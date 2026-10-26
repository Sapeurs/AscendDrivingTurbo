/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step2_grad bwd 算子注册（OpDef + Tiling 策略；语义：
 * grad_attn[m,h] = Σ_c grad_out[index0[m],h,c] * v[index1[m],h,c]
 * grad_v[index1[m],h,c] += grad_out[index0[m],h,c] * attn[m,h]）。
 * 成对先例：bev_pool_v3_grad.cpp（bwd OpDef 形态）；注册面同 fwd（aicoreConfig support_aclnn）。
 */
#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include <cstdint>

#include "attention_step2_tiling.h"
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t INPUT_GRAD_OUTPUT = 0; // (N_q, h, hdim) float32
constexpr size_t INPUT_ATTN = 1;        // (M, h) float32
constexpr size_t INPUT_V = 2;           // (N_v, h, hdim) float32
constexpr size_t INPUT_INDEX0 = 3;      // (M,) int32
constexpr size_t INPUT_INDEX1 = 4;      // (M,) int32
constexpr size_t OUTPUT_GRAD_ATTN = 0;  // (M, h) float32（c 维归约，核内直写 D3.3）
constexpr size_t OUTPUT_GRAD_V = 1;     // (N_v, h, hdim) float32（index1 散射原子累加 D3.2）
constexpr size_t ATTR_NQ_IDX = 0;
constexpr size_t ATTR_M_IDX = 1;
constexpr size_t ATTR_H_IDX = 2;
constexpr size_t ATTR_C_IDX = 3;
constexpr uint64_t C_CHUNK_VECTOR = 64;
constexpr uint64_t UB_RESERVE = 16 * 1024;
constexpr uint64_t VEC_ALIGN = 8;
} // namespace

namespace optiling {
static ge::graphStatus TilingForAttentionStep2Grad(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    AttentionStep2GradTilingData tiling;
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep2Grad tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto attnShape = context->GetRequiredInputShape(INPUT_ATTN);
    auto vShape = context->GetRequiredInputShape(INPUT_V);
    if (attnShape == nullptr || vShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto nQPtr = attrsPtr->GetInt(ATTR_NQ_IDX);
    auto mPtr = attrsPtr->GetInt(ATTR_M_IDX);
    auto hPtr = attrsPtr->GetInt(ATTR_H_IDX);
    auto cPtr = attrsPtr->GetInt(ATTR_C_IDX);
    CHECK_NULLPTR(nQPtr);
    CHECK_NULLPTR(mPtr);
    CHECK_NULLPTR(hPtr);
    CHECK_NULLPTR(cPtr);
    int64_t nQ = *nQPtr;
    int64_t m = *mPtr;
    int64_t h = *hPtr;
    int64_t c = *cPtr;
    if (nQ < 0 || m <= 0 || h <= 0 || c <= 0) {
        AD_DRIVING_LOGE("AttentionStep2Grad tiling: invalid attrs nQ=%ld m=%ld h=%ld c=%ld.", (long)nQ, (long)m,
            (long)h, (long)c);
        return ge::GRAPH_FAILED;
    }
    if (c % h != 0) {
        AD_DRIVING_LOGE("AttentionStep2Grad tiling: c(%ld) must be divisible by h(%ld).", (long)c, (long)h);
        return ge::GRAPH_FAILED;
    }
    int64_t hdim = c / h;
    if (hdim > 4096) { // bwd 二级归约 partialBuf 64 槽容量：DivCeil(hdim,64) <= 64（kernel ReduceHead 契约）
        AD_DRIVING_LOGE("AttentionStep2Grad tiling: hdim(%ld) exceeds supported 4096 for in-kernel reduction.",
            (long)hdim);
        return ge::GRAPH_FAILED;
    }
    if (attnShape->GetOriginShape().GetDim(0) != m || attnShape->GetOriginShape().GetDim(1) != h ||
        vShape->GetOriginShape().GetDim(1) != h || vShape->GetOriginShape().GetDim(2) != hdim) {
        AD_DRIVING_LOGE("AttentionStep2Grad tiling: attr m/h/c mismatch with tensor shapes (attn %ldx%ld, v dim1=%ld "
                        "dim2=%ld).",
            (long)attnShape->GetOriginShape().GetDim(0), (long)attnShape->GetOriginShape().GetDim(1),
            (long)vShape->GetOriginShape().GetDim(1), (long)vShape->GetOriginShape().GetDim(2));
        return ge::GRAPH_FAILED;
    }

    uint64_t hdimAlign = AlignUp(static_cast<uint64_t>(hdim), VEC_ALIGN);
    uint64_t rowBytes = static_cast<uint64_t>(h) * hdimAlign * sizeof(float);
    // bwd UB：goInQue×2 + vInQue×2 + rowOutQue×2（伪代码按两 TQue 展开）
    uint64_t queBytes = 6 * rowBytes;
    // 每边流式开销：attn mChunk*h*4 + grad_attn 攒批 mChunk*h*4 + index0/index1 各 4B
    uint64_t perEdgeBytes = 2 * static_cast<uint64_t>(h) * sizeof(float) + 2 * sizeof(int32_t);
    if (queBytes + UB_RESERVE > ubSize) {
        AD_DRIVING_LOGE("AttentionStep2Grad tiling: row %lu bytes does not fit UB %lu (queues %lu + reserve %lu).",
            rowBytes, ubSize, queBytes, UB_RESERVE);
        return ge::GRAPH_FAILED;
    }
    uint64_t mChunk = (ubSize - UB_RESERVE - queBytes) / perEdgeBytes;
    mChunk = mChunk / VEC_ALIGN * VEC_ALIGN;
    if (mChunk == 0) {
        mChunk = 1;
    }

    // 核分配与 fwd 同式独立计算（D1：便于未来非对称调优）
    uint64_t avgTaskNum = DivCeil(static_cast<uint64_t>(m), static_cast<uint64_t>(coreNum));
    avgTaskNum = AlignUp(avgTaskNum, VEC_ALIGN);
    avgTaskNum = std::min(avgTaskNum, mChunk);
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), DivCeil(static_cast<uint64_t>(m), avgTaskNum));
    if (usedCoreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep2Grad tiling: usedCoreNum is 0 (m=%ld).", (long)m);
        return ge::GRAPH_FAILED;
    }
    uint64_t tailTaskNum = static_cast<uint64_t>(m) - (usedCoreNum - 1) * avgTaskNum;
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);

    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_totalTaskNum(static_cast<uint64_t>(m));
    tiling.set_avgTaskNum(avgTaskNum);
    tiling.set_tailTaskNum(tailTaskNum);
    tiling.set_nQ(static_cast<uint64_t>(nQ));
    tiling.set_mTotal(static_cast<uint64_t>(m));
    tiling.set_hDim(static_cast<uint64_t>(hdim));
    tiling.set_hHead(static_cast<uint64_t>(h));
    tiling.set_cTotal(static_cast<uint64_t>(c));
    tiling.set_mChunk(mChunk);
    tiling.set_cChunk(std::min(static_cast<uint64_t>(c), C_CHUNK_VECTOR));
    AD_DRIVING_LOGI("AttentionStep2Grad tiling: usedCoreNum=%lu, m=%lu, avgTaskNum=%lu, tailTaskNum=%lu, hdim=%ld, "
                    "h=%ld, c=%ld, mChunk=%lu, cChunk=%lu.",
        usedCoreNum, (unsigned long)m, avgTaskNum, tailTaskNum, (long)hdim, (long)h, (long)c, mChunk,
        std::min(static_cast<uint64_t>(c), C_CHUNK_VECTOR));

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForAttentionStep2Grad(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    auto nQPtr = attrs->GetInt(ATTR_NQ_IDX);
    auto mPtr = attrs->GetInt(ATTR_M_IDX);
    auto hPtr = attrs->GetInt(ATTR_H_IDX);
    CHECK_NULLPTR(nQPtr);
    CHECK_NULLPTR(mPtr);
    CHECK_NULLPTR(hPtr);
    auto cPtr = attrs->GetInt(ATTR_C_IDX);
    CHECK_NULLPTR(cPtr);
    if (*nQPtr < 0 || *mPtr <= 0 || *hPtr <= 0 || *cPtr <= 0 || *cPtr % *hPtr != 0) {
        return ge::GRAPH_FAILED;
    }
    auto vShape = context->GetRequiredInputShape(INPUT_V);
    CHECK_NULLPTR(vShape);
    gert::Shape *gradAttnShape = context->GetOutputShape(OUTPUT_GRAD_ATTN);
    gert::Shape *gradVShape = context->GetOutputShape(OUTPUT_GRAD_V);
    CHECK_NULLPTR(gradAttnShape);
    CHECK_NULLPTR(gradVShape);
    *gradAttnShape = {*mPtr, *hPtr};                                  // (M, h)
    *gradVShape = {vShape->GetDim(0), *hPtr, *cPtr / *hPtr}; // (N_v, h, hdim)（InferShapeContext 返回 gert::Shape*，无 GetOriginShape）
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAttentionStep2Grad(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(OUTPUT_GRAD_ATTN, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_GRAD_V, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AttentionStep2Grad : public OpDef {
  public:
    explicit AttentionStep2Grad(const char *name) : OpDef(name) {
        this->Input("grad_output") // (N_q, h, hdim) float32 上游梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("attn") // (M, h) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v") // (N_v, h, hdim) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index0") // (M,) int32，无梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index1") // (M,) int32，无梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("n_q").AttrType(REQUIRED).Int();
        this->Attr("m").AttrType(REQUIRED).Int();
        this->Attr("h").AttrType(REQUIRED).Int();
        this->Attr("c").AttrType(REQUIRED).Int();

        this->Output("grad_attn") // (M, h) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_v") // (N_v, h, hdim) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "attention_step2_grad"); // kernel 文件名锚定

        this->AICore().SetTiling(optiling::TilingForAttentionStep2Grad);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AttentionStep2Grad)
    .InferShape(InferShapeForAttentionStep2Grad)
    .InferDataType(InferDataTypeForAttentionStep2Grad);

OP_ADD(AttentionStep2Grad);
} // namespace ops
