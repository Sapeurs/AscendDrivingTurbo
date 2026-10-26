/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step2 fwd 算子注册（OpDef + Tiling 策略；语义：
 * output[index0[m],h,c] += attn[m,h] * v[index1[m],h,c] 散射聚合，fwd/bwd 成对 D1 裁决 B）。
 * 宏/签名照搬同仓先例：bev_pool_v3.cpp（OpDef/Tiling/InferShape 形态）
 * + farthest_point_sampling.cpp（aicoreConfig support_aclnn + opFile.value + GetCoreNumAiv 动态核数）。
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
constexpr size_t INPUT_ATTN = 0;   // (M, h) float32
constexpr size_t INPUT_V = 1;      // (N_v, h, hdim) float32
constexpr size_t INPUT_INDEX0 = 2; // (M,) int32，值域 [0, N_q) 可重复
constexpr size_t INPUT_INDEX1 = 3; // (M,) int32，值域 [0, N_v) 可重复
constexpr size_t ATTR_NQ_IDX = 0;
constexpr size_t ATTR_M_IDX = 1;
constexpr size_t ATTR_H_IDX = 2;
constexpr size_t ATTR_C_IDX = 3;
constexpr uint64_t C_CHUNK_VECTOR = 64; // 行内向量分块上限（WholeReduceSum 单 repeat 64 float 上限）
constexpr uint64_t UB_RESERVE = 16 * 1024; // 队列 descriptor/系统余量（预算外留白）
constexpr uint64_t VEC_ALIGN = 8;          // 8 对齐 + V 指令 count 下限
} // namespace

namespace optiling {
static ge::graphStatus TilingForAttentionStep2(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    AttentionStep2TilingData tiling;
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = platform.GetCoreNumAiv(); // vector 核数动态获取，勿硬编码
    if (coreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep2 tiling: get core num of AIV failed.");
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
        AD_DRIVING_LOGE("AttentionStep2 tiling: invalid attrs nQ=%ld m=%ld h=%ld c=%ld.", (long)nQ, (long)m,
            (long)h, (long)c);
        return ge::GRAPH_FAILED;
    }
    if (c % h != 0) { // CUDA 语义 C=h*hdim 恒整除；整除断言 host 侧收敛（D4）
        AD_DRIVING_LOGE("AttentionStep2 tiling: c(%ld) must be divisible by h(%ld).", (long)c, (long)h);
        return ge::GRAPH_FAILED;
    }
    int64_t hdim = c / h;
    // shape 交叉校验（防御错值：attr 与张量形状失配提前失败）
    if (attnShape->GetOriginShape().GetDim(0) != m || attnShape->GetOriginShape().GetDim(1) != h ||
        vShape->GetOriginShape().GetDim(1) != h || vShape->GetOriginShape().GetDim(2) != hdim) {
        AD_DRIVING_LOGE("AttentionStep2 tiling: attr m/h/c mismatch with tensor shapes (attn %ldx%ld, v dim1=%ld "
                        "dim2=%ld).",
            (long)attnShape->GetOriginShape().GetDim(0), (long)attnShape->GetOriginShape().GetDim(1),
            (long)vShape->GetOriginShape().GetDim(1), (long)vShape->GetOriginShape().GetDim(2));
        return ge::GRAPH_FAILED;
    }

    // 行缓冲：h * AlignUp8(hdim) * 4B（hdim<8 时 Muls count=8 pad 计算的富余槽，pad 永不进入出向，D4）
    uint64_t hdimAlign = AlignUp(static_cast<uint64_t>(hdim), VEC_ALIGN);
    uint64_t rowBytes = static_cast<uint64_t>(h) * hdimAlign * sizeof(float);
    // fwd UB：rowInQue×2 + rowOutQue×2（TQue 双缓冲）
    uint64_t queBytes = 4 * rowBytes;
    // 每边流式开销：attn h*4B + index0/index1 各 4B
    uint64_t perEdgeBytes = static_cast<uint64_t>(h) * sizeof(float) + 2 * sizeof(int32_t);
    if (queBytes + UB_RESERVE > ubSize) {
        AD_DRIVING_LOGE("AttentionStep2 tiling: row %lu bytes does not fit UB %lu (queues %lu + reserve %lu).",
            rowBytes, ubSize, queBytes, UB_RESERVE);
        return ge::GRAPH_FAILED;
    }
    uint64_t mChunk = (ubSize - UB_RESERVE - queBytes) / perEdgeBytes;
    mChunk = mChunk / VEC_ALIGN * VEC_ALIGN; // AlignDown8
    if (mChunk == 0) {
        mChunk = 1; // 大行单边流式兜底（每轮 1 边仍正确）
    }

    // 核分配（D2 裁决 B：全核均匀化，Block Dim 空转消除）
    uint64_t avgTaskNum = DivCeil(static_cast<uint64_t>(m), static_cast<uint64_t>(coreNum));
    avgTaskNum = AlignUp(avgTaskNum, VEC_ALIGN);
    avgTaskNum = std::min(avgTaskNum, mChunk); // maxMPerCore = mChunk（UB 预算允许的单核边数上限）
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), DivCeil(static_cast<uint64_t>(m), avgTaskNum));
    if (usedCoreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep2 tiling: usedCoreNum is 0 (m=%ld).", (long)m);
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
    AD_DRIVING_LOGI("AttentionStep2 tiling: usedCoreNum=%lu, m=%lu, avgTaskNum=%lu, tailTaskNum=%lu, hdim=%ld, "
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
static ge::graphStatus InferShapeForAttentionStep2(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    auto nQPtr = attrs->GetInt(ATTR_NQ_IDX);
    auto hPtr = attrs->GetInt(ATTR_H_IDX);
    auto cPtr = attrs->GetInt(ATTR_C_IDX);
    CHECK_NULLPTR(nQPtr);
    CHECK_NULLPTR(hPtr);
    CHECK_NULLPTR(cPtr);
    if (*nQPtr < 0 || *hPtr <= 0 || *cPtr <= 0 || *cPtr % *hPtr != 0) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    *outShape = {*nQPtr, *hPtr, *cPtr / *hPtr}; // (N_q, h, hdim)
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAttentionStep2(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AttentionStep2 : public OpDef {
  public:
    explicit AttentionStep2(const char *name) : OpDef(name) {
        this->Input("attn") // (M, h) float32 注意力权重（step1 输出）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("v") // (N_v, h, hdim) float32 value 张量
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index0") // (M,) int32 输出（query）索引，可重复
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index1") // (M,) int32 value 索引，可重复
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("n_q").AttrType(REQUIRED).Int();
        this->Attr("m").AttrType(REQUIRED).Int();
        this->Attr("h").AttrType(REQUIRED).Int();
        this->Attr("c").AttrType(REQUIRED).Int();

        this->Output("output") // (N_q, h, hdim) float32 散射聚合输出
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
            .ExtendCfgInfo("opFile.value", "attention_step2"); // kernel 文件名锚定

        this->AICore().SetTiling(optiling::TilingForAttentionStep2);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AttentionStep2).InferShape(InferShapeForAttentionStep2).InferDataType(InferDataTypeForAttentionStep2);

OP_ADD(AttentionStep2);
} // namespace ops
