/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step1_v2_grad bwd 算子注册（OpDef + Tiling 策略；语义：
 * grad_q[q,h,i] = Σ_{m∈seg(q)} grad_out[m,h] * k[index1[m],h,i]（UB 累加直写，D3 裁决②）
 * grad_k[index1[m],h,i] += grad_out[m,h] * q[q_idx,h,i]（全局原子散射，D3 裁决①），fwd/bwd 成对 D1 裁决 B）。
 * 宏/签名照搬同仓先例：bev_pool_v3_grad.cpp（成对注册/双输出 InferShape 形态）
 * + attention_step2_grad.cpp（aicoreConfig support_aclnn + opFile.value + GetCoreNumAiv 动态核数）。
 * 硬约束：hdim∈{16,32} / n_max≤1024 host 校验拒绝；TilingKey 0=hdim16 / 1=hdim32（双模板守卫逐路一致）。
 */
#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include <cstdint>

#include "attention_step1_v2_tiling.h"
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr size_t INPUT_GRAD_OUT = 0; // (M, h) float32 上游梯度
constexpr size_t INPUT_INDEX1 = 1;   // (M,) int32
constexpr size_t INPUT_OFFSETS = 2;  // (N_q+1,) int32
constexpr size_t INPUT_Q = 3;        // (N_q, h, hdim) float32
constexpr size_t INPUT_K = 4;        // (N_k, h, hdim) float32
constexpr size_t OUTPUT_GRAD_Q = 0;  // (N_q, h, hdim)（= q shape）
constexpr size_t OUTPUT_GRAD_K = 1;  // (N_k, h, hdim)（= k shape）
constexpr size_t ATTR_NMAX_IDX = 0;
constexpr size_t ATTR_M_IDX = 1;
constexpr uint64_t VEC_ALIGN = 8;          // V 指令 count 8 对齐
constexpr uint64_t CHUNK_CAP = 1024;
constexpr uint64_t CHUNK_FLOOR = 16;
constexpr uint64_t RESERVE_UB = 10 * 1024;
// bwd 每 chunk 行 UB 字节数（kernel InitBuffer 一一对应，per-q 全宽布局）：
//   kBlockQue 双缓冲 2*cDim*4 + resultQue(散射行) 双缓冲 2*cDim*4 + goQue(slab [chunk,h]) 双缓冲 2*h*4
//   + idx1Que 双缓冲 2*4
constexpr uint64_t BWD_UB_PER_ROW(uint64_t h, uint64_t d) { return 16 * h * d + 8 * h + 8; }
// bwd 固定 UB：query/acc/gob/prod 各 cDim*4 + offsets 2*4 + 余量
constexpr uint64_t BWD_UB_STATIC(uint64_t h, uint64_t d) { return 16 * h * d + 1024; }
} // namespace

namespace optiling {
static ge::graphStatus TilingForAttentionStep1V2Grad(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    AttentionStep1V2GradTilingData tiling;
    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    auto gradOutShape = context->GetRequiredInputShape(INPUT_GRAD_OUT);
    auto index1Shape = context->GetRequiredInputShape(INPUT_INDEX1);
    auto offsetsShape = context->GetRequiredInputShape(INPUT_OFFSETS);
    auto qShape = context->GetRequiredInputShape(INPUT_Q);
    auto kShape = context->GetRequiredInputShape(INPUT_K);
    if (gradOutShape == nullptr || index1Shape == nullptr || offsetsShape == nullptr || qShape == nullptr ||
        kShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (gradOutShape->GetOriginShape().GetDimNum() != 2 || index1Shape->GetOriginShape().GetDimNum() != 1 ||
        offsetsShape->GetOriginShape().GetDimNum() != 1 || qShape->GetOriginShape().GetDimNum() != 3 ||
        kShape->GetOriginShape().GetDimNum() != 3) {
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: invalid dims grad_out=%u index1=%u offsets=%u q=%u k=%u.",
            gradOutShape->GetOriginShape().GetDimNum(), index1Shape->GetOriginShape().GetDimNum(),
            offsetsShape->GetOriginShape().GetDimNum(), qShape->GetOriginShape().GetDimNum(),
            kShape->GetOriginShape().GetDimNum());
        return ge::GRAPH_FAILED;
    }
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto nMaxPtr = attrsPtr->GetInt(ATTR_NMAX_IDX);
    auto mPtr = attrsPtr->GetInt(ATTR_M_IDX);
    CHECK_NULLPTR(nMaxPtr);
    CHECK_NULLPTR(mPtr);
    int64_t nMax = *nMaxPtr;
    int64_t m = *mPtr;
    if (nMax < 0 || m < 0) {
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: invalid attrs n_max=%ld m=%ld.", (long)nMax, (long)m);
        return ge::GRAPH_FAILED;
    }
    if (nMax > 1024) { // D4
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: n_max(%ld) exceeds hard limit 1024.", (long)nMax);
        return ge::GRAPH_FAILED;
    }
    uint64_t nQ = offsetsShape->GetOriginShape().GetDim(0) - 1;
    uint64_t mIndex1 = index1Shape->GetOriginShape().GetDim(0);
    uint64_t h = qShape->GetOriginShape().GetDim(1);
    uint64_t hdim = qShape->GetOriginShape().GetDim(2);
    if (hdim != 16 && hdim != 32) { // D4：源码 throw "d != 16 and d != 32" 的 host 对应物
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: hdim %lu not in {16, 32} (d != 16 and d != 32).",
            (unsigned long)hdim);
        return ge::GRAPH_FAILED;
    }
    // shape 交叉校验（OpDef 节；grad_out 必须 (M, h)）
    if (static_cast<uint64_t>(m) != mIndex1) {
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: attr m(%ld) != index1 dim0(%lu).", (long)m,
            (unsigned long)mIndex1);
        return ge::GRAPH_FAILED;
    }
    if (gradOutShape->GetOriginShape().GetDim(0) != mIndex1 || gradOutShape->GetOriginShape().GetDim(1) != h) {
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: grad_out (%lu,%lu) != (M=%lu, h=%lu).",
            (unsigned long)gradOutShape->GetOriginShape().GetDim(0),
            (unsigned long)gradOutShape->GetOriginShape().GetDim(1), (unsigned long)mIndex1, (unsigned long)h);
        return ge::GRAPH_FAILED;
    }
    if (qShape->GetOriginShape().GetDim(0) != nQ || kShape->GetOriginShape().GetDim(0) != nQ) {
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: q dim0(%lu)/k dim0(%lu) != N_q(%lu) (offsets len - 1).",
            (unsigned long)qShape->GetOriginShape().GetDim(0), (unsigned long)kShape->GetOriginShape().GetDim(0),
            (unsigned long)nQ);
        return ge::GRAPH_FAILED;
    }
    if (kShape->GetOriginShape().GetDim(1) != h || kShape->GetOriginShape().GetDim(2) != hdim) {
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: k dims (%lu,%lu) mismatch q head/hdim (%lu,%lu).",
            (unsigned long)kShape->GetOriginShape().GetDim(1), (unsigned long)kShape->GetOriginShape().GetDim(2),
            (unsigned long)h, (unsigned long)hdim);
        return ge::GRAPH_FAILED;
    }

    // 核分配（任务 = q_idx 全宽（覆盖全 h），taskNum = nQ；per-(q,h) → per-q 消除 h× 重复 gather
    // 与 per-m 标量/小 op 开销，kernel ProcessTask 一一对应）
    uint64_t taskNum = nQ;
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), taskNum);
    if (usedCoreNum == 0) {
        AD_DRIVING_LOGE("AttentionStep1V2Grad tiling: usedCoreNum is 0 (nQ=%lu h=%lu).", (unsigned long)nQ,
            (unsigned long)h);
        return ge::GRAPH_FAILED;
    }
    uint64_t avgTaskNum = taskNum / usedCoreNum;
    uint64_t tailTaskNum = taskNum % usedCoreNum;

    // chunkSize（bwd buffer 布局公式，kernel InitBuffer 一一对应）
    uint64_t nMaxCap = (nMax > 0) ? static_cast<uint64_t>(nMax) : CHUNK_CAP;
    uint64_t chunk = FloorAlign((ubSize - RESERVE_UB - BWD_UB_STATIC(h, hdim)) / BWD_UB_PER_ROW(h, hdim), VEC_ALIGN);
    chunk = std::min(chunk, std::min(nMaxCap, CHUNK_CAP));
    if (chunk < CHUNK_FLOOR) {
        chunk = CHUNK_FLOOR;
    }
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(hdim == 16 ? 0 : 1); // D4：TilingKey 0=hdim16 / 1=hdim32

    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_totalTaskNum(taskNum);
    tiling.set_avgTaskNum(avgTaskNum);
    tiling.set_tailTaskNum(tailTaskNum);
    tiling.set_nQ(nQ);
    tiling.set_mTotal(mIndex1);
    tiling.set_headNum(h);
    tiling.set_headDim(hdim);
    tiling.set_nMax(static_cast<uint64_t>(nMax));
    tiling.set_chunkSize(chunk);
    tiling.set_cDim(h * hdim);
    AD_DRIVING_LOGI("AttentionStep1V2Grad tiling: usedCoreNum=%lu, taskNum=%lu, avgTaskNum=%lu, tailTaskNum=%lu, "
                    "nQ=%lu, m=%lu, h=%lu, hdim=%lu, n_max=%ld, chunk=%lu.",
        usedCoreNum, taskNum, avgTaskNum, tailTaskNum, nQ, mIndex1, h, hdim, (long)nMax, chunk);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForAttentionStep1V2Grad(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs);
    auto mPtr = attrs->GetInt(ATTR_M_IDX);
    CHECK_NULLPTR(mPtr);
    auto index1Shape = context->GetRequiredInputShape(INPUT_INDEX1);
    auto offsetsShape = context->GetRequiredInputShape(INPUT_OFFSETS);
    auto qShape = context->GetRequiredInputShape(INPUT_Q);
    auto kShape = context->GetRequiredInputShape(INPUT_K);
    CHECK_NULLPTR(index1Shape);
    CHECK_NULLPTR(offsetsShape);
    CHECK_NULLPTR(qShape);
    CHECK_NULLPTR(kShape);
    if (*mPtr < 0 || qShape->GetDimNum() != 3 || kShape->GetDimNum() != 3 ||
        index1Shape->GetDim(0) != static_cast<int64_t>(*mPtr) ||
        qShape->GetDim(0) != offsetsShape->GetDim(0) - 1) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *gradQShape = context->GetOutputShape(OUTPUT_GRAD_Q);
    gert::Shape *gradKShape = context->GetOutputShape(OUTPUT_GRAD_K);
    CHECK_NULLPTR(gradQShape);
    CHECK_NULLPTR(gradKShape);
    *gradQShape = {qShape->GetDim(0), qShape->GetDim(1), qShape->GetDim(2)}; // (N_q, h, hdim)（= q shape）
    *gradKShape = {kShape->GetDim(0), kShape->GetDim(1), kShape->GetDim(2)}; // (N_k, h, hdim)（= k shape）
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAttentionStep1V2Grad(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(OUTPUT_GRAD_Q, ge::DT_FLOAT);
    context->SetOutputDataType(OUTPUT_GRAD_K, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AttentionStep1V2Grad : public OpDef {
  public:
    explicit AttentionStep1V2Grad(const char *name) : OpDef(name) {
        this->Input("grad_out") // (M, h) float32 上游梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index1") // (M,) int32，无梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("index0_offsets") // (N_q+1,) int32，无梯度
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("q") // (N_q, h, hdim) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("k") // (N_k, h, hdim) float32
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("n_max").AttrType(REQUIRED).Int(); // ≤1024（D4）
        this->Attr("m").AttrType(REQUIRED).Int();     // 一致性校验

        this->Output("grad_q") // (N_q, h, hdim) float32，UB 累加单写者直写（D3②）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("grad_k") // (N_k, h, hdim) float32，全局原子散射（D3①）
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
            .ExtendCfgInfo("opFile.value", "attention_step1_v2_grad"); // kernel 文件名锚定

        this->AICore().SetTiling(optiling::TilingForAttentionStep1V2Grad);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AttentionStep1V2Grad)
    .InferShape(InferShapeForAttentionStep1V2Grad)
    .InferDataType(InferDataTypeForAttentionStep1V2Grad);

OP_ADD(AttentionStep1V2Grad);
} // namespace ops
