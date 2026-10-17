/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * InterpolationGrad AscendC op_host (Vector/AIV_ONLY) — backward 载体。
 * 语义基准: Pointcept pointops interpolation_backward（atomicAdd 散射累加:
 * grad_input[m',c] = Σ_{(n,i): idx[n,i]=m'} grad_out[n,c] * weight[n,i]）。
 * - D2 双 OpDef（OD-44 硬约束）: 与 Interpolation(forward) 独立注册——bwd 行维取 grad_out(in0)
 *   而 fwd 取 idx(in1), 共享 Tiling 函数会 GetDim 读错张量 → 输出全零, 必须拆分且索引常量
 *   各自维护（本文件禁 include/复用 fwd 的 GetDim 逻辑）
 * - D5 原子策略: kernel 侧 SetAtomicAdd<float> + DataCopy 行加 + SetAtomicNone（bev_pool_v3_grad
 *   实锚同构）; GM 预零化由桥接 at::zeros 承担（api-atomic 前置条件）; float 原子累加非确定 =
 *   CUDA atomicAdd 同型（规格 §7 backward 一致披露）
 * - Attr m: grad_input 行数（无法从输入形状推导）, REQUIRED Int, ≥0（D6: m==0 允许——全 idx
 *   必无效 → 零散射, grad_input 全零, 与 CUDA 合法域一致）
 * - 契约/分核/空维度: 与 fwd 同构（k ∈ [1,128] / c % 8 == 0 / c ≤ 512 双层校验之外层;
 *   行维 n 均分 nPerCore = DivCeil(n, coreNum) plain 全核分配; 单实例无 TilingKey）
 */
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "interpolation_grad_tiling.h"
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
// 输入/Attr 索引常量（OD-44: bwd 行维取 grad_out(in0)——与 fwd(idx 为 in1) 禁止共享 GetDim 逻辑）
constexpr size_t GRAD_OUT_IN = 0;
constexpr size_t ATTR_M_IDX = 0;
constexpr uint64_t K_MAX = 128;  // 规格 §4 valid_range（与 fwd 同一常量语义, 双层校验之外层）
constexpr uint64_t C_ALIGN = 8;  // OD-34 派生通道契约（D4）
constexpr uint64_t C_CAP = 512;  // UB 预算守卫（D6 表, design §5.1 重算依据）
} // namespace

namespace optiling {
static ge::graphStatus TilingForInterpolationBackward(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto gradOutShape = context->GetRequiredInputShape(GRAD_OUT_IN); // (n, c) 行维输入
    auto idxShape = context->GetRequiredInputShape(1);               // (n, k)
    auto weightShape = context->GetRequiredInputShape(2);            // (n, k)
    if (gradOutShape == nullptr || idxShape == nullptr || weightShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (gradOutShape->GetOriginShape().GetDimNum() != 2 || idxShape->GetOriginShape().GetDimNum() != 2 ||
        weightShape->GetOriginShape().GetDimNum() != 2) {
        AD_DRIVING_LOGE("InterpolationGrad tiling: grad_out/idx/weight must all be 2D (n, c)/(n, k)/(n, k).");
        return ge::GRAPH_FAILED;
    }
    uint64_t c = gradOutShape->GetOriginShape().GetDim(1);
    uint64_t n = idxShape->GetOriginShape().GetDim(0);
    uint64_t k = idxShape->GetOriginShape().GetDim(1);
    if (gradOutShape->GetOriginShape().GetDim(0) != n) {
        AD_DRIVING_LOGE("InterpolationGrad tiling: grad_out and idx must agree on n (dim0).");
        return ge::GRAPH_FAILED;
    }
    if (weightShape->GetOriginShape().GetDim(0) != n || weightShape->GetOriginShape().GetDim(1) != k) {
        AD_DRIVING_LOGE("InterpolationGrad tiling: idx and weight must have the same shape (n, k).");
        return ge::GRAPH_FAILED;
    }
    if (k < 1 || k > K_MAX) {
        AD_DRIVING_LOGE("InterpolationGrad tiling: k must be in [1, %lu], got %lu.", K_MAX, k);
        return ge::GRAPH_FAILED;
    }
    if (c == 0 || c % C_ALIGN != 0 || c > C_CAP) {
        AD_DRIVING_LOGE("InterpolationGrad tiling: channel c must be nonzero, divisible by %lu and <= %lu, got %lu "
            "(pad at python layer for c %% 8 != 0).",
            C_ALIGN, C_CAP, c);
        return ge::GRAPH_FAILED;
    }
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto mPtr = attrsPtr->GetInt(ATTR_M_IDX);
    CHECK_NULLPTR(mPtr);
    if (*mPtr < 0) {
        AD_DRIVING_LOGE("InterpolationGrad tiling: attr m must be >= 0, got %ld.", *mPtr);
        return ge::GRAPH_FAILED;
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("InterpolationGrad tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }

    // 分核(D7): 与 fwd 同构——行维 n plain DivCeil 全核分配; n==0 允许（零行循环 no-op）
    uint64_t nPerCore = DivCeil(n, static_cast<uint64_t>(coreNum));
    if (nPerCore == 0) {
        nPerCore = 1;
    }
    uint64_t usedCoreNum = DivCeil(n, nPerCore);
    if (usedCoreNum == 0) {
        usedCoreNum = 1;
    }
    uint64_t nTail = n - (usedCoreNum - 1) * nPerCore;
    context->SetBlockDim(usedCoreNum);

    InterpolationGradTilingData tiling;
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_nTotal(n);
    tiling.set_mTotal(static_cast<uint64_t>(*mPtr)); // Attr m 回填（grad_input 行数 + valid 谓词上界）
    tiling.set_cTotal(c);
    tiling.set_k(k);
    tiling.set_nPerCore(nPerCore);
    tiling.set_nTail(nTail);
    tiling.set_reserve0(0); // 预留: 策略位（invalid 谓词上界/对拍开关扩展）
    tiling.set_reserve1(0); // 预留: chunk/对齐调优字段（T8 消费, design §5.3 预算公式重核义务）
    AD_DRIVING_LOGI("InterpolationGrad tiling: m=%ld, n=%lu, c=%lu, k=%lu, usedCoreNum=%lu, nPerCore=%lu, nTail=%lu.",
        *mPtr, n, c, k, usedCoreNum, nPerCore, nTail);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForInterpolationGrad(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    auto mPtr = attrs == nullptr ? nullptr : attrs->GetInt(0);
    CHECK_NULLPTR(mPtr);
    if (*mPtr < 0) {
        return ge::GRAPH_FAILED;
    }
    auto gradOutShape = context->GetRequiredInputShape(0); // (n, c)
    CHECK_NULLPTR(gradOutShape);
    gert::Shape *gradInShape = context->GetOutputShape(0);
    CHECK_NULLPTR(gradInShape);
    gradInShape->SetDimNum(2);
    gradInShape->SetDim(0, *mPtr); // m 取 Attr（GetIdx 0）
    gradInShape->SetDim(1, gradOutShape->GetDim(1));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForInterpolationGrad(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_FLOAT); // grad_input (m, c)
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class InterpolationGrad : public OpDef {
  public:
    explicit InterpolationGrad(const char *name) : OpDef(name) {
        this->Input("grad_out") // (n, c) 行维输入（OD-44: bwd 行维在 in0）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("idx") // (n, k) int32, knn_query 产出（forward 时保存）
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("weight") // (n, k) float32, torch 侧算好（D1）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("m").AttrType(REQUIRED).Int(); // grad_input 行数（无法从输入形状推导）

        this->Output("grad_input") // (m, c)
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
            .ExtendCfgInfo("opFile.value", "interpolation_grad"); // OD-22 文件名锚定

        this->AICore().SetTiling(optiling::TilingForInterpolationBackward); // OD-44 独立 Tiling 函数
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(InterpolationGrad)
    .InferShape(InferShapeForInterpolationGrad)
    .InferDataType(InferDataTypeForInterpolationGrad);

OP_ADD(InterpolationGrad);
} // namespace ops
