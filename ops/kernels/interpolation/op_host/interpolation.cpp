/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Interpolation AscendC op_host (Vector/AIV_ONLY) — forward 载体。
 * 语义基准: Pointcept pointops interpolation（(idx, weight) → 加权聚合纯 gather,
 * output[n,c] = Σ_i weight[n,i] * feat[idx[n,i],c]）。
 * - D1 忠实形态: 权重三步（recip → row_sum → normalize）留 torch 侧（IEEE 正确舍入; TL-1:
 *   AscendC Div/Reciprocal 为 fast-rcp 型近似, 禁在 kernel 内做权重归一化）——kernel 仅消费
 *   (feat, idx, weight), idx/dist 复用既有 npu_knn_query（T1 已证 1:1）
 * - 输入 feat (m, c) / idx (n, k) int32（knn_query 产出）/ weight (n, k) float（torch 侧算好）;
 *   无 Attr（k 由 idx.shape[1] 携带）; 输出 out (n, c)
 * - 契约: k ∈ [1, 128]（规格 valid_range, 双层校验之外层——内层 ad_driving/csrc/Interpolation.cpp）/
 *   c % 8 == 0（OD-34 V count 硬下限 8 + MTE 行搬运 32B 对齐, c%8≠0 由 python 组合层端到端零填充消化）/
 *   c ≤ 512（UB 预算守卫: c=512 最坏 182272B ≈ 178KB/192KB, design §五）
 * - 空维度(D6): n==0 / m==0 允许（安全超集下良定义——无效 idx 贡献置零, n==0 零行循环 no-op;
 *   与 knn 的 m==0 拒绝有意分叉, design §一 D6 表已声明理由）
 * - 无效索引(D3 安全超集): kernel 统一谓词 0 <= idx < mTotal（idx=-1 未满位哨兵贡献置零——
 *   CUDA 载体该域为 UB, 双载体披露见 ad_driving/ops/interpolation.py docstring）
 * - 分核(D7): 查询点行维 n 一维均分, nPerCore = DivCeil(n, coreNum) plain 全核分配（无 8 对齐需求,
 *   knn iter1 M3 实证防空转）; usedCoreNum = DivCeil(n, nPerCore); nTail 末核行数互证;
 *   单实例无 TilingKey
 */
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "interpolation_tiling.h"
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
// 输入索引常量（OD-44: fwd 行维取 idx(in1)——与 bwd(grad_out 为 in0) 禁止共享 GetDim 逻辑,
// 两 Tiling 函数索引常量各自维护）
constexpr size_t IDX_IN = 1;
constexpr uint64_t K_MAX = 128;   // 规格 §4 valid_range（knn_query op_host:28 同款常量）
constexpr uint64_t C_ALIGN = 8;   // OD-34 派生通道契约（D4）
constexpr uint64_t C_CAP = 512;   // UB 预算守卫（D6 表, design §5.1 重算依据）
} // namespace

namespace optiling {
static ge::graphStatus TilingForInterpolationForward(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto featShape = context->GetRequiredInputShape(0);     // (m, c)
    auto idxShape = context->GetRequiredInputShape(IDX_IN); // (n, k)
    auto weightShape = context->GetRequiredInputShape(2);   // (n, k)
    if (featShape == nullptr || idxShape == nullptr || weightShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (featShape->GetOriginShape().GetDimNum() != 2 || idxShape->GetOriginShape().GetDimNum() != 2 ||
        weightShape->GetOriginShape().GetDimNum() != 2) {
        AD_DRIVING_LOGE("Interpolation tiling: feat/idx/weight must all be 2D (m, c)/(n, k)/(n, k).");
        return ge::GRAPH_FAILED;
    }
    uint64_t m = featShape->GetOriginShape().GetDim(0);
    uint64_t c = featShape->GetOriginShape().GetDim(1);
    uint64_t n = idxShape->GetOriginShape().GetDim(0);
    uint64_t k = idxShape->GetOriginShape().GetDim(1);
    if (weightShape->GetOriginShape().GetDim(0) != n || weightShape->GetOriginShape().GetDim(1) != k) {
        AD_DRIVING_LOGE("Interpolation tiling: idx and weight must have the same shape (n, k).");
        return ge::GRAPH_FAILED;
    }
    if (k < 1 || k > K_MAX) {
        AD_DRIVING_LOGE("Interpolation tiling: k must be in [1, %lu], got %lu.", K_MAX, k);
        return ge::GRAPH_FAILED;
    }
    if (c == 0 || c % C_ALIGN != 0 || c > C_CAP) {
        AD_DRIVING_LOGE("Interpolation tiling: channel c must be nonzero, divisible by %lu and <= %lu, got %lu "
            "(pad at python layer for c %% 8 != 0).",
            C_ALIGN, C_CAP, c);
        return ge::GRAPH_FAILED;
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("Interpolation tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }

    // 分核(D7): plain DivCeil 全核分配（knn_query op_host:95 同款）; n==0 允许（D6 表）:
    // nPerCore=1 / usedCoreNum=1, kernel 零行循环 no-op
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

    InterpolationTilingData tiling;
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_nTotal(n);
    tiling.set_mTotal(m);
    tiling.set_cTotal(c);
    tiling.set_k(k);
    tiling.set_nPerCore(nPerCore);
    tiling.set_nTail(nTail);
    tiling.set_reserve0(0); // 预留: 策略位（invalid 谓词上界/对拍开关扩展）
    tiling.set_reserve1(0); // 预留: chunk/对齐调优字段（T8 消费, design §5.3 预算公式重核义务）
    AD_DRIVING_LOGI("Interpolation tiling: m=%lu, n=%lu, c=%lu, k=%lu, usedCoreNum=%lu, nPerCore=%lu, nTail=%lu.", m, n,
        c, k, usedCoreNum, nPerCore, nTail);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForInterpolation(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto featShape = context->GetRequiredInputShape(0); // (m, c)
    auto idxShape = context->GetRequiredInputShape(1);  // (n, k)
    CHECK_NULLPTR(featShape);
    CHECK_NULLPTR(idxShape);
    gert::Shape *outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    outShape->SetDimNum(2);
    outShape->SetDim(0, idxShape->GetDim(0)); // n 取 idx.dim0
    outShape->SetDim(1, featShape->GetDim(1)); // c 取 feat.dim1
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForInterpolation(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_FLOAT); // out (n, c)
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class Interpolation : public OpDef {
  public:
    explicit Interpolation(const char *name) : OpDef(name) {
        this->Input("feat") // (m, c) 源点特征
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("idx") // (n, k) int32, knn_query 产出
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

        this->Output("out") // (n, c)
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
            .ExtendCfgInfo("opFile.value", "interpolation"); // OD-22 文件名锚定（kernel 文件名==算子名）

        this->AICore().SetTiling(optiling::TilingForInterpolationForward);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(Interpolation).InferShape(InferShapeForInterpolation).InferDataType(InferDataTypeForInterpolation);

OP_ADD(Interpolation);
} // namespace ops
