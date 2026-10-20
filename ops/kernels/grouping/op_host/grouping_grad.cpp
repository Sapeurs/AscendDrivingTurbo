/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * GroupingGrad AscendC op_host (Vector/AIV_ONLY) — backward 载体（OD-142 分文件, fwd grouping.cpp 零改动）。
 * 语义基准: Pointcept pointops grouping backward 散射累加（T2 design_plan §a/§b, R2 修正口径）:
 *   grad_feat[j, ci] += grad_output[mi, si, cOff + ci]（grad_feat 零初始化后按 idx 散射累加）
 * - 输入 idx(m,nsample) int32 REQUIRED / grad_output(m,nsample,cIn) float32 REQUIRED;
 *   attr n int（源 feat 行数 = grad_feat 行数, D1 决策: 走 Attr 不设伪输入）/
 *   attr with_xyz bool（cIn = c + 3×with_xyz, cOff = 3×with_xyz）
 * - 输出 grad_feat(n,c) float32; D2 契约收窄: with_xyz=true 时坐标段梯度不反传（grad_xyz/new_xyz=null）
 * - legal_domain（R2-W2）: idx ∈ {0≤j<n} ∪ {-1}; 越界域（j<0 ∨ j>=n）行梯度直接丢弃（kernel 守卫,
 *   bwd 非法 idx 是写非法地址 → 硬正确性, design §e）
 * - 分核: 中心 m floor 全核分配 usedCoreNum=min(coreNum,m)（fwd 同构, OD-39; OD-43 结构性免疫——
 *   尾核多分而非空转, kernel 侧另有 coreEnd>mTotal 截断兜底）; coreUsed 独立重算对账（OD-43 审计锚）
 * - tileRows: UB 预算推导 AlignDown8((ub-10KB-6KB)/(8+8*cAlign)), ≤128（T7-opt1 tile 块化跨中心:
 *   bwd 行独立, 不设 nsample 上限; jCache/valid 栈缓存 128 容量同步约束）;
 *   tileRows=0 → GRAPH_FAILED（fwd :94-99 同款显式拒绝不静默）
 * - [决策 R2-W1] AddConfig 收窄至 910B 族（ascend910b/ascend910_93/950）, 不含 ascend310p:
 *   design §c 无 310P 原子 compat 分支（T2 审查指认缺口）; 仓内同构 backward 散射先例
 *   interpolation_grad.cpp 同样仅注册 910B 族; 目标 SoC=Ascend910_9382 实测（environment.md）
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "grouping_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint64_t RESERVE_UB = 10 * 1024; // 10 KB（CANN 栈余量, fwd 同口径）
constexpr uint64_t STATIC_UB = 6 * 1024;   // 6 KB（fwd 同口径, bwd 无 bcast 静态占用, 保守沿用）
constexpr uint64_t XYZ_DIM = 3;            // with_xyz 坐标段通道数
constexpr uint32_t MIN_ROWS = 1;           // m/nsample/c/n 下界
constexpr uint32_t TILE_ROWS_CAP = 128;    // kernel 侧 jCache 栈缓存容量上限（fwd :38 同款）
constexpr size_t ATTR_N_IDX = 0;           // attr n（源 feat 行数）
constexpr size_t ATTR_WITH_XYZ_IDX = 1;    // attr with_xyz
} // namespace

namespace optiling {
static ge::graphStatus TilingForGroupingGrad(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto idxShape = context->GetRequiredInputShape(0);     // (m, nsample) int32
    auto gradOutShape = context->GetRequiredInputShape(1); // (m, nsample, cIn) float32
    if (idxShape == nullptr || gradOutShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (idxShape->GetOriginShape().GetDimNum() != 2 || gradOutShape->GetOriginShape().GetDimNum() != 3) {
        AD_DRIVING_LOGE("GroupingGrad tiling: idx must be 2D (m, nsample), grad_output must be 3D (m, nsample, cIn).");
        return ge::GRAPH_FAILED;
    }
    uint64_t m = idxShape->GetOriginShape().GetDim(0);
    uint64_t nsample = idxShape->GetOriginShape().GetDim(1);
    uint64_t cIn = gradOutShape->GetOriginShape().GetDim(2);
    if (gradOutShape->GetOriginShape().GetDim(0) != m || gradOutShape->GetOriginShape().GetDim(1) != nsample) {
        AD_DRIVING_LOGE("GroupingGrad tiling: idx and grad_output must agree on (m, nsample) "
                        "(idx=(%lu,%lu), grad_output=(%lu,%lu,%lu)).",
            m, nsample, gradOutShape->GetOriginShape().GetDim(0), gradOutShape->GetOriginShape().GetDim(1), cIn);
        return ge::GRAPH_FAILED;
    }
    if (m == 0 || nsample == 0 || cIn == 0) {
        AD_DRIVING_LOGE("GroupingGrad tiling: empty tensor is not supported (m=%lu, nsample=%lu, cIn=%lu).", m,
            nsample, cIn);
        return ge::GRAPH_FAILED;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto nPtr = attrsPtr->GetInt(ATTR_N_IDX);
    CHECK_NULLPTR(nPtr);
    auto withXyzPtr = attrsPtr->GetBool(ATTR_WITH_XYZ_IDX);
    CHECK_NULLPTR(withXyzPtr);
    if (*nPtr < static_cast<int64_t>(MIN_ROWS)) {
        AD_DRIVING_LOGE("GroupingGrad tiling: attr n must be >= 1, got %ld.", *nPtr);
        return ge::GRAPH_FAILED;
    }
    uint64_t nTotal = static_cast<uint64_t>(*nPtr);
    uint64_t withXyz = *withXyzPtr ? 1U : 0U;
    if (cIn <= withXyz * XYZ_DIM) {
        AD_DRIVING_LOGE("GroupingGrad tiling: channel c = cIn - 3*with_xyz must be >= 1 (cIn=%lu, with_xyz=%lu).",
            cIn, withXyz);
        return ge::GRAPH_FAILED;
    }
    uint64_t c = cIn - withXyz * XYZ_DIM;

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("GroupingGrad tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }

    // tile_rows: UB 预算推导（design §b.3; 双缓冲 × (idx 行 4B + grad_out 特征段行 cAlign×4B)）
    uint64_t cAlign = (c + 7) / 8 * 8;
    if (ubSize <= RESERVE_UB + STATIC_UB) {
        AD_DRIVING_LOGE("GroupingGrad tiling: UB size %lu too small.", ubSize);
        return ge::GRAPH_FAILED;
    }
    uint64_t rowBytes = 2 * sizeof(int32_t) + 2 * cAlign * sizeof(float); // 8 + 8*cAlign
    uint64_t tileRows = (ubSize - RESERVE_UB - STATIC_UB) / rowBytes;
    tileRows = tileRows / 8 * 8; // AlignDown 8
    // T7-opt1（单变量: tile 块化跨中心, 增大单次处理粒度减少循环轴→降 scalar）:
    // bwd 全路径行独立（无 bcast/中心依赖, 每行独立判定+原子散射; idx GM 段跨中心连续）→
    // 解除 nsample 上限, tile 跨中心。重叠度≤2 逐位确定域由 IEEE 加法交换律 a+b≡b+a 保持,
    // tile 重划分不改逐位语义; UB 预算推导公式不变
    // 128 上限 = kernel 侧 jCache/valid 栈缓存容量（fwd :93 同款; host 侧同步收紧）
    tileRows = std::min<uint64_t>(tileRows, TILE_ROWS_CAP);
    if (tileRows == 0) {
        AD_DRIVING_LOGE("GroupingGrad tiling: channel c=%lu exceeds UB feasibility (rowBytes=%lu), "
                        "reject instead of silent zero (design §b.3).",
            c, rowBytes);
        return ge::GRAPH_FAILED;
    }

    // 全核分配（OD-39, fwd :102-104 同式）: usedCoreNum=min(coreNum,m); 前 mTail 核多分 1 个中心。
    // OD-43 对账: coreUsed 独立重算 = min(coreNum, ceil(m, mPerCore))——floor 案下 mPerCore>=1 恒成立,
    // 与 usedCoreNum 自洽; 字段保留供两案对账与 msprof op --kernel-name 核数审计。
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), m);
    uint64_t mPerCore = m / usedCoreNum;
    uint64_t mTail = m % usedCoreNum;
    uint64_t coreUsed = std::min(static_cast<uint64_t>(coreNum), (m + mPerCore - 1) / mPerCore);
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0); // 单实例 kernel, 单路 TILING_KEY 全显式（OD-112; design §b.4）

    GroupingGradTilingData tiling;
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_mPerCore(mPerCore);
    tiling.set_mTail(mTail);
    tiling.set_coreUsed(coreUsed);
    tiling.set_tileRows(static_cast<uint32_t>(tileRows));
    tiling.set_nsample(static_cast<uint32_t>(nsample));
    tiling.set_c(static_cast<uint32_t>(c));
    tiling.set_cIn(static_cast<uint32_t>(cIn));
    tiling.set_cOff(static_cast<uint32_t>(withXyz * XYZ_DIM));
    tiling.set_nTotal(static_cast<uint32_t>(nTotal));
    tiling.set_withXyz(static_cast<uint32_t>(withXyz));
    tiling.set_reserve0(0); // OD-44: 策略枚举/扩展预留
    tiling.set_reserve1(0); // OD-44: 对齐填充预留
    AD_DRIVING_LOGI("GroupingGrad tiling: m=%lu, nsample=%lu, cIn=%lu, n=%lu, c=%lu, with_xyz=%lu, usedCoreNum=%lu, "
                    "mPerCore=%lu, mTail=%lu, coreUsed=%lu, tileRows=%lu.",
        m, nsample, cIn, nTotal, c, withXyz, usedCoreNum, mPerCore, mTail, coreUsed, tileRows);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForGroupingGrad(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    auto nPtr = attrs == nullptr ? nullptr : attrs->GetInt(ATTR_N_IDX);
    auto withXyzPtr = attrs == nullptr ? nullptr : attrs->GetBool(ATTR_WITH_XYZ_IDX);
    CHECK_NULLPTR(nPtr);
    CHECK_NULLPTR(withXyzPtr);
    if (*nPtr < static_cast<int64_t>(MIN_ROWS)) {
        AD_DRIVING_LOGE("GroupingGrad infershape: attr n must be >= 1, got %ld.", *nPtr);
        return ge::GRAPH_FAILED;
    }
    auto idxShape = context->GetRequiredInputShape(0);     // (m, nsample)
    auto gradOutShape = context->GetRequiredInputShape(1); // (m, nsample, cIn)
    CHECK_NULLPTR(idxShape);
    CHECK_NULLPTR(gradOutShape);
    if (idxShape->GetDimNum() != 2 || gradOutShape->GetDimNum() != 3) {
        AD_DRIVING_LOGE("GroupingGrad infershape: idx must be 2D, grad_output must be 3D.");
        return ge::GRAPH_FAILED;
    }
    auto cIn = gradOutShape->GetDim(2);
    auto withXyz = *withXyzPtr ? static_cast<int64_t>(XYZ_DIM) : 0;
    auto c = cIn - withXyz;
    if (c < static_cast<int64_t>(MIN_ROWS)) {
        AD_DRIVING_LOGE("GroupingGrad infershape: channel c = cIn - 3*with_xyz must be >= 1 (cIn=%ld).", cIn);
        return ge::GRAPH_FAILED;
    }
    gert::Shape *gradFeatShape = context->GetOutputShape(0);
    CHECK_NULLPTR(gradFeatShape);
    // grad_feat = (n, c); n 取 Attr（D1: 源 feat 行数, 由 autograd Function 内部传递保证一致）
    *gradFeatShape = gert::Shape({static_cast<int64_t>(*nPtr), c});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForGroupingGrad(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetRequiredInputDataType(1)); // float32 同 grad_output（fwd :159 形态）
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class GroupingGrad : public OpDef {
  public:
    explicit GroupingGrad(const char *name) : OpDef(name) {
        this->Input("idx") // (m, nsample) int32 邻居索引，-1=哨兵；与 fwd 同源张量
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("grad_output") // (m, nsample, cIn) float32；cIn = c + 3×with_xyz（特征段偏移 cOff）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("n").AttrType(REQUIRED).Int(); // 源 feat 行数 = grad_feat 行数（D1: Attr 不设伪输入）
        this->Attr("with_xyz").Bool();            // 与 fwd attr 同值

        this->Output("grad_feat") // (n, c) 散射累加结果；桥接层 at::zeros 预清零（原子累加前置）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingForGroupingGrad);
        // [决策 R2-W1] 收窄至 910B 族（与 fwd grouping.cpp:202-207 相比去掉 ascend310p）:
        // design §c 无 310P 原子 compat 分支; 同构 backward 先例 interpolation_grad 同仅 910B 族;
        // 目标 SoC=Ascend910_9382 实测。若未来需 310P, 须补 DataCopyAtomicCompat 分支后再放开。
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

IMPL_OP_INFERSHAPE(GroupingGrad).InferShape(InferShapeForGroupingGrad).InferDataType(InferDataTypeForGroupingGrad);

OP_ADD(GroupingGrad);
} // namespace ops
