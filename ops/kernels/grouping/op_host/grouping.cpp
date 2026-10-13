/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Grouping AscendC op_host (Vector/AIV_ONLY).
 * 语义基准: Pointcept pointops 复合 grouping()（T1 operator_spec.yaml, T2 design_plan §c/§d）。
 * - 单 OpDef 融合: gather + 无效 idx 置零 +（with_xyz）相对坐标（邻居−中心）与通道拼接（坐标前特征后）
 * - 输入 idx(m,nsample) int32 REQUIRED / feat(n,c) float32 REQUIRED / xyz(n,3) OPTIONAL /
 *   new_xyz(m,3) OPTIONAL（bev_pool_v3 先例: OPTIONAL + Bool Attr 实证可用）
 * - attr with_xyz Bool（SetTilingKey 同 with_depth 先例）
 * - 分核: 中心 m 全核分配 usedCoreNum=min(coreNum,m)；mPerCore=floor(m/usedCoreNum)，
 *   前 mTail 核多分 1 个中心（design §d 字段语义；DivCeil 直除写法代数不自洽，已修正并记 manifest）
 * - tileRows: UB 预算推导 R=AlignDown((ub-10KB-6KB)/(8*(cAlign+cPrimeAlign)),8)，≤min(nsample,128)
 *   （128 上限=T8 iter1 M2 kernel 栈缓存容量约束）；
 *   R=0 → GRAPH_FAILED（§g: c 超 UB 容量显式报错不静默）
 * - nsample/c/m 均须 ≥1；with_xyz=true 时 xyz/new_xyz OPTIONAL 输入须存在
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
constexpr uint64_t RESERVE_UB = 10 * 1024; // 10 KB（CANN 栈余量，bev_pool_v3 先例）
constexpr uint64_t STATIC_UB = 6 * 1024;   // 6 KB（bcast nsample*8*4B≤4KB + idx tile + 常量）
constexpr uint32_t MIN_ROWS = 1;           // nsample/c/m 下界
} // namespace

namespace optiling {
static ge::graphStatus TilingForGrouping(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto idxShape = context->GetRequiredInputShape(0);  // (m, nsample)
    auto featShape = context->GetRequiredInputShape(1); // (n, c)
    if (idxShape == nullptr || featShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (idxShape->GetOriginShape().GetDimNum() != 2 || featShape->GetOriginShape().GetDimNum() != 2) {
        AD_DRIVING_LOGE("Grouping tiling: idx must be 2D (m, nsample), feat must be 2D (n, c).");
        return ge::GRAPH_FAILED;
    }
    uint64_t m = idxShape->GetOriginShape().GetDim(0);
    uint64_t nsample = idxShape->GetOriginShape().GetDim(1);
    uint64_t nTotal = featShape->GetOriginShape().GetDim(0);
    uint64_t c = featShape->GetOriginShape().GetDim(1);
    if (m == 0 || nsample == 0 || nTotal == 0 || c == 0) {
        AD_DRIVING_LOGE("Grouping tiling: empty tensor is not supported (m=%lu, nsample=%lu, n=%lu, c=%lu).", m,
            nsample, nTotal, c);
        return ge::GRAPH_FAILED;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto withXyzPtr = attrsPtr->GetBool(0);
    CHECK_NULLPTR(withXyzPtr);
    bool withXyz = *withXyzPtr;
    if (withXyz) {
        // OPTIONAL 输入存在性校验（桥接层已有 TORCH_CHECK 前置，此处 host 侧双保险）
        if (context->GetOptionalInputShape(2) == nullptr || context->GetOptionalInputShape(3) == nullptr) {
            AD_DRIVING_LOGE("Grouping tiling: with_xyz=true requires xyz and new_xyz inputs.");
            return ge::GRAPH_FAILED;
        }
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    auto coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("Grouping tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }

    // tile_rows: UB 预算推导（design §a 公式，8 对齐联动 OD-34 与 UB 行 32B 对齐）
    uint64_t cAlign = (c + 7) / 8 * 8;
    uint64_t cPrimeAlign = (c + (withXyz ? 3 : 0) + 7) / 8 * 8;
    if (ubSize <= RESERVE_UB + STATIC_UB) {
        AD_DRIVING_LOGE("Grouping tiling: UB size %lu too small.", ubSize);
        return ge::GRAPH_FAILED;
    }
    uint64_t rowBytes = 8 * (cAlign + cPrimeAlign); // 每 tile 行字节 ≈ R*4*(cAlign+cPrimeAlign)*2(in+out 双缓冲)
    uint64_t tileRows = (ubSize - RESERVE_UB - STATIC_UB) / rowBytes;
    tileRows = tileRows / 8 * 8; // AlignDown 8
    tileRows = std::min(tileRows, nsample);
    // M2 (T8 iter1): kernel 侧 idx 单遍扫描用 TILE_ROWS_CACHE=128 栈缓存, host 侧同步收紧上限;
    // bench 3 组 shape tileRows=16/32/32 不受影响; 大 nsample 场景仅增加每中心 tile 数, 语义不变
    tileRows = std::min<uint64_t>(tileRows, 128);
    if (tileRows == 0) {
        AD_DRIVING_LOGE("Grouping tiling: channel c=%lu exceeds UB feasibility (rowBytes=%lu), "
                        "reject instead of silent zero (design §g).",
            c, rowBytes);
        return ge::GRAPH_FAILED;
    }

    // 全核分配（OD-39）: usedCoreNum=min(coreNum,m)；前 mTail 核多分 1 个中心
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), m);
    uint64_t mPerCore = m / usedCoreNum;
    uint64_t mTail = m % usedCoreNum;
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(withXyz ? 1 : 0);

    GroupingTilingData tiling;
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_mPerCore(mPerCore);
    tiling.set_mTail(mTail);
    tiling.set_tileRows(static_cast<uint32_t>(tileRows));
    tiling.set_nsample(static_cast<uint32_t>(nsample));
    tiling.set_c(static_cast<uint32_t>(c));
    tiling.set_nTotal(static_cast<uint32_t>(nTotal));
    tiling.set_withXyz(withXyz ? 1U : 0U);
    tiling.set_invalidMode(0); // 0=分支置零（当前唯一实现；预留其他策略枚举）
    tiling.set_reserve0(0);    // OD-44: backward 复用预留
    tiling.set_reserve1(0);    // OD-44: 对齐填充预留
    AD_DRIVING_LOGI("Grouping tiling: m=%lu, nsample=%lu, n=%lu, c=%lu, with_xyz=%d, usedCoreNum=%lu, mPerCore=%lu, "
                    "mTail=%lu, tileRows=%lu.",
        m, nsample, nTotal, c, static_cast<int>(withXyz), usedCoreNum, mPerCore, mTail, tileRows);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = platform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForGrouping(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    auto withXyzPtr = attrs == nullptr ? nullptr : attrs->GetBool(0);
    bool withXyz = withXyzPtr != nullptr && *withXyzPtr;
    auto idxShape = context->GetRequiredInputShape(0);  // (m, nsample)
    auto featShape = context->GetRequiredInputShape(1); // (n, c)
    CHECK_NULLPTR(idxShape);
    CHECK_NULLPTR(featShape);
    if (idxShape->GetDimNum() != 2 || featShape->GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    auto m = idxShape->GetDim(0);
    auto nsample = idxShape->GetDim(1);
    auto c = featShape->GetDim(1);
    gert::Shape *outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    // 通道序: with_xyz=true → 相对坐标 3 通道在前、特征 c 通道在后（T1 §with_xyz_semantics.channel_order）
    *outShape = withXyz ? gert::Shape({m, nsample, c + 3}) : gert::Shape({m, nsample, c});
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForGrouping(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetRequiredInputDataType(1)); // float32 同 feat
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class Grouping : public OpDef {
  public:
    explicit Grouping(const char *name) : OpDef(name) {
        this->Input("idx") // (m, nsample) int32 邻居索引，-1=无效哨兵
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("feat") // (n, c) float32 源点特征
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("xyz") // (n, 3) float32，仅 with_xyz=true 参与
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("new_xyz") // (m, 3) float32 中心点；缺省→桥接层回退 xyz（自分组）
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("with_xyz").Bool();

        this->Output("grouped_feat") // (m,nsample,c) 或 (m,nsample,3+c)，Infershape 按 with_xyz 决定
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->AICore().SetTiling(optiling::TilingForGrouping);
        this->AICore().AddConfig("ascend310p");
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

IMPL_OP_INFERSHAPE(Grouping).InferShape(InferShapeForGrouping).InferDataType(InferDataTypeForGrouping);

OP_ADD(Grouping);
} // namespace ops
