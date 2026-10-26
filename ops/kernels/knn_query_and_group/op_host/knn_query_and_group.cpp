/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * KnnQueryAndGroup AscendC op_host (Vector/AIV_ONLY, 单 OpDef 融合 KNN+分组).
 * 语义基准: 参考实现复合 knn_query_and_group。
 * - 融合形态: KNN 段 + 分组段单 kernel, idx 中间量不落 GM（仅最终输出写一次）; dist2 不输出（复合语义丢弃）
 * - 输入 xyz/new_xyz 为 (3, n)/(3, m) 转置布局（python 侧 t().contiguous(), 同 knn_query 先例）
 * - 融合 OpDef 不设 idx 输入: idx≠None 由 Python 封装路由至仓内 npu_grouping
 * - 分核: m 查询点一维均分, mPerCore = DivCeil(m, coreNum) 全核分配（DivCeil 直除, knn_query 同款;
 *   标量点循环无 8 对齐需求, kernel 内自做向量化 chunk）
 * - nsample ∈ [1,128] 外层防护（内层在 ad_driving/csrc/KnnQueryAndGroup.cpp TORCH_CHECK）
 * - b ≤ 512 / n < 2^24: kernel offBuf 容量上限 / 索引 float 跟踪精度（<2^24 精确）
 * - c 支持域声明 [1,4096]（R≥2 保证吞吐）, 上限 8192 由 tileRows 公式核算（R=1 路径）,
 *   预算耗尽 R=0 → GRAPH_FAILED 显式报错不静默（grouping 先例）
 * - tileRows: 分组段 UB 预算推导（rowBytes 含 feat 行 + 坐标 32B 槽 ×双缓冲）,
 *   v0 host 再 cap 至 8（余量优先）; TILE_ROWS_CACHE=128 为 kernel 栈缓存上限
 * - TilingData 预留 reserve0/1 + invalidMode（扩展预留, grouping 同款）
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "knn_query_and_group_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint64_t MAX_NSAMPLE = 128;
constexpr uint64_t MAX_BATCH_NUM = 512;             // kernel offBuf 单 slot 容量（512 int32）
constexpr uint64_t MAX_INDEXABLE_POINTS = 0xFFFFFF; // float 索引精确上限 2^24-1
constexpr uint64_t MAX_CHANNELS = 8192;             // c 公式核算上限（声明支持域 4096）
constexpr uint64_t KNN_RESERVE_UB = 101 * 1024;     // KNN 段底本（~99.3KB）+ bestCoords 缓存余量
constexpr uint64_t STATIC_UB = 4 * 1024;            // qSlot 32B 槽 + 杂项
constexpr uint64_t GROUP_XYZ_UB_ROW = 8;            // 坐标 32B 槽宽（kernel XYZ_UB_ROW 同源）
constexpr uint64_t MAX_TILE_ROWS = 128;             // kernel jCache 栈缓存容量上限（grouping TILE_ROWS_CACHE 同源）
constexpr uint64_t V0_TILE_ROWS_CAP = 8;            // v0 余量优先 cap
} // namespace

namespace optiling {
static ge::graphStatus TilingForKnnQueryAndGroup(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto featShape = context->GetRequiredInputShape(0);    // (n, c)
    auto xyzShape = context->GetRequiredInputShape(1);     // (3, n)
    auto newXyzShape = context->GetRequiredInputShape(2);  // (3, m)
    auto offsetShape = context->GetRequiredInputShape(3);  // (b,)
    auto newOffsetShape = context->GetRequiredInputShape(4); // (b,)
    if (featShape == nullptr || xyzShape == nullptr || newXyzShape == nullptr || offsetShape == nullptr ||
        newOffsetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (featShape->GetOriginShape().GetDimNum() != 2 || xyzShape->GetOriginShape().GetDimNum() != 2 ||
        newXyzShape->GetOriginShape().GetDimNum() != 2 || offsetShape->GetOriginShape().GetDimNum() != 1 ||
        newOffsetShape->GetOriginShape().GetDimNum() != 1) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: feat must be 2D (n, c), xyz/new_xyz must be 2D (3, n)/(3, m), "
                        "offset/new_offset must be 1D.");
        return ge::GRAPH_FAILED;
    }
    uint64_t n = xyzShape->GetOriginShape().GetDim(1);
    uint64_t m = newXyzShape->GetOriginShape().GetDim(1);
    uint64_t b = offsetShape->GetOriginShape().GetDim(0);
    uint64_t c = featShape->GetOriginShape().GetDim(1);
    if (newOffsetShape->GetOriginShape().GetDim(0) != b) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: offset and new_offset must have the same length.");
        return ge::GRAPH_FAILED;
    }
    if (m == 0) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: empty new_xyz is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (n == 0) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: empty xyz/feat is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (c == 0 || c > MAX_CHANNELS) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: channel c=%lu out of range [1, %lu] (declared support domain "
                        "[1, 4096], design §f).",
            c, MAX_CHANNELS);
        return ge::GRAPH_FAILED;
    }
    if (b == 0) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: empty offset is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (b > MAX_BATCH_NUM) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: batch num %lu exceeds limit %lu.", b, MAX_BATCH_NUM);
        return ge::GRAPH_FAILED;
    }
    if (n > MAX_INDEXABLE_POINTS) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: point num %lu exceeds float-indexable limit %lu (2^24-1).", n,
            MAX_INDEXABLE_POINTS);
        return ge::GRAPH_FAILED;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto nsamplePtr = attrsPtr->GetInt(0);
    CHECK_NULLPTR(nsamplePtr);
    if (*nsamplePtr < 1 || *nsamplePtr > static_cast<int64_t>(MAX_NSAMPLE)) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: attr nsample must be in [1, 128], got %ld.", *nsamplePtr);
        return ge::GRAPH_FAILED;
    }
    auto withXyzPtr = attrsPtr->GetBool(1);
    CHECK_NULLPTR(withXyzPtr);
    bool withXyz = *withXyzPtr;

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    // 分核（全核分配, DivCeil 直除精化版——knn_query 实证注释同源）:
    // mPerCore = DivCeil(m, coreNum); usedCoreNum = DivCeil(m, mPerCore); 末核余量 mTail 冗余互证
    uint64_t mPerCore = (m + coreNum - 1) / coreNum;
    uint64_t usedCoreNum = (m + mPerCore - 1) / mPerCore;
    uint64_t mTail = m - (usedCoreNum - 1) * mPerCore;
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(withXyz ? 1 : 0);

    // tileRows: 分组段 UB 预算推导公式:
    // rowBytes = 2 × (cAlign + 8) × 4B（feat 行 + 坐标 32B 槽, 双缓冲）;
    // R = AlignDown8(min(nsample, 128, (ub - KNN_RESERVE - STATIC) / rowBytes)), v0 再 cap 8（余量优先）;
    // 小 R（<8）保留原值（R≥2 保证双缓冲意义, c=4096→R=2 实例）; R==0 → GRAPH_FAILED
    if (ubSize <= KNN_RESERVE_UB + STATIC_UB) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: UB size %lu too small.", ubSize);
        return ge::GRAPH_FAILED;
    }
    uint64_t cAlign = (c + 7) / 8 * 8;
    uint64_t rowBytes = 2 * (cAlign + GROUP_XYZ_UB_ROW) * sizeof(float);
    uint64_t tileRows = (ubSize - KNN_RESERVE_UB - STATIC_UB) / rowBytes;
    if (tileRows >= 8) {
        tileRows = tileRows / 8 * 8; // AlignDown8（32B 对齐/V 指令 count 吞吐联动）, 小 R 区保留原值
    }
    tileRows = std::min(tileRows, static_cast<uint64_t>(*nsamplePtr));
    tileRows = std::min(tileRows, MAX_TILE_ROWS);
    tileRows = std::min(tileRows, V0_TILE_ROWS_CAP);
    if (tileRows == 0) {
        AD_DRIVING_LOGE("KnnQueryAndGroup tiling: channel c=%lu exceeds UB feasibility (rowBytes=%lu), "
                        "reject instead of silent zero (design §f/§g).",
            c, rowBytes);
        return ge::GRAPH_FAILED;
    }

    KnnQueryAndGroupTilingData tiling;
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_mTotal(m);
    tiling.set_nTotal(n);
    tiling.set_mPerCore(mPerCore);
    tiling.set_mTail(mTail);
    tiling.set_batchNum(b);
    tiling.set_nsample(static_cast<uint64_t>(*nsamplePtr));
    tiling.set_c(static_cast<uint32_t>(c));
    tiling.set_cAlign(static_cast<uint32_t>(cAlign));
    tiling.set_cPrime(static_cast<uint32_t>(c + (withXyz ? 3 : 0)));
    tiling.set_tileRows(static_cast<uint32_t>(tileRows));
    tiling.set_withXyz(withXyz ? 1U : 0U);
    tiling.set_invalidMode(0); // 0=分支置零（当前唯一实现; 预留其他策略枚举, grouping 同款）
    tiling.set_reserve0(0);    // 扩展预留
    tiling.set_reserve1(0);    // 对齐填充预留
    AD_DRIVING_LOGI("KnnQueryAndGroup tiling: m=%lu, n=%lu, b=%lu, c=%lu, nsample=%ld, with_xyz=%d, usedCoreNum=%lu, "
                    "mPerCore=%lu, mTail=%lu, tileRows=%lu.",
        m, n, b, c, *nsamplePtr, static_cast<int>(withXyz), usedCoreNum, mPerCore, mTail, tileRows);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForKnnQueryAndGroup(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    auto nsamplePtr = attrs == nullptr ? nullptr : attrs->GetInt(0);
    auto withXyzPtr = attrs == nullptr ? nullptr : attrs->GetBool(1);
    CHECK_NULLPTR(nsamplePtr);
    CHECK_NULLPTR(withXyzPtr);
    if (*nsamplePtr < 1 || *nsamplePtr > 128) {
        return ge::GRAPH_FAILED;
    }
    auto featShape = context->GetRequiredInputShape(0);   // (n, c), c 取 dim1
    auto newXyzShape = context->GetRequiredInputShape(2); // (3, m), m 取 dim1（knn_query InferShape 同款取法）
    CHECK_NULLPTR(featShape);
    CHECK_NULLPTR(newXyzShape);
    auto m = newXyzShape->GetDim(1);
    auto c = featShape->GetDim(1);
    gert::Shape *groupedFeatShape = context->GetOutputShape(0);
    gert::Shape *idxShape = context->GetOutputShape(1);
    CHECK_NULLPTR(groupedFeatShape);
    CHECK_NULLPTR(idxShape);
    // 通道序: with_xyz=true → 相对坐标 3 通道在前、特征 c 通道在后（cat((grouped_xyz, grouped_feat), -1) 口径）
    *groupedFeatShape =
        *withXyzPtr ? gert::Shape({m, static_cast<int64_t>(*nsamplePtr), c + 3})
                    : gert::Shape({m, static_cast<int64_t>(*nsamplePtr), c});
    idxShape->SetDimNum(2);
    idxShape->SetDim(0, m);
    idxShape->SetDim(1, *nsamplePtr);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForKnnQueryAndGroup(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetRequiredInputDataType(0)); // grouped_feat 同 feat（grouping 先例）
    context->SetOutputDataType(1, ge::DT_INT32);                         // idx
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class KnnQueryAndGroup : public OpDef {
  public:
    explicit KnnQueryAndGroup(const char *name) : OpDef(name) {
        this->Input("feat") // (n, c) float32 源点特征
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("xyz") // (3, n) 转置布局源点云（python 侧 t().contiguous()）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("new_xyz") // (3, m) 转置布局查询点
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("offset") // (b,) int32 源点云累计 end
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("new_offset") // (b,) int32 查询点累计 end
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("nsample").AttrType(REQUIRED).Int(); // k，1..128
        this->Attr("with_xyz").Bool();                  // Bool attr 先例: bev_pool_v3 with_depth / grouping with_xyz

        this->Output("grouped_feat") // (m, nsample, c) 或 (m, nsample, c+3)（坐标前特征后）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("idx") // (m, nsample) int32，未满槽位 -1（v1 哨兵）
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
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
            .ExtendCfgInfo("opFile.value", "knn_query_and_group");

        this->AICore().SetTiling(optiling::TilingForKnnQueryAndGroup);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(KnnQueryAndGroup)
    .InferShape(InferShapeForKnnQueryAndGroup)
    .InferDataType(InferDataTypeForKnnQueryAndGroup);

OP_ADD(KnnQueryAndGroup);
} // namespace ops
