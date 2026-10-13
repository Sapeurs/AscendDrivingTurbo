/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * KnnQuery AscendC op_host (Vector/AIV_ONLY).
 * 语义基准: Pointcept pointops knn_query（v1: 哨兵 idx=-1/dist2=1e10）。
 * - v2 扩展（queryandgroup D4）: attr pad_start（optional Bool, 缺省 false=v1 向后兼容）——
 *   true 时未满位 idx padding = 批首全局索引 start（dist2 哨兵 1e10 不变），经 TilingKey 0/1
 *   双实例分发（op_kernel TILING_KEY_IS, grouping 先例）+ tiling.reserve0 传递（原预留字段兑现）
 * - 输入 xyz/new_xyz 为 (3, n)/(3, m) 转置布局（python 侧 t().contiguous()，同 farthest_point_sampling 先例）
 * - 分核: m 查询点一维均分，mPerCore = DivCeil(m, coreNum) 全核分配（标量点循环无对齐需求，iter1 M3
 *   去 AlignUp8——原上取整使 small/medium 少用核，iter0 实证 Block Num 25/42 vs 47）
 * - nsample ∈ [1,128] 双层防护之外层（内层在 ad_driving/csrc/KNNQuery.cpp TORCH_CHECK）
 * - b ≤ 512 / n < 2^24 范围防护：kernel offBuf 容量上限 / 索引 float 跟踪精度（<2^24 精确）
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "knn_query_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint64_t MAX_NSAMPLE = 128;
constexpr uint64_t MAX_BATCH_NUM = 512;             // kernel offBuf 单 slot 容量（512 int32）
constexpr uint64_t MAX_INDEXABLE_POINTS = 0xFFFFFF; // float 索引精确上限 2^24-1
} // namespace

namespace optiling {
static ge::graphStatus TilingForKnnQuery(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto xyzShape = context->GetRequiredInputShape(0);       // (3, n)
    auto newXyzShape = context->GetRequiredInputShape(1);    // (3, m)
    auto offsetShape = context->GetRequiredInputShape(2);    // (b,)
    auto newOffsetShape = context->GetRequiredInputShape(3); // (b,)
    if (xyzShape == nullptr || newXyzShape == nullptr || offsetShape == nullptr || newOffsetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xyzShape->GetOriginShape().GetDimNum() != 2 || newXyzShape->GetOriginShape().GetDimNum() != 2 ||
        offsetShape->GetOriginShape().GetDimNum() != 1 || newOffsetShape->GetOriginShape().GetDimNum() != 1) {
        AD_DRIVING_LOGE("KnnQuery tiling: xyz/new_xyz must be 2D (3, n)/(3, m), offset/new_offset must be 1D.");
        return ge::GRAPH_FAILED;
    }
    uint64_t n = xyzShape->GetOriginShape().GetDim(1);
    uint64_t m = newXyzShape->GetOriginShape().GetDim(1);
    uint64_t b = offsetShape->GetOriginShape().GetDim(0);
    if (newOffsetShape->GetOriginShape().GetDim(0) != b) {
        AD_DRIVING_LOGE("KnnQuery tiling: offset and new_offset must have the same length.");
        return ge::GRAPH_FAILED;
    }
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto nsamplePtr = attrsPtr->GetInt(0);
    CHECK_NULLPTR(nsamplePtr);
    if (*nsamplePtr < 1 || *nsamplePtr > static_cast<int64_t>(MAX_NSAMPLE)) {
        AD_DRIVING_LOGE("KnnQuery tiling: attr nsample must be in [1, 128], got %ld.", *nsamplePtr);
        return ge::GRAPH_FAILED;
    }
    // v2 padding 模式 attr（bev_pool_v3 with_depth 同款 GetBool + 判空; OPTIONAL 缺省 false = v1）
    auto padStartPtr = attrsPtr->GetBool(1);
    CHECK_NULLPTR(padStartPtr);
    bool padStart = *padStartPtr;
    if (m == 0) {
        AD_DRIVING_LOGE("KnnQuery tiling: empty new_xyz is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (b == 0) {
        AD_DRIVING_LOGE("KnnQuery tiling: empty offset is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (b > MAX_BATCH_NUM) {
        AD_DRIVING_LOGE("KnnQuery tiling: batch num %lu exceeds limit %lu.", b, MAX_BATCH_NUM);
        return ge::GRAPH_FAILED;
    }
    if (n > MAX_INDEXABLE_POINTS) {
        AD_DRIVING_LOGE("KnnQuery tiling: point num %lu exceeds float-indexable limit %lu (2^24-1).", n,
            MAX_INDEXABLE_POINTS);
        return ge::GRAPH_FAILED;
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("KnnQuery tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }

    // iter1 M3: mPerCore 去 AlignUp8 上取整——单核任务是标量点循环（核内自做向量化 chunk），无 8 对齐需求；
    // DivCeil 直除实现真·全核分配（iter0 kernel_details.csv 实证 small Block Num=25/47、medium 42/47 空转）
    uint64_t mPerCore = (m + coreNum - 1) / coreNum;
    uint64_t usedCoreNum = (m + mPerCore - 1) / mPerCore;
    uint64_t mTail = m - (usedCoreNum - 1) * mPerCore;
    context->SetBlockDim(usedCoreNum);
    // TilingKey 0/1 双实例分发（grouping TILING_KEY_IS 先例; ccec 按 key 生成独立 kernelList 条目）
    context->SetTilingKey(padStart ? 1 : 0);

    KnnQueryTilingData tiling;
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_mTotal(m);
    tiling.set_nTotal(n);
    tiling.set_mPerCore(mPerCore);
    tiling.set_mTail(mTail);
    tiling.set_batchNum(b);
    tiling.set_nsample(static_cast<uint64_t>(*nsamplePtr));
    // 哨兵模式: 0=v1(idx=-1/dist2=1e10) / 1=v2(padding=批首全局索引 start, dist2=1e10 不变)——
    // 原预留字段兑现（queryandgroup D4）; 与 SetTilingKey 同源（op_kernel 经模板双实例消费）
    tiling.set_reserve0(padStart ? 1 : 0);
    tiling.set_reserve1(0); // 预留: chunk/对齐参数调优字段
    AD_DRIVING_LOGI("KnnQuery tiling: m=%lu, n=%lu, b=%lu, nsample=%ld, usedCoreNum=%lu, mPerCore=%lu, mTail=%lu.", m,
        n, b, *nsamplePtr, usedCoreNum, mPerCore, mTail);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForKnnQuery(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    auto nsamplePtr = attrs == nullptr ? nullptr : attrs->GetInt(0);
    CHECK_NULLPTR(nsamplePtr);
    if (*nsamplePtr < 1 || *nsamplePtr > 128) {
        return ge::GRAPH_FAILED;
    }
    auto newXyzShape = context->GetRequiredInputShape(1); // (3, m), m 取 dim1
    CHECK_NULLPTR(newXyzShape);
    gert::Shape *idxShape = context->GetOutputShape(0);
    gert::Shape *dist2Shape = context->GetOutputShape(1);
    CHECK_NULLPTR(idxShape);
    CHECK_NULLPTR(dist2Shape);
    idxShape->SetDimNum(2);
    idxShape->SetDim(0, newXyzShape->GetDim(1));
    idxShape->SetDim(1, *nsamplePtr);
    *dist2Shape = *idxShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForKnnQuery(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_INT32); // idx
    context->SetOutputDataType(1, ge::DT_FLOAT); // dist2
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class KnnQuery : public OpDef {
  public:
    explicit KnnQuery(const char *name) : OpDef(name) {
        this->Input("xyz") // (3, n) 转置布局源点云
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
        // v2 padding 模式（queryandgroup D4）: 缺省 false = v1 哨兵 idx=-1（向后兼容既有调用与测试）
        this->Attr("pad_start").AttrType(OPTIONAL).Bool(false); // 默认False（solve_triangular unitriangular 先例）

        this->Output("idx") // (m, nsample) int32
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("dist2") // (m, nsample) float32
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
            .ExtendCfgInfo("opFile.value", "knn_query");

        this->AICore().SetTiling(optiling::TilingForKnnQuery);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(KnnQuery).InferShape(InferShapeForKnnQuery).InferDataType(InferDataTypeForKnnQuery);

OP_ADD(KnnQuery);
} // namespace ops
