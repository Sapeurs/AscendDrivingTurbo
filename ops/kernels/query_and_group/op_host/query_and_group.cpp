/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * QueryAndGroup AscendC op_host (Vector/AIV_ONLY, 单 OpDef 融合 KNN+分组).
 * 语义基准: Pointcept pointops 复合 queryandgroup（pointops.py:964-1001; T1 inputs/analysis.md,
 * T2 operator_spec.yaml v1.0 + design_plan.md 五裁决）。
 * - 融合形态: KNN 段 + 分组段单 kernel, idx 中间量不落 GM（仅最终输出写一次）; dist2 不输出
 *   （复合语义即刻丢弃, pointops.py:983）
 * - ★xyz 双布局（attr xyz_plane 显式选通, runtime 分发零回退）: true = (3, n) 分量平面连续布局
 *   （T8 H1 扫描段布局优化: ops 层独立 Transpose kernel 预转置承担, kernel 3 次平面连续载入,
 *   GatherMask mod-3 解交织全链消除——T7 基线 scan 段 vs KnnQuery 1.85x 回归根因; KAG 先例
 *   lessons L8 + T2 design_plan §1 F2 预授权路径 + T6 40 连跑竞态 gate 履约）; false = (n, 3)
 *   行主直读（T3-R2 ROW_MAJOR_DIRECT 兼容原路径, R2-F1 整块交织载入 + GatherMask 位图解交织）;
 *   new_xyz 恒行主 (m, 3)（查询点标量读无转置收益）
 * - 融合 OpDef 不设 idx 输入: idx≠None 由 Python 封装路由至仓内 npu_grouping（design_plan §3-5）
 * - idx 输出 OPTIONAL（D-融合 §3-4 裁决）: return_idx=false 时桥接不产出 idx、省 m×nsample×4B
 *   GM 写; 桥接 attr return_idx → tiling reserve0 写出开关（OD-44 扩展预留位）; KNN 段 idx 恒产
 *   出于 UB（jCache 源）, GM 写是唯一落点
 * - 分核: m 查询点一维均分, mPerCore = DivCeil(m, coreNum) 全核分配（DivCeil 直除, KAG host:120-125
 *   同款; 标量点循环无 8 对齐需求, kernel 内自做向量化 chunk）
 * - padding 语义 = v2 pad_start（padMode=1 固定入 tiling 便于诊断, design_plan §1.3）: 未满堆槽
 *   idx = 批首全局索引 start（knn.cu:88-91 初始化语义）, dist2 = 1e10; 相对坐标由 kernel
 *   startCoordBuf（批首行 12B 拷入）替换 bestCoords 陈旧脏值（KAG kernel:185 假设失效修复,
 *   min_sem_proof S3 含负向对照承重验证）; padMode=0（v1 哨兵 -1）仅留防御对照不作运行模式
 * - nsample ∈ [1,128] host 双层防护之外层（内层在 ad_driving/csrc/QueryAndGroup.cpp TORCH_CHECK;
 *   源 CUDA 栈数组硬上限 100, 101-128 为 NPU 定义域扩展）; 越界显式拒绝不静默（KAG host:32,102-105）
 * - b ≤ 512（kernel offBuf 单 slot 容量）/ n < 2^24（float 索引跟踪 <2^24 精确）/ m ≥ 1:
 *   空输入 GRAPH_FAILED 不静默
 * - c 支持域声明 [1,4096], 公式上限 8192 由 tileRows 公式核算, 预算耗尽 R=0 → GRAPH_FAILED
 *   显式报错不静默; 非 8 倍数 c 由 cAlign=AlignUp8(c) UB 槽 + DataCopyPad 消化
 * - tileRows: 分组段 UB 预算推导（KAG host:128-150 同款公式, rowBytes 含 feat 行 + 坐标 32B 槽
 *   ×双缓冲）, v0 host cap 至 8（余量优先, T7 profiling 后可调）; TILE_ROWS_CACHE=128 为 kernel
 *   栈缓存上限
 * - TilingData 预留 reserve0/1（OD-44 扩展预留; reserve0 兼 idx 写出开关）
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "query_and_group_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint64_t MAX_NSAMPLE = 128;
constexpr uint64_t MAX_BATCH_NUM = 512;             // kernel offBuf 单 slot 容量（512 int32）
constexpr uint64_t MAX_INDEXABLE_POINTS = 0xFFFFFF; // float 索引精确上限 2^24-1
constexpr uint64_t MAX_CHANNELS = 8192;             // c 公式核算上限（声明支持域 4096, spec §inputs.feat）
constexpr uint64_t COORD_DIM = 3;                   // 行主布局 (n, 3)/(m, 3) 列数
constexpr uint64_t KNN_RESERVE_UB = 101 * 1024;     // KNN 段底本（~99.3KB）+ bestCoords/startCoord 缓存余量
constexpr uint64_t STATIC_UB = 4 * 1024;            // qSlot/startCoord 32B 槽 + 杂项
constexpr uint64_t GROUP_XYZ_UB_ROW = 8;            // 坐标 32B 槽宽（kernel XYZ_UB_ROW 同源）
constexpr uint64_t MAX_TILE_ROWS = 128;             // kernel jCache 栈缓存容量上限（grouping TILE_ROWS_CACHE 同源）
constexpr uint64_t V0_TILE_ROWS_CAP = 8;            // v0 余量优先 cap（T7 profiling 后可调, KAG host:40 同款）
constexpr uint64_t PAD_MODE_V2_START = 1;           // v2 padding=批首 start（本算子固定; 0=v1 哨兵仅防御对照）
} // namespace

namespace optiling {
static ge::graphStatus TilingForQueryAndGroup(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto xyzShape = context->GetRequiredInputShape(0);       // (n, 3) 行主 或 (3, n) 分量平面（attr xyz_plane 选通）
    auto newXyzShape = context->GetRequiredInputShape(1);    // (m, 3) 行主
    auto featShape = context->GetRequiredInputShape(2);      // (n, c)
    auto offsetShape = context->GetRequiredInputShape(3);    // (b,)
    auto newOffsetShape = context->GetRequiredInputShape(4); // (b,)
    if (xyzShape == nullptr || newXyzShape == nullptr || featShape == nullptr || offsetShape == nullptr ||
        newOffsetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (xyzShape->GetOriginShape().GetDimNum() != 2 || newXyzShape->GetOriginShape().GetDimNum() != 2 ||
        featShape->GetOriginShape().GetDimNum() != 2 || offsetShape->GetOriginShape().GetDimNum() != 1 ||
        newOffsetShape->GetOriginShape().GetDimNum() != 1) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: xyz/new_xyz must be 2D (n, 3)/(m, 3) row-major or xyz (3, n) "
                        "plane-layout (attr xyz_plane), feat must be 2D (n, c), offset/new_offset must be 1D.");
        return ge::GRAPH_FAILED;
    }
    // ★H1 双布局（T7 基线 scan 段 1.85x 回归优化, KAG 先例 lessons L8 + T2 design_plan F2 预授权路径）:
    // xyz_plane=true → xyz 为 (3, n) 分量平面连续布局（ops 层独立 Transpose kernel 预转置, KnnQuery
    // 平面载入同构）; false → (n, 3) 行主直读（T3-R2 ROW_MAJOR_DIRECT 兼容原路径）。attr 显式选通,
    // 不做 shape 推断——(3,3) 形状双解不可歧义（T6 P_pad n=3 用例承重）; new_xyz 恒行主（查询点
    // 标量读, 无转置收益）
    auto attrsEarly = context->GetAttrs();
    CHECK_NULLPTR(attrsEarly);
    auto xyzPlanePtr = attrsEarly->GetBool(3);
    CHECK_NULLPTR(xyzPlanePtr);
    bool xyzPlane = *xyzPlanePtr;
    uint64_t n;
    if (xyzPlane) {
        if (xyzShape->GetOriginShape().GetDim(0) != COORD_DIM) {
            AD_DRIVING_LOGE("QueryAndGroup tiling: xyz must be plane-layout (3, n) when xyz_plane=true, got dim0=%lu.",
                xyzShape->GetOriginShape().GetDim(0));
            return ge::GRAPH_FAILED;
        }
        n = xyzShape->GetOriginShape().GetDim(1);
    } else {
        if (xyzShape->GetOriginShape().GetDim(1) != COORD_DIM) {
            AD_DRIVING_LOGE("QueryAndGroup tiling: xyz must be row-major (n, 3) when xyz_plane=false.");
            return ge::GRAPH_FAILED;
        }
        n = xyzShape->GetOriginShape().GetDim(0);
    }
    uint64_t m = newXyzShape->GetOriginShape().GetDim(0);
    uint64_t b = offsetShape->GetOriginShape().GetDim(0);
    uint64_t c = featShape->GetOriginShape().GetDim(1);
    if (newXyzShape->GetOriginShape().GetDim(1) != COORD_DIM) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: new_xyz must be row-major (m, 3).");
        return ge::GRAPH_FAILED;
    }
    if (featShape->GetOriginShape().GetDim(0) != n) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: feat rows (%lu) must agree with xyz rows n=%lu.",
            featShape->GetOriginShape().GetDim(0), n);
        return ge::GRAPH_FAILED;
    }
    if (newOffsetShape->GetOriginShape().GetDim(0) != b) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: offset and new_offset must have the same length.");
        return ge::GRAPH_FAILED;
    }
    if (m == 0) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: empty new_xyz is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (n == 0) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: empty xyz/feat is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (c == 0 || c > MAX_CHANNELS) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: channel c=%lu out of range [1, %lu] (declared support domain "
                        "[1, 4096]).",
            c, MAX_CHANNELS);
        return ge::GRAPH_FAILED;
    }
    if (b == 0) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: empty offset is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (b > MAX_BATCH_NUM) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: batch num %lu exceeds limit %lu.", b, MAX_BATCH_NUM);
        return ge::GRAPH_FAILED;
    }
    if (n > MAX_INDEXABLE_POINTS) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: point num %lu exceeds float-indexable limit %lu (2^24-1).", n,
            MAX_INDEXABLE_POINTS);
        return ge::GRAPH_FAILED;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto nsamplePtr = attrsPtr->GetInt(0);
    CHECK_NULLPTR(nsamplePtr);
    if (*nsamplePtr < 1 || *nsamplePtr > static_cast<int64_t>(MAX_NSAMPLE)) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: attr nsample must be in [1, 128], got %ld.", *nsamplePtr);
        return ge::GRAPH_FAILED;
    }
    auto withXyzPtr = attrsPtr->GetBool(1);
    CHECK_NULLPTR(withXyzPtr);
    bool withXyz = *withXyzPtr;
    auto returnIdxPtr = attrsPtr->GetBool(2);
    CHECK_NULLPTR(returnIdxPtr);
    bool returnIdx = *returnIdxPtr; // idx 输出 OPTIONAL 写出开关（false → 不落 GM, spec §outputs.idx）

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    // 分核（OD-39 全核分配, DivCeil 直除——KAG host:120-125 同款）:
    // mPerCore = DivCeil(m, coreNum); usedCoreNum = DivCeil(m, mPerCore); 末核余量 mTail 冗余互证
    uint64_t mPerCore = (m + coreNum - 1) / coreNum;
    uint64_t usedCoreNum = (m + mPerCore - 1) / mPerCore;
    uint64_t mTail = m - (usedCoreNum - 1) * mPerCore;
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(withXyz ? 1 : 0);

    // tileRows: 分组段 UB 预算推导（KAG host:128-150 同款公式）:
    // rowBytes = 2 × (cAlign + 8) × 4B（feat 行 + 坐标 32B 槽, 双缓冲）;
    // R = AlignDown8(min(nsample, 128, (ub - KNN_RESERVE - STATIC) / rowBytes)), v0 再 cap 8（余量优先）;
    // 小 R（<8）保留原值（R≥2 保证双缓冲意义）; R==0 → GRAPH_FAILED
    if (ubSize <= KNN_RESERVE_UB + STATIC_UB) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: UB size %lu too small.", ubSize);
        return ge::GRAPH_FAILED;
    }
    uint64_t cAlign = (c + 7) / 8 * 8;
    uint64_t rowBytes = 2 * (cAlign + GROUP_XYZ_UB_ROW) * sizeof(float);
    uint64_t tileRows = (ubSize - KNN_RESERVE_UB - STATIC_UB) / rowBytes;
    if (tileRows >= 8) {
        tileRows = tileRows / 8 * 8; // AlignDown8（32B 对齐/OD-34 吞吐联动）, 小 R 区保留原值
    }
    tileRows = std::min(tileRows, static_cast<uint64_t>(*nsamplePtr));
    tileRows = std::min(tileRows, MAX_TILE_ROWS);
    tileRows = std::min(tileRows, V0_TILE_ROWS_CAP);
    if (tileRows == 0) {
        AD_DRIVING_LOGE("QueryAndGroup tiling: channel c=%lu exceeds UB feasibility (rowBytes=%lu), "
                        "reject instead of silent zero.",
            c, rowBytes);
        return ge::GRAPH_FAILED;
    }

    QueryAndGroupTilingData tiling;
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_mTotal(m);
    tiling.set_nTotal(n);
    tiling.set_mPerCore(mPerCore);
    tiling.set_mTail(mTail);
    tiling.set_batchNum(b);
    tiling.set_nsample(static_cast<uint64_t>(*nsamplePtr));
    tiling.set_c(static_cast<uint32_t>(c));
    tiling.set_cAlign(static_cast<uint32_t>(cAlign));
    tiling.set_cPrime(static_cast<uint32_t>(c + (withXyz ? COORD_DIM : 0)));
    tiling.set_tileRows(static_cast<uint32_t>(tileRows));
    tiling.set_withXyz(withXyz ? 1U : 0U);
    tiling.set_padMode(static_cast<uint32_t>(PAD_MODE_V2_START)); // 1=v2 pad_start 固定; 0=v1 哨兵防御对照
    tiling.set_reserve0(returnIdx ? 1U : 0U);                     // OD-44 预留位兼 idx 写出开关（OPTIONAL 裁剪 GM 写）
    tiling.set_reserve1(xyzPlane ? 1U : 0U);                      // ★H1: OD-44 预留位兼 xyz 平面布局开关（kernel 双路径 runtime 分发）
    AD_DRIVING_LOGI("QueryAndGroup tiling: m=%lu, n=%lu, b=%lu, c=%lu, nsample=%ld, with_xyz=%d, return_idx=%d, "
                    "xyz_plane=%d, usedCoreNum=%lu, mPerCore=%lu, mTail=%lu, tileRows=%lu.",
        m, n, b, c, *nsamplePtr, static_cast<int>(withXyz), static_cast<int>(returnIdx), static_cast<int>(xyzPlane),
        usedCoreNum, mPerCore, mTail, tileRows);

    ADD_TILING_DATA(context, tiling);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForQueryAndGroup(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    auto nsamplePtr = attrs == nullptr ? nullptr : attrs->GetInt(0);
    auto withXyzPtr = attrs == nullptr ? nullptr : attrs->GetBool(1);
    CHECK_NULLPTR(nsamplePtr);
    CHECK_NULLPTR(withXyzPtr);
    if (*nsamplePtr < 1 || *nsamplePtr > 128) {
        return ge::GRAPH_FAILED;
    }
    auto xyzShape = context->GetRequiredInputShape(0);    // (n, 3) 行主, m 取 new_xyz dim0
    auto newXyzShape = context->GetRequiredInputShape(1); // (m, 3)
    auto featShape = context->GetRequiredInputShape(2);   // (n, c), c 取 dim1
    CHECK_NULLPTR(xyzShape);
    CHECK_NULLPTR(newXyzShape);
    CHECK_NULLPTR(featShape);
    auto m = newXyzShape->GetDim(0);
    auto c = featShape->GetDim(1);
    gert::Shape *groupedFeatShape = context->GetOutputShape(0);
    gert::Shape *idxShape = context->GetOutputShape(1);
    CHECK_NULLPTR(groupedFeatShape);
    CHECK_NULLPTR(idxShape);
    // 通道序: with_xyz=true → 相对坐标 3 通道在前、特征 c 通道在后（cat((grouped_xyz, grouped_feat), -1)
    // 实码真值 pointops.py:994/996; 源 docstring "(m,c+3,nsample)" 为陈旧错写已排除）
    *groupedFeatShape =
        *withXyzPtr ? gert::Shape({m, static_cast<int64_t>(*nsamplePtr), c + 3})
                    : gert::Shape({m, static_cast<int64_t>(*nsamplePtr), c});
    idxShape->SetDimNum(2);
    idxShape->SetDim(0, m);
    idxShape->SetDim(1, *nsamplePtr);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForQueryAndGroup(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetRequiredInputDataType(2)); // grouped_feat 同 feat（grouping 先例）
    context->SetOutputDataType(1, ge::DT_INT32);                         // idx（OPTIONAL, Cast CAST_TRUNC 产出）
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class QueryAndGroup : public OpDef {
  public:
    explicit QueryAndGroup(const char *name) : OpDef(name) {
        this->Input("xyz") // (n, 3) 行主 或 (3, n) 分量平面（attr xyz_plane 选通; plane = T7 H1 scan
                           // 段布局优化入口, ops 层独立 Transpose 预转置; KAG 竞态先例 lessons L8 +
                           // T2 design_plan F2 预授权 + T6 连跑 gate 履约）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("new_xyz") // (m, 3) 行主布局查询点（直读; None 别名由 Python 封装展开为 xyz 引用）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("feat") // (n, c) float32 源点特征
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("offset") // (b,) int32 源点云累计 end（CSR, 非起点数组; knn.cu:74-80）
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
        this->Attr("with_xyz").Bool();                  // Bool attr 先例: KAG/grouping
        this->Attr("return_idx").Bool();                // idx 输出 OPTIONAL 写出开关（D-接口 §4.1 桥接形参）
        this->Attr("xyz_plane").Bool();                 // ★H1: xyz (3,n) 分量平面布局开关（false=行主兼容; aclnn 实参序尾位）

        this->Output("grouped_feat") // (m, nsample, c) 或 (m, nsample, c+3)（坐标前特征后）
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("idx") // (m, nsample) int32，v2 未满槽位 = 批首全局索引 start（padMode=1）
            .ParamType(OPTIONAL) // ★T2 裁决: return_idx=false 桥接不产出/不落 GM（省 4mk 写）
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
            .ExtendCfgInfo("opFile.value", "query_and_group");

        this->AICore().SetTiling(optiling::TilingForQueryAndGroup);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(QueryAndGroup)
    .InferShape(InferShapeForQueryAndGroup)
    .InferDataType(InferDataTypeForQueryAndGroup);

OP_ADD(QueryAndGroup);
} // namespace ops
