/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "farthest_point_sampling_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t CHUNK = 2048; // kernel 单 chunk 向量宽度（2 的幂，>=8 满足向量 count 下限）
// 点维分核启发阈值：云均点数 >= SPLIT_MIN_AVG_PTS 才切分（每轮跨核同步+归并开销 ~1-3us，
// 单核点扫描实测 ~0.39-0.65ns/pt，赢面窗口推演 [2000,20000] 取幂次居中；T7 R1 建模）
constexpr uint64_t SPLIT_MIN_AVG_PTS = 4096;
constexpr uint64_t CAND_SLOTS_PER_CORE = 2; // workspace 候选槽：每核 (val, idxF) 各 1 float
constexpr uint64_t WORKSPACE_ALIGN = 32;    // ⛔ MTE 搬运 GM 侧 32B 对齐
constexpr uint64_t AlignUp(uint64_t v, uint64_t a) {
    return (v + a - 1) / a * a;
}
constexpr uint64_t UB_BYTES_PER_LANE =
    3 * 2 * sizeof(float) +   // xyz 三坐标 x/y/z 分量队列（双缓冲）
    2 * sizeof(float) +       // tmp 输入队列（双缓冲）
    2 * sizeof(float) +       // tmp 输出队列（双缓冲）
    2 * sizeof(float) +       // 距离 max 归约树双缓冲
    2 * sizeof(int32_t) +     // 索引 min 归约树双缓冲
    sizeof(int32_t);          // chunk 内局部位置 laneIdx
} // namespace

namespace optiling {
// split tag 跨调用递增基（进程内静态序号；同流串行调用前提，本算子测试/基准均为单流）
static uint64_t g_tagSeq = 0;
static ge::graphStatus TilingForFarthestPointSampling(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto xyzShape = context->GetRequiredInputShape(0);
    auto offsetShape = context->GetRequiredInputShape(1);
    if (xyzShape == nullptr || offsetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    auto mPtr = attrsPtr->GetInt(0);
    CHECK_NULLPTR(mPtr);
    if (*mPtr < 0) {
        AD_DRIVING_LOGE("FarthestPointSampling tiling: attr m must be >= 0, got %ld.", *mPtr);
        return ge::GRAPH_FAILED;
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    auto coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("FarthestPointSampling tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    if (CHUNK * UB_BYTES_PER_LANE + 1024 > ubSize) {
        AD_DRIVING_LOGE("FarthestPointSampling tiling: chunk %u needs %lu bytes UB, only %lu available.", CHUNK,
            CHUNK * UB_BYTES_PER_LANE + 1024, ubSize);
        return ge::GRAPH_FAILED;
    }

    uint64_t cloudNum = offsetShape->GetOriginShape().GetDim(0);
    if (cloudNum == 0) {
        AD_DRIVING_LOGE("FarthestPointSampling tiling: empty offset is not supported.");
        return ge::GRAPH_FAILED;
    }
    if (xyzShape->GetOriginShape().GetDimNum() < 2) {
        AD_DRIVING_LOGE("FarthestPointSampling tiling: xyzT must be (3, n).");
        return ge::GRAPH_FAILED;
    }
    uint64_t pointNum = xyzShape->GetOriginShape().GetDim(1);
    // 分核决策（OD-39① 适配：cloudNum < coreNum 时 Block Dim 空转，云内点维切分提并行度；
    // P>=2 且云均点数达阈值才切，否则 legacy round-robin——小 shape 零回归风险）。
    // ⛔ P 取 2 的幂（R3 实测权衡：放开 P=48/24 后 mid +38.5%/large +18.9% 回退——每轮
    // poll 读 P×32B/标量检查 P 次随 P 线性涨、扫描仅 −33%/−17%，屏障开销吞没收益；
    // 回退快照保留 kernel 端通用 c/rank 映射与 ceil-fixup，2 的幂下 fixup 零迭代）。
    uint64_t coresPerCloud = 1;
    uint64_t shiftAmt = 0;
    if (cloudNum < coreNum) {
        uint64_t p = coreNum / cloudNum;
        if (p >= 2 && pointNum / cloudNum >= SPLIT_MIN_AVG_PTS) {
            while ((p & (p - 1)) != 0) {
                p &= p - 1; // 快照到 ≤p 的最大 2 的幂（48→32 / 24→16 / 12→8 ...）
            }
            if (p >= 2) {
                coresPerCloud = p;
                uint64_t v = p; // shiftAmt = estShift（估商移位基准；2 的幂下即精确 log2）
                while ((v >>= 1) != 0) {
                    ++shiftAmt;
                }
            }
        }
    }
    uint64_t usedCoreNum = cloudNum * coresPerCloud;

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);

    FarthestPointSamplingTilingData tiling;
    tiling.set_cloudNum(cloudNum);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_pointNum(pointNum);
    tiling.set_coresPerCloud(coresPerCloud);
    AD_DRIVING_LOGI("FarthestPointSampling tiling: cloudNum=%lu, usedCoreNum=%lu, pointNum=%lu, coresPerCloud=%lu, m=%ld.",
        cloudNum, usedCoreNum, pointNum, coresPerCloud, *mPtr);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    // split 路径 workspace 追加：候选槽区 usedCoreNum × (val, idxF) 2 float + 同步槽区每核 1×int32。
    // ⛔ kernel 收到的 workspace 实参 = GetUserWorkspace(workspace)（已扣系统区，wrapper L39 实证），
    // candOffset/syncOffset 必须为用户区相对偏移（从 0 起）；GetWorkspaceSize 仍须覆盖系统区+用户区。
    uint64_t candOffset = 0;
    // 候选槽 3 bank（0/1 数据 + 2 init/exit 握手），每 bank 每核独占 32B 扇区
    // （kernel EXP-T8-6a/9/12/13：共扇区 RMW、融合 tag 单写、== 双 bank、脏页隔断）
    uint64_t candBytes = usedCoreNum * 3 * 32;
    tiling.set_candOffset(candOffset);
    tiling.set_shiftAmt(shiftAmt);
    // tag = tagBase + r（int32 槽）：跨调用严格递增 → 槽免清零、无末尾清零竞态；m 为 tag 轮数上界
    uint64_t tagBase = (g_tagSeq++) * (static_cast<uint64_t>(*mPtr) + 2) + 1;
    if (tagBase + static_cast<uint64_t>(*mPtr) + 2 >= 0x7FFF0000ULL) {
        g_tagSeq = 0; // int32 安全余量兜底（实测调用量远小于该界）
        tagBase = 1;
    }
    tiling.set_tagBase(tagBase);
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize) + candBytes;
    ADD_TILING_DATA(context, tiling);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForFarthestPointSampling(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto attrs = context->GetAttrs();
    auto mPtr = attrs == nullptr ? nullptr : attrs->GetInt(0);
    CHECK_NULLPTR(mPtr);
    gert::Shape *outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    outShape->SetDimNum(1);
    outShape->SetDim(0, *mPtr);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForFarthestPointSampling(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_INT32);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class FarthestPointSampling : public OpDef {
  public:
    explicit FarthestPointSampling(const char *name) : OpDef(name) {
        this->Input("xyz")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("new_offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("tmp")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .AutoContiguous()
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("m").AttrType(REQUIRED).Int();

        this->Output("idx")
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
            .ExtendCfgInfo("opFile.value", "farthest_point_sampling");

        this->AICore().SetTiling(optiling::TilingForFarthestPointSampling);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(FarthestPointSampling).InferShape(InferShapeForFarthestPointSampling).InferDataType(InferDataTypeForFarthestPointSampling);

OP_ADD(FarthestPointSampling);
} // namespace ops
