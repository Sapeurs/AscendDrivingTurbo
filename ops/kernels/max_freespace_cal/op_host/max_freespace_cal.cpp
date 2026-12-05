/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * MaxFreespaceCal host side: op registration / validation / tiling / workspace.
 *
 * 里程碑（与 方案.md §4.8 对齐）：
 *   M1  OP_STAGE=1  kernel 占位（gtOut=gt, weights=1.0f）
 *   M2  OP_STAGE=2  K0 行程编码 + K1 union-find/argmax/bbox/reject  -> comp
 *   M3  OP_STAGE=3  + 背景 CCL 填洞                                  -> maskfs
 *   M4  OP_STAGE=4  + 膨胀 + gt 修补 + 权重                          -> 最终结果
 *
 * OP_DUMP_MODE 只用于里程碑验证：把中间 mask 直接写进 weights 输出，
 * 配合测试包的 check_mask.py 做逐位比对（正式验收必须置 0）。
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>
#include <register/op_def_registry.h>
#include <tiling/platform/platform_ascendc.h>

#include "ge/utils.h"
#include "max_freespace_cal_tiling.h"

namespace {
constexpr uint32_t MIN_TILING_DIMS = 3;
constexpr uint32_t ATTR_IDX_DILATE_SIZE = 0;
constexpr uint32_t ATTR_IDX_FILL_MODE = 1;
constexpr uint32_t DEFAULT_DILATE_SIZE = 3;
constexpr uint32_t DEFAULT_FILL_MODE = 0;
constexpr uint32_t CFG_WEIGHTS_LEN = 9;

constexpr uint32_t OP_STAGE = 2;     // M2：先验证 CCL
constexpr uint32_t OP_DUMP_MODE = 2; // 2=把 comp 写进 weights；正式验收改 0

constexpr uint32_t MAX_BLOCK_DIM = 64;
constexpr uint32_t MAX_WIDTH = 4095;   // kernel 行缓冲上限
constexpr uint64_t WS_ALIGN = 512;
constexpr uint64_t META_LEN = 8;       // int32 x 8 per sample
constexpr uint64_t BAND_META_LEN = 16;  // 每带 64B（cache line 隔离，防跨核 DCache 行冲突）  // 每带 bandBase,runCnt,firstCnt,lastBegin,lastCnt,y0
// 行带并行开关：需与 op_kernel/max_freespace_cal.cpp 的 MFC_BAND_SPLIT 同时置 1
#define MFC_BAND_SPLIT 1

static inline uint64_t AlignUp(uint64_t v)
{
    return (v + WS_ALIGN - 1) / WS_ALIGN * WS_ALIGN;
}
} // namespace

namespace optiling {
static ge::graphStatus TilingForMaxFreespaceCal(gert::TilingContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto gtTensor = context->GetInputTensor(0);
    auto idsTensor = context->GetInputTensor(1);
    auto weightsTensor = context->GetInputTensor(2);
    if (gtTensor == nullptr || idsTensor == nullptr || weightsTensor == nullptr) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: input tensor is nullptr.");
        return ge::GRAPH_FAILED;
    }

    auto gtShape = gtTensor->GetStorageShape();
    if (gtShape.GetDimNum() != MIN_TILING_DIMS) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: gt must be 3-D, got %zu.", gtShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }
    const int64_t b = gtShape.GetDim(0);
    const int64_t h = gtShape.GetDim(1);
    const int64_t w = gtShape.GetDim(2);
    if (b <= 0 || h <= 0 || w <= 0) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: invalid shape [%ld,%ld,%ld].", b, h, w);
        return ge::GRAPH_FAILED;
    }
    if (w > static_cast<int64_t>(MAX_WIDTH)) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: W=%ld exceeds kernel limit %u.", w, MAX_WIDTH);
        return ge::GRAPH_FAILED;
    }
    if (b > static_cast<int64_t>(MAX_BLOCK_DIM)) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: B=%ld exceeds block limit %u.", b, MAX_BLOCK_DIM);
        return ge::GRAPH_FAILED;
    }
    if (gtTensor->GetDataType() != ge::DT_INT32) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: gt dtype must be int32.");
        return ge::GRAPH_FAILED;
    }
    if (idsTensor->GetDataType() != ge::DT_INT32 || idsTensor->GetStorageShape().GetShapeSize() != 8) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: classIds must be int32[8].");
        return ge::GRAPH_FAILED;
    }
    if (weightsTensor->GetDataType() != ge::DT_FLOAT ||
        weightsTensor->GetStorageShape().GetShapeSize() != CFG_WEIGHTS_LEN) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: classWeights must be float32[9].");
        return ge::GRAPH_FAILED;
    }

    uint32_t dilateSize = DEFAULT_DILATE_SIZE;
    uint32_t fillMode = DEFAULT_FILL_MODE;
    auto attrs = context->GetAttrs();
    if (attrs != nullptr) {
        const int64_t *dilatePtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_DILATE_SIZE);
        const int64_t *fillPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_FILL_MODE);
        if (dilatePtr != nullptr && *dilatePtr >= 1) {
            dilateSize = static_cast<uint32_t>(*dilatePtr);
        }
        if (fillPtr != nullptr) {
            fillMode = static_cast<uint32_t>(*fillPtr);
        }
    }
    if (fillMode > 1) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: fill_mode must be 0 or 1, got %u.", fillMode);
        return ge::GRAPH_FAILED;
    }

    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }

    const uint64_t totalElems64 = static_cast<uint64_t>(b) * static_cast<uint64_t>(h) * static_cast<uint64_t>(w);
    const uint32_t totalElems = static_cast<uint32_t>(totalElems64);
    const uint32_t alignElems = 32U / sizeof(int32_t);

    // 行带并行：BlockDim = B * bands（目标占满 AIV 核；bands=1 时等价旧路径）
    //   bands = min(coreNum / B, H / MIN_ROWS_PER_BAND, MAX_BANDS)
    constexpr uint32_t MIN_ROWS_PER_BAND = 8;
    constexpr uint32_t MAX_BANDS = 32;
    uint32_t bands = 1;
#if MFC_BAND_SPLIT
    if (b > 0 && coreNum > 0) {
        uint32_t want = coreNum / static_cast<uint32_t>(b);
        const uint32_t byRows = static_cast<uint32_t>(h) / MIN_ROWS_PER_BAND;
        bands = std::min<uint32_t>(std::max<uint32_t>(want, 1U), MAX_BANDS);
        bands = std::min<uint32_t>(bands, std::max<uint32_t>(byRows, 1U));
        bands = std::max<uint32_t>(bands, 1U);
    }
#endif
    uint32_t usedCoreNum = static_cast<uint32_t>(b) * bands;
    usedCoreNum = std::min<uint32_t>(usedCoreNum, coreNum);
    usedCoreNum = std::max<uint32_t>(usedCoreNum, 1U);

    // 每行最多 ceil(W/2) 个 run；run id 空间按"带"切分：band k 用 [k*bandRunCap, (k+1)*bandRunCap)
    const uint64_t runsPerRow = (static_cast<uint64_t>(w) + 1) / 2;
    const uint64_t rowsPerBand = (static_cast<uint64_t>(h) + bands - 1U) / bands;
    const uint64_t bandRunCap = ((rowsPerBand * runsPerRow + 2 + 15ULL) / 16ULL) * 16ULL; // 64B 对齐：相邻带 run 表不共享 cache line
    // SIMT S1：每行固定槽（ceil(W/2)+2），runsCap 取「行带」与「行槽」两者较大者，
    // 保证任一实现都能复用同一 workspace；默认宏关闭时 kernel 仍走旧路径。
    const uint64_t rowRunCap = runsPerRow + 2;
    const uint64_t rowSlotCap = static_cast<uint64_t>(h) * rowRunCap;
    const uint64_t runsCap = std::max(static_cast<uint64_t>(bands) * bandRunCap, rowSlotCap);
    const uint32_t threadNum = std::min<uint32_t>(2048U, ((static_cast<uint32_t>(h) + 31U) / 32U) * 32U);
    if (runsCap > 0xFFFFFFFFull) {
        AD_DRIVING_LOGE("MaxFreespaceCal tiling: runsCap overflow.");
        return ge::GRAPH_FAILED;
    }

    // ---- workspace 布局 ----
    uint64_t off = 0;
    const uint64_t maskBytes = AlignUp(totalElems64 * sizeof(float));
    const uint64_t runBytes = AlignUp(static_cast<uint64_t>(b) * runsCap * sizeof(int32_t));
    const uint64_t metaStride = ((static_cast<uint64_t>(META_LEN) + static_cast<uint64_t>(bands) * BAND_META_LEN + 15ULL) / 16ULL) * 16ULL;
    const uint64_t metaBytes = AlignUp(static_cast<uint64_t>(b) * metaStride * sizeof(int32_t));

    const uint64_t offMaskfs = off;        off += maskBytes;
    const uint64_t offMaskdil = off;       off += maskBytes;
    const uint64_t offRunRow = off;        off += runBytes;
    const uint64_t offRunStart = off;      off += runBytes;
    const uint64_t offRunEnd = off;        off += runBytes;
    const uint64_t offParent = off;        off += runBytes;
    const uint64_t offCount = off;         off += runBytes;
    const uint64_t offRowCnt = off;        off += AlignUp(static_cast<uint64_t>(b) * h * sizeof(int32_t));
    const uint64_t offMeta = off;          off += metaBytes;
    const uint64_t userWs = off;

    MaxFreespaceCalTilingData tiling;
    tiling.set_batch(static_cast<uint32_t>(b));
    tiling.set_height(static_cast<uint32_t>(h));
    tiling.set_width(static_cast<uint32_t>(w));
    tiling.set_totalElems(totalElems);
    tiling.set_alignElems(alignElems);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_coreDataNum(0);
    tiling.set_dilateSize(dilateSize);
    tiling.set_fillMode(fillMode);
    tiling.set_stage(OP_STAGE);
    tiling.set_dumpMode(OP_DUMP_MODE);
    tiling.set_runsCap(static_cast<uint32_t>(runsCap));
    tiling.set_offMaskfs(static_cast<uint32_t>(offMaskfs));
    tiling.set_offMaskdil(static_cast<uint32_t>(offMaskdil));
    tiling.set_offRunRow(static_cast<uint32_t>(offRunRow));
    tiling.set_offRunStart(static_cast<uint32_t>(offRunStart));
    tiling.set_offRunEnd(static_cast<uint32_t>(offRunEnd));
    tiling.set_offParent(static_cast<uint32_t>(offParent));
    tiling.set_offCount(static_cast<uint32_t>(offCount));
    tiling.set_offMeta(static_cast<uint32_t>(offMeta));
    tiling.set_workspaceBytes(static_cast<uint32_t>(userWs));
    tiling.set_bands(bands);
    tiling.set_rowsPerBand(static_cast<uint32_t>(rowsPerBand));
    tiling.set_bandRunCap(static_cast<uint32_t>(bandRunCap));
    tiling.set_rowRunCap(static_cast<uint32_t>(rowRunCap));
    tiling.set_threadNum(threadNum);
    tiling.set_offRowCnt(static_cast<uint32_t>(offRowCnt));
    ADD_TILING_DATA(context, tiling);

#if MFC_BAND_SPLIT
    // SyncAll 硬同步需要批调度模式；CANN 9.2 头文件未导出该常量，自定义
    constexpr uint32_t BATCH_MODE_SCHEDULE = 1;
    (void)context->SetScheduleMode(BATCH_MODE_SCHEDULE);
#endif
    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize() + static_cast<size_t>(userWs);
    AD_DRIVING_LOGI("MaxFreespaceCal tiling: B=%u H=%u W=%u total=%u cores=%u k=%u fill=%u stage=%u dump=%u ws=%u bytes",
        tiling.get_batch(), tiling.get_height(), tiling.get_width(), tiling.get_totalElems(),
        tiling.get_usedCoreNum(), tiling.get_dilateSize(), tiling.get_fillMode(),
        tiling.get_stage(), tiling.get_dumpMode(), tiling.get_workspaceBytes());
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForMaxFreespaceCal(gert::InferShapeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto gtShape = context->GetInputShape(0);
    if (gtShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto gtOutShape = context->GetOutputShape(0);
    auto weightsShape = context->GetOutputShape(1);
    if (gtOutShape == nullptr || weightsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *gtOutShape = *gtShape;
    *weightsShape = *gtShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForMaxFreespaceCal(gert::InferDataTypeContext *context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, context->GetInputDataType(0));
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AdDrivingMaxFreespaceCal : public OpDef {
  public:
    explicit AdDrivingMaxFreespaceCal(const char *name) : OpDef(name)
    {
        this->Input("gt")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("classIds")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("classWeights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Output("gtOut")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("weights")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("dilate_size").Int();
        this->Attr("fill_mode").Int();

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "ad_driving_max_freespace_cal");
        this->AICore().SetTiling(optiling::TilingForMaxFreespaceCal);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AdDrivingMaxFreespaceCal)
    .InferShape(InferShapeForMaxFreespaceCal)
    .InferDataType(InferDataTypeForMaxFreespaceCal);

OP_ADD(AdDrivingMaxFreespaceCal);
} // namespace ops
