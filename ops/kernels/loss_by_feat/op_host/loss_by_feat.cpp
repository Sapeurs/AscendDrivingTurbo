/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * loss_by_feat v1 - HOST side (tiling / infershape / OpDef).
 *
 * Design note: this operator is a *vector-only data plane* producer. It emits
 * the SimOTA geometry/cost tensors and the per-prior all-GT argmin; the
 * top-k / conflict / assembly stage is delegated to the framework (torch)
 * because per-element selection cannot be expressed with SIMD primitives
 * without falling back to scalar UB access.
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "ge/utils.h"
#include "loss_by_feat_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t MAX_LEVELS = 4;
constexpr uint32_t MAX_GT = 256;
constexpr uint32_t MAX_IGN = 256;
constexpr uint32_t MIN_ALIGN = 512;
// UB footprint per chunk. The kernel holds 35 chunk-sized tiles; on top of that
// each of the 8 gt-const broadcast tiles spans pcChunk + kAlign*kAlign floats,
// because Brcb advances its destination by one block per repeat (see the
// kernel's bcastBytes). Charging the real footprint is what keeps pcChunk safe
// inside the per-AIV UB (248 KB on DAV_3510, 192 KB on DAV_2201).
constexpr uint32_t kChunkTiles = 35;
constexpr uint32_t kConsts = 8;
constexpr uint32_t kAlign = 8;
constexpr uint32_t kPcMin = 64;
constexpr uint32_t kPcMax = 2048;
constexpr uint32_t kCenterAlign = 64;
// Guard only: DAV_3510 ships 56/64/72 Vector cores per SKU, DAV_2201 48.
// The real value always comes from GetCoreNumAiv(); never plan for a fixed 64.
constexpr uint32_t kMaxCores = 128;
constexpr float kInfCost = 1e5f;
constexpr float kIouEps = 1e-7f;
constexpr float kCenterRadius = 2.5f;
constexpr float kClsWeight = 1.0f;
constexpr float kIouWeight = 3.0f;
constexpr float kLogClamp = -100.0f;
constexpr float kInfPad = 1e9f;
} // namespace

namespace optiling {
static ge::graphStatus TilingForLossByFeat(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto clsTensor = context->GetInputTensor(0);
    CHECK_NULLPTR(clsTensor);
    auto gtTensor = context->GetInputTensor(10);
    CHECK_NULLPTR(gtTensor);
    auto ignTensor = context->GetInputTensor(11);
    CHECK_NULLPTR(ignTensor);

    const auto &clsShape = clsTensor->GetStorageShape();
    const auto &gtShape = gtTensor->GetStorageShape();
    const auto &ignShape = ignTensor->GetStorageShape();
    if (clsShape.GetDimNum() != 2 || gtShape.GetDimNum() != 3 || ignShape.GetDimNum() != 3) {
        AD_DRIVING_LOGE("LossByFeat tiling: unexpected input rank.");
        return ge::GRAPH_FAILED;
    }
    const uint32_t batch = static_cast<uint32_t>(clsShape.GetDim(0));
    const uint32_t numPriors = static_cast<uint32_t>(clsShape.GetDim(1));
    const uint32_t maxGt = static_cast<uint32_t>(gtShape.GetDim(1));
    const uint32_t maxIgn = static_cast<uint32_t>(ignShape.GetDim(1));
    if (batch == 0 || numPriors == 0 || maxGt == 0 || maxIgn == 0) {
        AD_DRIVING_LOGE("LossByFeat tiling: empty shape.");
        return ge::GRAPH_FAILED;
    }
    if (numPriors > (1U << 22) || maxGt > MAX_GT || maxIgn > MAX_IGN) {
        AD_DRIVING_LOGE("LossByFeat tiling: Np/Gmax/Imax out of range.");
        return ge::GRAPH_FAILED;
    }
    // 32B alignment of every [g, Np] row start in the cost/iou outputs.
    if ((numPriors & 7U) != 0U) {
        AD_DRIVING_LOGE("LossByFeat tiling: Np must be a multiple of 8.");
        return ge::GRAPH_FAILED;
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto platform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint64_t ubSize = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);

    uint32_t coreNum = platform.GetCoreNumAiv();
    if (coreNum == 0) {
        coreNum = 1;
    }
    if (coreNum > kMaxCores) {
        coreNum = kMaxCores;
    }

    // ---- UB-limited chunk size
    const uint64_t ubReserve = 32ULL << 10;
    const uint64_t ubBudget = (ubSize > ubReserve) ? (ubSize - ubReserve) : ubSize;
    const uint64_t constBytes =
        static_cast<uint64_t>(kConsts) * static_cast<uint64_t>(kAlign) * static_cast<uint64_t>(kAlign + 1) * sizeof(float);
    const uint64_t perChunkBytes = static_cast<uint64_t>(kChunkTiles + kConsts) * sizeof(float);
    const uint32_t pcUb = (ubBudget > constBytes)
        ? static_cast<uint32_t>(((ubBudget - constBytes) / perChunkBytes) / kCenterAlign * kCenterAlign) : 0U;
    if (pcUb < kPcMin) {
        AD_DRIVING_LOGE("LossByFeat tiling: UB %llu B cannot hold one chunk (%u lanes).",
            static_cast<unsigned long long>(ubSize), kPcMin);
        return ge::GRAPH_FAILED;
    }

    // ---- core-limited chunk size
    // The kernel hands out `batch * nChunks` (img, chunk) units round-robin over
    // blockDim, so the real parallelism IS the unit count. Split the priors into
    // at least ceil(coreNum / batch) chunks, otherwise a small batch leaves most
    // AIVs idle (e.g. Np=10080 with pcChunk=512 gives 20 units per image).
    uint32_t wantChunks = (coreNum + batch - 1) / batch;
    const uint32_t maxChunks = numPriors / kPcMin;      // keeps pcChunk >= kPcMin
    if (maxChunks > 0 && wantChunks > maxChunks) {
        wantChunks = maxChunks;
    }
    if (wantChunks == 0) {
        wantChunks = 1;
    }
    // Start from an even split of the priors over the wanted chunk count, then
    // shrink the chunk (still >= kPcMin) until every AIV has at least one unit.
    // Shrinking rather than rounding down keeps the unit count as close to
    // coreNum as possible, which matters because blocks are handed out
    // round-robin: units == coreNum means every AIV runs exactly one unit.
    uint32_t pcChunk = (numPriors + wantChunks - 1) / wantChunks;
    pcChunk = (pcChunk + kCenterAlign - 1) / kCenterAlign * kCenterAlign;
    if (pcChunk > pcUb) {
        pcChunk = pcUb;
    }
    while (pcChunk > kPcMin && batch * ((numPriors + pcChunk - 1) / pcChunk) < coreNum) {
        pcChunk -= kCenterAlign;
    }
    pcChunk = std::max(pcChunk, kPcMin);
    if (pcChunk > numPriors) {
        pcChunk = (numPriors + kCenterAlign - 1) / kCenterAlign * kCenterAlign;
    }
    const uint32_t nChunks = (numPriors + pcChunk - 1) / pcChunk;
    const uint32_t units = batch * nChunks;
    const uint32_t usedCore = std::min(coreNum, units);
    context->SetBlockDim(usedCore);
    context->SetTilingKey(0);

    LossByFeatTilingData tiling;
    tiling.set_batch(batch);
    tiling.set_numPriors(numPriors);
    tiling.set_maxGt(maxGt);
    tiling.set_maxIgn(maxIgn);
    tiling.set_pcChunk(pcChunk);
    tiling.set_nChunks(nChunks);
    tiling.set_gmRowStride(numPriors);
    tiling.set_infCost(kInfCost);
    tiling.set_iouEps(kIouEps);
    tiling.set_centerRadius(kCenterRadius);
    tiling.set_clsWeight(kClsWeight);
    tiling.set_iouWeight(kIouWeight);
    tiling.set_logClamp(kLogClamp);
    tiling.set_infPad(kInfPad);
    ADD_TILING_DATA(context, tiling);
    context->SetScheduleMode(1);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = platform.GetLibApiWorkSpaceSize();
    AD_DRIVING_LOGI("LossByFeat v1 tiling: B=%u Np=%u Gmax=%u Imax=%u pc=%u nChunks=%u "
        "units=%u aiv=%u ubUsed=%llu/%llu core=%u.",
        batch, numPriors, maxGt, maxIgn, pcChunk, nChunks, units, coreNum,
        static_cast<unsigned long long>((kChunkTiles + kConsts) * pcChunk * sizeof(float) + constBytes),
        static_cast<unsigned long long>(ubSize), usedCore);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForLossByFeat(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto clsShape = context->GetInputShape(0);
    CHECK_NULLPTR(clsShape);
    auto gtShape = context->GetInputShape(10);
    CHECK_NULLPTR(gtShape);
    const int64_t batch = clsShape->GetDim(0);
    const int64_t numPriors = clsShape->GetDim(1);
    const int64_t maxGt = gtShape->GetDim(1);

    auto setDims = [context](size_t idx, const int64_t *dims, size_t n) -> ge::graphStatus {
        auto out = context->GetOutputShape(idx);
        CHECK_NULLPTR(out);
        out->SetDimNum(n);
        for (size_t i = 0; i < n; ++i) {
            out->SetDim(i, dims[i]);
        }
        return ge::GRAPH_SUCCESS;
    };

    // 0: cost [B,G,Np], 1: iou [B,G,Np]
    const int64_t dims3[3] = {batch, maxGt, numPriors};
    // 2: ign_mask, 3: valid_mask, 4: argmin gt, 5: argmin iou -> [B,Np]
    const int64_t dims2[2] = {batch, numPriors};
    for (size_t i = 0; i < 2; ++i) {
        if (setDims(i, dims3, 3) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    for (size_t i = 2; i < 6; ++i) {
        if (setDims(i, dims2, 2) != ge::GRAPH_SUCCESS) {
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForLossByFeat(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);   // ign_mask kept fp32 (no u8 cast path)
    context->SetOutputDataType(3, ge::DT_FLOAT);
    context->SetOutputDataType(4, ge::DT_FLOAT);
    context->SetOutputDataType(5, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AdDrivingLossByFeat : public OpDef {
  public:
    explicit AdDrivingLossByFeat(const char *name) : OpDef(name) {
        auto addF32 = [this](const char *n) {
            this->Input(n).ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND})
                .UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        };
        addF32("cls");
        addF32("obj");
        addF32("dx");
        addF32("dy");
        addF32("dw");
        addF32("dh");
        addF32("px");
        addF32("py");
        addF32("sw");
        addF32("sh");
        addF32("gt_const");   // [B, Gmax, 64] = 8 constants x 8 lanes
        addF32("ign_const");  // [B, Imax, 64]

        this->Output("cost").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("iou").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("ign_mask").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("valid_mask").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("argmin_gt").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});
        this->Output("argmin_iou").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "ad_driving_loss_by_feat");

        this->AICore().SetTiling(optiling::TilingForLossByFeat);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AdDrivingLossByFeat)
    .InferShape(ops::InferShapeForLossByFeat)
    .InferDataType(ops::InferDataTypeForLossByFeat);

OP_ADD(AdDrivingLossByFeat);
} // namespace ops
