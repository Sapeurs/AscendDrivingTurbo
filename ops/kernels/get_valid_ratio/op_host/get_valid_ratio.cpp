/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingGetValidRatio: BEVFusion padding-mask valid ratio.
 *   mask        : (B, H, W) float32, 0.0 = valid, 1.0 = invalid/padded
 *   valid_ratio : (B, 2) float32, [valid_ratio_w, valid_ratio_h]
 *
 * Reference (mmdet3d BEVFusionHead._get_valid_ratio):
 *   _, H, W = mask.shape
 *   valid_H = torch.sum(~mask[:, :, 0], 1)
 *   valid_W = torch.sum(~mask[:, 0, :], 1)
 *   valid_ratio_h = valid_H.float() / H
 *   valid_ratio_w = valid_W.float() / W
 *   valid_ratio = torch.stack([valid_ratio_w, valid_ratio_h], -1)
 *
 * The op output is only (B, 2), and the two "columns" it reduces (first row /
 * first column of the mask) are tiny slices of the input.
 *
 * Optimization (profiling-driven): the previous single-block + per-element
 * scalar `GetValue` reduction was scalar-bound (aiv_scalar ~99%). The new
 * scheme:
 *   ① splits batch B across AIV cores (`usedCoreNum = min(coreNum, B)`), each
 *      core writing a disjoint (B, 2) slice → deterministic, race-free;
 *   ② vectorizes the first-row reduction (DataCopyPad + Muls/Adds + ReduceSum)
 *      in the kernel, removing W scalar loads per batch.
 *   ③ vectorizes the first-column reduction (stride-W across H): a 2D DataCopyPad
 *      loads the first 8 columns of each row (blockLen=32B, srcStride=(W-8)*4) into
 *      UB, then a GatherMask mod-8 bitmap extracts column 0, then Muls/Adds +
 *      ReduceSum(count=H) sums it. Falls back to scalar for W<8 / H<8 / H>4095.
 *      (A strided sub-32B 2D column load is a documented-broken path in this repo —
 *      faults.md F1 — so column extraction uses >=32B row-segment loads plus the
 *      V-pipeline GatherMask deinterleave instead.)
 * Numerical bit-exactness vs the PyTorch reference is preserved: the mask is a
 * 0/1 float, so (1 - mask) ∈ {0.0, 1.0} and the sum is an exact float integer
 * for any summation order; the /W, /H are identical IEEE-754 fp32 divisions.
 */
#include <algorithm>
#include "get_valid_ratio_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
static ge::graphStatus TilingForGetValidRatio(gert::TilingContext *context)
{
    CHECK_NULLPTR(context);

    const gert::StorageShape *maskShapePtr = context->GetInputShape(0);
    CHECK_NULLPTR(maskShapePtr);
    auto maskShape = maskShapePtr->GetStorageShape();
    if (maskShape.GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    uint32_t B = static_cast<uint32_t>(maskShape.GetDim(0));
    uint32_t H = static_cast<uint32_t>(maskShape.GetDim(1));
    uint32_t W = static_cast<uint32_t>(maskShape.GetDim(2));
    if (B == 0 || H == 0 || W == 0) {
        return ge::GRAPH_FAILED;
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    // 按 batch 连续切分：每个 AIV 核处理 [c*blockBatch, (c+1)*blockBatch)，
    // 尾核负责余量 lastBatch。每个核写 (B,2) 中互不相交的连续段。
    uint32_t usedCoreNum = std::min(coreNum, B);
    uint32_t blockBatch = B / usedCoreNum;
    uint32_t lastBatch = B - (usedCoreNum - 1) * blockBatch;

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);
    GetValidRatioTilingData tiling;
    tiling.set_batchSize(B);
    tiling.set_height(H);
    tiling.set_width(W);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_blockBatch(blockBatch);
    tiling.set_lastBatch(lastBatch);
    ADD_TILING_DATA(context, tiling);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForGetValidRatio(gert::InferShapeContext *context)
{
    CHECK_NULLPTR(context);
    const gert::Shape *maskShape = context->GetInputShape(0);
    CHECK_NULLPTR(maskShape);
    if (maskShape->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    int64_t B = maskShape->GetDim(0);
    *outShape = {B, 2};
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForGetValidRatio(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class AdDrivingGetValidRatio : public OpDef {
  public:
    explicit AdDrivingGetValidRatio(const char *name) : OpDef(name) {
        this->Input("mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("valid_ratio")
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
            .ExtendCfgInfo("opFile.value", "ad_driving_get_valid_ratio");

        this->AICore().SetTiling(optiling::TilingForGetValidRatio);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(AdDrivingGetValidRatio)
    .InferShape(InferShapeForGetValidRatio)
    .InferDataType(InferDataTypeForGetValidRatio);

OP_ADD(AdDrivingGetValidRatio);
} // namespace ops
