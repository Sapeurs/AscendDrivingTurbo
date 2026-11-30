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
 * The op is intentionally scalar on AICore: its output is only (B, 2),
 * and the two "columns" it reduces (first row / first column of the mask)
 * are tiny slices of the input, so scalar GM access is deterministic,
 * exact w.r.t. the PyTorch reference, and dominant bottleneck-free.
 */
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

    // 单 block：本算子输出仅有 (B, 2)，逐 batch 顺序计算并在核内
    // 攒批后经 MTE3 向量搬写落盘，不依赖多核调度，结果确定。
    uint32_t usedCoreNum = 1;

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);
    GetValidRatioTilingData tiling;
    tiling.set_batchSize(B);
    tiling.set_height(H);
    tiling.set_width(W);
    tiling.set_usedCoreNum(usedCoreNum);
    ADD_TILING_DATA(context, tiling);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = 0; // scalar-only kernel: no workspace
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
