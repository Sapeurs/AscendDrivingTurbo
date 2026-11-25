/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "batch_norm_elemt_backward_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

namespace optiling {
static constexpr int64_t GRAD_OUT_IDX = 0;
static constexpr int64_t INPUT_IDX = 1;
static constexpr uint64_t UB_SIZE_RESERVE = 4096;
static constexpr uint64_t FLOAT_SIZE = 4;
static constexpr uint64_t HALF_SIZE = 2;
static constexpr uint64_t BLOCK_SIZE = 32;
static constexpr int64_t DEFAULT_TILE_SIZE = 4096;

static ge::graphStatus AdBatchNormElemtBackwardTilingFunc(gert::TilingContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = context->GetPlatformInfo();
    auto gradOutShape = context->GetInputShape(GRAD_OUT_IDX);
    if (platformInfo == nullptr || gradOutShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (aivCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    auto gradOutStorageShape = gradOutShape->GetStorageShape();
    int64_t dimNum = static_cast<int64_t>(gradOutStorageShape.GetDimNum());
    if (dimNum < 2) {
        return ge::GRAPH_FAILED;
    }

    int64_t channelNum = gradOutStorageShape.GetDim(1);
    int64_t hwNum = 1;
    for (int64_t i = 2; i < dimNum; i++) {
        hwNum *= gradOutStorageShape.GetDim(i);
    }
    int64_t nNum = gradOutStorageShape.GetDim(0);
    int64_t totalElements = nNum * channelNum * hwNum;

    // Partition by (n, c) blocks — each block is contiguous in [N,C,H,W] layout
    int64_t totalBlocks = nNum * channelNum;
    int64_t usedCoreNum = static_cast<int64_t>(aivCoreNum);
    if (totalBlocks < usedCoreNum) {
        usedCoreNum = totalBlocks;
    }
    if (usedCoreNum < 1) {
        usedCoreNum = 1;
    }

    int64_t tileSize = DEFAULT_TILE_SIZE;
    if (hwNum < tileSize) {
        tileSize = hwNum;
    }
    if (tileSize < 32) {
        tileSize = 32;
    }

    uint8_t inputDtype = 0;
    auto inputDesc = context->GetInputDesc(INPUT_IDX);
    if (inputDesc != nullptr && inputDesc->GetDataType() == ge::DT_FLOAT16) {
        inputDtype = 1;
    }

    AdBatchNormElemtBackwardTilingData tiling;
    context->SetBlockDim(usedCoreNum);
    tiling.set_totalElements(totalElements);
    tiling.set_channelNum(channelNum);
    tiling.set_hwNum(hwNum);
    tiling.set_usedCoreNum(usedCoreNum);
    tiling.set_tileSize(tileSize);
    tiling.set_inputDtype(inputDtype);

    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();

    return ge::GRAPH_SUCCESS;
}

} // namespace optiling

namespace ops {
static constexpr int64_t INPUT_IDX = 1;

static ge::graphStatus AdBatchNormElemtBackwardInferShape(gert::InferShapeContext* context)
{
    auto inputShape = context->GetInputShape(INPUT_IDX);
    auto outputShape = context->GetOutputShape(0);
    if (inputShape == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus AdBatchNormElemtBackwardInferDataType(gert::InferDataTypeContext* context)
{
    context->SetOutputDataType(0, context->GetInputDataType(INPUT_IDX));
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(AdBatchNormElemtBackward)
    .InferShape(AdBatchNormElemtBackwardInferShape)
    .InferDataType(AdBatchNormElemtBackwardInferDataType);
} // namespace ops

namespace ops {
class AdBatchNormElemtBackward : public OpDef {
  public:
    explicit AdBatchNormElemtBackward(const char* name) : OpDef(name) {
        this->Input("grad_out")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("mean")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("invstd")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("weight")
            .ParamType(OPTIONAL)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("sum_dy")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("sum_dy_xmu")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("count")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("grad_input")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        OpAICoreConfig aicConfig;
        aicConfig.DynamicShapeSupportFlag(true);
        this->AICore().SetTiling(optiling::AdBatchNormElemtBackwardTilingFunc);
        this->AICore().AddConfig("ascend910b", aicConfig);
        this->AICore().AddConfig("ascend910_93", aicConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicConfig);
#endif
    }
};
OP_ADD(AdBatchNormElemtBackward);
} // namespace ops
