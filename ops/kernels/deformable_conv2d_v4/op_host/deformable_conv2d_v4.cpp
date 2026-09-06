/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */
#include "deformable_conv2d_v4_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"


namespace {
    constexpr size_t OFFSET_SCALE_IDX = 10;
    constexpr size_t REMOVE_CENTER_IDX = 11;
    constexpr uint32_t TASK_STEP = 8;
}

namespace optiling {
static ge::graphStatus TilingForDeformableConv2dV4(gert::TilingContext* context)
{
    CHECK_NULLPTR(context);
    auto platformInfoPtr = context->GetPlatformInfo();
    if (platformInfoPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    static uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    context->SetBlockDim(coreNum);

    const gert::StorageShape* xShapePtr = context->GetInputShape(0);
    const gert::StorageShape* offsetShapePtr = context->GetInputShape(1);
    CHECK_NULLPTR(xShapePtr);
    CHECK_NULLPTR(offsetShapePtr);
    auto xShape = xShapePtr->GetStorageShape();           // n, cIn, hIn, wIn
    auto offsetShape = offsetShapePtr->GetStorageShape(); // n, hOut, wOut, group, kw*kh*2

    uint32_t n = xShape.GetDim(0);
    uint32_t hIn = xShape.GetDim(1);
    uint32_t wIn = xShape.GetDim(2);
    uint32_t hOut = offsetShape.GetDim(1);
    uint32_t wOut = offsetShape.GetDim(2);

    uint32_t totalTask = n * hOut * wOut;
    uint32_t totalStep = totalTask / TASK_STEP;
    uint32_t tailTask = totalTask % TASK_STEP;

    uint32_t avgTask = totalStep / coreNum;
    uint32_t coreNum0 = totalStep % coreNum;
    uint32_t taskNum0 = avgTask + 1;
    uint32_t taskNum1 = avgTask;

    auto attrs = context->GetAttrs();
    CHECK_NULLPTR(attrs)

    auto getIntAttr = [attrs](size_t idx) -> int32_t {
        auto ptr = attrs->GetInt(idx);
        if (!ptr) {
            return -1;
        }
        return static_cast<int32_t>(*ptr);
    };
 
    float offsetScale = *(attrs->GetAttrPointer<float>(OFFSET_SCALE_IDX));
    int32_t removeCenter = getIntAttr(REMOVE_CENTER_IDX);

    DeformableConv2dV4TilingData tilingData;

    tilingData.set_n(n);
    tilingData.set_hIn(hIn);
    tilingData.set_wIn(wIn);
    tilingData.set_hOut(hOut);
    tilingData.set_wOut(wOut);
    tilingData.set_kH(getIntAttr(0));
    tilingData.set_kW(getIntAttr(1));
    tilingData.set_padH(getIntAttr(2));
    tilingData.set_padW(getIntAttr(3));
    tilingData.set_strideH(getIntAttr(4));
    tilingData.set_strideW(getIntAttr(5));
    tilingData.set_dilationH(getIntAttr(6));
    tilingData.set_dilationW(getIntAttr(7));
    tilingData.set_groups(getIntAttr(8));
    tilingData.set_groupChannels(getIntAttr(9));
    tilingData.set_offsetScale(offsetScale);
    tilingData.set_removeCenter(removeCenter);
    tilingData.set_usedCoreNum(coreNum);
    tilingData.set_coreNum0(coreNum0);
    tilingData.set_taskNum0(taskNum0);
    tilingData.set_taskNum1(taskNum1);
    tilingData.set_tailTaskNum(tailTask);

    ADD_TILING_DATA(context, tilingData);

    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
namespace ge {
static ge::graphStatus InferShapeForDeformableConv2dV4(gert::InferShapeContext* context)
{
    CHECK_NULLPTR(context);
    const gert::Shape* xShape = context->GetInputShape(0);
    const gert::Shape* offsetShape = context->GetInputShape(1);
    if (xShape == nullptr || offsetShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* yShape = context->GetOutputShape(0);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int64_t B = xShape->GetDim(0);
    int64_t Cin = xShape->GetDim(3);     // Cin == Cout == group * group_channels
    int64_t Hout = offsetShape->GetDim(1);
    int64_t Wout = offsetShape->GetDim(2);

    *yShape = {B, Hout, Wout, Cin};
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeForDeformableConv2dV4(gert::InferDataTypeContext* context)
{
    CHECK_NULLPTR(context)
    const ge::DataType value_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, value_dtype);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class DeformableConv2dV4 : public OpDef {
public:
    explicit DeformableConv2dV4(const char* name) : OpDef(name)
    {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("kernel_start")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("kernel_offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Attr("kernel_h").Int();
        this->Attr("kernel_w").Int();
        this->Attr("stride_h").Int();
        this->Attr("stride_w").Int();
        this->Attr("pad_h").Int();
        this->Attr("pad_w").Int();
        this->Attr("dilation_h").Int();
        this->Attr("dilation_w").Int();
        this->Attr("group").Int();
        this->Attr("group_channels").Int();
        this->Attr("offset_scale").Float();
        this->Attr("remove_center").Int();

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShapeForDeformableConv2dV4).SetInferDataType(ge::InferDataTypeForDeformableConv2dV4);
        this->AICore().SetTiling(optiling::TilingForDeformableConv2dV4);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
    }
};

OP_ADD(DeformableConv2dV4);
} // namespace ops