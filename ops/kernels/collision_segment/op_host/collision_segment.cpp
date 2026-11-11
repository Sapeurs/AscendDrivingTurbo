/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2022-2024. All rights reserved.
 */
#include "collision_segment_tiling.h"

#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
#include "ge/utils.h"

using namespace ge;
using namespace std;

namespace {
const uint32_t POS_INPUT_EGO = 0;
const uint32_t POS_INPUT_POLYLINE = 1;
const uint32_t POS_INPUT_MASK = 2;
const uint32_t POS_OUTPUT_DISTANCE = 0;
const uint32_t POS_ATTR_ZERO_COMPAT = 0;
const uint32_t POS_ATTR_DEFAULT_VALUE = 1;
} // namespace

namespace optiling {
static ge::graphStatus TilingFunc4CollisionSegment(gert::TilingContext *context) {
    CollisionSegmentTilingData tiling;
    if (context == nullptr) return ge::GRAPH_FAILED;
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) return ge::GRAPH_FAILED;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) return ge::GRAPH_FAILED;
    context->SetBlockDim(coreNum);

    auto egoTensorPtr = context->GetInputTensor(POS_INPUT_EGO);
    auto polylineTensorPtr = context->GetInputTensor(POS_INPUT_POLYLINE);
    auto maskTensorPtr = context->GetInputTensor(POS_INPUT_MASK);
    if (egoTensorPtr == nullptr || polylineTensorPtr == nullptr || maskTensorPtr == nullptr)
        return ge::GRAPH_FAILED;

    auto attrs = context->GetAttrs();
    if (attrs == nullptr) return ge::GRAPH_FAILED;
    auto zeroCompatPtr = attrs->GetAttrPointer<float>(POS_ATTR_ZERO_COMPAT);
    auto defaultValuePtr = attrs->GetAttrPointer<float>(POS_ATTR_DEFAULT_VALUE);
    if (zeroCompatPtr == nullptr || defaultValuePtr == nullptr) return ge::GRAPH_FAILED;

    auto polylineShape = polylineTensorPtr->GetStorageShape();
    auto maskShape = maskTensorPtr->GetStorageShape();

    uint32_t B = polylineShape.GetDim(0);
    uint32_t L = polylineShape.GetDim(1);
    uint32_t N = polylineShape.GetDim(3);
    uint32_t M = maskShape.GetDim(1);
    uint32_t T = maskShape.GetDim(3);

    uint64_t taskNum = static_cast<uint64_t>(B) * M * L * T;
    uint32_t numLargeCores = static_cast<uint32_t>(taskNum % coreNum);
    if (numLargeCores == 0) numLargeCores = coreNum;
    uint64_t numTasksPerLargeCore = Ceil(taskNum, static_cast<uint64_t>(coreNum));

    tiling.set_B(B); tiling.set_M(M); tiling.set_L(L); tiling.set_N(N); tiling.set_T(T);
    tiling.set_zeroCompatM(*zeroCompatPtr); tiling.set_defaultValue(*defaultValuePtr);
    tiling.set_numLargeCores(numLargeCores); tiling.set_numTasksPerLargeCore(numTasksPerLargeCore);

    if (context->GetRawTilingData() == nullptr) return ge::GRAPH_FAILED;
    tiling.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    context->SetTilingKey(0);

    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) return ge::GRAPH_FAILED;
    currentWorkspace[0] = 0;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus Infershape4CollisionSegment(gert::InferShapeContext *context) {
    auto maskShape = context->GetInputShape(POS_INPUT_MASK);
    auto distanceShape = context->GetOutputShape(POS_OUTPUT_DISTANCE);
    if (maskShape == nullptr || distanceShape == nullptr) return ge::GRAPH_FAILED;
    distanceShape->SetDimNum(0);
    distanceShape->AppendDim(maskShape->GetDim(0));
    distanceShape->AppendDim(maskShape->GetDim(1));
    distanceShape->AppendDim(maskShape->GetDim(2));
    distanceShape->AppendDim(maskShape->GetDim(3));
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataType4CollisionSegment(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(POS_OUTPUT_DISTANCE, context->GetInputDataType(POS_INPUT_EGO));
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class CollisionSegment : public OpDef {
  public:
    explicit CollisionSegment(const char *name) : OpDef(name) {
        this->Input("ego_traj").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("polyline").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Input("mask").ParamType(REQUIRED).DataType({ge::DT_BOOL}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND}).AutoContiguous();
        this->Output("distance").ParamType(REQUIRED).DataType({ge::DT_FLOAT}).Format({ge::FORMAT_ND}).UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("zero_compat_m").AttrType(OPTIONAL).Float(0.0);
        this->Attr("default_value").AttrType(OPTIONAL).Float(0.0);
        this->SetInferShape(ge::Infershape4CollisionSegment).SetInferDataType(ge::InferDataType4CollisionSegment);
        this->AICore().SetTiling(optiling::TilingFunc4CollisionSegment);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(CollisionSegment);
} // namespace ops
