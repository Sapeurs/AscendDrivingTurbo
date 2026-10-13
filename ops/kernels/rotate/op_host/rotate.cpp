 /*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "rotate_tiling.h"
#include <cmath>
using namespace ge;
 
namespace {
constexpr size_t X_IDX = 0;
constexpr size_t Y_IDX = 1;
constexpr float AVALIABLE_UB_RATIO = 0.8;
constexpr float PI = 3.14159265358979323846;
}
 
namespace optiling {
ge::graphStatus TilingForRotate(gert::TilingContext* context)
{
    RotateTilingData tiling;
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platformInfoptr = context->GetPlatformInfo();
    if (platformInfoptr == nullptr) {
        return ge::GRAPH_FAILED;
    }
 
    auto ascendplatformInfo = platform_ascendc::PlatformAscendC(platformInfoptr);
    auto aivNum = ascendplatformInfo.GetCoreNumAiv();
    if (aivNum == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(aivNum);
 
    uint64_t ubSize;
    ascendplatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ubSize *= AVALIABLE_UB_RATIO;
 
    auto xPtr = context->GetInputShape(X_IDX);
    auto attr = context->GetAttrs();
    if (xPtr == nullptr || attr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    float angle = *(attr->GetAttrPointer<float>(0));
    float cos_value = std::cos(angle);
    float sin_value = std::sin(angle);
    auto nSize = xPtr->GetStorageShape().GetDim(0);
    int32_t blockCount = nSize / aivNum;
    int32_t bigCoreCount = nSize % aivNum;
 
    tiling.set_blockCount(blockCount);
    tiling.set_bigCoreCount(bigCoreCount);
    tiling.set_nSize(nSize);
    tiling.set_availableUBSize(ubSize);
    tiling.set_cosAngle(cos_value);
    tiling.set_sinAngle(sin_value);
    ADD_TILING_DATA(context, tiling);
 
    return ge::GRAPH_SUCCESS;
}
}
 
namespace ge {
static graphStatus InferShapeForRotate(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto *xPtr = context->GetInputTensor(X_IDX);
    auto *yPtr = context->GetInputTensor(Y_IDX);
    CHECK_NULLPTR(xPtr);
    CHECK_NULLPTR(yPtr);
 
    auto xDim0 = xPtr->GetStorageShape().GetDim(0);
    auto yDim0 = yPtr->GetStorageShape().GetDim(0);
    if (xDim0 != yDim0) {
        return ge::GRAPH_FAILED;
    }
 
    auto *outXShape = context->GetOutputShape(0);
    auto *outYShape = context->GetOutputShape(1);
    CHECK_NULLPTR(outXShape);
    CHECK_NULLPTR(outYShape);
    *outXShape = {static_cast<int64_t>(xDim0)};
    *outYShape = {static_cast<int64_t>(yDim0)};
    return GRAPH_SUCCESS;
}
 
static ge::graphStatus InferDtypeForRotate(gert::InferDataTypeContext* context)
{
    const ge::DataType x_dtype = context->GetInputDataType(X_IDX);
    const ge::DataType y_dtype = context->GetInputDataType(Y_IDX);
    context->SetOutputDataType(0, x_dtype);
    context->SetOutputDataType(1, y_dtype);
    return GRAPH_SUCCESS;
}
}
 
namespace ops {
class Rotate : public OpDef {
  public:
    explicit Rotate(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("angle").AttrType(REQUIRED).Float();
        this->Output("res_x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("res_y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
 
        this->SetInferShape(ge::InferShapeForRotate).SetInferDataType(ge::InferDtypeForRotate);
        this->AICore().SetTiling(optiling::TilingForRotate);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
 
OP_ADD(Rotate);
}