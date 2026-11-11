/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 */
#include "l2_distance_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
    constexpr uint32_t TASK_STEP = 1;
}

namespace optiling {

static bool CheckShapeValid(const gert::Shape & shape1, const gert::Shape & shape2) {
    if (shape1.GetDimNum() != shape2.GetDimNum() || shape1.GetDimNum() != 4) {
        return false;
    }
    if (shape1.GetDim(0) != shape2.GetDim(0)) {
        return false;
    }
    if (shape2.GetDim(1) != 1) {
        return false;
    }
    if (shape1.GetDim(3) != 2 || shape2.GetDim(3) != 2) {
        return false;
    }
    return true;
}

static ge::graphStatus TilingForL2Distance(gert::TilingContext* context)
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

    const gert::StorageShape* x1ShapePtr = context->GetInputShape(0);
    const gert::StorageShape* x2ShapePtr = context->GetInputShape(1);
    CHECK_NULLPTR(x1ShapePtr);
    CHECK_NULLPTR(x2ShapePtr);
    auto x1Shape = x1ShapePtr->GetStorageShape(); // b, n, p, 2
    auto x2Shape = x2ShapePtr->GetStorageShape(); // b, 1, r, 2
    if (!CheckShapeValid(x1Shape, x2Shape)) {
        OP_LOGE("L2Distance", "CheckShape failed.");
        return ge::GRAPH_FAILED;
    }

    uint32_t b = x1Shape.GetDim(0);
    uint32_t n = x1Shape.GetDim(1);
    uint32_t p = x1Shape.GetDim(2);
    uint32_t r = x2Shape.GetDim(2);

    uint32_t totalTask = b * n;
    uint32_t totalStep = totalTask / TASK_STEP;
    uint32_t tailTask = totalTask % TASK_STEP;

    uint32_t avgTask = totalStep / coreNum;
    uint32_t coreNum0 = totalStep % coreNum;
    uint32_t taskNum0 = avgTask + 1;
    uint32_t taskNum1 = avgTask;

    L2DistanceTilingData tilingData;
    tilingData.set_b(b);
    tilingData.set_n(n);
    tilingData.set_p(p);
    tilingData.set_r(r);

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
static ge::graphStatus InferShapeForL2Distance(gert::InferShapeContext* context)
{
    // Todo
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeForL2Distance(gert::InferDataTypeContext* context)
{
    CHECK_NULLPTR(context)
    const ge::DataType value_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, value_dtype);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class L2Distance : public OpDef {
public:
    explicit L2Distance(const char* name) : OpDef(name)
    {
        this->Input("x1")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Input("x2")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->SetInferShape(ge::InferShapeForL2Distance).SetInferDataType(ge::InferDataTypeForL2Distance);
        this->AICore().SetTiling(optiling::TilingForL2Distance);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

OP_ADD(L2Distance);
} // namespace ops
