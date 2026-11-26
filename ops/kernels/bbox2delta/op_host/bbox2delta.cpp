/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * Bbox2Delta：融合的 bbox 编码算子（对应 mmdet delta_xywh_bbox_coder.bbox2delta）。
 *   proposals : [N, 4]      (x1, y1, x2, y2)
 *   gt        : [N, 4]      (x1, y1, x2, y2)
 *   output    : [4, nPad]   通道主序（dx, dy, dw, dh），nPad = align8(N)
 * 一个 AI Core 核内完成：center/size 计算 -> div/log -> normalize，中间张量不落 HBM。
 */
#include <cmath>
#include <cstdint>
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "tiling/platform/platform_ascendc.h"
#include "bbox2delta_tiling.h"

namespace optiling {

constexpr int32_t ATTR_MEANS0_INDEX = 0;
constexpr int32_t ATTR_MEANS1_INDEX = 1;
constexpr int32_t ATTR_MEANS2_INDEX = 2;
constexpr int32_t ATTR_MEANS3_INDEX = 3;
constexpr int32_t ATTR_STDS0_INDEX  = 4;
constexpr int32_t ATTR_STDS1_INDEX  = 5;
constexpr int32_t ATTR_STDS2_INDEX  = 6;
constexpr int32_t ATTR_STDS3_INDEX  = 7;

constexpr uint32_t TILE_ROWS = 1024;

static ge::graphStatus TilingForBbox2Delta(gert::TilingContext* context)
{
    CHECK_NULLPTR(context);
    auto propsShape = context->GetInputShape(0);
    auto gtShape = context->GetInputShape(1);
    CHECK_NULLPTR(propsShape);
    CHECK_NULLPTR(gtShape);
    const gert::Shape& pShape = propsShape->GetStorageShape();   // [N, 4]
    const gert::Shape& gShape = gtShape->GetStorageShape();      // [N, 4]
    if (pShape.GetDimNum() != 2 || gShape.GetDimNum() != 2) {
        return ge::GRAPH_FAILED;
    }
    if (pShape.GetDim(1) != 4 || gShape.GetDim(1) != 4) {
        return ge::GRAPH_FAILED;
    }
    if (pShape.GetDim(0) != gShape.GetDim(0)) {
        return ge::GRAPH_FAILED;
    }
    const int64_t n = pShape.GetDim(0);
    if (n <= 0) {
        return ge::GRAPH_FAILED;
    }

    auto attrsPtr = context->GetAttrs();
    CHECK_NULLPTR(attrsPtr);
    const float* meansPtr[4] = {
        attrsPtr->GetAttrPointer<float>(ATTR_MEANS0_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_MEANS1_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_MEANS2_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_MEANS3_INDEX)};
    const float* stdsPtr[4] = {
        attrsPtr->GetAttrPointer<float>(ATTR_STDS0_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_STDS1_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_STDS2_INDEX),
        attrsPtr->GetAttrPointer<float>(ATTR_STDS3_INDEX)};
    const float means[4] = {
        (meansPtr[0] != nullptr) ? meansPtr[0][0] : 0.0f,
        (meansPtr[1] != nullptr) ? meansPtr[1][0] : 0.0f,
        (meansPtr[2] != nullptr) ? meansPtr[2][0] : 0.0f,
        (meansPtr[3] != nullptr) ? meansPtr[3][0] : 0.0f};
    const float stds[4] = {
        (stdsPtr[0] != nullptr) ? stdsPtr[0][0] : 1.0f,
        (stdsPtr[1] != nullptr) ? stdsPtr[1][0] : 1.0f,
        (stdsPtr[2] != nullptr) ? stdsPtr[2][0] : 1.0f,
        (stdsPtr[3] != nullptr) ? stdsPtr[3][0] : 1.0f};

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }

    const uint32_t nU = static_cast<uint32_t>(n);
    const uint32_t blockRows = ((nU + coreNum - 1) / coreNum + 7) / 8 * 8;
    const uint32_t usedCores = (nU + blockRows - 1) / blockRows;
    const uint32_t lastRows = nU - (usedCores - 1) * blockRows;

    Bbox2DeltaTilingData tiling;
    tiling.set_n(nU);
    tiling.set_used_core_num(usedCores);
    tiling.set_block_rows(blockRows);
    tiling.set_last_rows(lastRows);
    tiling.set_tile_rows(TILE_ROWS);
    tiling.set_means0(means[0]);
    tiling.set_means1(means[1]);
    tiling.set_means2(means[2]);
    tiling.set_means3(means[3]);
    tiling.set_stds0(stds[0]);
    tiling.set_stds1(stds[1]);
    tiling.set_stds2(stds[2]);
    tiling.set_stds3(stds[3]);

    context->SetBlockDim(usedCores);
    context->SetTilingKey(0);

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = static_cast<size_t>(sysWorkspaceSize);

    ADD_TILING_DATA(context, tiling);
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ge {
static ge::graphStatus InferShapeForBbox2Delta(gert::InferShapeContext* context)
{
    CHECK_NULLPTR(context);
    gert::Shape* outShape = context->GetOutputShape(0);
    CHECK_NULLPTR(outShape);
    const int64_t n = context->GetInputShape(0)->GetDim(0);
    const int64_t nPad = (n + 7) / 8 * 8;
    outShape->SetDimNum(2);
    outShape->SetDim(0, 4);
    outShape->SetDim(1, nPad);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForBbox2Delta(gert::InferDataTypeContext* context)
{
    CHECK_NULLPTR(context);
    context->SetOutputDataType(0, context->GetInputDataType(0));
    return ge::GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AdDrivingBbox2delta : public OpDef {
public:
    explicit AdDrivingBbox2delta(const char* name) : OpDef(name)
    {
        this->Input("proposals")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("gt")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("output")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});

        this->Attr("means0").AttrType(REQUIRED).Float();
        this->Attr("means1").AttrType(REQUIRED).Float();
        this->Attr("means2").AttrType(REQUIRED).Float();
        this->Attr("means3").AttrType(REQUIRED).Float();
        this->Attr("stds0").AttrType(REQUIRED).Float();
        this->Attr("stds1").AttrType(REQUIRED).Float();
        this->Attr("stds2").AttrType(REQUIRED).Float();
        this->Attr("stds3").AttrType(REQUIRED).Float();

        this->SetInferShape(ge::InferShapeForBbox2Delta)
            .SetInferDataType(ge::InferDataTypeForBbox2Delta);
        this->AICore().SetTiling(optiling::TilingForBbox2Delta);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};

OP_ADD(AdDrivingBbox2delta);
} // namespace ops

