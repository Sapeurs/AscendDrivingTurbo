/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
 
#include "dvr_tiling.h"
#include "common/op_host/common.h"
 
namespace optiling {
static constexpr int32_t RAY_BATCH_SIZE = 128;
static constexpr int32_t MAX_D = 1446;
 
static ge::graphStatus TilingForDVR(gert::TilingContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
 
    const gert::StorageShape *sigmaShape = context->GetInputShape(0);
    const gert::StorageShape *pointsShape = context->GetInputShape(2);
    const gert::RuntimeAttrs *attr = context->GetAttrs();
    auto platformInfoPtr = context->GetPlatformInfo();
    if ((sigmaShape == nullptr) || (pointsShape == nullptr) || (attr == nullptr) || (platformInfoPtr == nullptr) ||
        (context->GetInputDesc(0) == nullptr)) {
        return ge::GRAPH_FAILED;
    }
 
    auto platformInfo = platform_ascendc::PlatformAscendC(platformInfoPtr);
    uint32_t coreNum = platformInfo.GetCoreNumAiv();
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
 
    uint32_t N = sigmaShape->GetStorageShape().GetDim(0);
    uint32_t T = sigmaShape->GetStorageShape().GetDim(1);
    uint32_t gridH = sigmaShape->GetStorageShape().GetDim(2);
    uint32_t gridL = sigmaShape->GetStorageShape().GetDim(3);
    uint32_t gridW = sigmaShape->GetStorageShape().GetDim(4);
    uint32_t M = pointsShape->GetStorageShape().GetDim(1);
 
    uint64_t R = static_cast<uint64_t>(N) * static_cast<uint64_t>(M);
    uint64_t totalTaskNum = (R + RAY_BATCH_SIZE - 1) / RAY_BATCH_SIZE;
    uint64_t usedCoreNum = std::min(static_cast<uint64_t>(coreNum), totalTaskNum);
    if (usedCoreNum == 0) {
        return ge::GRAPH_FAILED;
    }
 
    uint64_t avgTaskNum = totalTaskNum / usedCoreNum;
    uint64_t tailTaskNum = totalTaskNum % usedCoreNum;
    uint64_t tailRayBatchSize = R - (totalTaskNum - 1) * RAY_BATCH_SIZE;
 
    uint32_t phaseName = 1; // default train
    const char* phaseStr = attr->GetAttrPointer<char>(0);
    if (phaseStr != nullptr && strcmp(phaseStr, "test") == 0) {
        phaseName = 0;
    }
 
    DVRTilingData tilingData;
    tilingData.set_usedCoreNum(usedCoreNum);
    tilingData.set_totalTaskNum(totalTaskNum);
    tilingData.set_avgTaskNum(avgTaskNum);
    tilingData.set_tailTaskNum(tailTaskNum);
    tilingData.set_rayBatchSize(RAY_BATCH_SIZE);
    tilingData.set_tailRayBatchSize(tailRayBatchSize);
    tilingData.set_totalRays(R);
    tilingData.set_N(N);
    tilingData.set_M(M);
    tilingData.set_T(T);
    tilingData.set_gridH(gridH);
    tilingData.set_gridL(gridL);
    tilingData.set_gridW(gridW);
    tilingData.set_maxD(MAX_D);
    tilingData.set_phaseName(phaseName);
 
    context->SetBlockDim(usedCoreNum);
    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(),
                            context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
 
    size_t sysWorkspaceSize = 16 * 1024 * 1024;
    size_t *currentWorkSpace = context->GetWorkspaceSizes(1);
    if (currentWorkSpace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkSpace[0] = sysWorkspaceSize;
 
    return ge::GRAPH_SUCCESS;
}
}
 
namespace ge {
static ge::graphStatus InferShapeForDVR(gert::InferShapeContext *context) {
    const gert::Shape *pointsShape = context->GetInputShape(2);
    gert::Shape *predDistShape = context->GetOutputShape(0);
    gert::Shape *gtDistShape = context->GetOutputShape(1);
    if ((pointsShape == nullptr) || (predDistShape == nullptr) || (gtDistShape == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    if (pointsShape->GetDimNum() != 3) {
        return ge::GRAPH_FAILED;
    }
    predDistShape->SetDimNum(2);
    predDistShape->SetDim(0, pointsShape->GetDim(0));
    predDistShape->SetDim(1, pointsShape->GetDim(1));
    gtDistShape->SetDimNum(2);
    gtDistShape->SetDim(0, pointsShape->GetDim(0));
    gtDistShape->SetDim(1, pointsShape->GetDim(1));
    return ge::GRAPH_SUCCESS;
}
 
static ge::graphStatus InferDataTypeForDVR(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
}
 
namespace ops {
class DVR : public OpDef {
  public:
    explicit DVR(const char *name) : OpDef(name) {
        this->Input("sigma")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("origin")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("points")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("tindex")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("phase_name").AttrType(REQUIRED).String();
        this->Output("pred_dist")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("gt_dist")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeForDVR).SetInferDataType(ge::InferDataTypeForDVR);
        this->AICore().SetTiling(optiling::TilingForDVR);
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend910b", aicore_config);
        this->AICore().AddConfig("ascend910_93", aicore_config);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
 
OP_ADD(DVR);
}