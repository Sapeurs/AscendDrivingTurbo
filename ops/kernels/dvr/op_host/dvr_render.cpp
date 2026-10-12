/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
 
#include "dvr_render_tiling.h"
#include "common/op_host/common.h"
 
namespace optiling {
static constexpr int32_t RAY_BATCH_SIZE = 128;
static constexpr int32_t MAX_D = 1446;
 
// Workspace layout constants (must match kernel)
static constexpr int32_t CUM_PER_STEP = 8;
static constexpr int32_t TRAJ_STRIDE = MAX_D * CUM_PER_STEP;
static constexpr int32_t PER_LANE_FLOATS = TRAJ_STRIDE + MAX_D;
static constexpr int32_t PER_LANE_ALIGNED = ((PER_LANE_FLOATS + 7) / 8) * 8;
static constexpr int32_t PER_CORE_TRAJ_FLOATS = RAY_BATCH_SIZE * PER_LANE_ALIGNED;
static constexpr int32_t PER_CORE_ALIGNED_FLOATS =
    ((PER_CORE_TRAJ_FLOATS * sizeof(float) + 31) / 32) * 32 / sizeof(float);
static constexpr int32_t FINAL_STATE_FLOATS = RAY_BATCH_SIZE * 7;
static constexpr int32_t PER_CORE_TOTAL_FLOATS = PER_CORE_ALIGNED_FLOATS + FINAL_STATE_FLOATS;
 
static ge::graphStatus TilingForDVRRender(gert::TilingContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
 
    const gert::StorageShape *sigmaShape = context->GetInputShape(0);
    const gert::StorageShape *pointsShape = context->GetInputShape(2);
    auto platformInfoPtr = context->GetPlatformInfo();
    if ((sigmaShape == nullptr) || (pointsShape == nullptr) || (platformInfoPtr == nullptr) ||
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
 
    DVRRenderTilingData tilingData;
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
static ge::graphStatus InferShapeForDVRRender(gert::InferShapeContext *context) {
    const gert::Shape *sigmaShape = context->GetInputShape(0);
    const gert::Shape *pointsShape = context->GetInputShape(2);
    gert::Shape *predDistShape = context->GetOutputShape(0);
    gert::Shape *gtDistShape = context->GetOutputShape(1);
    gert::Shape *pathBufShape = context->GetOutputShape(2);
    if ((sigmaShape == nullptr) || (pointsShape == nullptr) ||
        (predDistShape == nullptr) || (gtDistShape == nullptr) || (pathBufShape == nullptr)) {
        return ge::GRAPH_FAILED;
    }
    if (pointsShape->GetDimNum() != 3 || sigmaShape->GetDimNum() != 5) {
        return ge::GRAPH_FAILED;
    }
    int64_t N = pointsShape->GetDim(0);
    int64_t M = pointsShape->GetDim(1);
    predDistShape->SetDimNum(2);
    predDistShape->SetDim(0, N);
    predDistShape->SetDim(1, M);
    gtDistShape->SetDimNum(2);
    gtDistShape->SetDim(0, N);
    gtDistShape->SetDim(1, M);
 
    // path_buf: per-batch × per-core total floats (1D)
    constexpr int32_t BATCH = 128;
    constexpr int32_t MAXD = 1446;
    constexpr int32_t CUM = 8;
    constexpr int32_t STRIDE = MAXD * CUM;
    constexpr int32_t LANE_F = STRIDE + MAXD;
    constexpr int32_t LANE_A = ((LANE_F + 7) / 8) * 8;
    constexpr int32_t TRAJ_F = BATCH * LANE_A;
    constexpr int32_t ALIGNED_F = ((TRAJ_F * 4 + 31) / 32) * 32 / 4;
    constexpr int32_t TOTAL_F = ALIGNED_F + BATCH * 7;
    int64_t R = N * M;
    int64_t numBatches = (R + BATCH - 1) / BATCH;
    pathBufShape->SetDimNum(1);
    pathBufShape->SetDim(0, numBatches * TOTAL_F);
    return ge::GRAPH_SUCCESS;
}
 
static ge::graphStatus InferDataTypeForDVRRender(gert::InferDataTypeContext *context) {
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_FLOAT);
    context->SetOutputDataType(2, ge::DT_FLOAT);
    return ge::GRAPH_SUCCESS;
}
}
 
namespace ops {
class DVRRender : public OpDef {
  public:
    explicit DVRRender(const char *name) : OpDef(name) {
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
        this->Output("path_buf")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->SetInferShape(ge::InferShapeForDVRRender).SetInferDataType(ge::InferDataTypeForDVRRender);
        this->AICore().SetTiling(optiling::TilingForDVRRender);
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
 
OP_ADD(DVRRender);
}