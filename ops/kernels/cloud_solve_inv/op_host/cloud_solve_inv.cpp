/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include <algorithm>
#include <cstdint>

#include <graph/types.h>
#include <log/log.h>
#include <register/op_def.h>

#include "cloud_solve_inv_tiling.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace {
constexpr uint32_t BLOCK_DIM = 32;
constexpr uint32_t MIN_MATRIX_DIMS = 2;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t UB_RESERVED_BYTES = 16 * 1024;
constexpr uint32_t FLOAT_SIZE = 4;
constexpr uint32_t ALIGN_MASK = 31U;
constexpr uint32_t MIN_BUFFER_BYTES = 32;
constexpr uint32_t MATRIX_SIZE_3X3 = 3;
constexpr uint32_t SIMT_UB_RESERVED_BYTES = 40 * 1024;
} // namespace

namespace optiling {
static ge::graphStatus TilingForCloudSolveInv(gert::TilingContext *context) {
    CHECK_NULLPTR(context);
    auto inputTensor = context->GetInputTensor(0);
    if (inputTensor == nullptr) {
        AD_DRIVING_LOGE("CloudSolveInv tiling: input tensor is nullptr.");
        return ge::GRAPH_FAILED;
    }

    ge::DataType dtype = inputTensor->GetDataType();
    uint32_t elemBytes = (dtype == ge::DT_FLOAT16) ? 2 : 4;

    auto storageShape = inputTensor->GetStorageShape();
    uint32_t dimNum = storageShape.GetDimNum();

    uint32_t batchSize = 1;
    uint32_t matrixN = 0;
    if (dimNum < MIN_MATRIX_DIMS) {
        AD_DRIVING_LOGE("CloudSolveInv tiling: input dim must be >= 2, got %u.", dimNum);
        return ge::GRAPH_FAILED;
    }
    matrixN = static_cast<uint32_t>(storageShape.GetDim(dimNum - 1));
    if (matrixN != static_cast<uint32_t>(storageShape.GetDim(dimNum - MIN_MATRIX_DIMS))) {
        AD_DRIVING_LOGE("CloudSolveInv tiling: last two dims must be equal, got [%ld, %ld].",
            storageShape.GetDim(dimNum - MIN_MATRIX_DIMS), storageShape.GetDim(dimNum - 1));
        return ge::GRAPH_FAILED;
    }
    for (uint32_t i = 0; i < dimNum - MIN_MATRIX_DIMS; ++i) {
        batchSize *= static_cast<uint32_t>(storageShape.GetDim(i));
    }

    CHECK_NULLPTR(context->GetPlatformInfo());
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    uint32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    if (coreNum == 0) {
        AD_DRIVING_LOGE("CloudSolveInv tiling: get core num of AIV failed.");
        return ge::GRAPH_FAILED;
    }

    uint32_t alignElems = BLOCK_DIM / elemBytes;
    uint32_t alignedN = AlignUp(matrixN, alignElems);

    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    uint32_t availableUB = static_cast<uint32_t>(ubSize) > UB_RESERVED_BYTES ?
                               static_cast<uint32_t>(ubSize) - UB_RESERVED_BYTES :
                               MIN_BUFFER_BYTES;
    // Ascend950: the Gauss path runs on SIMT threads whose DCache shares the UB space;
    // reserve 40KB to avoid UB overrun (L3 SIMT tiling requirement).
    // The Ascend950 Gauss path runs on SIMT threads whose DCache shares the UB space;
    // reserve 40KB to avoid UB overrun (L3 SIMT tiling requirement). Reserving it
    // unconditionally keeps the tiling conservative on other platforms (no functional impact).
    if (availableUB > SIMT_UB_RESERVED_BYTES) {
        availableUB -= SIMT_UB_RESERVED_BYTES;
    }

    uint32_t usedCoreNum = std::min(coreNum, batchSize);
    if (usedCoreNum == 0) {
        AD_DRIVING_LOGE("CloudSolveInv tiling: empty input tensor is not supported.");
        return ge::GRAPH_FAILED;
    }

    uint32_t coreDataNum = batchSize / usedCoreNum;
    uint32_t coreRemain = batchSize % usedCoreNum;

    uint32_t floatBytes = (matrixN * matrixN * FLOAT_SIZE + ALIGN_MASK) & ~ALIGN_MASK;
    if (floatBytes == 0) {
        floatBytes = MIN_BUFFER_BYTES;
    }

    uint32_t perMatBytes = 0;
    uint32_t strideNVal = 0;
    if (matrixN <= MATRIX_SIZE_3X3) {
        strideNVal = AlignUp(matrixN * matrixN, alignElems);
        uint32_t ioBytes = (strideNVal * elemBytes + ALIGN_MASK) & ~ALIGN_MASK;
        if (ioBytes == 0) {
            ioBytes = MIN_BUFFER_BYTES;
        }
        perMatBytes = ioBytes * BUFFER_NUM + floatBytes * BUFFER_NUM;
    } else {
        strideNVal = AlignUp(matrixN, alignElems);
        uint32_t ioBytes = (matrixN * strideNVal * elemBytes + ALIGN_MASK) & ~ALIGN_MASK;
        if (ioBytes == 0) {
            ioBytes = MIN_BUFFER_BYTES;
        }
        perMatBytes = ioBytes * BUFFER_NUM * 2;
        if (elemBytes != FLOAT_SIZE) {
            uint32_t calcBytes = (matrixN * strideNVal * FLOAT_SIZE + ALIGN_MASK) & ~ALIGN_MASK;
            if (calcBytes == 0) {
                calcBytes = MIN_BUFFER_BYTES;
            }
            perMatBytes += calcBytes * 2;
        }
    }

    uint32_t maxBatchByUB = perMatBytes > 0 ? availableUB / perMatBytes : 1;
    uint32_t maxBatchThisCore = coreDataNum + (coreRemain > 0 ? 1 : 0);
    uint32_t singleLoopTask = std::min(maxBatchByUB, maxBatchThisCore);
    singleLoopTask = std::max(singleLoopTask, 1u);

    SolveInvTilingData tiling;
    tiling.set_batchSize(batchSize);
    tiling.set_matrixN(matrixN);
    tiling.set_coreDataNum(coreDataNum);
    tiling.set_coreDataNumLast(coreRemain);
    tiling.set_padN(alignedN);
    tiling.set_singleLoopTask(singleLoopTask);
    tiling.set_strideN(strideNVal);
    tiling.set_dataType((dtype == ge::DT_FLOAT16) ? 1 : 0);
    ADD_TILING_DATA(context, tiling);
    AD_DRIVING_LOGI("CloudSolveInv tiling: batchSize=%u, matrixN=%u, coreDataNum=%u, coreDataNumLast=%u, "
                    "singleLoopTask=%u, strideN=%u, dataType=%u.",
        batchSize, matrixN, coreDataNum, coreRemain, singleLoopTask, strideNVal, tiling.get_dataType());

    context->SetBlockDim(usedCoreNum);
    context->SetTilingKey(0);

    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    CHECK_NULLPTR(currentWorkspace);
    currentWorkspace[0] = sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling

namespace ops {
static ge::graphStatus InferShapeForCloudSolveInv(gert::InferShapeContext *context) {
    CHECK_NULLPTR(context);
    auto inputShape = context->GetInputShape(0);
    if (inputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto outputShape = context->GetOutputShape(0);
    if (outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    *outputShape = *inputShape;
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForCloudSolveInv(gert::InferDataTypeContext *context) {
    CHECK_NULLPTR(context);
    const auto inputDtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, inputDtype);
    return ge::GRAPH_SUCCESS;
}
} // namespace ops

namespace ops {
class CloudSolveInv : public OpDef {
  public:
    explicit CloudSolveInv(const char *name) : OpDef(name) {
        this->Input("x")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();

        this->Output("y")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});

        OpAICoreConfig aicoreConfig;
        aicoreConfig.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true)
            .NeedCheckSupportFlag(false)
            .PrecisionReduceFlag(true)
            .ExtendCfgInfo("aclnnSupport.value", "support_aclnn")
            .ExtendCfgInfo("opFile.value", "cloud_solve_inv");

        this->AICore().SetTiling(optiling::TilingForCloudSolveInv);
        this->AICore().AddConfig("ascend910b", aicoreConfig);
        this->AICore().AddConfig("ascend910_93", aicoreConfig);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicoreConfig);
#endif
    }
};

IMPL_OP_INFERSHAPE(CloudSolveInv).InferShape(InferShapeForCloudSolveInv).InferDataType(InferDataTypeForCloudSolveInv);

OP_ADD(CloudSolveInv);
} // namespace ops
