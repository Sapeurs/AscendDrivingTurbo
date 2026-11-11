/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "common/op_host/common.h"
#include "ge/utils.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "sparse_max_tiling.h"
using namespace ge;
using namespace matmul_tiling;
 
namespace {
constexpr float AVALIABLE_UB_RATIO = 0.8;
constexpr int32_t FLOAT_BYTE_SIZE = 4;
constexpr int32_t INT32_BYTE_SIZE = 4;
constexpr int32_t HALF_BYTE_SIZE = 2;
constexpr int32_t BYTE_ALIGN_SIZE = 32;
};
 
namespace optiling {
 
ge::graphStatus TilingForSparseMax(gert::TilingContext* context)
{
    SparseMaxTilingData tiling;
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto platformInfoptr = context->GetPlatformInfo();
    if (platformInfoptr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendplatformInfo = platform_ascendc::PlatformAscendC(platformInfoptr);
    
    uint64_t ubSize;
    ascendplatformInfo.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    ubSize *= AVALIABLE_UB_RATIO;
 
    auto aivNum = ascendplatformInfo.GetCoreNumAiv();
    auto aicNum = ascendplatformInfo.GetCoreNumAic();
    if (aivNum == 0 || aicNum == 0) {
        return ge::GRAPH_FAILED;
    }
    context->SetBlockDim(aivNum);
 
    auto inputFeaturePtr = context->GetInputTensor(0);
    auto indicesOffsetPtr = context->GetInputTensor(1);
    auto featureDataTypePtr = context->GetInputDesc(0);
    auto attrsPtr = context->GetAttrs();
    if (indicesOffsetPtr == nullptr || featureDataTypePtr == nullptr || inputFeaturePtr == nullptr || attrsPtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
 
    auto inputFeatureShape = inputFeaturePtr->GetStorageShape();
    auto indicesOffsetShape = indicesOffsetPtr->GetStorageShape();
 
    auto featureDataType = featureDataTypePtr->GetDataType();
    uint32_t byteSizePerElements = featureDataType == ge::DT_FLOAT16?  HALF_BYTE_SIZE : FLOAT_BYTE_SIZE;
    auto kernelSizePtr = attrsPtr->GetAttrPointer<gert::ContinuousVector>(0);
    auto kernelSizeData = reinterpret_cast<const int64_t*>(kernelSizePtr->GetData());
    uint32_t k0 = kernelSizeData[0];
    uint32_t k1 = kernelSizeData[1];
    uint32_t k2 = kernelSizeData[2];
    uint32_t kernelSize = k0 * k1 * k2;
    uint32_t inChannels = inputFeatureShape.GetDim(1);
 
    uint32_t inChannelsAligned = CeilAlign(inChannels, BYTE_ALIGN_SIZE / byteSizePerElements);
    uint32_t kernelSizeAligned = CeilAlign(kernelSize, BYTE_ALIGN_SIZE / byteSizePerElements);
 
    uint32_t outputTaskCount = indicesOffsetShape.GetDim(0) - 1;
    uint32_t outputCoreTaskCount = outputTaskCount / aivNum;
    uint32_t outputBigCoreCount = outputTaskCount % aivNum;
    // feature: outputSingleLoopTask*kernelSize*inChannels || sparse_value: outputSingleLoopTask*inChannels
    uint32_t feature_in_and_out = (kernelSizeAligned * inChannelsAligned + inChannelsAligned) * byteSizePerElements;
    // unique_indices_offset: outputSingleLoopTask+1 || former_sorted_indices: outputSingleLoopTask * kernelSize
    uint32_t indices = (kernelSizeAligned + 1) * INT32_BYTE_SIZE; // former_sorted_indices + unique_indices_offset
    uint32_t outputSingleLoopTask = ubSize / ((feature_in_and_out + indices)) ; 
    
    tiling.set_k0(k0);
    tiling.set_k1(k1);
    tiling.set_k2(k2);
    tiling.set_inChannels(inChannels);
    tiling.set_outputCoreTaskCount(outputCoreTaskCount);
    tiling.set_outputBigCoreCount(outputBigCoreCount);
    tiling.set_outputSingleLoopTask(outputSingleLoopTask);
    tiling.set_outputTaskCount(outputTaskCount);
    tiling.set_availableUBSize(ubSize);
    ADD_TILING_DATA(context, tiling);
 
    return ge::GRAPH_SUCCESS;
}
}
 
namespace ge {
static ge::graphStatus InferShapeForSparseMax(gert::InferShapeContext* context)
{
    auto featuresShape = context->GetInputShape(0);
    auto uniqueIndicesOffsetShape = context->GetInputShape(1);
    if (uniqueIndicesOffsetShape == nullptr || featuresShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* sparseValueShape = context->GetOutputShape(0);
    if (sparseValueShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    uint64_t totalCoreTask = uniqueIndicesOffsetShape->GetDim(0) - 1;
    auto featureNum = featuresShape->GetDim(1);
    *sparseValueShape = {totalCoreTask, featureNum};
    return GRAPH_SUCCESS;
}
 
static ge::graphStatus InferDtypeForSparseMax(gert::InferDataTypeContext* context)
{
    const ge::DataType feature_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, feature_dtype);
    return GRAPH_SUCCESS;
}
}
 
namespace ops {
class SparseMax : public OpDef {
public:
    explicit SparseMax(const char* name) : OpDef(name)
    {
        this->Input("features")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("unique_indices_offset")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("former_sorted_indices")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32, ge::DT_INT32})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("sparse_value")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT, ge::DT_FLOAT16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND, ge::FORMAT_ND});
 
        this->Attr("kernel_size").ListInt();
 
        this->SetInferShape(ge::InferShapeForSparseMax).SetInferDataType(ge::InferDtypeForSparseMax);
 
        this->AICore().SetTiling(optiling::TilingForSparseMax);
         this->AICore().AddConfig("ascend910b");
         this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
         this->AICore().AddConfig("ascend950");
#endif
     }
 };
 
 OP_ADD(SparseMax);
}