/*
 * Copyright 2026 Huawei Technologies Co., Ltd.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include "ad_driving_dynamic_scatter_zyx_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"

using namespace ge;
using namespace std;
using namespace AscendC;

namespace optiling {
constexpr uint32_t BYTE_BLOCK = 32;
constexpr uint32_t BYTE_REPEAT = 256;
constexpr uint32_t SIZE_OF_B8 = 1;
constexpr uint32_t SIZE_OF_B16 = 2;
constexpr uint32_t SIZE_OF_B32 = 4;
constexpr uint32_t BIT_OF_B8 = 8;
constexpr uint32_t DIM_INDEX0 = 0;
constexpr uint32_t DIM_INDEX1 = 1;
constexpr uint32_t TILING_KEY_COE = 100;
constexpr uint32_t RESERVED_UB_SIZE = 16 * 1024;
constexpr uint32_t MAX_ROWS_PER_CHUNK = 512;
static std::map<std::string, uint32_t> REDUCE_TYPE_MAP = {{"sum", 0}, {"mean", 1}, {"max", 2}};

void AdDrivingDynamicScatterZyxTiling::CalUsedCoreNum() {
    voxelNumPerCore = (totalVoxelNum + coreNum - 1) / coreNum;
    usedCoreNum = (totalVoxelNum + voxelNumPerCore - 1) / voxelNumPerCore;
    voxelNumLastCore = totalVoxelNum - (voxelNumPerCore * (usedCoreNum - 1));
    voxelFeatsNumPerCore = voxelNumPerCore * featsDim;
    voxelFeatsNumLastCore = voxelNumLastCore * featsDim;
}

ge::graphStatus AdDrivingDynamicScatterZyxTiling::CalTilingAligned() {
    alignedNum = BYTE_BLOCK / SIZE_OF_B32;
    featsDimAligned = (featsDim + alignedNum - 1) / alignedNum * alignedNum;
    blockLen = featsDimAligned / alignedNum;
    if (featsDimAligned == 0) {
        return ge::GRAPH_FAILED;
    }
    if (featsDim == featsDimAligned) {
        isFeatsAligned = true;
    } else {
        blockLenPad = featsDim * SIZE_OF_B32;
    }
    return ge::GRAPH_SUCCESS;
}

void AdDrivingDynamicScatterZyxTiling::CalMaskTiling() {
    maskDim = (featsDim + BIT_OF_B8 - 1) / BIT_OF_B8;
    // One 32-byte mask block per 64 features: whole repeats are compared / selected.
    maskDimAligned = (featsDim + 63) / 64 * BYTE_BLOCK;
    maskDimAlignedB16 = maskDimAligned / 2;
    maskNum = maskDim * totalPointNum;
    blockLenMask = maskDim * SIZE_OF_B8;
    uint32_t elePerRepeat = BYTE_REPEAT / SIZE_OF_B32;
    repeatTimes = (featsDim + elePerRepeat) / elePerRepeat;
}

// Points per chunk: every chunk holds two feature rows (accumulator + gathered row) and two index words
// per point, plus two mask rows per point for "max". The chunk must fit in UB.
void AdDrivingDynamicScatterZyxTiling::CalChunkTiling(const std::string &reduceType) {
    uint64_t availableUbSize = ubSizePlatForm - RESERVED_UB_SIZE;
    uint64_t bytesPerRow = 2 * ((featsDimAligned + 63) / 64 * 64) * SIZE_OF_B32 + 2 * SIZE_OF_B32;
    if (reduceType == "max") {
        bytesPerRow += 2 * maskDimAligned;
    }
    uint64_t rows = availableUbSize / bytesPerRow;
    rows = std::max<uint64_t>(1, std::min<uint64_t>(rows, MAX_ROWS_PER_CHUNK));
    rowsPerChunk = static_cast<uint32_t>(rows);
}

ge::graphStatus AdDrivingDynamicScatterZyxTiling::Init() {
    if (tilingContext == nullptr || tilingContext->GetInputShape(0) == nullptr ||
        tilingContext->GetOutputShape(0) == nullptr || tilingContext->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto pointFeatsShape = tilingContext->GetInputShape(0)->GetStorageShape();
    totalPointNum = pointFeatsShape.GetDim(DIM_INDEX0);
    featsDim = pointFeatsShape.GetDim(DIM_INDEX1);
    auto voxelFeatsShape = tilingContext->GetOutputShape(0)->GetStorageShape();
    totalVoxelNum = voxelFeatsShape.GetDim(DIM_INDEX0);
    pointFeatsNum = totalPointNum * featsDim;

    auto platformInfo = tilingContext->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    coreNum = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    if (coreNum == 0) {
        return ge::GRAPH_FAILED;
    }
    CalUsedCoreNum();

    auto attrs = tilingContext->GetAttrs();
    if (attrs == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const char *reduceTypePtr = attrs->GetAttrPointer<char>(DIM_INDEX0);
    if (reduceTypePtr == nullptr) {
        return ge::GRAPH_FAILED;
    }
    std::string reduceType(reduceTypePtr);
    if (reduceType != "sum" && reduceType != "mean" && reduceType != "max") {
        return ge::GRAPH_PARAM_INVALID;
    }
    tilingContext->SetTilingKey(TILING_KEY_COE + REDUCE_TYPE_MAP[reduceType]);

    ge::graphStatus flag = CalTilingAligned();
    if (flag == ge::GRAPH_FAILED) {
        // division by zero
        return ge::GRAPH_FAILED;
    }
    CalMaskTiling();
    CalChunkTiling(reduceType);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdDrivingDynamicScatterZyxTiling::RunKernelTiling() {
    tilingData.set_totalPointNum(totalPointNum);
    tilingData.set_totalVoxelNum(totalVoxelNum);
    tilingData.set_featsDim(featsDim);
    tilingData.set_pointFeatsNum(pointFeatsNum);
    tilingData.set_voxelNumPerCore(voxelNumPerCore);
    tilingData.set_voxelNumLastCore(voxelNumLastCore);
    tilingData.set_voxelFeatsNumPerCore(voxelFeatsNumPerCore);
    tilingData.set_voxelFeatsNumLastCore(voxelFeatsNumLastCore);
    tilingData.set_alignedNum(alignedNum);
    tilingData.set_featsDimAligned(featsDimAligned);
    tilingData.set_availablePointNum(availablePointNum);
    tilingData.set_maskNum(maskNum);
    tilingData.set_maskDim(maskDim);
    tilingData.set_maskDimAligned(maskDimAligned);
    tilingData.set_blockLen(blockLen);
    tilingData.set_blockLenPad(blockLenPad);
    tilingData.set_blockLenMask(blockLenMask);
    tilingData.set_repeatTimes(repeatTimes);
    tilingData.set_maskDimAlignedB16(maskDimAlignedB16);
    tilingData.set_isFeatsAligned(isFeatsAligned);
    tilingData.set_rowsPerChunk(rowsPerChunk);
    tilingData.set_usedCoreNum(usedCoreNum);
    tilingContext->SetBlockDim(usedCoreNum);

    if (tilingContext == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(tilingContext->GetPlatformInfo());
    uint32_t sysWorkspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    size_t *currentWorkspace = tilingContext->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = sysWorkspaceSize;

    if (tilingContext->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(
        tilingContext->GetRawTilingData()->GetData(), tilingContext->GetRawTilingData()->GetCapacity());
    tilingContext->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForAdDrivingDynamicScatterZyx(gert::TilingContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    AdDrivingDynamicScatterZyxTiling tilingObject(context);
    if (tilingObject.Init() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    return tilingObject.RunKernelTiling();
}
} // namespace optiling

namespace ge {
constexpr uint32_t BIT_OF_B8 = 8;

static ge::graphStatus InferShapeForAdDrivingDynamicScatterZyx(gert::InferShapeContext *context) {
    const gert::Shape *featShape = context->GetInputShape(0);
    if (featShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape *prefixSumShape = context->GetInputShape(1);
    if (prefixSumShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *voxelFeatsShape = context->GetOutputShape(0);
    if (voxelFeatsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape *compareMaskShape = context->GetOutputShape(1);
    if (compareMaskShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    auto featsDim = featShape->GetDim(1);
    auto maskDim = (featsDim + BIT_OF_B8 - 1) / BIT_OF_B8;
    // One 32-byte mask block per 64 features, see CalMaskTiling.
    auto maskStride = (featsDim + 63) / 64 * 32;

    voxelFeatsShape->SetDim(0, prefixSumShape->GetDim(0));
    voxelFeatsShape->SetDim(1, featsDim);
    compareMaskShape->SetDim(0, featShape->GetDim(0));
    compareMaskShape->SetDim(1, maskStride);

    return GRAPH_SUCCESS;
}

static ge::graphStatus InferDataTypeForAdDrivingDynamicScatterZyx(gert::InferDataTypeContext *context) {
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    context->SetOutputDataType(0, ge::DT_FLOAT);
    context->SetOutputDataType(1, ge::DT_UINT8);
    return GRAPH_SUCCESS;
}
} // namespace ge

namespace ops {
class AdDrivingDynamicScatterZyx : public OpDef {
  public:
    explicit AdDrivingDynamicScatterZyx(const char *name) : OpDef(name) {
        this->Input("feats")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("prefix_sum_point_per_voxel")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Input("argsort_coor")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("voxel_feats")
            .ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Output("compare_mask")
            .ParamType(REQUIRED)
            .DataType({ge::DT_UINT8})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND});
        this->Attr("reduce_type").AttrType(REQUIRED).String("max");
        this->SetInferShape(ge::InferShapeForAdDrivingDynamicScatterZyx).SetInferDataType(ge::InferDataTypeForAdDrivingDynamicScatterZyx);
        this->AICore().SetTiling(optiling::TilingForAdDrivingDynamicScatterZyx);
        OpAICoreConfig aicore_config;
        aicore_config.DynamicCompileStaticFlag(true)
            .DynamicFormatFlag(true)
            .DynamicRankSupportFlag(true)
            .DynamicShapeSupportFlag(true);
        this->AICore().AddConfig("ascend910b", aicore_config);
        this->AICore().AddConfig("ascend910_93", aicore_config);
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950", aicore_config);
#endif
    }
};

OP_ADD(AdDrivingDynamicScatterZyx);
} // namespace ops
