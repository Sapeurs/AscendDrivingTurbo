#include <algorithm>
#include "ad_driving_voxel_decode_zyx_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
using namespace ge;
namespace optiling {
constexpr int32_t TILE_NUM = 1024;
static ge::graphStatus TilingForAdDrivingVoxelDecodeZyx(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int32_t totalVoxels = context->GetInputShape(0)->GetStorageShape().GetDim(0);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    int32_t totalTiles = (totalVoxels + TILE_NUM - 1) / TILE_NUM;
    int32_t usedBlkNum = std::max(1, std::min(coreNum, totalTiles));
    int32_t tilesPerBlk = (totalTiles + usedBlkNum - 1) / usedBlkNum;
    AdDrivingVoxelDecodeZyxTilingData tilingData;
    tilingData.set_totalVoxels(totalVoxels);
    tilingData.set_voxelsPerBlk(tilesPerBlk * TILE_NUM);
    context->SetBlockDim(usedBlkNum);
    size_t *currentWorkspace = context->GetWorkspaceSizes(1);
    if (currentWorkspace == nullptr) {
        return ge::GRAPH_FAILED;
    }
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();
    if (context->GetRawTilingData() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    tilingData.SaveToBuffer(context->GetRawTilingData()->GetData(), context->GetRawTilingData()->GetCapacity());
    context->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
namespace ge {
static ge::graphStatus InferShapeForAdDrivingVoxelDecodeZyx(gert::InferShapeContext *context)
{
    const gert::Shape *voxelIdxShape = context->GetInputShape(0);
    gert::Shape *coorsShape = context->GetOutputShape(0);
    if (voxelIdxShape == nullptr || coorsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    coorsShape->SetDim(0, 3);
    coorsShape->SetDim(1, voxelIdxShape->GetDim(0));
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeForAdDrivingVoxelDecodeZyx(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
} // namespace ge
namespace ops {
class AdDrivingVoxelDecodeZyx : public OpDef {
public:
    explicit AdDrivingVoxelDecodeZyx(const char *name) : OpDef(name)
    {
        this->Input("voxel_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("coors")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->SetInferShape(ge::InferShapeForAdDrivingVoxelDecodeZyx)
            .SetInferDataType(ge::InferDataTypeForAdDrivingVoxelDecodeZyx);
        this->AICore().SetTiling(optiling::TilingForAdDrivingVoxelDecodeZyx);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(AdDrivingVoxelDecodeZyx);
} // namespace ops
