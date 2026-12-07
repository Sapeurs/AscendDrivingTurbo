#include <algorithm>
#include "ad_driving_voxel_encode_zyx_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "tiling/tiling_api.h"
using namespace ge;
namespace optiling {
constexpr int32_t TILE_ROWS = 1024;
static ge::graphStatus TilingForAdDrivingVoxelEncodeZyx(gert::TilingContext *context)
{
    if (context == nullptr || context->GetInputShape(0) == nullptr || context->GetPlatformInfo() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    int32_t totalRows = context->GetInputShape(0)->GetStorageShape().GetDim(0);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    int32_t coreNum = ascendcPlatform.GetCoreNumAiv();
    int32_t totalTiles = (totalRows + TILE_ROWS - 1) / TILE_ROWS;
    int32_t usedBlkNum = std::max(1, std::min(coreNum, totalTiles));
    int32_t tilesPerBlk = (totalTiles + usedBlkNum - 1) / usedBlkNum;
    AdDrivingVoxelEncodeZyxTilingData tilingData;
    tilingData.set_totalRows(totalRows);
    tilingData.set_rowsPerBlk(tilesPerBlk * TILE_ROWS);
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
static ge::graphStatus InferShapeForAdDrivingVoxelEncodeZyx(gert::InferShapeContext *context)
{
    const gert::Shape *coorsShape = context->GetInputShape(0);
    gert::Shape *voxelIdxShape = context->GetOutputShape(0);
    if (coorsShape == nullptr || voxelIdxShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    voxelIdxShape->SetDim(0, coorsShape->GetDim(0));
    return GRAPH_SUCCESS;
}
static ge::graphStatus InferDataTypeForAdDrivingVoxelEncodeZyx(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(0, ge::DT_INT32);
    return GRAPH_SUCCESS;
}
} // namespace ge
namespace ops {
class AdDrivingVoxelEncodeZyx : public OpDef {
public:
    explicit AdDrivingVoxelEncodeZyx(const char *name) : OpDef(name)
    {
        this->Input("coors")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->Output("voxel_idx")
            .ParamType(REQUIRED)
            .DataType({ge::DT_INT32})
            .Format({ge::FORMAT_ND})
            .UnknownShapeFormat({ge::FORMAT_ND})
            .AutoContiguous();
        this->SetInferShape(ge::InferShapeForAdDrivingVoxelEncodeZyx)
            .SetInferDataType(ge::InferDataTypeForAdDrivingVoxelEncodeZyx);
        this->AICore().SetTiling(optiling::TilingForAdDrivingVoxelEncodeZyx);
        this->AICore().AddConfig("ascend910b");
        this->AICore().AddConfig("ascend910_93");
#if __DRIVING_HOST_AICORE__ == 310
        this->AICore().AddConfig("ascend950");
#endif
    }
};
OP_ADD(AdDrivingVoxelEncodeZyx);
} // namespace ops
