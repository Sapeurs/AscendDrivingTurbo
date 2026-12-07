#ifndef AD_DRIVING_VOXEL_DECODE_ZYX_TILING_H_
#define AD_DRIVING_VOXEL_DECODE_ZYX_TILING_H_
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(AdDrivingVoxelDecodeZyxTilingData)
TILING_DATA_FIELD_DEF(int32_t, totalVoxels);
TILING_DATA_FIELD_DEF(int32_t, voxelsPerBlk);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(AdDrivingVoxelDecodeZyx, AdDrivingVoxelDecodeZyxTilingData)
} // namespace optiling
#endif
