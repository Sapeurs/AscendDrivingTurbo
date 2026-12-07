#ifndef AD_DRIVING_VOXEL_ENCODE_ZYX_TILING_H_
#define AD_DRIVING_VOXEL_ENCODE_ZYX_TILING_H_
#include "register/tilingdata_base.h"
namespace optiling {
BEGIN_TILING_DATA_DEF(AdDrivingVoxelEncodeZyxTilingData)
TILING_DATA_FIELD_DEF(int32_t, totalRows);
TILING_DATA_FIELD_DEF(int32_t, rowsPerBlk);
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(AdDrivingVoxelEncodeZyx, AdDrivingVoxelEncodeZyxTilingData)
} // namespace optiling
#endif
