#ifndef AD_BATCH_NORM_ELEMT_BACKWARD_TILING_H
#define AD_BATCH_NORM_ELEMT_BACKWARD_TILING_H

#include "tiling/tiling_api.h"
#include "register/tilingdata_base.h"
#include "exe_graph/runtime/tiling_context.h"
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AdBatchNormElemtBackwardTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalElements)
TILING_DATA_FIELD_DEF(int64_t, channelNum)
TILING_DATA_FIELD_DEF(int64_t, hwNum)
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(int64_t, tileSize)
TILING_DATA_FIELD_DEF(uint8_t, inputDtype)
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(AdBatchNormElemtBackward, AdBatchNormElemtBackwardTilingData)

} // namespace optiling

#endif // AD_BATCH_NORM_ELEMT_BACKWARD_TILING_H
