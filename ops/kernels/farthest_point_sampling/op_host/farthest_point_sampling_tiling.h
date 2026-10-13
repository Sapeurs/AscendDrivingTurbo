/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef FARTHEST_POINT_SAMPLING_TILING_H
#define FARTHEST_POINT_SAMPLING_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(FarthestPointSamplingTilingData)
TILING_DATA_FIELD_DEF(uint64_t, cloudNum)     // 云数 b（offset 元素个数）
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)  // 实际启用 AIV 核数（legacy=min(b, aivCoreNum)；split=cloudNum×coresPerCloud）
TILING_DATA_FIELD_DEF(uint64_t, pointNum)     // 点数 n（xyzT 转置布局 (3, n) 的列数，坐标分量寻址用）
TILING_DATA_FIELD_DEF(uint64_t, coresPerCloud) // 云内点维分核数 P（1=legacy 路径；>=2=split 路径）
TILING_DATA_FIELD_DEF(uint64_t, candOffset)    // workspace 候选槽字节偏移（AlignUp32(sysWorkspace)）
TILING_DATA_FIELD_DEF(uint64_t, shiftAmt)      // estShift=floor(log2(coresPerCloud))：kernel ceil 估商移位基准（P 任意值，免除法 fixup）
TILING_DATA_FIELD_DEF(uint64_t, tagBase)       // split tag 基值（host 静态序号×(m+2)，跨调用严格递增，免清零）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(FarthestPointSampling, FarthestPointSamplingTilingData)
} // namespace optiling
#endif // FARTHEST_POINT_SAMPLING_TILING_H
