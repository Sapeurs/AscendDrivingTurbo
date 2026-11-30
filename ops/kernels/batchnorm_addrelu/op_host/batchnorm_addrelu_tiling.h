/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingBatchnormAddrelu（BatchNorm 训练态 + Add + ReLU）融合算子 TilingData。
 *
 * 数据视图：[aDim, cDim, bDim]，bDim = prod(shape[2:]) = H*W，
 *           (n, c, b) 的 GM 偏移 = (n * cDim + c) * bDim + b。
 * 每通道元素数 m = aDim * bDim。
 *
 * 多核策略：按通道连续切分（每核 cp 个通道），通道之间完全独立，
 *           因此统计阶段不需要 workspace、不需要跨核归约、不需要 SyncAll。
 */
#ifndef BATCHNORM_ADDRELU_TILING_H
#define BATCHNORM_ADDRELU_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(BatchnormAddreluTilingData)
TILING_DATA_FIELD_DEF(int64_t, aDim)         // N
TILING_DATA_FIELD_DEF(int64_t, bDim)         // H*W（每行连续元素数）
TILING_DATA_FIELD_DEF(int64_t, cDim)         // 通道数 C（dim 1）
TILING_DATA_FIELD_DEF(int64_t, totalM)       // 每通道元素数 m = aDim * bDim
TILING_DATA_FIELD_DEF(int64_t, cpBase)       // 每核基础通道数 C / usedCores
TILING_DATA_FIELD_DEF(int64_t, cpTail)       // 前 cpTail 个核各多 1 个通道
TILING_DATA_FIELD_DEF(int64_t, usedCores)    // 实际使用核数 = min(coreNum, C)
TILING_DATA_FIELD_DEF(int64_t, hwTile)       // 单 tile 的 HW 方向有效长度
TILING_DATA_FIELD_DEF(int64_t, alignedCols)  // hwTile 向上对齐到 8 float（32B）
TILING_DATA_FIELD_DEF(int64_t, hwLoop)       // ceil(bDim / hwTile)
TILING_DATA_FIELD_DEF(int64_t, cg)           // 通道分组大小（每核 cp 个通道再按 cg 分组，放大 DMA burst）
TILING_DATA_FIELD_DEF(float, eps)            // BatchNorm eps（默认 1e-5）
TILING_DATA_FIELD_DEF(float, momentum)       // running 统计量 momentum（默认 0.1）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AdDrivingBatchnormAddrelu, BatchnormAddreluTilingData)
} // namespace optiling
#endif // BATCHNORM_ADDRELU_TILING_H
