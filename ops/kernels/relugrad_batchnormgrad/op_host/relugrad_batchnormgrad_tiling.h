/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef RELUGRAD_BATCHNORMGRAD_TILING_H
#define RELUGRAD_BATCHNORMGRAD_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(RelugradBatchnormgradTilingData)
// 逻辑视图：[aDim, cDim, bDim]，bDim = prod(shape[2:])，m = aDim * bDim（每通道元素数）
TILING_DATA_FIELD_DEF(int64_t, aDim)          // N（或点云点数）
TILING_DATA_FIELD_DEF(int64_t, bDim)          // H*W（或 L），每行连续元素数
TILING_DATA_FIELD_DEF(int64_t, cDim)          // 通道数 C（dim 1）
TILING_DATA_FIELD_DEF(int64_t, totalM)        // 每通道元素数 m = aDim * bDim
TILING_DATA_FIELD_DEF(int64_t, splitCore)     // 每个通道被拆成的份数 S（1 表示无需跨核归约）
TILING_DATA_FIELD_DEF(int64_t, totalTasks)    // 总任务数 = cDim * S（0 表示 m == 0 的空用例）
TILING_DATA_FIELD_DEF(int64_t, tasksPerCore)  // 每核基础任务数
TILING_DATA_FIELD_DEF(int64_t, tasksTail)     // 前 tasksTail 个核各多 1 个任务
TILING_DATA_FIELD_DEF(int64_t, redPerCore)    // 跨核归约阶段每核基础通道数
TILING_DATA_FIELD_DEF(int64_t, redTail)       // 跨核归约阶段前 redTail 个核各多 1 个通道
// tileElems：单个 tile 可容纳的元素数（64 对齐，满足 Compare/Compares 的 256B 约束），
//            允许一个 tile 覆盖多行，不被 bDim（每行长度）截断。
TILING_DATA_FIELD_DEF(int64_t, tileElems)
// route：kernel 搬运/切分模板。1=行优先 2D 跨行 tile，2=按 a 行连续切核（点云/极小 bDim，
//        跨核归约），3=逐通道 UCache（4N/5N）
TILING_DATA_FIELD_DEF(int64_t, route)
// usedCores：实际下发的 block 数（route==2 时为全部 AIV 核，所有核必须参与 SyncAll）
TILING_DATA_FIELD_DEF(int64_t, usedCores)
// ---- route 3（UCache）----
TILING_DATA_FIELD_DEF(int64_t, cacheMode)     // 0=none, 1=缓存 dyhat(5N), 2=缓存 dyhat+xmu(4N)
TILING_DATA_FIELD_DEF(int64_t, cacheElems)    // cache 每通道元素数（= m + 64 对齐余量）
// ---- mask 落盘（pass2 不再读 y，7N->6.25N）----
TILING_DATA_FIELD_DEF(int64_t, maskMode)      // 0=关, 1=开（route 1）
TILING_DATA_FIELD_DEF(int64_t, maskSlotFloats)// 每个 tile 的 mask 槽位数（32B 对齐，float 计）
TILING_DATA_FIELD_DEF(int64_t, maskTiles)     // 每任务最大 tile 数
TILING_DATA_FIELD_DEF(int64_t, maskWsOffset)  // mask 区在用户 workspace 中的 float 偏移
TILING_DATA_FIELD_DEF(int64_t, wsPartFloats)  // workspace 中局部和区 float 数
TILING_DATA_FIELD_DEF(int64_t, userWsFloats)  // 用户 workspace 总 float 数（host/kernel 预算唯一来源）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AdDrivingRelugradBatchnormgrad, RelugradBatchnormgradTilingData)
} // namespace optiling
#endif // RELUGRAD_BATCHNORMGRAD_TILING_H
