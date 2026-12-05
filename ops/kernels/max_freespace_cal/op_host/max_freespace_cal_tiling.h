/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef MAX_FREESPACE_CAL_TILING_H
#define MAX_FREESPACE_CAL_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(MaxFreespaceCalTilingData)
TILING_DATA_FIELD_DEF(uint32_t, batch)            // B
TILING_DATA_FIELD_DEF(uint32_t, height)           // H
TILING_DATA_FIELD_DEF(uint32_t, width)            // W
TILING_DATA_FIELD_DEF(uint32_t, totalElems)       // B*H*W
TILING_DATA_FIELD_DEF(uint32_t, alignElems)       // 32B 对齐元素数（int32）
TILING_DATA_FIELD_DEF(uint32_t, usedCoreNum)      // SetBlockDim
TILING_DATA_FIELD_DEF(uint32_t, coreDataNum)      // K2 行块并行时每核元素数（预留）
TILING_DATA_FIELD_DEF(uint32_t, dilateSize)       // 膨胀核边长 k
TILING_DATA_FIELD_DEF(uint32_t, fillMode)         // 0=全图填洞 1=bbox 填洞
TILING_DATA_FIELD_DEF(uint32_t, stage)            // 1=占位 2=CCL 3=填洞 4=完整
TILING_DATA_FIELD_DEF(uint32_t, dumpMode)         // 0=正常 2=输出 comp 3=输出 maskfs 4=输出 maskdil
// ---- 里程碑 M2 (K0/K1) 需要的 workspace 布局（字节偏移，均已 512B 对齐）----
TILING_DATA_FIELD_DEF(uint32_t, runsCap)          // 每样本 run 容量 = H*ceil(W/2)+2
TILING_DATA_FIELD_DEF(uint32_t, offMaskfs)        // float32 [B*H*W]
TILING_DATA_FIELD_DEF(uint32_t, offMaskdil)       // float32 [B*H*W]
TILING_DATA_FIELD_DEF(uint32_t, offRunRow)        // int32   [B*runsCap]
TILING_DATA_FIELD_DEF(uint32_t, offRunStart)      // int32   [B*runsCap]
TILING_DATA_FIELD_DEF(uint32_t, offRunEnd)        // int32   [B*runsCap]
TILING_DATA_FIELD_DEF(uint32_t, offParent)        // int32   [B*runsCap]
TILING_DATA_FIELD_DEF(uint32_t, offCount)         // int32   [B*runsCap]
TILING_DATA_FIELD_DEF(uint32_t, offMeta)          // int32   [B*(8+bands*6)]  main,hasFs,rejected,y0,y1,x0,x1,pad + band meta
TILING_DATA_FIELD_DEF(uint32_t, workspaceBytes)   // 用户 workspace 总字节
// ---- 行带并行（band split）：BlockDim = B*bands，每带处理 rowsPerBand 行 ----
TILING_DATA_FIELD_DEF(uint32_t, bands)            // 每样本行带数（1 = 关闭，退回单核整样本）
TILING_DATA_FIELD_DEF(uint32_t, rowsPerBand)      // 每带行数上限
TILING_DATA_FIELD_DEF(uint32_t, bandRunCap)       // 每带 run 容量 = rowsPerBand*ceil(W/2)+2
// ---- SIMT S1（行并行 + 每行固定槽）----
TILING_DATA_FIELD_DEF(uint32_t, rowRunCap)        // 单行 run 容量 = ceil(W/2)+2
TILING_DATA_FIELD_DEF(uint32_t, threadNum)        // SIMT 线程数 = min(2048, round_up(H,32))
TILING_DATA_FIELD_DEF(uint32_t, offRowCnt)        // int32 [B*H] 每行 run 数
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AdDrivingMaxFreespaceCal, MaxFreespaceCalTilingData)
} // namespace optiling
#endif
