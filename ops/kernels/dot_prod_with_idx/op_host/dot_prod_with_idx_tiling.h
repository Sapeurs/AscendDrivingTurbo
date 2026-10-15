/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef DOT_PROD_WITH_IDX_TILING_H
#define DOT_PROD_WITH_IDX_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
// 任务空间（TilingData 结构 fwd/bwd 共享，各 op 语义独立）：
//   fwd: [T10 opt3 C4] T = M（task = m，单任务处理单 m 全 h 头；v2 为 M*3h，v1 为 (m*3+j)*h+hIdx）
//   bwd: [T10 opt3 C4] T = M（task = m，单任务处理单 m 全 h 头；v2 为 M*h，v1 为 M*3h）
// maxMSeg: 单核 m 段上界（kernel idxBuf/relBuf 定容；v3 task=m 除数 1；v2 fwd 除数 3h / bwd 除数 h）；
// idxChunkM: 索引分块载入块长（UB 预算静态校验产物，超限多趟 DataCopyPad，不静默截断）
BEGIN_TILING_DATA_DEF(DotProdWithIdxTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)   // 实际启用核数 min(T, coreNum)
TILING_DATA_FIELD_DEF(uint64_t, totalTaskNum)  // fwd/bwd(C4): M
TILING_DATA_FIELD_DEF(uint64_t, avgTaskNum)    // T / usedCoreNum
TILING_DATA_FIELD_DEF(uint64_t, tailTaskNum)   // T % usedCoreNum（前 tail 核各 +1 任务）
TILING_DATA_FIELD_DEF(uint64_t, maxMSeg)       // 单核 m 段上界 = min(M, DivCeil(avgTaskNum+1, 1)+1)
TILING_DATA_FIELD_DEF(uint64_t, idxChunkM)     // 索引分块载入块长（UB 预算内）
TILING_DATA_FIELD_DEF(uint64_t, n)             // N（q/grad_q 容量校验）
TILING_DATA_FIELD_DEF(uint64_t, m)
TILING_DATA_FIELD_DEF(uint64_t, h)
TILING_DATA_FIELD_DEF(uint64_t, hdim)
TILING_DATA_FIELD_DEF(uint64_t, l)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(DotProdWithIdx, DotProdWithIdxTilingData)
REGISTER_TILING_DATA_CLASS(DotProdWithIdxGrad, DotProdWithIdxTilingData)
} // namespace optiling
#endif // DOT_PROD_WITH_IDX_TILING_H
