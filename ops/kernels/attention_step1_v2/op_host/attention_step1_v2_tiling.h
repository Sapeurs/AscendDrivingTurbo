/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step1_v2 fwd/bwd TilingData（Tiling 策略节字段表；全核均匀分配）。
 * 命名先例：farthest_point_sampling_tiling.h / bev_pool_v3_tiling.h（同仓先例）。
 * ⛔ D1 裁决 fwd/bwd 成对独立算子：两个结构体同文件分立（attention_step2_tiling.h 先例），
 *   REGISTER_TILING_DATA_CLASS 各自注册（AttentionStep1V2 / AttentionStep1V2Grad）。
 */
#ifndef ATTENTION_STEP1_V2_TILING_H
#define ATTENTION_STEP1_V2_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AttentionStep1V2TilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)   // 实际启用 AIV 核数 = min(coreNumAiv, totalTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, totalTaskNum)  // = N_q * h（任务 = (q_idx, h_idx) 展平，D2 裁决 B）
TILING_DATA_FIELD_DEF(uint64_t, avgTaskNum)    // 均摊任务数 = totalTaskNum / usedCoreNum
TILING_DATA_FIELD_DEF(uint64_t, tailTaskNum)   // 尾差核数 = totalTaskNum % usedCoreNum（前 tail 核各 +1）
TILING_DATA_FIELD_DEF(uint64_t, nQ)            // N_q（语义锚 = len(index0_offsets) - 1）
TILING_DATA_FIELD_DEF(uint64_t, mTotal)        // = M（attn 行数，校验冗余字段）
TILING_DATA_FIELD_DEF(uint64_t, headNum)       // = h（任务反解 q_idx = task_id / headNum）
TILING_DATA_FIELD_DEF(uint64_t, headDim)       // = hdim（16/32，TilingKey 分发冗余字段）
TILING_DATA_FIELD_DEF(uint64_t, nMax)          // n_max（上限断言冗余字段，≤1024）
TILING_DATA_FIELD_DEF(uint64_t, chunkSize)     // 段内 m 分块（8 对齐；UB 预算公式见 op_host）
TILING_DATA_FIELD_DEF(uint64_t, cDim)          // C = h * hdim（k/grad_k flatten 步长）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AttentionStep1V2, AttentionStep1V2TilingData)

BEGIN_TILING_DATA_DEF(AttentionStep1V2GradTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, totalTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, avgTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, tailTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, nQ)
TILING_DATA_FIELD_DEF(uint64_t, mTotal)
TILING_DATA_FIELD_DEF(uint64_t, headNum)
TILING_DATA_FIELD_DEF(uint64_t, headDim)
TILING_DATA_FIELD_DEF(uint64_t, nMax)
TILING_DATA_FIELD_DEF(uint64_t, chunkSize)
TILING_DATA_FIELD_DEF(uint64_t, cDim)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AttentionStep1V2Grad, AttentionStep1V2GradTilingData)
} // namespace optiling
#endif // ATTENTION_STEP1_V2_TILING_H
