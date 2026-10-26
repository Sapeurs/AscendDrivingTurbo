/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#ifndef ATTENTION_STEP2_TILING_H
#define ATTENTION_STEP2_TILING_H
#include "register/tilingdata_base.h"

// attention_step2 fwd/bwd TilingData（任务单元=边 m，整行 C 含全部 h 头，D2 裁决 B）
// ⛔ D1 裁决 fwd/bwd TilingData 各自独立：两个结构体同文件分立（fwd/bwd 字段可非对称调优）；
//    两个结构体收敛于单个 attention_step2_tiling.h 文件。
namespace optiling {
BEGIN_TILING_DATA_DEF(AttentionStep2TilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)  // 实际启用 AIV 核数 = min(coreNumAiv, DivCeil(M, avgTaskNum))
TILING_DATA_FIELD_DEF(uint64_t, totalTaskNum) // = M（任务=边）
TILING_DATA_FIELD_DEF(uint64_t, avgTaskNum)   // 每核均摊边数 = min(AlignUp8(DivCeil(M, coreNumAiv)), mChunk)
TILING_DATA_FIELD_DEF(uint64_t, tailTaskNum)  // 尾核余量 = M - (usedCoreNum-1)*avgTaskNum
TILING_DATA_FIELD_DEF(uint64_t, nQ)           // N_q（容量校验/预留；kernel 计算路径不消费——CUDA dead param 语义保留）
TILING_DATA_FIELD_DEF(uint64_t, mTotal)       // = M
TILING_DATA_FIELD_DEF(uint64_t, hDim)         // = C/h（host 整除断言后直传，核内零除法，风险源消除）
TILING_DATA_FIELD_DEF(uint64_t, hHead)        // = h
TILING_DATA_FIELD_DEF(uint64_t, cTotal)       // = C = h*hdim（校验冗余字段）
TILING_DATA_FIELD_DEF(uint64_t, mChunk)       // 核内每轮迭代处理的边数（UB 预算推得）
TILING_DATA_FIELD_DEF(uint64_t, cChunk)       // 行内 c 分块宽度（向量档 = min(C, 64)，hdim>64 归约/缩放 chunk 上限）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AttentionStep2, AttentionStep2TilingData)

BEGIN_TILING_DATA_DEF(AttentionStep2GradTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, totalTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, avgTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, tailTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, nQ)
TILING_DATA_FIELD_DEF(uint64_t, mTotal)
TILING_DATA_FIELD_DEF(uint64_t, hDim)
TILING_DATA_FIELD_DEF(uint64_t, hHead)
TILING_DATA_FIELD_DEF(uint64_t, cTotal)
TILING_DATA_FIELD_DEF(uint64_t, mChunk)
TILING_DATA_FIELD_DEF(uint64_t, cChunk)
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AttentionStep2Grad, AttentionStep2GradTilingData)
} // namespace optiling
#endif // ATTENTION_STEP2_TILING_H
