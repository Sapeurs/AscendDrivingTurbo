/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * attention_step2_with_rel_pos_value_v2 fwd/bwd TilingData（单文件双结构体，v1 先例）。
 * 任务单元 = q（整 query 全 h 头）；fwd/bwd 字段同构、mChunk 独立按各自
 * UB 预算推导（两结构体可非对称调优，v1 tiling.h 先例注释）。
 * ⛔ TilingData 无字面 n_max 字段：n_max 仅在 host TilingFunc 内消费
 * （mChunk 上界 min(AlignUp8(n_max), 预算推得上限)），不进 TilingData——承载面 =
 * mChunk（核内 chunk 粒度上限已含 n_max 约束）+ offsets 段表（device 张量逐段真实长度），
 * 本注释即为实现侧字面契约的显式对齐留痕。
 */
#ifndef ATTENTION_STEP2_WITH_REL_POS_VALUE_V2_TILING_H
#define ATTENTION_STEP2_WITH_REL_POS_VALUE_V2_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(AttentionStep2WithRelPosValueV2TilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)  // 实际启用 AIV 核数 = min(coreNumAiv, DivCeil(N, avgTaskNum))
TILING_DATA_FIELD_DEF(uint64_t, totalTaskNum) // = N（任务 = query，D2）
TILING_DATA_FIELD_DEF(uint64_t, avgTaskNum)   // 每核均摊任务数 = DivCeil(N, usedCoreNum)（opt1-C1 全核均摊；
                                              // 基线 AlignUp8 抬升小 N 压塌核数已废）
TILING_DATA_FIELD_DEF(uint64_t, tailTaskNum)  // 尾核余量 = N - (usedCoreNum-1)*avgTaskNum
TILING_DATA_FIELD_DEF(uint64_t, mTotal)       // = M（全 m 总数）
TILING_DATA_FIELD_DEF(uint64_t, hHead)        // = h
TILING_DATA_FIELD_DEF(uint64_t, hDim)         // = hdim（host 已拦 ∈{16,32}，核内零分支，D4）
TILING_DATA_FIELD_DEF(uint64_t, cTotal)       // = C = h*hdim（校验冗余字段）
TILING_DATA_FIELD_DEF(uint64_t, tableL)       // = L（容量校验/预留）
TILING_DATA_FIELD_DEF(uint64_t, mChunk)       // 核内段内每轮 chunk 的 m 数 = min(AlignUp8(n_max), UB 预算推得上限)
TILING_DATA_FIELD_DEF(uint64_t, tblResident)  // opt1-C2'：常驻反交错表模式（1=每核 ctor 整表反交错进 UB，
                                              // per-m tsum 走 2 条稠密 V Add；0=基线流式路径。host 决策：
                                              // L≥1 且整表+暂存适配 UB 且 M>2L；两路径值域 bitwise 一致）
TILING_DATA_FIELD_DEF(uint64_t, tblShare)     // opt3-E1：workspace 共享反交错表模式（1=行分区构建写 workspace
                                              // + 单轮软屏障 arrive/poll + 全表 MTE2 回装，ctor S 质量 6C·L 均摊
                                              // /usedCore；0=每核本地整表构建（opt1-C2' 原路径）。host 决策：
                                              // tblResident 且 usedCoreNum≥2 且 L·C≥384（屏障固定开销 > ctor
                                              // 收益的小 L·C 域不走）。三路径产出的 tDeint 逐位一致，纯性能开关）
TILING_DATA_FIELD_DEF(uint64_t, syncTag)      // opt3-E1：本轮 barrier 单调 tag（host g_tagSeq 每次调用递增；
                                              // workspace 脏页只可能携带旧 tag < 本轮 tag → 轮询无假通过，
                                              // fps 同款；0x7FFF0000 界内安全，越界重置由 host 兜底）
TILING_DATA_FIELD_DEF(uint64_t, syncOffset)   // opt3-E1：workspace 用户区内 sync 槽区字节偏移（= 反交错表区
                                              // 尾 L*3C*4B；槽 32B/核，tag int32 落槽首；kernel 收到的 workspace
                                              // 实参 = 用户区基址（fps host L118 wrapper 实证），从 0 起编址）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AttentionStep2WithRelPosValueV2, AttentionStep2WithRelPosValueV2TilingData)

BEGIN_TILING_DATA_DEF(AttentionStep2WithRelPosValueV2GradTilingData)
TILING_DATA_FIELD_DEF(uint64_t, usedCoreNum)
TILING_DATA_FIELD_DEF(uint64_t, totalTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, avgTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, tailTaskNum)
TILING_DATA_FIELD_DEF(uint64_t, mTotal)
TILING_DATA_FIELD_DEF(uint64_t, hHead)
TILING_DATA_FIELD_DEF(uint64_t, hDim)
TILING_DATA_FIELD_DEF(uint64_t, cTotal)
TILING_DATA_FIELD_DEF(uint64_t, tableL)
TILING_DATA_FIELD_DEF(uint64_t, mChunk) // bwd 独立预算（含 gAttn 攒批槽 mChunk*h*4 流式面）
TILING_DATA_FIELD_DEF(uint64_t, tblResident) // opt2-D1：常驻反交错表模式（镜像 fwd opt1-C2' 语义；host 决策
                                             // L≥1 ∧ M>2L ∧ 整表+暂存适配 UB；per-m tsum = 2 条稠密 V Add，
                                             // (t0+t1)+t2 序与基线标量提取位等价 → grad_attn 位确定档不受影响）
TILING_DATA_FIELD_DEF(uint64_t, tblShare)    // opt3-E1：workspace 共享反交错表模式（镜像 fwd 同名语义；host 决策
                                             // tblResident ∧ usedCoreNum≥2 ∧ L·C≥384；C1g 单核域 n≤8 自动排除，
                                             // 守卫散射序不受本字段影响）
TILING_DATA_FIELD_DEF(uint64_t, syncTag)     // opt3-E1：本轮 barrier 单调 tag（镜像 fwd；grad host 独立 g_tagSeq）
TILING_DATA_FIELD_DEF(uint64_t, syncOffset)  // opt3-E1：workspace 用户区内 sync 槽区字节偏移（镜像 fwd）
END_TILING_DATA_DEF

REGISTER_TILING_DATA_CLASS(AttentionStep2WithRelPosValueV2Grad, AttentionStep2WithRelPosValueV2GradTilingData)
} // namespace optiling
#endif // ATTENTION_STEP2_WITH_REL_POS_VALUE_V2_TILING_H
