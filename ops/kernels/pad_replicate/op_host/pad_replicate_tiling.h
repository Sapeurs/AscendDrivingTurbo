/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2024. All rights reserved.
 *
 * PadReplicate 算子 Tiling 数据结构
 *
 * 功能说明：
 *   - 对输入张量进行四周复制填充（replicate mode），支持非对称填充
 *   - 输入输出格式：NC1HWC0（C0=8，通道数需为8的倍数）
 *   - 支持前向 PadReplicate 和反向 PadReplicateBackward
 *
 * Tiling 策略：
 *   - 策略0（hcnt模式）：UB空间充足时，一次性批量处理多行，提升数据复用率
 *   - 策略1（blockW模式）：UB空间不足时，逐行分块处理，减少单次UB占用
 *   - 策略选择由 GetTilingKey() 根据 UB 可用空间和 WOut 计算得出
 */
#ifndef PAD_REPLICATE_TILING_H
#define PAD_REPLICATE_TILING_H
#include "register/tilingdata_base.h"

namespace optiling {

BEGIN_TILING_DATA_DEF(PadTilingData)
    // 输入形状信息（N=batch, C1=通道组数, H/W=高宽）
    TILING_DATA_FIELD_DEF(uint32_t, N);
    TILING_DATA_FIELD_DEF(uint32_t, C1);
    TILING_DATA_FIELD_DEF(uint32_t, H);
    TILING_DATA_FIELD_DEF(uint32_t, W);

    // 填充参数（左右上下四个方向的填充像素数）
    TILING_DATA_FIELD_DEF(uint32_t, padHLeft);   // 顶部填充行数
    TILING_DATA_FIELD_DEF(uint32_t, padHRight);  // 底部填充行数
    TILING_DATA_FIELD_DEF(uint32_t, padWLeft);   // 左侧填充列数
    TILING_DATA_FIELD_DEF(uint32_t, padWRight);  // 右侧填充列数

    // 输出形状信息
    TILING_DATA_FIELD_DEF(uint32_t, HOut);       // HOut = H + padHLeft + padHRight
    TILING_DATA_FIELD_DEF(uint32_t, WOut);       // WOut = W + padWLeft + padWRight

    // 核调度参数（按 N*C1*HOut 行切分到多核并行）
    TILING_DATA_FIELD_DEF(uint32_t, blockNum);   // 实际使用的核数
    TILING_DATA_FIELD_DEF(uint32_t, rowPerCore); // 每核处理的平均行数
    TILING_DATA_FIELD_DEF(uint32_t, tailRow);    // 最后一核的尾行数（可能小于rowPerCore）

    // 策略1专用参数（blockW模式，用于UB空间不足时）
    TILING_DATA_FIELD_DEF(uint32_t, blockW);     // 每次处理的宽度块大小
    TILING_DATA_FIELD_DEF(uint32_t, wSplitNum);  // 宽度方向的分块数
    TILING_DATA_FIELD_DEF(uint32_t, tailW);      // 最后一块的宽度

    // 常量参数
    TILING_DATA_FIELD_DEF(uint32_t, c0);         // 固定值8，NC1HWC0格式的最小通道维度

    // 策略0专用参数（hcnt模式，用于UB空间充足时）
    TILING_DATA_FIELD_DEF(uint32_t, hcnt);       // 每次批量处理的行数，范围1-16
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(PadReplicate, PadTilingData)
REGISTER_TILING_DATA_CLASS(PadReplicateBackward, PadTilingData)

}  // namespace optiling
#endif  // PAD_REPLICATE_TILING_H
