/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * MaxFreespaceCal · SIMT S1：行并行行程扫描（独立头文件，默认不参与构建）
 * =====================================================================
 * 用途：把 K0 中"逐像素标量扫描"改为"每线程一行"，一行内的逻辑与原实现逐行等价，
 *       因此可直接用 check_mask --stage 2 做逐位验收。
 *
 * 特性（对应 docs/simt_s1_plan.md）：
 *   - 每线程处理一行（grid-stride），行内串行扫描，无原子 / 无前缀和 / 无跨线程竞争；
 *   - 每行把 run 写到自己独占的槽区 rowBase = row * rowRunCap，行内 run 按列有序，
 *     行间按 row 有序 => 与原扫描顺序逐位一致（平票取最早标签的规则不变）；
 *   - 每行实际 run 数写 rowCnt[row]，K1 按 rowCnt 顺序遍历即可，无需改动 union 逻辑。
 *
 * 接入方式（S1 第二步）：
 *   1) 打开宏：op_kernel 里 #define MFC_ENABLE_SIMT_K0 1（默认 0，不参与编译）；
 *   2) host 增加 rowRunCap = ceil(W/2)+2 与 threadNum = min(2048, round_up(H,32))；
 *   3) workspace 的 runRow/runStart/runEnd/parent 改成 [B][H][rowRunCap]，新增 rowCnt[B][H]；
 *   4) kernel 里用 Simt::VF_CALL<MfcK0RowSimt>(Simt::Dim3{threadNum,1,1}, ...) 调用；
 *   5) K1 的 selectMain 遍历改为 for row: for i < rowCnt[row]。
 */
#ifndef MFC_SIMT_K0_ROW_H
#define MFC_SIMT_K0_ROW_H

#if defined(MFC_ENABLE_SIMT_K0) && (MFC_ENABLE_SIMT_K0 == 1)

#include "kernel_operator.h"
#include "asc_simt.h"

namespace mfc_simt {
constexpr uint32_t MFC_SIMT_THREADS = 2048;

// 每线程一行：行内扫描 gt==fs 的行程，写入该行独占槽区
//   gt        : __gm__ int32_t*，样本基址已按 sampleBase 偏移
//   rowRunCap : 单行 run 上界 = ceil(W/2)+2（host 计算，与 kernel 一致）
//   rowCnt    : __gm__ int32_t*，长度 H，输出每行 run 数
__simt_vf__ __aicore__ LAUNCH_BOUND(MFC_SIMT_THREADS) inline void MfcK0RowSimt(
    __gm__ int32_t *gt, int32_t h, int32_t w, int32_t fs, int32_t rowRunCap,
    __gm__ int32_t *runStart, __gm__ int32_t *runEnd, __gm__ int32_t *rowCnt)
{
    const int32_t threadNum = static_cast<int32_t>(Simt::GetThreadNum());
    for (int32_t y = static_cast<int32_t>(Simt::GetThreadIdx()); y < h; y += threadNum) {
        const __gm__ int32_t *row = gt + static_cast<int64_t>(y) * w;
        __gm__ int32_t *pStart = runStart + static_cast<int64_t>(y) * rowRunCap;
        __gm__ int32_t *pEnd = runEnd + static_cast<int64_t>(y) * rowRunCap;
        int32_t n = 0;
        int32_t x = 0;
        while (x < w && n < rowRunCap) {
            while (x < w && row[x] != fs) {
                ++x;
            }
            if (x >= w) {
                break;
            }
            const int32_t s0 = x;
            while (x < w && row[x] == fs) {
                ++x;
            }
            pStart[n] = s0;
            pEnd[n] = x;
            ++n;
        }
        rowCnt[y] = n;
    }
}

// 可选：一线程一像素的 gt 拷贝（S4），用于替换逐行 DataCopy 的尾部标量
__simt_vf__ __aicore__ LAUNCH_BOUND(MFC_SIMT_THREADS) inline void MfcCopyGtSimt(
    __gm__ int32_t *src, __gm__ int32_t *dst, int64_t total)
{
    const int64_t stride = static_cast<int64_t>(Simt::GetThreadNum());
    for (int64_t i = static_cast<int64_t>(Simt::GetThreadIdx()); i < total; i += stride) {
        dst[i] = src[i];
    }
}
} // namespace mfc_simt

#endif // MFC_ENABLE_SIMT_K0
#endif // MFC_SIMT_K0_ROW_H
