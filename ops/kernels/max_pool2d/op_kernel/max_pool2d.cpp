/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool2d.cpp
 * \brief MaxPool2d 算子 kernel 实现（迁移自 ad-driving/max_pool2d，arch22 目录拍平）。
 * 文件名与入口函数名必须是算子名的工具侧 snake 名 optype_snake("MaxPool2d")="max_pool2d"
 * （数字前不插下划线），ascendc_impl_build.py 按 <snake>.cpp 发现 kernel 并生成同名 .py 适配器。
 *
 * 语义：
 *   - 输入 x: (N, C, H, W)  fp32，行主序连续
 *   - 属性: kh, kw, sh(stride_h), sw(stride_w)（运行期传入），padding = 0
 *   - 输出 y: (N, C, (H-kh)/sh+1, (W-kw)/sw+1) fp32
 *   - y[n][c][i][j] = max(x[n][c][i*sh .. i*sh+kh-1][j*sw .. j*sw+kw-1])
 *   - 注意：sh/sw 是 pooling 的滑窗步长，与 DataCopyPad 的 srcStride/dstStride 无关，
 *          二者只是数值上都描述「间隔」，语义完全无关，命名/注释已刻意区分。
 *
 * ==== 算法：先横向、后纵向（横向结果按输入行复用）====
 * 记 H_r[j] = max_{s=0..kw-1} x[r][j*sw + s]（第 r 输入行、第 j 输出列的横向 kw 窗 max），则
 *   y[i][j] = max_{k=0..kh-1} H_{i*sh + k}[j]
 * 关键：H_r 只依赖输入行 r，会被多个相邻输出行复用。
 *
 * 同步：不手写 PipeBarrier<PIPE_ALL>，改用 TQue 双缓冲，由框架自动插入
 * 最小依赖（MTE2->V / V->MTE3），让 MTE2 与 V 真正流水重叠。
 *
 * ==== 横向取数两条通路 ====
 * A) sw == 1（性能关键路径，等同历史实现）
 *    每输入行搬 kw 份「连续整块」副本：raw[s] = x[r][s .. s+outW)，故 raw[s][j] = x[r][j+s]。
 *    blockCount=1，dst 天然 32B 对齐，每行只需 kw 次 MTE2。
 *
 * B) sw > 1（strided 采样路径）
 *    第 j 个输出列需要 x[r][j*sw + s]，即「以 sw 为间隔」取数。UB 矢量操作数要求 32B 对齐，
 *    因此无法在 UB 内对稠密行做间隔采样。这里改用 MTE2 直接产生「稀疏 UB 布局」：
 *    每次搬入一个 tap（固定 s），blockCount=outW、blockLen=sizeof(T)、srcStride=(sw-1)*sizeof(T)。
 *    dav-c220 上 blockLen 非 32B 对齐时，每个数据块在 UB 侧被补齐到 32B（Compact 模式仅
 *    950 支持），于是第 j 个输出元素恰好落在 UB 的 j*32B 处 —— 稀疏但 32B 对齐。
 *    随后所有 Max 都在该稀疏布局上逐元素进行，输出时再用 UB->GM 的 DataCopyPad
 *    （blockLen=sizeof(T)、srcStride=0，每块占 1 个 dataBlock）把 j*32B 处的值连续写回 GM。
 *
 * UB 布局（每行 rowElems_ 个元素）：
 *   sw == 1 : rowElems_ = align(outW, 8)          inQue_ : 2 x kw 行
 *   sw >  1 : rowElems_ = outW * 8（32B/元素）     inQue_ : 2 x 1 行（逐 tap 搬入）
 *   ringBuf_: kh 行 —— H_r 环形缓冲，slot = (行号 % kh)
 *   outQue_ : 2 行  —— 输出行（双缓冲）
 *
 * 环形缓冲正确性：输出行 i 需要 slot (i*sh .. i*sh+kh-1)%kh，恰好覆盖全部 kh 个 slot 各一次；
 * 累加结果写回 slot (i*sh)%kh，而该 slot 要到输入行 i*sh+kh 才被覆盖，此时已不再被任何输出行需要。
 *
 * 迁移说明：原工程的 ASCENDC_TPL 模板参数机制（D_T_X 按 dtype 分发）随单 dtype
 * 去模板化移除，入口直接实例化 float；tiling 获取由 REGISTER_TILING_DEFAULT/
 * GET_TILING_DATA_WITH_STRUCT 改为本仓标准的 GET_TILING_DATA。
 *
 * A5（ascend950/DAV_3510，arch35 构建通道）迁移：L1 基础适配 + 性能分档，本文件被
 * USE_ARCH35 构建直接复用（无 op_kernel/arch35 子目录时回落顶层，见 kernels/CMakeLists.txt）。
 * tiling 的 UB 预算走 GetCoreMemSize 动态查询，A5 上自动按 248KB/AIV 生效；
 * 性能分档（__CCE_AICORE__ == 310）：队列深度 2→4 + 深预取流水（preload=IN-1）+
 * UB 行距 32B→64B，用 248KB 换 MTE2/V/MTE3 更深重叠；A3 分支逐指令等价于已验证实现。
 *
 * ★ A5 上 sw>1 稀疏路径禁止放行（python 白名单 (7,7,1,1) 即 sw=1 快路径，不受影响），
 *   双重风险（ascendc-api-best-practices api-datacopy.md 实测证据）：
 *   ① DAV_3510 上 2D DataCopyPad 带 stride（srcStride>0，即 CopyInTap 形态）时
 *      blockCount 存在 ~29-32 行隐式上限，超限静默丢弃为零（无报错）——本路径
 *      blockCount=outW（tiling 域校验上限 4095），远超该隐式上限；
 *   ② 「blockLen 非 32B 对齐时 UB 侧逐块补齐到 32B」布局行为在 A5 未实测
 *      （Compact 模式仅 950 支持，若默认语义不同则稀疏布局整体失效，含 EmitRow 腿）。
 *   未来在 A5 放行 sw>1 的适配方向：tiling 钳制 strided 单批 ≤28 块 + CopyInTap
 *   分批搬运，或改用 NDDMA（DAV_3510 原生多维 stride/pad 搬运）重设计，均需真机验证。
 * 评估与验证计划详见同目录 analysis_max_pool2d.md。
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace NsMaxPool2d {

using namespace AscendC;

constexpr int64_t ELEMS_PER_BLOCK = 8;   // 32B / sizeof(float)（sw>1 稀疏块语义，两平台一致）
// A5（DAV_3510）性能分档：UB 248KB/AIV 换更深流水（4 深度）+ 64B 行距（api-datacopy.md
// DAV_3510 实测：UB 行 pitch 为 64B 倍数时 MTE2 效率更高）。A3 保持已验证的 2 深度 +
// 32B 行距，行为逐位不变。注意：本组常量与 op_host/max_pool2d.cpp 的同名常量
// （__DRIVING_HOST_AICORE__ == 310 分档）必须保持一致——host 用它算 rowFactor/ubNeed，
// kernel 用它做 TQue 模板深度与 UB 行布局。
#if defined(__CCE_AICORE__) && __CCE_AICORE__ == 310
constexpr int64_t IN_QUEUE_DEPTH = 4;    // 输入 4 深流水（预取 3 行）
constexpr int64_t OUT_QUEUE_DEPTH = 4;   // 输出 4 深流水
constexpr int64_t UB_ALIGN_ELEMS = 16;   // 64B / sizeof(float)
#else
constexpr int64_t IN_QUEUE_DEPTH = 2;    // 输入双缓冲
constexpr int64_t OUT_QUEUE_DEPTH = 2;   // 输出双缓冲
constexpr int64_t UB_ALIGN_ELEMS = 8;    // 32B / sizeof(float)
#endif
constexpr int64_t SPARSE_STEP = ELEMS_PER_BLOCK;  // sw>1：每个输出元素独占一个 32B block

template <typename T>
class MaxPool2d {
public:
    __aicore__ inline MaxPool2d() {}
    __aicore__ inline ~MaxPool2d() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const MaxPool2dTilingData* tilingData, TPipe* pipe);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInRow(int64_t plane, int64_t inRow);
    __aicore__ inline void CopyInTap(int64_t plane, int64_t inRow, int64_t tap);
    __aicore__ inline void ComputeHRow(int64_t inRow);
    __aicore__ inline void ComputeHTap(int64_t inRow, int64_t tap);
    __aicore__ inline void EmitRow(int64_t plane, int64_t oh);

private:
    TPipe* pipe_ = nullptr;
    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;

    TQue<TPosition::VECIN, IN_QUEUE_DEPTH> inQue_;
    TQue<TPosition::VECOUT, OUT_QUEUE_DEPTH> outQue_;
    TBuf<TPosition::VECCALC> ringBuf_;

    int64_t planes_ = 0;
    int64_t inH_ = 0;
    int64_t inW_ = 0;
    int64_t outH_ = 0;
    int64_t outW_ = 0;
    int64_t kernelH_ = 0;         // kh
    int64_t kernelW_ = 0;         // kw
    int64_t strideH_ = 1;         // sh（pooling 纵向步长）
    int64_t strideW_ = 1;         // sw（pooling 横向步长）
    int64_t rowElems_ = 0;        // UB 内每行元素数（sw>1 时含稀疏填充）
    bool stridedW_ = false;       // sw > 1 时走稀疏布局通路
    int64_t startRow_ = 0;
    int64_t endRow_ = 0;
};

template <typename T>
__aicore__ inline void MaxPool2d<T>::Init(
    GM_ADDR x, GM_ADDR y, const MaxPool2dTilingData* tilingData, TPipe* pipe)
{
    pipe_ = pipe;
    planes_ = tilingData->planes;
    inH_ = tilingData->inHeight;
    inW_ = tilingData->inWidth;
    outH_ = tilingData->outHeight;
    outW_ = tilingData->outWidth;
    kernelH_ = tilingData->kernelH;
    kernelW_ = tilingData->kernelW;
    strideH_ = tilingData->strideH;
    strideW_ = tilingData->strideW;

    stridedW_ = (strideW_ > 1);
    if (stridedW_) {
        rowElems_ = outW_ * SPARSE_STEP;   // outW*32B：每输出元素独占一个 32B block
    } else {
        rowElems_ = (outW_ + UB_ALIGN_ELEMS - 1) / UB_ALIGN_ELEMS * UB_ALIGN_ELEMS;
    }

    const int64_t totalRows = planes_ * outH_;
    const int64_t blockIdx = AscendC::GetBlockIdx();
    startRow_ = blockIdx * tilingData->taskPerCore;
    endRow_ = startRow_ + tilingData->taskPerCore;
    if (startRow_ > totalRows) {
        startRow_ = totalRows;
    }
    if (endRow_ > totalRows) {
        endRow_ = totalRows;
    }

    xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x));
    yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y));

    // sw==1 时一个 queue entry 承载 kw 份连续副本；sw>1 时一个 entry 只承载 1 个 tap
    const int64_t inEntryElems = stridedW_ ? rowElems_ : (kernelW_ * rowElems_);
    pipe_->InitBuffer(inQue_, IN_QUEUE_DEPTH, static_cast<uint32_t>(inEntryElems * sizeof(T)));
    pipe_->InitBuffer(outQue_, OUT_QUEUE_DEPTH, static_cast<uint32_t>(rowElems_ * sizeof(T)));
    pipe_->InitBuffer(ringBuf_, static_cast<uint32_t>(kernelH_ * rowElems_ * sizeof(T)));
}

/*!
 * \brief sw==1 快路径：搬入输入行 inRow 的 kw 个「连续」列偏移副本（offset 0..kw-1）
 *
 * 第 s 份的第 j 个元素 = x[inRow][j + s]，即输出列 j 对应窗口内第 s 列。
 * blockCount=1 的连续搬运，与历史实现完全一致，dst 天然 32B 对齐。
 */
template <typename T>
__aicore__ inline void MaxPool2d<T>::CopyInRow(int64_t plane, int64_t inRow)
{
    AscendC::LocalTensor<T> raw = inQue_.template AllocTensor<T>();

    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = 1;
    copyParams.blockLen = static_cast<uint32_t>(outW_ * sizeof(T));
    copyParams.srcStride = 0;   // DataCopyPad 参数（与 pooling stride 无关）
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};

    const int64_t base = (plane * inH_ + inRow) * inW_;
    for (int64_t s = 0; s < kernelW_; ++s) {
        AscendC::DataCopyPad(raw[s * rowElems_], xGm_[base + s], copyParams, padParams);
    }
    inQue_.EnQue(raw);
}

/*!
 * \brief sw>1 稀疏路径：搬入输入行 inRow 的第 tap 个采样点
 *
 * outW 个 block，每个 block 只取 1 个元素 x[inRow][j*sw + tap]。
 * srcStride = (sw-1)*sizeof(T) 是 DataCopyPad 的「源块间隔」（字节），用来实现
 * pooling 的横向步长 sw —— 它属于搬运寻址参数，与 pooling stride 的语义无关。
 * 由于 blockLen=sizeof(T) 非 32B 对齐，dav-c220 会把每个 block 在 UB 侧补齐到 32B，
 * 因此第 j 个元素落在 UB 偏移 j*32B 处（稀疏但 32B 对齐）。
 */
template <typename T>
__aicore__ inline void MaxPool2d<T>::CopyInTap(int64_t plane, int64_t inRow, int64_t tap)
{
    AscendC::LocalTensor<T> raw = inQue_.template AllocTensor<T>();

    AscendC::DataCopyExtParams copyParams;
    copyParams.blockCount = static_cast<uint16_t>(outW_);
    copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
    copyParams.srcStride = static_cast<uint32_t>((strideW_ - 1) * sizeof(T));
    copyParams.dstStride = 0;
    copyParams.rsv = 0;
    AscendC::DataCopyPadExtParams<T> padParams{false, 0, 0, static_cast<T>(0)};

    const int64_t base = (plane * inH_ + inRow) * inW_ + tap;
    AscendC::DataCopyPad(raw, xGm_[base], copyParams, padParams);
    inQue_.EnQue(raw);
}

/*!
 * \brief 计算输入行 inRow 的横向 kw 窗 max，写入环形缓冲 slot (inRow % kh)（sw==1 路径）
 *
 * 全程 V 管道、单一累加器，指令天然保序，因此不需要任何 PipeBarrier。
 */
template <typename T>
__aicore__ inline void MaxPool2d<T>::ComputeHRow(int64_t inRow)
{
    AscendC::LocalTensor<T> raw = inQue_.template DeQue<T>();
    AscendC::LocalTensor<T> ring = ringBuf_.Get<T>();
    const int64_t ob = (inRow % kernelH_) * rowElems_;
    const int32_t cnt = static_cast<int32_t>(outW_);

    AscendC::Max(ring[ob], raw[0], raw[0], cnt);
    for (int64_t s = 1; s < kernelW_; ++s) {
        AscendC::Max(ring[ob], ring[ob], raw[s * rowElems_], cnt);
    }
    inQue_.FreeTensor(raw);
}

/*!
 * \brief sw>1：把第 tap 个采样点的稀疏块累加进环形缓冲 slot (inRow % kh)
 *
 * 累加在全稀疏布局上进行（含填充位，填充位随输出一起被丢弃）。
 */
template <typename T>
__aicore__ inline void MaxPool2d<T>::ComputeHTap(int64_t inRow, int64_t tap)
{
    AscendC::LocalTensor<T> raw = inQue_.template DeQue<T>();
    AscendC::LocalTensor<T> ring = ringBuf_.Get<T>();
    const int64_t ob = (inRow % kernelH_) * rowElems_;
    const int32_t cnt = static_cast<int32_t>(rowElems_);

    if (tap == 0) {
        AscendC::Max(ring[ob], raw, raw, cnt);
    } else {
        AscendC::Max(ring[ob], ring[ob], raw, cnt);
    }
    inQue_.FreeTensor(raw);
}

/*!
 * \brief 输出行 oh：对环形缓冲的 kh 个 slot 取 max 并搬出
 *
 * 输出行 oh 的窗口是输入行 [oh*sh, oh*sh + kh - 1]，对应 slot 取模 kh。
 * 结果直接写入 outQue_ 的缓冲（双缓冲），不覆盖环形缓冲，避免与 MTE3 的 WAR 竞争。
 *
 * sw==1：一次连续 DataCopyPad。
 * sw>1 ：稀疏结果按 UB 块间隔=1 dataBlock(32B) 写回 GM，dst 连续，得到稠密输出行。
 */
template <typename T>
__aicore__ inline void MaxPool2d<T>::EmitRow(int64_t plane, int64_t oh)
{
    AscendC::LocalTensor<T> ring = ringBuf_.Get<T>();
    AscendC::LocalTensor<T> out = outQue_.template AllocTensor<T>();
    const int32_t cnt = static_cast<int32_t>(stridedW_ ? rowElems_ : outW_);

    const int64_t r0 = oh * strideH_;
    const int64_t slot0 = r0 % kernelH_;
    AscendC::Max(out, ring[slot0 * rowElems_], ring[slot0 * rowElems_], cnt);
    for (int64_t k = 1; k < kernelH_; ++k) {
        const int64_t slot = (r0 + k) % kernelH_;
        AscendC::Max(out, out, ring[slot * rowElems_], cnt);
    }
    outQue_.EnQue(out);

    AscendC::LocalTensor<T> got = outQue_.template DeQue<T>();
    AscendC::DataCopyExtParams copyParams;
    copyParams.rsv = 0;
    if (stridedW_) {
        copyParams.blockCount = static_cast<uint16_t>(outW_);
        copyParams.blockLen = static_cast<uint32_t>(sizeof(T));
        copyParams.srcStride = 0;   // UB 侧每块占 1 个 dataBlock(32B)
        copyParams.dstStride = 0;   // GM 侧连续写入 -> 稠密输出行
    } else {
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint32_t>(outW_ * sizeof(T));
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
    }
    AscendC::DataCopyPad(yGm_[(plane * outH_ + oh) * outW_], got, copyParams);
    outQue_.FreeTensor(got);
}

/*!
 * \brief 主流程：按 plane 分段，段内以「输入行」为步长的软件流水
 *
 * 输出行 i 的窗口是输入行 [i*sh, i*sh + kh - 1]；段内顺序计算输入行 r，
 * 当 r 恰好等于某输出行窗口的最后一行时（r - (kh-1) 能被 sh 整除）即刻产出该输出行，
 * 此时环形缓冲里恰好是最近的 kh 行（即该窗口），不会与后续计算产生 WAR 冲突。
 */
template <typename T>
__aicore__ inline void MaxPool2d<T>::Process()
{
    const int64_t kSpan = kernelH_ - 1;
    int64_t rowCur = startRow_;
    while (rowCur < endRow_) {
        const int64_t plane = rowCur / outH_;
        const int64_t planeAbs = plane * outH_;
        const int64_t ohStart = rowCur - planeAbs;
        const int64_t planeEndAbs = planeAbs + outH_;
        const int64_t segEndAbs = (planeEndAbs < endRow_) ? planeEndAbs : endRow_;
        const int64_t ohEnd = segEndAbs - planeAbs;

        const int64_t rStart = ohStart * strideH_;
        const int64_t rLast = (ohEnd - 1) * strideH_ + kSpan;
        const int64_t nIn = rLast - rStart + 1;

        if (!stridedW_) {
            // 快路径：MTE2 深预取流水——先预取 IN_QUEUE_DEPTH-1 行，此后每轮先发起
            // 第 t+preload 行的搬入再计算第 t 行，使 MTE2 恒领先 V 计算多行以隐藏延迟。
            // A3（IN_QUEUE_DEPTH=2，preload=1）：与历史实现逐指令等价（预取 1 行）。
            const int64_t preload = IN_QUEUE_DEPTH - 1;
            for (int64_t k = 0; k < preload && k < nIn; ++k) {
                CopyInRow(plane, rStart + k);
            }
            for (int64_t t = 0; t < nIn; ++t) {
                if (t + preload < nIn) {
                    CopyInRow(plane, rStart + t + preload);
                }
                const int64_t r = rStart + t;
                ComputeHRow(r);
                const int64_t cand = r - kSpan;
                if (cand >= 0 && cand % strideH_ == 0) {
                    const int64_t oh = cand / strideH_;
                    if (oh >= ohStart && oh < ohEnd) {
                        EmitRow(plane, oh);
                    }
                }
            }
        } else {
            // strided 路径：逐 tap 搬入并累加（正确性优先，不做 MTE2/V 重叠）
            for (int64_t t = 0; t < nIn; ++t) {
                const int64_t r = rStart + t;
                for (int64_t s = 0; s < kernelW_; ++s) {
                    CopyInTap(plane, r, s);
                    ComputeHTap(r, s);
                }
                const int64_t cand = r - kSpan;
                if (cand >= 0 && cand % strideH_ == 0) {
                    const int64_t oh = cand / strideH_;
                    if (oh >= ohStart && oh < ohEnd) {
                        EmitRow(plane, oh);
                    }
                }
            }
        }
        rowCur = segEndAbs;
    }
}

} // namespace NsMaxPool2d

extern "C" __global__ __aicore__ void max_pool2d(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    AscendC::TPipe pipe;
    NsMaxPool2d::MaxPool2d<float> op;
    op.Init(x, y, &tilingData, &pipe);
    op.Process();
}
