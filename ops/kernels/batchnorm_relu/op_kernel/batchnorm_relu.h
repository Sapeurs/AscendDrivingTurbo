/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * y = relu(bn(x)) 融合算子 Kernel（arch22 与 arch35 共用同一份 SIMD 实现）。
 *
 * 布局约定：x 视为 [N, C, inner]，inner = prod(shape[2:])。
 *
 * 切分（2026-11 性能优化版）：
 *   任务 = (channel, part)：单通道按「行区间」再拆 splitCore 份，任务连续均分到各核。
 *   - 训练态 pass A（统计）：每任务读自己的行区间，累加 Σ(x-ref) / Σ(x-ref)²；
 *     ref 固定取「该通道第 0 行第 0 个元素」，所有 part 同 ref（数值口径与原单核实现一致），
 *     每个任务把 4 个标量写入 workspace（8 float 槽位/任务）。
 *     splitCore > 1 时 SyncAll，保证所有局部和落盘。
 *   - pass B（归一化）：每任务折叠该通道 splitCore 个局部和 → mean/var/rstd → a/b，
 *     再按 tile 做 y = relu(a*x + b)；part==0 的任务顺带写 running/save 统计量。
 *   - 推理态：无 pass A，mean/rstd 直接来自 running 统计量。
 *
 * tile：
 *   - 跨行模式（inner 能整行进 UB 且 inner*sizeof(T) 为 32B 整数倍）：一次 2D DataCopyPad
 *     覆盖 rowsPerTile 行（srcStride 跨过其它通道），搬运粒度从「192B/行」提升到 ~15KB，
 *     点云 [N,32,48,1] 的小事务问题由此消除；
 *   - 否则退化为单行 1D 搬运 + 行内切 tile（长行 shape）。
 *   in/out 队列均为 2 缓冲，MTE2 / V / MTE3 可流水。
 *
 * 访存：训练态 3N（pass A 读 + pass B 读/写），推理态 2N。
 */
#ifndef BATCHNORM_RELU_H
#define BATCHNORM_RELU_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t BNR_BUFFER_NUM = 2;
constexpr int64_t BNR_ALIGN_FLOATS = 8;          // 32B
constexpr int64_t BNR_WS_SLOT = 8;               // workspace：每任务 8 个 float
constexpr int64_t BNR_TILE_ALIGN = 64;           // ReduceSum / 向量对齐
constexpr uint32_t BNR_STAT_FLUSH_ITERS = 8192;  // 两级累加的合并周期
constexpr int64_t BNR_SCALAR_FLOATS = 64;        // 标量 staging
constexpr int64_t BNR_PARTIAL_FLOATS = 64 * BNR_WS_SLOT; // 局部和 staging（≤64 任务/核）

__aicore__ inline int64_t BnrMin(int64_t a, int64_t b) { return a < b ? a : b; }
__aicore__ inline int64_t BnrMax(int64_t a, int64_t b) { return a > b ? a : b; }
} // namespace

template <typename T>
class BatchnormReluKernel {
public:
    __aicore__ inline BatchnormReluKernel() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR bias, GM_ADDR runningMean,
                                GM_ADDR runningVar, GM_ADDR y, GM_ADDR runningMeanOut,
                                GM_ADDR runningVarOut, GM_ADDR saveMean, GM_ADDR saveRstd,
                                GM_ADDR workspace, const BatchnormReluTilingData* tilingData)
    {
        nNum = tilingData->nNum;
        cNum = tilingData->cNum;
        inner = tilingData->inner;
        reduceCount = tilingData->reduceCount;
        tileElems = BnrMax(static_cast<int64_t>(tilingData->tileElems), BNR_TILE_ALIGN);
        rowsPerTile = BnrMax(static_cast<int64_t>(tilingData->rowsPerTile), 1);
        rowMode = (tilingData->rowMode != 0);
        splitCore = BnrMax(static_cast<int64_t>(tilingData->splitCore), 1);
        tasksPerCore = static_cast<int64_t>(tilingData->tasksPerCore);
        tasksTail = static_cast<int64_t>(tilingData->tasksTail);
        usedCores = BnrMax(static_cast<int64_t>(tilingData->usedCoreNum), 1);
        userWsFloats = BnrMax(static_cast<int64_t>(tilingData->userWsFloats), BNR_WS_SLOT);
        eps = tilingData->eps;
        momentum = tilingData->momentum;
        isTraining = (tilingData->isTraining != 0);
        accLen = (tileElems + BNR_TILE_ALIGN - 1) / BNR_TILE_ALIGN * BNR_TILE_ALIGN;

        int64_t blockIdx = BnrMin(static_cast<int64_t>(GetBlockIdx()), usedCores - 1);
        taskBegin = blockIdx * tasksPerCore + BnrMin(blockIdx, tasksTail);
        taskCount = tasksPerCore + ((blockIdx < tasksTail) ? 1 : 0);

        int64_t totalElems = static_cast<int64_t>(nNum) * static_cast<int64_t>(cNum) *
                             static_cast<int64_t>(inner);
        xGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalElems);
        yGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalElems);
        gammaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weight), cNum);
        betaGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(bias), cNum);
        runningMeanGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(runningMean), cNum);
        runningVarGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(runningVar), cNum);
        runningMeanOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(runningMeanOut), cNum);
        runningVarOutGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(runningVarOut), cNum);
        saveMeanGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(saveMean), cNum);
        saveRstdGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(saveRstd), cNum);
        if (workspace != nullptr) {
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(GetUserWorkspace(workspace)), userWsFloats);
        }
    }

    __aicore__ inline void InitBuffers(TPipe* pipe)
    {
        uint32_t tileBytes = static_cast<uint32_t>(tileElems) * static_cast<uint32_t>(sizeof(T));
        uint32_t workBytes = static_cast<uint32_t>(tileElems) * static_cast<uint32_t>(sizeof(float));
        uint32_t accBytes = static_cast<uint32_t>(accLen) * static_cast<uint32_t>(sizeof(float));
        pipe->InitBuffer(inQueue, BNR_BUFFER_NUM, tileBytes);
        pipe->InitBuffer(outQueue, BNR_BUFFER_NUM, tileBytes);
        pipe->InitBuffer(workBuf, accBytes);   // 位置累加 + ReduceSum temp（accLen）
        pipe->InitBuffer(sqBuf, workBytes);    // (x-ref)² 暂存
        pipe->InitBuffer(calcBuf, workBytes);  // fp16 cast / ref 转换
        pipe->InitBuffer(accBuf, accBytes);
        pipe->InitBuffer(accSqBuf, accBytes);
        pipe->InitBuffer(accBigBuf, accBytes);
        pipe->InitBuffer(accSqBigBuf, accBytes);
        pipe->InitBuffer(partialBuf, static_cast<uint32_t>(BNR_PARTIAL_FLOATS) * sizeof(float));
        pipe->InitBuffer(scalarBuf, static_cast<uint32_t>(BNR_SCALAR_FLOATS) * sizeof(float));
    }

    __aicore__ inline void Process()
    {
        if (taskCount <= 0) {
            // 无任务的核也必须参与 SyncAll，否则其它核会一直等
            if (isTraining && splitCore > 1) {
                PipeBarrier<PIPE_ALL>();
                SyncAll();
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }
        if (isTraining) {
            StatsPhase();
            FlushPartials();
            PipeBarrier<PIPE_ALL>();
            if (splitCore > 1) {
                SyncAll();
            }
            PipeBarrier<PIPE_ALL>();
            NormalizePhase(true);
        } else {
            NormalizePhase(false);
        }
    }

private:
    // ------------------------------------------------------------------
    // 同步 / 搬运小工具
    // ------------------------------------------------------------------
    __aicore__ inline void SyncSV()
    {
        event_t eventSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventSV);
        WaitFlag<HardEvent::S_V>(eventSV);
    }

    __aicore__ inline void SyncVS()
    {
        event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
        SetFlag<HardEvent::V_S>(eventVS);
        WaitFlag<HardEvent::V_S>(eventVS);
    }

    __aicore__ inline void SyncMte2ToS()
    {
        event_t eventMte2ToS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventMte2ToS);
        WaitFlag<HardEvent::MTE2_S>(eventMte2ToS);
    }

    __aicore__ inline void SyncMte2ToV()
    {
        event_t eventMte2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventMte2ToV);
    }

    __aicore__ inline void SyncSToMte3()
    {
        event_t eventSToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE3));
        SetFlag<HardEvent::S_MTE3>(eventSToMte3);
        WaitFlag<HardEvent::S_MTE3>(eventSToMte3);
    }

    // 等本核先前发出的 MTE3 完成，再允许 MTE2/V 覆盖同一块 UB（标量 staging 复用）
    __aicore__ inline void SyncMte3ToMte2()
    {
        event_t eventMte3ToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventMte3ToMte2);
    }

    // GM → UB：整行跨 rows 行（2D，dstStride=0 紧排），或单行/行内切片（1D）
    __aicore__ inline void CopyTileIn(int64_t gmOffset, int64_t rows, int64_t rowLen)
    {
        LocalTensor<T> xLocal = inQueue.AllocTensor<T>();
        if (rows > 1) {
            DataCopyExtParams copyParams;
            copyParams.blockCount = static_cast<uint16_t>(rows);
            copyParams.blockLen = static_cast<uint32_t>(rowLen * sizeof(T));
            copyParams.srcStride = static_cast<uint32_t>(
                (static_cast<int64_t>(cNum) * static_cast<int64_t>(inner) - rowLen) *
                static_cast<int64_t>(sizeof(T)));
            copyParams.dstStride = 0;
            copyParams.rsv = 0;
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(xLocal, xGm[gmOffset], copyParams, padParams);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(rowLen * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
            DataCopyPad(xLocal, xGm[gmOffset], copyParams, padParams);
        }
        inQueue.EnQue(xLocal);
    }

    // UB → GM：与 CopyTileIn 对称
    __aicore__ inline void CopyTileOut(int64_t gmOffset, int64_t rows, int64_t rowLen)
    {
        LocalTensor<T> yLocal = outQueue.DeQue<T>();
        if (rows > 1) {
            DataCopyExtParams copyParams;
            copyParams.blockCount = static_cast<uint16_t>(rows);
            copyParams.blockLen = static_cast<uint32_t>(rowLen * sizeof(T));
            copyParams.srcStride = 0;
            copyParams.dstStride = static_cast<uint32_t>(
                (static_cast<int64_t>(cNum) * static_cast<int64_t>(inner) - rowLen) *
                static_cast<int64_t>(sizeof(T)));
            copyParams.rsv = 0;
            DataCopyPad(yGm[gmOffset], yLocal, copyParams);
        } else {
            DataCopyExtParams copyParams{1, static_cast<uint32_t>(rowLen * sizeof(T)), 0, 0, 0};
            DataCopyPad(yGm[gmOffset], yLocal, copyParams);
        }
        outQueue.FreeTensor(yLocal);
    }

    __aicore__ inline float ReadScalar(const GlobalTensor<float>& gm, int64_t idx)
    {
        LocalTensor<float> sc = scalarBuf.Get<float>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyPad(sc[0], gm[idx], copyParams, padParams);
        SyncMte2ToS();
        return sc.GetValue(0);
    }

    // 一次 MTE2 读两个 [C] 标量（gamma/beta 或 running_mean/var）
    __aicore__ inline void ReadTwoScalars(const GlobalTensor<float>& gm1, const GlobalTensor<float>& gm2,
                                         int64_t idx, float& v1, float& v2)
    {
        LocalTensor<float> sc = scalarBuf.Get<float>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyPad(sc[0], gm1[idx], copyParams, padParams);
        DataCopyPad(sc[BNR_ALIGN_FLOATS], gm2[idx], copyParams, padParams);
        SyncMte2ToS();
        v1 = sc.GetValue(0);
        v2 = sc.GetValue(BNR_ALIGN_FLOATS);
    }

    // 读 ref = x[0, channel, 0]（fp16 先转 fp32）
    __aicore__ inline float ReadRefValue(int64_t channel)
    {
        LocalTensor<float> sc = scalarBuf.Get<float>();
        LocalTensor<T> st = sc.template ReinterpretCast<T>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padParams{false, 0, 0, 0};
        DataCopyPad(st, xGm[channel * static_cast<int64_t>(inner)], copyParams, padParams);
        if constexpr (sizeof(T) == sizeof(float)) {
            SyncMte2ToS();
            return sc.GetValue(0);
        } else {
            LocalTensor<float> calc = calcBuf.Get<float>();
            SyncMte2ToV();
            Cast(calc, st, RoundMode::CAST_NONE, 8); // 只有第 0 个元素有意义
            PipeBarrier<PIPE_V>();
            SyncVS();
            return calc.GetValue(0);
        }
    }

    __aicore__ inline float InvSqrt(float v)
    {
        LocalTensor<float> sc = scalarBuf.Get<float>();
        if (!(v > 0.0f)) {
            v = 0.0f;
        }
        sc.SetValue(0, v);
        SyncSV();
        Sqrt(sc, sc, 1);
        SyncVS();
        float r = sc.GetValue(0);
        return (r > 0.0f) ? (1.0f / r) : 0.0f;
    }

    __aicore__ inline void WriteChannelStats(int64_t channel, float rmOut, float rvOut, float saveMean,
                                             float saveRstd)
    {
        LocalTensor<float> sc = scalarBuf.Get<float>();
        sc.SetValue(0, rmOut);
        sc.SetValue(BNR_ALIGN_FLOATS, rvOut);
        sc.SetValue(2 * BNR_ALIGN_FLOATS, saveMean);
        sc.SetValue(3 * BNR_ALIGN_FLOATS, saveRstd);
        SyncSToMte3();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
        DataCopyPad(runningMeanOutGm[channel], sc[0], copyParams);
        DataCopyPad(runningVarOutGm[channel], sc[BNR_ALIGN_FLOATS], copyParams);
        DataCopyPad(saveMeanGm[channel], sc[2 * BNR_ALIGN_FLOATS], copyParams);
        DataCopyPad(saveRstdGm[channel], sc[3 * BNR_ALIGN_FLOATS], copyParams);
        // 下一次复用标量 staging 前必须等这 4 个 MTE3 完成
        SyncMte3ToMte2();
    }

    // ------------------------------------------------------------------
    // 阶段 1：训练态统计（Σ(x-ref)、Σ(x-ref)²）
    // ------------------------------------------------------------------
    __aicore__ inline void StatsPhase()
    {
        LocalTensor<float> partial = partialBuf.Get<float>();
        for (int64_t i = 0; i < taskCount; ++i) {
            int64_t taskIdx = taskBegin + i;
            int64_t channel = taskIdx / splitCore;
            int64_t part = taskIdx - channel * splitCore;
            int64_t rowBegin = static_cast<int64_t>(nNum) * part / splitCore;
            int64_t rowEnd = static_cast<int64_t>(nNum) * (part + 1) / splitCore;

            float ref = ReadRefValue(channel);
            float sumShift = 0.0f;
            float sqShift = 0.0f;
            if (rowEnd > rowBegin) {
                AccumulateStats(channel, rowBegin, rowEnd, ref, sumShift, sqShift);
            }
            partial.SetValue(i * BNR_WS_SLOT, sumShift);
            partial.SetValue(i * BNR_WS_SLOT + 1, sqShift);
            partial.SetValue(i * BNR_WS_SLOT + 2, ref);
            partial.SetValue(i * BNR_WS_SLOT + 3,
                             static_cast<float>((rowEnd - rowBegin) * static_cast<int64_t>(inner)));
        }
    }

    __aicore__ inline void AccumulateStats(int64_t channel, int64_t rowBegin, int64_t rowEnd, float ref,
                                           float& sumShift, float& sqShift)
    {
        LocalTensor<float> acc = accBuf.Get<float>();
        LocalTensor<float> accSq = accSqBuf.Get<float>();
        LocalTensor<float> accBig = accBigBuf.Get<float>();
        LocalTensor<float> accSqBig = accSqBigBuf.Get<float>();
        LocalTensor<float> work = workBuf.Get<float>();
        LocalTensor<float> sq = sqBuf.Get<float>();
        LocalTensor<float> calc = calcBuf.Get<float>();
        LocalTensor<float> sc = scalarBuf.Get<float>();

        Duplicate(acc, 0.0f, static_cast<int32_t>(accLen));
        Duplicate(accSq, 0.0f, static_cast<int32_t>(accLen));
        Duplicate(accBig, 0.0f, static_cast<int32_t>(accLen));
        Duplicate(accSqBig, 0.0f, static_cast<int32_t>(accLen));
        PipeBarrier<PIPE_V>();

        uint32_t iters = 0;
        int64_t row = rowBegin;
        int64_t pos = 0;
        while (row < rowEnd) {
            int64_t rows = 1;
            int64_t rowLen;
            int64_t gmOffset;
            if (rowMode) {
                rows = BnrMin(rowEnd - row, rowsPerTile);
                rowLen = static_cast<int64_t>(inner);
                gmOffset = (row * static_cast<int64_t>(cNum) + channel) * static_cast<int64_t>(inner);
            } else {
                rowLen = BnrMin(tileElems, static_cast<int64_t>(inner) - pos);
                gmOffset = (row * static_cast<int64_t>(cNum) + channel) * static_cast<int64_t>(inner) + pos;
            }
            CopyTileIn(gmOffset, rows, rowLen);
            LocalTensor<T> xLocal = inQueue.DeQue<T>();
            LocalTensor<float> xf;
            if constexpr (sizeof(T) == sizeof(float)) {
                xf = xLocal.template ReinterpretCast<float>();
            } else {
                Cast(calc, xLocal, RoundMode::CAST_NONE, static_cast<int32_t>(rows * rowLen));
                xf = calc;
            }
            int32_t cnt = static_cast<int32_t>(rows * rowLen);
            Adds(work, xf, -ref, cnt);
            Add(acc, acc, work, cnt);
            Mul(sq, work, work, cnt);
            Add(accSq, accSq, sq, cnt);
            inQueue.FreeTensor(xLocal);

            if (rowMode) {
                row += rows;
            } else {
                pos += rowLen;
                if (pos >= static_cast<int64_t>(inner)) {
                    pos = 0;
                    ++row;
                }
            }
            // 两级累加：长序列（点云单通道可达数百万行）把位置累加器周期性并入大累加器，
            // fp32 顺序累加误差从 O(n^1.5) 降到两级树形量级
            if (++iters >= BNR_STAT_FLUSH_ITERS) {
                Add(accBig, accBig, acc, static_cast<int32_t>(accLen));
                Add(accSqBig, accSqBig, accSq, static_cast<int32_t>(accLen));
                Duplicate(acc, 0.0f, static_cast<int32_t>(accLen));
                Duplicate(accSq, 0.0f, static_cast<int32_t>(accLen));
                iters = 0;
            }
        }
        Add(accBig, accBig, acc, static_cast<int32_t>(accLen));
        Add(accSqBig, accSqBig, accSq, static_cast<int32_t>(accLen));

        ReduceSum<float>(sc, accBig, work, static_cast<int32_t>(accLen));
        PipeBarrier<PIPE_V>();
        SyncVS();
        sumShift = sc.GetValue(0);
        ReduceSum<float>(sc, accSqBig, work, static_cast<int32_t>(accLen));
        PipeBarrier<PIPE_V>();
        SyncVS();
        sqShift = sc.GetValue(0);
    }

    // 本核所有任务的局部和一次性落盘
    __aicore__ inline void FlushPartials()
    {
        LocalTensor<float> partial = partialBuf.Get<float>();
        SyncSToMte3();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(taskCount * BNR_WS_SLOT * sizeof(float)), 0, 0, 0};
        DataCopyPad(wsGm[taskBegin * BNR_WS_SLOT], partial, copyParams);
    }

    // ------------------------------------------------------------------
    // 阶段 2：归一化 + ReLU
    // ------------------------------------------------------------------
    __aicore__ inline void NormalizePhase(bool training)
    {
        for (int64_t i = 0; i < taskCount; ++i) {
            int64_t taskIdx = taskBegin + i;
            int64_t channel = taskIdx / splitCore;
            int64_t part = taskIdx - channel * splitCore;
            int64_t rowBegin = static_cast<int64_t>(nNum) * part / splitCore;
            int64_t rowEnd = static_cast<int64_t>(nNum) * (part + 1) / splitCore;

            float gamma = 0.0f;
            float beta = 0.0f;
            float mean = 0.0f;
            float rstd = 0.0f;
            if (training) {
                float sumShift = 0.0f;
                float sqShift = 0.0f;
                float ref = 0.0f;
                if (splitCore == 1) {
                    // 单份时局部和就是本核刚算出的值（partialBuf 未被覆盖），省一次 GM 往返
                    LocalTensor<float> partial = partialBuf.Get<float>();
                    sumShift = partial.GetValue(i * BNR_WS_SLOT);
                    sqShift = partial.GetValue(i * BNR_WS_SLOT + 1);
                    ref = partial.GetValue(i * BNR_WS_SLOT + 2);
                } else {
                    ReadChannelPartials(channel, sumShift, sqShift, ref);
                }
                ReadTwoScalars(gammaGm, betaGm, channel, gamma, beta);

                float cnt = static_cast<float>(reduceCount);
                float meanShift = sumShift / cnt;
                mean = ref + meanShift;
                float var = sqShift / cnt - meanShift * meanShift;
                if (var < 0.0f) {
                    var = 0.0f;
                }
                rstd = InvSqrt(var + eps);

                if (part == 0) {
                    // running 统计量：var 用 n/(n-1) 无偏修正，对齐 torch
                    float unbiased = var;
                    if (reduceCount > 1) {
                        unbiased = var * static_cast<float>(reduceCount) /
                                   static_cast<float>(reduceCount - 1);
                    }
                    float rmOld = ReadScalar(runningMeanGm, channel);
                    float rvOld = ReadScalar(runningVarGm, channel);
                    WriteChannelStats(channel, (1.0f - momentum) * rmOld + momentum * mean,
                                      (1.0f - momentum) * rvOld + momentum * unbiased, mean, rstd);
                }
            } else {
                float rm = 0.0f;
                float rv = 0.0f;
                ReadTwoScalars(runningMeanGm, runningVarGm, channel, rm, rv);
                ReadTwoScalars(gammaGm, betaGm, channel, gamma, beta);
                mean = rm;
                rstd = InvSqrt(rv + eps);
                if (part == 0) {
                    WriteChannelStats(channel, rm, rv, rm, rstd);
                }
            }

            // 仿射折叠：y = relu(x * a + b)
            float a = rstd * gamma;
            float b = beta - mean * a;
            if (rowEnd > rowBegin) {
                NormalizeRows(channel, rowBegin, rowEnd, a, b);
            }
        }
    }

    // 折叠该通道 splitCore 个任务的局部和（所有 part 同一 ref，故直接相加）
    __aicore__ inline void ReadChannelPartials(int64_t channel, float& sumShift, float& sqShift, float& ref)
    {
        LocalTensor<float> m = partialBuf.Get<float>();
        int64_t floats = splitCore * BNR_WS_SLOT;
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(floats * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padParams{false, 0, 0, 0};
        DataCopyPad(m, wsGm[channel * splitCore * BNR_WS_SLOT], copyParams, padParams);
        SyncMte2ToS();

        sumShift = 0.0f;
        sqShift = 0.0f;
        ref = m.GetValue(2);
        for (int64_t p = 0; p < splitCore; ++p) {
            sumShift += m.GetValue(p * BNR_WS_SLOT);
            sqShift += m.GetValue(p * BNR_WS_SLOT + 1);
        }
    }

    __aicore__ inline void NormalizeRows(int64_t channel, int64_t rowBegin, int64_t rowEnd, float a, float b)
    {
        LocalTensor<float> calc = calcBuf.Get<float>();
        int64_t row = rowBegin;
        int64_t pos = 0;
        while (row < rowEnd) {
            int64_t rows = 1;
            int64_t rowLen;
            int64_t gmOffset;
            if (rowMode) {
                rows = BnrMin(rowEnd - row, rowsPerTile);
                rowLen = static_cast<int64_t>(inner);
                gmOffset = (row * static_cast<int64_t>(cNum) + channel) * static_cast<int64_t>(inner);
            } else {
                rowLen = BnrMin(tileElems, static_cast<int64_t>(inner) - pos);
                gmOffset = (row * static_cast<int64_t>(cNum) + channel) * static_cast<int64_t>(inner) + pos;
            }

            CopyTileIn(gmOffset, rows, rowLen);
            LocalTensor<T> xLocal = inQueue.DeQue<T>();
            LocalTensor<T> yLocal = outQueue.AllocTensor<T>();
            int32_t cnt = static_cast<int32_t>(rows * rowLen);
            if constexpr (sizeof(T) == sizeof(float)) {
                auto xf = xLocal.template ReinterpretCast<float>();
                auto yf = yLocal.template ReinterpretCast<float>();
                Muls(yf, xf, a, cnt);
                Adds(yf, yf, b, cnt);
                Maxs(yf, yf, 0.0f, cnt); // ReLU
            } else {
                Cast(calc, xLocal, RoundMode::CAST_NONE, cnt);
                Muls(calc, calc, a, cnt);
                Adds(calc, calc, b, cnt);
                Maxs(calc, calc, 0.0f, cnt); // ReLU
                Cast(yLocal, calc, RoundMode::CAST_RINT, cnt);
            }
            inQueue.FreeTensor(xLocal);
            outQueue.EnQue(yLocal);
            CopyTileOut(gmOffset, rows, rowLen);

            if (rowMode) {
                row += rows;
            } else {
                pos += rowLen;
                if (pos >= static_cast<int64_t>(inner)) {
                    pos = 0;
                    ++row;
                }
            }
        }
    }

    GlobalTensor<T> xGm;
    GlobalTensor<T> yGm;
    GlobalTensor<float> gammaGm;
    GlobalTensor<float> betaGm;
    GlobalTensor<float> runningMeanGm;
    GlobalTensor<float> runningVarGm;
    GlobalTensor<float> runningMeanOutGm;
    GlobalTensor<float> runningVarOutGm;
    GlobalTensor<float> saveMeanGm;
    GlobalTensor<float> saveRstdGm;
    GlobalTensor<float> wsGm;

    TQue<QuePosition::VECIN, BNR_BUFFER_NUM> inQueue;
    TQue<QuePosition::VECOUT, BNR_BUFFER_NUM> outQueue;
    TBuf<TPosition::VECCALC> workBuf;
    TBuf<TPosition::VECCALC> sqBuf;
    TBuf<TPosition::VECCALC> calcBuf;
    TBuf<TPosition::VECCALC> accBuf;
    TBuf<TPosition::VECCALC> accSqBuf;
    TBuf<TPosition::VECCALC> accBigBuf;
    TBuf<TPosition::VECCALC> accSqBigBuf;
    TBuf<TPosition::VECCALC> partialBuf;
    TBuf<TPosition::VECCALC> scalarBuf;

    int64_t nNum = 0;
    int64_t cNum = 0;
    int64_t inner = 0;
    int64_t reduceCount = 0;
    int64_t tileElems = 0;
    int64_t rowsPerTile = 1;
    int64_t splitCore = 1;
    int64_t tasksPerCore = 0;
    int64_t tasksTail = 0;
    int64_t usedCores = 1;
    int64_t userWsFloats = 0;
    int64_t accLen = 0;
    int64_t taskBegin = 0;
    int64_t taskCount = 0;
    bool rowMode = false;
    bool isTraining = true;
    float eps = 1e-5f;
    float momentum = 0.1f;
};
#endif // BATCHNORM_RELU_H
