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
 *     splitCore > 1 时走 GM 软件栅障（GmBarrier），保证所有局部和落盘。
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
// 跨核栅障：每核独占一个 32B 槽位（8 个 int32），token 由 host 每次下发（tiling.syncToken），
// 各核写入自己的 token 后自旋等待全部槽位都等于该 token。不使用 AscendC::SyncAll()：
// 纯 vector（KERNEL_TYPE_AIV_ONLY）核上实测 SyncAll 触发 CCU 异常（vector core exception）。
constexpr int64_t BNR_BAR_SLOT = 8;              // int32/核（32B）
constexpr int64_t BNR_BAR_MAX_CORES = 64;        // 栅障读缓冲上限（覆盖 910B 的 48 AIV）
constexpr int64_t BNR_TILE_ALIGN = 64;           // ReduceSum / 向量对齐
constexpr uint32_t BNR_STAT_FLUSH_ITERS = 8192;  // 两级累加的合并周期
constexpr int64_t BNR_SCALAR_FLOATS = 64;        // 标量 staging
constexpr int64_t BNR_PARTIAL_FLOATS = 64 * BNR_WS_SLOT; // 局部和 staging（≤64 任务/核）
// P1b：参数窗口（gamma/beta/running_mean/running_var 常驻 UB）最多容纳的通道数。
// 4 个向量 × 4B × 1024 = 16KB，落在 host UB_RESERVED_BYTES=24KB 余量内；超出则关窗回退标量读。
constexpr int64_t BNR_PARAM_WINDOW_MAX = 1024;
// contig 路线（[N, C*inner] 整块连续搬运）：
//   - 通道级小向量统一按 BNR_CTG_CHAN_PAD 个 float 对齐，整块小 buffer 分 BNR_CTG_CH_BLOCKS 块；
//   - y = x*a + b 的 a/b 通道系数先写成 [C]，再用「倍增复制」按日志级次展开成整 tile 模板。
constexpr int64_t BNR_CTG_CHAN_PAD = 64;
constexpr int64_t BNR_CTG_ACC_SUM = 0;    // Σx（本核局部和 / 折叠后总数）
constexpr int64_t BNR_CTG_ACC_SQ = 1;     // Σx²（本核局部和）
constexpr int64_t BNR_CTG_TOT_SQ = 2;     // Σx²（折叠后总数）
constexpr int64_t BNR_CTG_MEAN = 3;       // mean
constexpr int64_t BNR_CTG_VAR = 4;        // var
constexpr int64_t BNR_CTG_RSTD = 5;       // rstd
constexpr int64_t BNR_CTG_GAMMA = 6;      // gamma
constexpr int64_t BNR_CTG_BETA = 7;       // beta
constexpr int64_t BNR_CTG_RM = 8;         // running_mean
constexpr int64_t BNR_CTG_RV = 9;         // running_var
constexpr int64_t BNR_CTG_T0 = 10;        // 临时向量
constexpr int64_t BNR_CTG_T1 = 11;        // 临时向量
constexpr int64_t BNR_CTG_T2 = 12;        // 临时向量
constexpr int64_t BNR_CTG_T3 = 13;        // 临时向量
constexpr int64_t BNR_CTG_CH_BLOCKS = 14;

__aicore__ inline int64_t BnrMin(int64_t a, int64_t b) { return a < b ? a : b; }
__aicore__ inline int64_t BnrMax(int64_t a, int64_t b) { return a > b ? a : b; }
__aicore__ inline int64_t BnrAlignUp(int64_t x, int64_t y) { return (x + y - 1) / y * y; }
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
        contigMode = (tilingData->contigMode != 0);
        splitCore = BnrMax(static_cast<int64_t>(tilingData->splitCore), 1);
        tasksPerCore = static_cast<int64_t>(tilingData->tasksPerCore);
        tasksTail = static_cast<int64_t>(tilingData->tasksTail);
        usedCores = BnrMax(static_cast<int64_t>(tilingData->usedCoreNum), 1);
        userWsFloats = BnrMax(static_cast<int64_t>(tilingData->userWsFloats), BNR_WS_SLOT);
        eps = tilingData->eps;
        momentum = tilingData->momentum;
        isTraining = (tilingData->isTraining != 0);
        accLen = (tileElems + BNR_TILE_ALIGN - 1) / BNR_TILE_ALIGN * BNR_TILE_ALIGN;

        blockIdx_ = BnrMin(static_cast<int64_t>(GetBlockIdx()), usedCores - 1);

        if (contigMode) {
            // contig 路线：每核负责连续一段 N 行（行内是全部通道）
            ctgRowLen = BnrMax(static_cast<int64_t>(tilingData->contigRowLen), 1);
            // rowsPerTile 由 host 保证为 2 的幂，且 rowsPerTile*rowLen <= tileElems
            ctgRows = BnrMax(rowsPerTile, 1);
            ctgTile = ctgRows * ctgRowLen;
            ctgChanStride = BnrAlignUp(BnrMax(cNum, ctgRowLen), BNR_CTG_CHAN_PAD);
            int64_t cores = BnrMax(usedCores, 1);
            ctgRowBegin = static_cast<int64_t>(nNum) * blockIdx_ / cores;
            ctgRowEnd = static_cast<int64_t>(nNum) * (blockIdx_ + 1) / cores;
            // contig 用 ctgSmallBuf 常驻全部通道参数，不开参数窗口
            paramWinOn = false;
            taskBegin = 0;
            taskCount = 1;
        } else {
            taskBegin = blockIdx_ * tasksPerCore + BnrMin(blockIdx_, tasksTail);
            taskCount = tasksPerCore + ((blockIdx_ < tasksTail) ? 1 : 0);

            // P1b：参数窗口。本核 NormalizePhase 访问的通道 = [taskBegin/splitCore,
            // (taskBegin+taskCount-1)/splitCore]，把 gamma/beta/running_mean/running_var 这段
            // 通道一次性搬进 paramBuf（4 段各 [stride] float），消除逐通道标量 GM 读。
            if (taskCount > 0) {
                paramWinLo = taskBegin / splitCore;
                int64_t chanHi = (taskBegin + taskCount - 1) / splitCore;
                paramWinChans = chanHi - paramWinLo + 1;
                // 每段按 8 float(32B) 对齐，DataCopyPad 右 pad 满足对齐
                paramWinStride = BnrAlignUp(paramWinChans, BNR_ALIGN_FLOATS);
                // 窗口超 1024 通道时（4×4B×1024=16KB 超 UB 余量预算）关窗回退标量读
                paramWinOn = (paramWinChans <= BNR_PARAM_WINDOW_MAX);
            } else {
                paramWinLo = 0;
                paramWinChans = 0;
                paramWinStride = 0;
                paramWinOn = false;
            }
        }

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
            __gm__ uint8_t* userWs = GetUserWorkspace(workspace);
            wsGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(userWs), userWsFloats);
            // 栅障区放在用户 workspace 末尾：usedCores * 32B
            int64_t barBase = userWsFloats - usedCores * BNR_BAR_SLOT;
            syncToken = tilingData->syncToken;
            if (barBase >= 0 && usedCores > 0 && usedCores <= BNR_BAR_MAX_CORES && syncToken != 0) {
                barGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(userWs) + barBase,
                                      usedCores * BNR_BAR_SLOT);
                barOn = true;
            }
        }
    }

    __aicore__ inline void InitBuffers(TPipe* pipe)
    {
        if (contigMode) {
            InitContigBuffers(pipe);
            if (barOn) {
                pipe->InitBuffer(barBuf, static_cast<uint32_t>(BNR_BAR_MAX_CORES * BNR_BAR_SLOT) * sizeof(int32_t));
                pipe->InitBuffer(barWrBuf, static_cast<uint32_t>(BNR_BAR_SLOT) * sizeof(int32_t));
            }
            return;
        }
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
        // P1b：参数窗口。仅开窗时分配；4 段 × paramWinStride float × 4B，≤ 16KB。
        if (paramWinOn) {
            pipe->InitBuffer(paramBuf, static_cast<uint32_t>(4 * paramWinStride) * sizeof(float));
        }
        // 跨核栅障读/写缓冲（2KB + 32B）
        if (barOn) {
            pipe->InitBuffer(barBuf, static_cast<uint32_t>(BNR_BAR_MAX_CORES * BNR_BAR_SLOT) * sizeof(int32_t));
            pipe->InitBuffer(barWrBuf, static_cast<uint32_t>(BNR_BAR_SLOT) * sizeof(int32_t));
        }
    }

    __aicore__ inline void Process()
    {
        if (contigMode) {
            ContigProcess();
            return;
        }
        if (taskCount <= 0) {
            // 无任务的核也必须参与栅障，否则其它核会一直等
            if (isTraining && splitCore > 1) {
                PipeBarrier<PIPE_ALL>();
                GmBarrier();
                PipeBarrier<PIPE_ALL>();
            }
            return;
        }
        if (isTraining) {
            StatsPhase();
            FlushPartials();
            PipeBarrier<PIPE_ALL>();
            if (splitCore > 1) {
                GmBarrier();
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

    // 标量（S）读完 UB 后，允许 MTE2 再次覆盖该 UB（自旋轮询复用读缓冲）
    __aicore__ inline void SyncSToMte2()
    {
        event_t eventSToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_MTE2));
        SetFlag<HardEvent::S_MTE2>(eventSToMte2);
        WaitFlag<HardEvent::S_MTE2>(eventSToMte2);
    }

    // ------------------------------------------------------------------
    // 跨核栅障（GM 软件栅障，替代 AscendC::SyncAll）
    //   所有 block 必须调用相同次数；token 由 host 每次调用下发，保证不会与残留值相等。
    // ------------------------------------------------------------------
    __aicore__ inline void GmBarrier()
    {
        if (!barOn) {
            return;  // 未分配栅障区（单核/无跨核需求）：直接返回
        }
        int32_t token = static_cast<int32_t>(syncToken);
        int64_t rawBlock = static_cast<int64_t>(GetBlockIdx());
        LocalTensor<int32_t> wr = barWrBuf.Get<int32_t>();
        LocalTensor<int32_t> rd = barBuf.Get<int32_t>();
        for (int64_t i = 0; i < BNR_BAR_SLOT; ++i) {
            wr.SetValue(i, token);
        }
        SyncSToMte3();
        DataCopy(barGm[rawBlock * BNR_BAR_SLOT], wr, static_cast<uint32_t>(BNR_BAR_SLOT));
        SyncMte3ToMte2();
        int64_t total = usedCores * BNR_BAR_SLOT;
        while (true) {
            DataCopy(rd, barGm[0], static_cast<uint32_t>(total));
            SyncMte2ToS();
            bool allArrived = true;
            for (int64_t i = 0; i < usedCores; ++i) {
                if (rd.GetValue(i * BNR_BAR_SLOT) != token) {
                    allArrived = false;
                    break;
                }
            }
            if (allArrived) {
                break;
            }
            SyncSToMte2();
        }
        PipeBarrier<PIPE_ALL>();
    }

    // contig 路线：TBuf 手工复用，V 读写完才允许 MTE2 覆盖 / MTE3 搬运
    __aicore__ inline void SyncVToMte2()
    {
        event_t eventVToMte2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventVToMte2);
        WaitFlag<HardEvent::V_MTE2>(eventVToMte2);
    }

    __aicore__ inline void SyncVToMte3()
    {
        event_t eventVToMte3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventVToMte3);
        WaitFlag<HardEvent::V_MTE3>(eventVToMte3);
    }

    // 等本核先前发出的 MTE3 把 UB 读完，后续 VEC 才能覆盖同一块 UB
    __aicore__ inline void SyncMte3ToV()
    {
        event_t eventMte3ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_V));
        SetFlag<HardEvent::MTE3_V>(eventMte3ToV);
        WaitFlag<HardEvent::MTE3_V>(eventMte3ToV);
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

    // ------------------------------------------------------------------
    // P1b：参数窗口。把本核访问的 [paramWinLo, paramWinLo+paramWinChans) 通道的
    // gamma/beta/running_mean/running_var 一次性搬进 paramBuf（4 段各 [paramWinStride]）。
    // ------------------------------------------------------------------
    __aicore__ inline void LoadParamWindow()
    {
        if (!paramWinOn) {
            return;
        }
        LocalTensor<float> p = paramBuf.Get<float>();
        DataCopyExtParams cp;
        cp.blockCount = 1;
        cp.blockLen = static_cast<uint32_t>(paramWinChans * sizeof(float));
        cp.srcStride = 0;
        cp.dstStride = 0;
        cp.rsv = 0;
        DataCopyPadExtParams<float> pad;
        pad.isPad = (paramWinStride > paramWinChans);
        pad.leftPadding = 0;
        pad.rightPadding = static_cast<uint8_t>(paramWinStride - paramWinChans);
        pad.paddingValue = 0.0f;

        int64_t lo = paramWinLo;
        DataCopyPad(p[0], gammaGm[lo], cp, pad);
        DataCopyPad(p[paramWinStride], betaGm[lo], cp, pad);
        DataCopyPad(p[2 * paramWinStride], runningMeanGm[lo], cp, pad);
        DataCopyPad(p[3 * paramWinStride], runningVarGm[lo], cp, pad);
        SyncMte2ToS();  // 4 段 MTE2 落 UB 后，后续 GetValue(S) 才可见
    }

    // 窗口内读单标量：which=0 gamma / 1 beta / 2 running_mean / 3 running_var
    __aicore__ inline float PeekParam(int64_t which, int64_t channel)
    {
        LocalTensor<float> p = paramBuf.Get<float>();
        return p.GetValue(which * paramWinStride + (channel - paramWinLo));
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
        // P1b：整段通道参数一次性入 UB（开窗时），后续逐通道只从窗口 PeekParam 读。
        LoadParamWindow();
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
                // P1b：gamma/beta 优先从窗口读，关窗走原标量读
                if (paramWinOn) {
                    gamma = PeekParam(0, channel);
                    beta = PeekParam(1, channel);
                } else {
                    ReadTwoScalars(gammaGm, betaGm, channel, gamma, beta);
                }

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
                    float rmOld = paramWinOn ? PeekParam(2, channel) : ReadScalar(runningMeanGm, channel);
                    float rvOld = paramWinOn ? PeekParam(3, channel) : ReadScalar(runningVarGm, channel);
                    WriteChannelStats(channel, (1.0f - momentum) * rmOld + momentum * mean,
                                      (1.0f - momentum) * rvOld + momentum * unbiased, mean, rstd);
                }
            } else {
                float rm = 0.0f;
                float rv = 0.0f;
                // P1b：rm/rv/gamma/beta 优先从窗口读，关窗走原标量读
                if (paramWinOn) {
                    rm = PeekParam(2, channel);
                    rv = PeekParam(3, channel);
                    gamma = PeekParam(0, channel);
                    beta = PeekParam(1, channel);
                } else {
                    ReadTwoScalars(runningMeanGm, runningVarGm, channel, rm, rv);
                    ReadTwoScalars(gammaGm, betaGm, channel, gamma, beta);
                }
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

    // ==================================================================
    // contig 路线：[N, C*inner] 在 GM 上整块连续，一次 1D 搬运 rows*C 个元素；
    // 统计按 [rows, C] 的 AR 归约得到每通道部分和，再跨核折叠。
    //   pass1：Σx / Σx² → 跨核折叠 → mean/var/rstd + 4 个统计输出
    //   pass2：y = relu(x*a + b)，a/b 为通道级系数展开成的整 tile 模板
    // ==================================================================
    __aicore__ inline LocalTensor<float> CtgSmall(int64_t which)
    {
        LocalTensor<float> buf = ctgSmallBuf.Get<float>();
        return buf[which * ctgChanStride];
    }

    __aicore__ inline void InitContigBuffers(TPipe* pipe)
    {
        uint32_t tileBytes = static_cast<uint32_t>(ctgTile) * static_cast<uint32_t>(sizeof(float));
        pipe->InitBuffer(ctgDataBuf, tileBytes);   // x tile（原地算完再整体拷出）
        pipe->InitBuffer(ctgPatABuf, tileBytes);   // a 模板（倍增展开到整 tile）
        pipe->InitBuffer(ctgPatBBuf, tileBytes);   // b 模板
        pipe->InitBuffer(ctgRedBuf, tileBytes);    // ReduceSum work + 跨核折叠 staging
        pipe->InitBuffer(ctgSmallBuf,
                         static_cast<uint32_t>(BNR_CTG_CH_BLOCKS * ctgChanStride) * sizeof(float));
    }

    __aicore__ inline void CtgCopyIn(int64_t gmOffset, int64_t len)
    {
        LocalTensor<T> data = ctgDataBuf.Get<float>().template ReinterpretCast<T>();
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(data, xGm[gmOffset], cp, pad);
    }

    __aicore__ inline void CtgCopyOut(int64_t gmOffset, int64_t len)
    {
        LocalTensor<T> data = ctgDataBuf.Get<float>().template ReinterpretCast<T>();
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPad(yGm[gmOffset], data, cp);
    }

    __aicore__ inline void LoadCtgParams()
    {
        LocalTensor<float> gamma = CtgSmall(BNR_CTG_GAMMA);
        LocalTensor<float> beta = CtgSmall(BNR_CTG_BETA);
        LocalTensor<float> rm = CtgSmall(BNR_CTG_RM);
        LocalTensor<float> rv = CtgSmall(BNR_CTG_RV);
        DataCopyExtParams cp{1, static_cast<uint32_t>(cNum * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0};
        DataCopyPad(gamma, gammaGm[0], cp, pad);
        DataCopyPad(beta, betaGm[0], cp, pad);
        DataCopyPad(rm, runningMeanGm[0], cp, pad);
        DataCopyPad(rv, runningVarGm[0], cp, pad);
        SyncMte2ToS();
        // 局部和清零（含对齐 padding）
        LocalTensor<float> accSum = CtgSmall(BNR_CTG_ACC_SUM);
        LocalTensor<float> accSq = CtgSmall(BNR_CTG_ACC_SQ);
        Duplicate(accSum, 0.0f, static_cast<int32_t>(ctgChanStride));
        Duplicate(accSq, 0.0f, static_cast<int32_t>(ctgChanStride));
        PipeBarrier<PIPE_V>();
    }

    // [ctgRows, C] tile 的「通道列和」：对半折叠，结果落在 buf[0:C]。
    // 级次 = log2(ctgRows)，整 tile 工作量 ≈ 2×tile；比逐行累加少一个数量级的指令数。
    // 前提前提：ctgRows 为 2 的幂（host 保证），且 [rows*C, ctgRows*C) 已补 0。
    __aicore__ inline void CtgColumnSum(const LocalTensor<float> &buf)
    {
        int64_t span = ctgRows;
        while (span > 1) {
            int64_t half = span / 2;
            int32_t cnt = static_cast<int32_t>(half * ctgRowLen);
            // 同一 PIPE_V 内的 Add 按发射顺序执行（前一级结果即后一级输入），无需逐级屏障；
            // 逐级 PipeBarrier 会在每级多一次流水冲刷，实测是本 pass 的主要向量侧开销。
            Add(buf, buf, buf[half * ctgRowLen], cnt);
            span = half;
        }
    }

    __aicore__ inline void ContigStatsPass()
    {
        LocalTensor<float> data = ctgDataBuf.Get<float>();
        LocalTensor<float> sq = ctgPatABuf.Get<float>();   // pass1 阶段 a 模板空闲，复用为 x² 暂存
        LocalTensor<float> accSum = CtgSmall(BNR_CTG_ACC_SUM);
        LocalTensor<float> accSq = CtgSmall(BNR_CTG_ACC_SQ);
        int32_t cCnt = static_cast<int32_t>(ctgRowLen);
        int32_t tileCnt = static_cast<int32_t>(ctgTile);
        int64_t pos = ctgRowBegin;
        while (pos < ctgRowEnd) {
            int64_t rows = BnrMin(ctgRows, ctgRowEnd - pos);
            int64_t len = rows * ctgRowLen;
            CtgCopyIn(pos * ctgRowLen, len);
            SyncMte2ToV();
            if (len < ctgTile) {
                Duplicate(data[len], 0.0f, tileCnt - static_cast<int32_t>(len));   // 尾部补 0 到 2 的幂
                PipeBarrier<PIPE_V>();
            }
            Adds(sq, data, 0.0f, tileCnt);                   // 备份：算完 Σx 后 data 已被折叠破坏
            PipeBarrier<PIPE_V>();
            CtgColumnSum(data);                              // data[0:C] = Σ_rows x
            Mul(sq, sq, sq, tileCnt);                        // x²
            PipeBarrier<PIPE_V>();
            CtgColumnSum(sq);                                // sq[0:C] = Σ_rows x²
            Add(accSum, accSum, data, cCnt);                 // Σx（本核）
            Add(accSq, accSq, sq, cCnt);                     // Σx²（本核）
            PipeBarrier<PIPE_V>();
            SyncVToMte2();
            pos += rows;
        }
    }

    // 本核局部和写 workspace（每核 2 段：Σx / Σx²，段内按 ctgChanStride 对齐）
    __aicore__ inline void ContigPublish()
    {
        LocalTensor<float> accSum = CtgSmall(BNR_CTG_ACC_SUM);
        LocalTensor<float> accSq = CtgSmall(BNR_CTG_ACC_SQ);
        int32_t cCnt = static_cast<int32_t>(ctgRowLen);
        DataCopyExtParams cp{1, static_cast<uint32_t>(cCnt * sizeof(float)), 0, 0, 0};
        SyncVToMte3();
        DataCopyPad(wsGm[blockIdx_ * 2 * ctgChanStride], accSum, cp);
        DataCopyPad(wsGm[blockIdx_ * 2 * ctgChanStride + ctgChanStride], accSq, cp);
        SyncMte3ToMte2();
    }

    // 读全部核的局部和，向量折叠成全局 Σx / Σx²
    __aicore__ inline void ContigReduceAll()
    {
        LocalTensor<float> totSum = CtgSmall(BNR_CTG_ACC_SUM);
        LocalTensor<float> totSq = CtgSmall(BNR_CTG_TOT_SQ);
        LocalTensor<float> stage = ctgRedBuf.Get<float>();
        int32_t cCnt = static_cast<int32_t>(ctgRowLen);
        Duplicate(totSum, 0.0f, static_cast<int32_t>(ctgChanStride));
        Duplicate(totSq, 0.0f, static_cast<int32_t>(ctgChanStride));
        PipeBarrier<PIPE_V>();
        int64_t cores = BnrMax(usedCores, 1);
        int64_t perCore = 2 * ctgChanStride;
        int64_t chunk = BnrMax(ctgTile / BnrMax(perCore, 1), 1);
        int64_t base = 0;
        while (base < cores) {
            int64_t n = BnrMin(chunk, cores - base);
            DataCopyExtParams cp{1, static_cast<uint32_t>(n * perCore * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> pad{false, 0, 0, 0};
            DataCopyPad(stage, wsGm[base * perCore], cp, pad);
            SyncMte2ToV();
            for (int64_t j = 0; j < n; ++j) {
                Add(totSum, totSum, stage[j * perCore], cCnt);
                Add(totSq, totSq, stage[j * perCore + ctgChanStride], cCnt);
            }
            PipeBarrier<PIPE_V>();
            SyncVToMte2();
            base += n;
        }
    }

    // 训练态：mean/var/rstd + running_*/save_* 输出（按核切通道写出）
    __aicore__ inline void ContigFinalizeTraining()
    {
        LocalTensor<float> totSum = CtgSmall(BNR_CTG_ACC_SUM);
        LocalTensor<float> totSq = CtgSmall(BNR_CTG_TOT_SQ);
        LocalTensor<float> mean = CtgSmall(BNR_CTG_MEAN);
        LocalTensor<float> var = CtgSmall(BNR_CTG_VAR);
        LocalTensor<float> rstd = CtgSmall(BNR_CTG_RSTD);
        LocalTensor<float> t0 = CtgSmall(BNR_CTG_T0);
        LocalTensor<float> t1 = CtgSmall(BNR_CTG_T1);
        int32_t cCnt = static_cast<int32_t>(ctgRowLen);
        float invM = 1.0f / static_cast<float>(BnrMax(reduceCount, 1));
        Muls(mean, totSum, invM, cCnt);
        Muls(var, totSq, invM, cCnt);
        PipeBarrier<PIPE_V>();
        Mul(t0, mean, mean, cCnt);
        Sub(var, var, t0, cCnt);
        Maxs(var, var, 0.0f, cCnt);          // 数值保护：var ≥ 0
        Adds(t1, var, eps, cCnt);
        Sqrt(t1, t1, cCnt);
        PipeBarrier<PIPE_V>();
        Duplicate(t0, 1.0f, cCnt);
        Div(rstd, t0, t1, cCnt);
        PipeBarrier<PIPE_V>();
        CtgWriteStats(mean, var, rstd, true);
    }

    // 推理态：mean/rstd 直接取 running 统计
    __aicore__ inline void ContigFinalizeInfer()
    {
        LocalTensor<float> mean = CtgSmall(BNR_CTG_MEAN);
        LocalTensor<float> var = CtgSmall(BNR_CTG_VAR);
        LocalTensor<float> rstd = CtgSmall(BNR_CTG_RSTD);
        LocalTensor<float> t0 = CtgSmall(BNR_CTG_T0);
        LocalTensor<float> t1 = CtgSmall(BNR_CTG_T1);
        int32_t cCnt = static_cast<int32_t>(ctgRowLen);
        Adds(mean, CtgSmall(BNR_CTG_RM), 0.0f, cCnt);
        Adds(var, CtgSmall(BNR_CTG_RV), 0.0f, cCnt);
        PipeBarrier<PIPE_V>();
        Adds(t1, var, eps, cCnt);
        Sqrt(t1, t1, cCnt);
        Duplicate(t0, 1.0f, cCnt);
        Div(rstd, t0, t1, cCnt);
        PipeBarrier<PIPE_V>();
        CtgWriteStats(mean, var, rstd, false);
    }

    __aicore__ inline void CtgWriteStats(const LocalTensor<float> &mean, const LocalTensor<float> &var,
                                        const LocalTensor<float> &rstd, bool training)
    {
        // 通道统计只由 block 0 统一写出：通道偏移恒为 0，保证 VEC 指令访问的 UB 地址 32B 对齐
        // （按核切通道时 c0 不是 8 的倍数，会触发 "UB address accessed by the VEC instruction
        //   is not aligned"）。cNum ≤ 256，单核写出代价可忽略。
        if (blockIdx_ != 0) {
            return;
        }
        int64_t c0 = 0;
        int64_t n = cNum;
        if (n <= 0) {
            return;
        }
        LocalTensor<float> rm = CtgSmall(BNR_CTG_RM);
        LocalTensor<float> rv = CtgSmall(BNR_CTG_RV);
        LocalTensor<float> t0 = CtgSmall(BNR_CTG_T0);   // running_mean 结果
        LocalTensor<float> t1 = CtgSmall(BNR_CTG_T1);   // 乘子暂存
        LocalTensor<float> t2 = CtgSmall(BNR_CTG_T2);   // running_var 结果
        int32_t cnt = static_cast<int32_t>(n);
        float unbiased = (reduceCount > 1) ?
            static_cast<float>(reduceCount) / static_cast<float>(reduceCount - 1) : 1.0f;
        DataCopyExtParams cp{1, static_cast<uint32_t>(n * sizeof(float)), 0, 0, 0};
        // 注意：4 次 DataCopyPad 的源必须一直保持有效到 MTE3 真正读完，
        // 所以 running_mean / running_var 各用一个独立临时，且收尾用 SyncMte3ToV 挡住
        // 后续 VEC 对同一 UB 的覆盖（否则拷贝会读到被改写的临时，写出的统计量错位）。
        if (training) {
            Muls(t0, mean, momentum, cnt);
            Muls(t1, rm, 1.0f - momentum, cnt);
            Muls(t2, var, momentum * unbiased, cnt);
            PipeBarrier<PIPE_V>();
            Add(t0, t0, t1, cnt);
            Muls(t1, rv, 1.0f - momentum, cnt);
            PipeBarrier<PIPE_V>();
            Add(t2, t2, t1, cnt);
        } else {
            Adds(t0, rm, 0.0f, cnt);
            Adds(t2, rv, 0.0f, cnt);
        }
        PipeBarrier<PIPE_V>();
        SyncVToMte3();
        DataCopyPad(runningMeanOutGm[c0], t0, cp);
        DataCopyPad(runningVarOutGm[c0], t2, cp);
        DataCopyPad(saveMeanGm[c0], mean, cp);
        DataCopyPad(saveRstdGm[c0], rstd, cp);
        SyncMte3ToV();   // 等 MTE3 读完 t0/t2 后，后续 VEC 才能覆盖它们
    }

    // a/b 通道系数展开成整 tile 模板：[C] → 倍增复制 → [ctgRows, C]
    __aicore__ inline void CtgExpand(const LocalTensor<float> &buf, int64_t total, int64_t len0)
    {
        int64_t len = len0;
        while (len < total) {
            int64_t n = BnrMin(len, total - len);
            Adds(buf[len], buf, 0.0f, static_cast<int32_t>(n));
            PipeBarrier<PIPE_V>();
            len += n;
        }
    }

    __aicore__ inline void ContigBuildPatterns()
    {
        LocalTensor<float> patA = ctgPatABuf.Get<float>();
        LocalTensor<float> patB = ctgPatBBuf.Get<float>();
        LocalTensor<float> t0 = CtgSmall(BNR_CTG_T0);
        int32_t cCnt = static_cast<int32_t>(ctgRowLen);
        Mul(patA, CtgSmall(BNR_CTG_GAMMA), CtgSmall(BNR_CTG_RSTD), cCnt);   // a = gamma * rstd
        PipeBarrier<PIPE_V>();
        Mul(t0, CtgSmall(BNR_CTG_MEAN), patA, cCnt);
        Sub(patB, CtgSmall(BNR_CTG_BETA), t0, cCnt);                        // b = beta - mean * a
        PipeBarrier<PIPE_V>();
        CtgExpand(patA, ctgTile, static_cast<int64_t>(cCnt));
        CtgExpand(patB, ctgTile, static_cast<int64_t>(cCnt));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ContigNormalizePass()
    {
        LocalTensor<float> data = ctgDataBuf.Get<float>();
        LocalTensor<float> patA = ctgPatABuf.Get<float>();
        LocalTensor<float> patB = ctgPatBBuf.Get<float>();
        int64_t pos = ctgRowBegin;
        while (pos < ctgRowEnd) {
            int64_t rows = BnrMin(ctgRows, ctgRowEnd - pos);
            int64_t len = rows * ctgRowLen;
            int32_t cnt = static_cast<int32_t>(len);
            CtgCopyIn(pos * ctgRowLen, len);
            SyncMte2ToV();
            Mul(data, data, patA, cnt);
            PipeBarrier<PIPE_V>();
            Add(data, data, patB, cnt);
            PipeBarrier<PIPE_V>();
            Maxs(data, data, 0.0f, cnt);       // ReLU
            PipeBarrier<PIPE_V>();
            SyncVToMte3();
            CtgCopyOut(pos * ctgRowLen, len);
            SyncMte3ToMte2();
            pos += rows;
        }
    }

    __aicore__ inline void ContigProcess()
    {
        int64_t realBlock = static_cast<int64_t>(GetBlockIdx());
        bool active = (realBlock < BnrMax(usedCores, 1));
        if (active) {
            LoadCtgParams();
        }
        if (isTraining) {
            if (active) {
                ContigStatsPass();
                ContigPublish();
            }
            // 所有 block 都必须参与栅障
            PipeBarrier<PIPE_ALL>();
            GmBarrier();
            PipeBarrier<PIPE_ALL>();
            if (!active) {
                return;
            }
            ContigReduceAll();
            ContigFinalizeTraining();
        } else {
            if (!active) {
                return;
            }
            ContigFinalizeInfer();
        }
        ContigBuildPatterns();
        ContigNormalizePass();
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
    GlobalTensor<int32_t> barGm;   // 跨核栅障槽位（用户 workspace 末尾）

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
    TBuf<TPosition::VECCALC> ctgDataBuf;
    TBuf<TPosition::VECCALC> ctgPatABuf;
    TBuf<TPosition::VECCALC> ctgPatBBuf;
    TBuf<TPosition::VECCALC> ctgRedBuf;
    TBuf<TPosition::VECCALC> ctgSmallBuf;
    TBuf<TPosition::VECCALC> paramBuf;
    TBuf<TPosition::VECCALC> barBuf;    // 栅障读缓冲（usedCores*32B）
    TBuf<TPosition::VECCALC> barWrBuf;  // 栅障本核槽位（32B）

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
    int64_t blockIdx_ = 0;
    int64_t taskBegin = 0;
    int64_t taskCount = 0;
    int64_t paramWinLo = 0;
    int64_t paramWinChans = 0;
    int64_t paramWinStride = 0;
    bool paramWinOn = false;
    bool rowMode = false;
    bool contigMode = false;
    bool barOn = false;          // 跨核栅障是否可用（多核 + workspace 已分配）
    uint32_t syncToken = 0;      // 本次调用的栅障 token（host 下发）
    int64_t ctgRowLen = 0;
    int64_t ctgRows = 1;
    int64_t ctgTile = 0;
    int64_t ctgChanStride = 0;
    int64_t ctgRowBegin = 0;
    int64_t ctgRowEnd = 0;
    bool isTraining = true;
    float eps = 1e-5f;
    float momentum = 0.1f;
};
#endif // BATCHNORM_RELU_H
