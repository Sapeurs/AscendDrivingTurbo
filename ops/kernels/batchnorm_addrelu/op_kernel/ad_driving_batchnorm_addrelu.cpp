/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * AdDrivingBatchnormAddrelu（BatchNorm 训练态 + Add + ReLU）融合算子 Kernel。
 *
 * 数据视图：[aDim, cDim, bDim]，bDim = H*W，单通道元素数 m = aDim * bDim，
 *           (n, c, b) 的 GM 偏移 = (n * cDim + c) * bDim + b。
 *
 * 多核策略：按通道连续切分，每核独立负责 cp 个通道，通道间零依赖：
 *           -> 无 workspace、无跨核归约、无原子操作、无 SyncAll。
 *
 * 核内再按 `cg` 个通道一组处理：2D 拷贝的 blockCount 为 cg、blockLen = hwTile*4B，
 * 放大每通道的 DMA burst；分组只影响搬运粒度，统计/应用数学不变，仍无跨核同步。
 *
 * 计算分两段（x 必然读两遍：统计一遍 + 应用一遍）：
 *   阶段 A（统计）：以首 tile 均值平移基准 ref（小样本估计），
 *                  累加 Σ(x-ref) 与 Σ(x-ref)²，再合成
 *                  mu = ref + Σ(x-ref)/m、var = Σ(x-ref)²/m - (Σ(x-ref)/m)²；
 *                  写 running/save 统计量。
 *   阶段 B（应用）：out = relu((x - mu) * (rstd*gamma) + beta + identity)，
 *                  保持 golden 的运算顺序。不要改写成 x*scale + shift：
 *                  零方差/小方差时 scale = 1/sqrt(var+eps) 很大，x*scale 与 shift 会大幅抵消，
 *                  放大 fp32 绝对误差。
 *                  阶段 B 倒序遍历 HW tile，优先读阶段 A 刚读过的尾块，
 *                  提高 x 第二次读的 L2 命中率。
 *
 * 访存：阶段 A 读 x（1S），阶段 B 读 x + identity、写 out（3S），合计 4S；
 *       S 小于 L2 时阶段 B 的 x 读可部分命中，实际低于 4S。
 *       相比 BN + AddRelu 串联省掉 y 的写 + 读（2S）。
 *
 * 数值说明：
 *   - 统计：首 tile 均值平移后累加，避免 E[x²]-mu² 在小 m / 小方差下的抵消；
 *     ref 只用于平移，取 256 float 小样本即可（mu 的最终结果与 ref 取值无关）；
 *   - 应用：保持 golden 的 (x-mu)*(rstd*gamma)+beta 运算顺序，避免 scale/shift 抵消；
 *   - 归约：逐 tile 向量累加 + ReduceSum(AR) 行归约 + 标量合并，与 golden 的两遍扫描数学等价。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

using namespace AscendC;

namespace {
constexpr int64_t FLOAT_BYTES = 4;
constexpr int64_t ALIGN_FLOATS = 8; // 32B
constexpr int32_t BUFFER_NUM = 2;
constexpr uint16_t MAX_BLOCK_COUNT = 4095;
// ref 平移基准的采样长度（float）：只用于数值平移，1KB/通道足够，且显著缩短串行阶段
constexpr int64_t REF_SAMPLE_FLOATS = 256;

__aicore__ inline int64_t MinI64(int64_t a, int64_t b) { return a < b ? a : b; }
__aicore__ inline int64_t MaxI64(int64_t a, int64_t b) { return a > b ? a : b; }
__aicore__ inline int64_t AlignUpI64(int64_t x, int64_t a) { return (x + a - 1) / a * a; }

// 一次性同步：Set 后立即 Wait（同 pipe 保序 / 跨 pipe 依赖）
template <HardEvent event>
__aicore__ inline void SyncEvent() {
    auto eventId = GetTPipePtr()->FetchEventID(event);
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

__aicore__ inline void Fill1DCopyParams(DataCopyExtParams &cp, uint32_t blockLen) {
    cp.blockCount = 1;
    cp.blockLen = blockLen;
    cp.srcStride = 0;
    cp.dstStride = 0;
    cp.rsv = 0;
}

__aicore__ inline void FillNoPadParams(DataCopyPadExtParams<float> &pad) {
    pad.isPad = false;
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    pad.paddingValue = 0.0f;
}
} // namespace

class BatchnormAddreluKernel {
  public:
    __aicore__ inline BatchnormAddreluKernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR runningMean,
        GM_ADDR runningVar, GM_ADDR identity, GM_ADDR out, GM_ADDR runningMeanOut, GM_ADDR runningVarOut,
        GM_ADDR saveMean, GM_ADDR saveRstd, GM_ADDR workspace, const BatchnormAddreluTilingData &tilingData) {
        (void)workspace; // 无跨核归约，不需要用户 workspace

        aDim_ = tilingData.aDim;
        bDim_ = tilingData.bDim;
        cDim_ = MaxI64(tilingData.cDim, 0);
        totalM_ = tilingData.totalM;
        cpBase_ = tilingData.cpBase;
        cpTail_ = tilingData.cpTail;
        usedCores_ = tilingData.usedCores;
        hwTile_ = MaxI64(tilingData.hwTile, 1);
        alignedCols_ = MaxI64(tilingData.alignedCols, ALIGN_FLOATS);
        hwLoop_ = tilingData.hwLoop;
        eps_ = tilingData.eps;
        momentum_ = tilingData.momentum;

        int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        if (blockIdx >= usedCores_ || cDim_ <= 0) {
            cp_ = 0;
            return;
        }
        cp_ = cpBase_ + ((blockIdx < cpTail_) ? 1 : 0);
        c0_ = blockIdx * cpBase_ + MinI64(blockIdx, cpTail_);
        if (cp_ <= 0) {
            return;
        }
        // 通道分组：cg 由 host 决定（<= cp）；ncg = ceil(cp/cg)，最后一组可能不满
        cg_ = MaxI64(1, MinI64(tilingData.cg, cp_));
        ncg_ = (cp_ + cg_ - 1) / cg_;
        cpAlign_ = AlignUpI64(cp_, ALIGN_FLOATS);
        tileFloats_ = cg_ * alignedCols_;
        tileBytes_ = tileFloats_ * FLOAT_BYTES;

        int64_t totalElems = aDim_ * cDim_ * bDim_;
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x), totalElems);
        identityGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(identity), totalElems);
        outGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(out), totalElems);
        gammaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gamma), cDim_);
        betaGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(beta), cDim_);
        runningMeanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(runningMean), cDim_);
        runningVarGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(runningVar), cDim_);
        runningMeanOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(runningMeanOut), cDim_);
        runningVarOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(runningVarOut), cDim_);
        saveMeanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(saveMean), cDim_);
        saveRstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(saveRstd), cDim_);

        // 阶段 B 峰值 8 个 tile（inX 2 + inId 2 + out 2 + scale 1 + shift 1）
        // 阶段 A 峰值 7 个 tile（inX 2 + accSum 1 + accSq 1 + tmp 1 + reduceTmp 1 + 预留 1）
        // 统一按 11 个 tile 分配，host 侧按 12 个 tile 反算 hwTile（cg*hwTile <= tileElems）。
        // matA/matB/accSum/tmp 同时被 FinalizeStats 的 [cpAlign] 向量复用，按 max(tile, cpAlign) 分配。
        uint32_t calcBytes = static_cast<uint32_t>(MaxI64(tileFloats_, cpAlign_) * FLOAT_BYTES);
        uint32_t tileBytes = static_cast<uint32_t>(tileBytes_);
        pipe_.InitBuffer(inX_, BUFFER_NUM, tileBytes);
        pipe_.InitBuffer(inIdentity_, BUFFER_NUM, tileBytes);
        pipe_.InitBuffer(outQueue_, BUFFER_NUM, tileBytes);
        pipe_.InitBuffer(matABuf_, calcBytes);
        pipe_.InitBuffer(matBBuf_, calcBytes);
        pipe_.InitBuffer(accSumBuf_, calcBytes);
        pipe_.InitBuffer(tmpBuf_, calcBytes);
        pipe_.InitBuffer(reduceTmpBuf_, tileBytes);

        pipe_.InitBuffer(rowBuf_, static_cast<uint32_t>(5 * cpAlign_ * FLOAT_BYTES));
        pipe_.InitBuffer(paramBuf_, static_cast<uint32_t>(4 * cpAlign_ * FLOAT_BYTES));
        pipe_.InitBuffer(scaleBuf_, static_cast<uint32_t>(cpAlign_ * FLOAT_BYTES));
        pipe_.InitBuffer(statBuf_, static_cast<uint32_t>(4 * cpAlign_ * FLOAT_BYTES));

        matA_ = matABuf_.Get<float>();
        matB_ = matBBuf_.Get<float>();
        accSum_ = accSumBuf_.Get<float>();
        tmp_ = tmpBuf_.Get<float>();
        reduceTmp_ = reduceTmpBuf_.Get<uint8_t>();

        LocalTensor<float> row = rowBuf_.Get<float>();
        totalSum_ = row[0];
        totalSq_ = row[cpAlign_];
        rowSum_ = row[2 * cpAlign_];
        rowSq_ = row[3 * cpAlign_];
        ref_ = row[4 * cpAlign_];

        LocalTensor<float> param = paramBuf_.Get<float>();
        gamma_ = param[0];
        beta_ = param[cpAlign_];
        runningMean_ = param[2 * cpAlign_];
        runningVar_ = param[3 * cpAlign_];

        LocalTensor<float> scale = scaleBuf_.Get<float>();
        scale_ = scale[0];

        LocalTensor<float> stat = statBuf_.Get<float>();
        statMean_ = stat[0];
        statRstd_ = stat[cpAlign_];
        statRunningMean_ = stat[2 * cpAlign_];
        statRunningVar_ = stat[3 * cpAlign_];
    }

    __aicore__ inline void Process() {
        if (cp_ <= 0) {
            return;
        }
        if (totalM_ <= 0 || bDim_ <= 0 || hwLoop_ <= 0) {
            WriteEmptyStats();
            return;
        }

        ComputeRef();
        PhaseStats();
        FinalizeStats();
        // 应用段按通道组倒序推进：先处理统计阶段最后读过的通道组，并在组内倒序走 tile，
        // 让 x 的第二次读优先命中 L2。
        for (int64_t g = ncg_ - 1; g >= 0; --g) {
            int64_t base = g * cg_;
            int64_t cpg = MinI64(cg_, cp_ - base);
            if (cpg <= 0) {
                continue;
            }
            BuildAffineMats(base, cpg);
            PhaseApply(c0_ + base, cpg);
        }
    }

  private:
    // ------------------------------------------------------------------
    // 数据搬运
    // ------------------------------------------------------------------
    // GM -> UB：cpg 行，每行 [h0, h0+len)，UB 行跨度 alignedCols（32B 对齐）。
    //   len == bDim 且 alignedCols == bDim：cpg 个通道在 GM 上连续，合并成一次 1D 拷贝；
    //   len 32B 对齐：2D 拷贝（blockCount=cpg + dstStride），尾部 gap 由 ZeroTileTail 清零；
    //   len 非对齐：逐行 1D 拷贝，rightPadding 补到 32B（<= 7 个 float，满足硬件 <=32B 约束），
    //              剩余 gap 由 ZeroTileTail 从 32B 对齐位置清零。
    __aicore__ inline void CopyInTile(const GlobalTensor<float> &gm, TQue<TPosition::VECIN, BUFFER_NUM> &queue,
        int64_t c0g, int64_t cpg, int64_t n, int64_t h0, int64_t len) {
        LocalTensor<float> dst = queue.AllocTensor<float>();
        int64_t gmOffset = (n * cDim_ + c0g) * bDim_ + h0;
        DataCopyExtParams cp;
        DataCopyPadExtParams<float> pad;
        FillNoPadParams(pad);
        if (CanUseContiguous(len, cpg)) {
            Fill1DCopyParams(cp, static_cast<uint32_t>(cpg * len * FLOAT_BYTES));
            DataCopyPad(dst, gm[gmOffset], cp, pad);
        } else if (CanUse2D(len, cpg)) {
            cp.blockCount = static_cast<uint16_t>(cpg);
            cp.blockLen = static_cast<uint32_t>(len * FLOAT_BYTES);
            cp.srcStride = static_cast<uint32_t>((bDim_ - len) * FLOAT_BYTES);
            cp.dstStride = static_cast<uint32_t>((alignedCols_ - len) / ALIGN_FLOATS);
            cp.rsv = 0;
            DataCopyPad(dst, gm[gmOffset], cp, pad);
        } else {
            int64_t alignedLen = AlignUpI64(len, ALIGN_FLOATS);
            Fill1DCopyParams(cp, static_cast<uint32_t>(len * FLOAT_BYTES));
            pad.isPad = true;
            pad.leftPadding = 0;
            pad.rightPadding = static_cast<uint8_t>(alignedLen - len);
            pad.paddingValue = 0.0f;
            for (int64_t i = 0; i < cpg; ++i) {
                DataCopyPad(dst[i * alignedCols_], gm[gmOffset + i * bDim_], cp, pad);
            }
        }
        queue.EnQue(dst);
    }

    // UB -> GM：cpg 行，每行 [h0, h0+len)，UB 行跨度 alignedCols。
    __aicore__ inline void CopyOutTile(const LocalTensor<float> &src, int64_t c0g, int64_t cpg,
        int64_t n, int64_t h0, int64_t len) {
        int64_t gmOffset = (n * cDim_ + c0g) * bDim_ + h0;
        DataCopyExtParams cp;
        if (CanUseContiguous(len, cpg)) {
            Fill1DCopyParams(cp, static_cast<uint32_t>(cpg * len * FLOAT_BYTES));
            DataCopyPad(outGm_[gmOffset], src, cp);
        } else if (CanUse2D(len, cpg)) {
            cp.blockCount = static_cast<uint16_t>(cpg);
            cp.blockLen = static_cast<uint32_t>(len * FLOAT_BYTES);
            cp.srcStride = static_cast<uint32_t>((alignedCols_ - len) / ALIGN_FLOATS);
            cp.dstStride = static_cast<uint32_t>((bDim_ - len) * FLOAT_BYTES);
            cp.rsv = 0;
            DataCopyPad(outGm_[gmOffset], src, cp);
        } else {
            Fill1DCopyParams(cp, static_cast<uint32_t>(len * FLOAT_BYTES));
            for (int64_t i = 0; i < cpg; ++i) {
                DataCopyPad(outGm_[gmOffset + i * bDim_], src[i * alignedCols_], cp);
            }
        }
    }

    // 整行且行跨度无 padding：cpg 个通道在 GM/UB 上都连续，可合并成一次 1D DMA
    __aicore__ inline bool CanUseContiguous(int64_t len, int64_t cpg) const {
        return (len > 0) && (len == bDim_) && (alignedCols_ == bDim_) && (cpg > 0);
    }

    __aicore__ inline bool CanUse2D(int64_t len, int64_t cpg) const {
        return (len > 0) && (cpg <= static_cast<int64_t>(MAX_BLOCK_COUNT)) &&
               (len % ALIGN_FLOATS == 0);
    }

    // 把 [AlignUp(len, 8), alignedCols) 的 gap 清零（start 一定 32B 对齐）。
    // [len, AlignUp(len, 8)) 已由 DMA 的 rightPadding 补 0（2D 路径下 len 本身已对齐，无此区间）。
    __aicore__ inline void ZeroTileTail(const LocalTensor<float> &buf, int64_t len, int64_t rows) {
        int64_t from = AlignUpI64(len, ALIGN_FLOATS);
        if (from >= alignedCols_) {
            return;
        }
        int32_t pad = static_cast<int32_t>(alignedCols_ - from);
        for (int64_t i = 0; i < rows; ++i) {
            Duplicate(buf[i * alignedCols_ + from], 0.0f, pad);
        }
        PipeBarrier<PIPE_V>();
    }

    // 每行归约：src [rows, alignedCols] -> dst [rows]
    // srcInnerPad=false：UB 行跨度就是 alignedCols（已 32B 对齐），没有额外 padding。
    __aicore__ inline void ReduceRows(const LocalTensor<float> &src, const LocalTensor<float> &dst,
        int64_t rows) {
        uint32_t srcShape[2] = {static_cast<uint32_t>(rows), static_cast<uint32_t>(alignedCols_)};
        ReduceSum<float, Pattern::Reduce::AR, true>(dst, src, reduceTmp_, srcShape, false);
        PipeBarrier<PIPE_V>();
    }

    // ------------------------------------------------------------------
    // 阶段 A：统计（小样本均值平移，避免 E[x^2]-mu^2 的抵消）
    // ------------------------------------------------------------------
    // ref = 每通道首段小样本均值（1KB/通道；只影响平移，不影响 mu/var 的数学结果）
    // 按通道组搬运，保证不超出 cg 行的 tile 缓冲；ref_ 按本核局部通道下标 [0, cp) 存放。
    __aicore__ inline void ComputeRef() {
        int64_t len = MinI64(MinI64(REF_SAMPLE_FLOATS, hwTile_), bDim_);
        if (len <= 0) {
            return;
        }
        float invLen = 1.0f / static_cast<float>(len);
        for (int64_t g = 0; g < ncg_; ++g) {
            int64_t base = g * cg_;
            int64_t cpg = MinI64(cg_, cp_ - base);
            if (cpg <= 0) {
                break;
            }
            CopyInTile(xGm_, inX_, c0_ + base, cpg, 0, 0, len);
            LocalTensor<float> x = inX_.DeQue<float>();
            ZeroTileTail(x, len, cpg);
            ReduceRows(x, rowSum_, cpg);
            SyncEvent<HardEvent::V_S>();
            for (int64_t i = 0; i < cpg; ++i) {
                ref_.SetValue(base + i, rowSum_.GetValue(i) * invLen);
            }
            inX_.FreeTensor(x);
            PipeBarrier<PIPE_ALL>();
        }
    }

    // matA_ 行 i = -ref[base+i]（前 len 个元素），pad 保持 0；x 的 pad 也是 0
    __aicore__ inline void BuildRefMat(int64_t len, int64_t base, int64_t rows, int64_t groupFloats) {
        Duplicate(matA_, 0.0f, static_cast<int32_t>(groupFloats));
        for (int64_t i = 0; i < rows; ++i) {
            Adds(matA_[i * alignedCols_], matA_[i * alignedCols_], -ref_.GetValue(base + i),
                 static_cast<int32_t>(len));
        }
        PipeBarrier<PIPE_V>();
    }

    // 分组累加：ncg==1 时偏移 0 可用向量；分组偏移 g*cg 不保证 32B 对齐，走标量合并
    __aicore__ inline void AccumulateGroupSums(int64_t base, int64_t rows) {
        if (ncg_ <= 1) {
            Add(totalSum_, totalSum_, rowSum_, static_cast<int32_t>(rows));
            Add(totalSq_, totalSq_, rowSq_, static_cast<int32_t>(rows));
            PipeBarrier<PIPE_V>();
            return;
        }
        SyncEvent<HardEvent::V_S>();
        for (int64_t i = 0; i < rows; ++i) {
            totalSum_.SetValue(base + i, totalSum_.GetValue(base + i) + rowSum_.GetValue(i));
            totalSq_.SetValue(base + i, totalSq_.GetValue(base + i) + rowSq_.GetValue(i));
        }
        PipeBarrier<PIPE_ALL>(); // S -> V：下一 tile 的向量累加可见
    }

    __aicore__ inline void PhaseStats() {
        Duplicate(totalSum_, 0.0f, static_cast<int32_t>(cpAlign_));
        Duplicate(totalSq_, 0.0f, static_cast<int32_t>(cpAlign_));
        PipeBarrier<PIPE_V>();

        for (int64_t g = 0; g < ncg_; ++g) {
            int64_t base = g * cg_;
            int64_t cpg = MinI64(cg_, cp_ - base);
            if (cpg <= 0) {
                break;
            }
            int64_t c0g = c0_ + base;
            int64_t groupFloats = cpg * alignedCols_;

            for (int64_t t = 0; t < hwLoop_; ++t) {
                int64_t h0 = t * hwTile_;
                int64_t len = MinI64(hwTile_, bDim_ - h0);
                if (len <= 0) {
                    break;
                }
                BuildRefMat(len, base, cpg, groupFloats);
                Duplicate(accSum_, 0.0f, static_cast<int32_t>(groupFloats));
                Duplicate(matB_, 0.0f, static_cast<int32_t>(groupFloats)); // accSq 复用 matB_
                PipeBarrier<PIPE_V>();

                for (int64_t n = 0; n < aDim_; ++n) {
                    CopyInTile(xGm_, inX_, c0g, cpg, n, h0, len);
                    LocalTensor<float> x = inX_.DeQue<float>();
                    ZeroTileTail(x, len, cpg);
                    // d = x - ref
                    Add(tmp_, x, matA_, static_cast<int32_t>(groupFloats));
                    PipeBarrier<PIPE_V>();
                    Add(accSum_, accSum_, tmp_, static_cast<int32_t>(groupFloats));
                    PipeBarrier<PIPE_V>();
                    Mul(tmp_, tmp_, tmp_, static_cast<int32_t>(groupFloats));
                    PipeBarrier<PIPE_V>();
                    Add(matB_, matB_, tmp_, static_cast<int32_t>(groupFloats));
                    PipeBarrier<PIPE_V>();
                    inX_.FreeTensor(x);
                }

                // 本 HW 段在全部 n 上的 Σd / Σd²，累加到该通道的全局累加器
                ReduceRows(accSum_, rowSum_, cpg);
                ReduceRows(matB_, rowSq_, cpg);
                AccumulateGroupSums(base, cpg);
            }
        }
    }

    __aicore__ inline void LoadStatParams() {
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(cp_ * FLOAT_BYTES));
        DataCopyPadExtParams<float> pad;
        FillNoPadParams(pad);
        DataCopyPad(gamma_, gammaGm_[c0_], cp, pad);
        DataCopyPad(beta_, betaGm_[c0_], cp, pad);
        DataCopyPad(runningMean_, runningMeanGm_[c0_], cp, pad);
        DataCopyPad(runningVar_, runningVarGm_[c0_], cp, pad);
        SyncEvent<HardEvent::MTE2_S>();
    }

    __aicore__ inline void FinalizeStats() {
        LoadStatParams();
        SyncEvent<HardEvent::V_S>(); // 确保 totalSum_/totalSq_ 的向量累加完成

        const float invM = 1.0f / static_cast<float>(totalM_);
        const int32_t n = static_cast<int32_t>(cpAlign_);

        // P1a：Loop1 向量化（原每通道 2 次标量 SetValue → 2 次向量 Muls）。
        //   rowSum_ = totalSum_*invM（meanD = Σ(x-ref)/m）；matA_ = totalSq_*invM（E[(x-ref)²]）。
        //   totalSum_/totalSq_ 的 pad 在 PhaseStats 已清零，全量 cpAlign_ 读取安全，
        //   且 rowSum_/matA_ 的 pad 由本次 Muls 自然归零（原显式写 0 的 Loop2 可删）。
        Muls(rowSum_, totalSum_, invM, n);
        PipeBarrier<PIPE_V>();
        Muls(matA_, totalSq_, invM, n);
        PipeBarrier<PIPE_V>();
        // 下面的末循环（已向量化）会读取 ref_/gamma_/runningMean_/runningVar_ 的 pad 通道，
        // 它们的 pad 未被初始化，先清零避免把残留值带进逐通道运算（仅 cp_ 通道写出，pad 不落盘）。
        for (int64_t i = cp_; i < cpAlign_; ++i) {
            ref_.SetValue(i, 0.0f);
            gamma_.SetValue(i, 0.0f);
            runningMean_.SetValue(i, 0.0f);
            runningVar_.SetValue(i, 0.0f);
        }
        PipeBarrier<PIPE_ALL>(); // S -> V

        // var = E[x^2] - mu^2; rstd = 1 / sqrt(var + eps)
        Mul(rowSq_, rowSum_, rowSum_, n);
        PipeBarrier<PIPE_V>();
        Sub(matA_, matA_, rowSq_, n);
        PipeBarrier<PIPE_V>();
        Maxs(matA_, matA_, 0.0f, n); // 浮点噪声；数学上 var >= 0
        PipeBarrier<PIPE_V>();
        Adds(matA_, matA_, eps_, n);
        PipeBarrier<PIPE_V>();
        Sqrt(tmp_, matA_, n);
        PipeBarrier<PIPE_V>();
        Duplicate(rowSq_, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Div(rowSq_, rowSq_, tmp_, n); // rstd = 1 / sqrt(var + eps)
        PipeBarrier<PIPE_V>();
        SyncEvent<HardEvent::V_S>();

        const float unbiased = (totalM_ > 1) ?
            static_cast<float>(totalM_) / static_cast<float>(totalM_ - 1) : 1.0f;
        const float keep = 1.0f - momentum_;

        // P1a：末循环向量化（原每通道 ~12 次标量运算 → 固定 12 次向量运算，覆盖 cpAlign_ 通道）。
        //   逐项与标量版 bitwise 等价：标量 `*`/`-`/`+` 与向量 Muls/Mul/Sub/Add 同为
        //   独立 IEEE fp32 运算，且保持逐元素运算顺序：
        //     mu   = ref + meanD；scale = rstd * gamma；
        //     var  = totalSq*invM - meanD*meanD（clamp 到 0，等价标量 if(var<0)var=0）；
        //     running_mean = keep*rm + momentum_*mu；
        //     running_var  = keep*rv + (momentum_*var)*unbiased（先乘 momentum_ 再 unbiased，
        //                    与标量左结合 `momentum_ * var * unbiased` 顺序一致）。
        //   [需上板 A/B] 验证与标量保持一致（理论上 bitwise，理论见注释）。
        Add(statMean_, ref_, rowSum_, n);              // mu = ref + meanD
        PipeBarrier<PIPE_V>();
        Muls(statRstd_, rowSq_, 1.0f, n);              // rstd（x*1.0 精确拷贝）
        PipeBarrier<PIPE_V>();
        Mul(scale_, rowSq_, gamma_, n);                // scale = rstd * gamma
        PipeBarrier<PIPE_V>();

        Muls(matA_, totalSq_, invM, n);                // matA_ 复用：E[(x-ref)²]
        PipeBarrier<PIPE_V>();
        Mul(tmp_, rowSum_, rowSum_, n);                // meanD²
        PipeBarrier<PIPE_V>();
        Sub(matA_, matA_, tmp_, n);                    // var = E - meanD²
        PipeBarrier<PIPE_V>();
        Maxs(matA_, matA_, 0.0f, n);                   // clamp(var, 0)
        PipeBarrier<PIPE_V>();

        Muls(statRunningMean_, runningMean_, keep, n); // keep*rm
        PipeBarrier<PIPE_V>();
        Muls(tmp_, statMean_, momentum_, n);           // momentum_*mu
        PipeBarrier<PIPE_V>();
        Add(statRunningMean_, statRunningMean_, tmp_, n);
        PipeBarrier<PIPE_V>();

        Muls(statRunningVar_, runningVar_, keep, n);   // keep*rv
        PipeBarrier<PIPE_V>();
        Muls(tmp_, matA_, momentum_, n);               // momentum_*var
        PipeBarrier<PIPE_V>();
        Muls(tmp_, tmp_, unbiased, n);                 // *unbiased
        PipeBarrier<PIPE_V>();
        Add(statRunningVar_, statRunningVar_, tmp_, n);
        PipeBarrier<PIPE_V>();

        // 统计量缓冲已由上面的向量运算（V 管）写入，MTE3 读取前须等 V 完成
        // （原标量版用 S_MTE3；向量化后改为 V_MTE3）。
        SyncEvent<HardEvent::V_MTE3>();
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(cp_ * FLOAT_BYTES));
        DataCopyPad(runningMeanOutGm_[c0_], statRunningMean_, cp);
        DataCopyPad(runningVarOutGm_[c0_], statRunningVar_, cp);
        DataCopyPad(saveMeanGm_[c0_], statMean_, cp);
        DataCopyPad(saveRstdGm_[c0_], statRstd_, cp);
        SyncEvent<HardEvent::MTE3_V>();
        PipeBarrier<PIPE_ALL>();
    }

    // 每通道把 scale=rstd*gamma / beta / mu 广播成 [cpg, alignedCols]：
    //   out = (x - mu) * scale + beta + identity
    // 保持 golden 的运算顺序；matC 复用 accSum_（统计阶段已结束）。
    // base 为该组首通道在本核局部通道空间中的下标（= g*cg，scale_/beta_/statMean_ 按此索引）。
    __aicore__ inline void BuildAffineMats(int64_t base, int64_t rows) {
        for (int64_t i = 0; i < rows; ++i) {
            Duplicate(matA_[i * alignedCols_], scale_.GetValue(base + i), static_cast<int32_t>(alignedCols_));
            Duplicate(matB_[i * alignedCols_], beta_.GetValue(base + i), static_cast<int32_t>(alignedCols_));
            Duplicate(accSum_[i * alignedCols_], statMean_.GetValue(base + i),
                      static_cast<int32_t>(alignedCols_));
        }
        PipeBarrier<PIPE_V>();
    }

    // ------------------------------------------------------------------
    // 阶段 B：应用（倒序遍历 tile，提高 x 二次读的 L2 命中率）
    // ------------------------------------------------------------------
    __aicore__ inline void PhaseApply(int64_t c0g, int64_t cpg) {
        int64_t groupFloats = cpg * alignedCols_;
        for (int64_t t = hwLoop_ - 1; t >= 0; --t) {
            int64_t h0 = t * hwTile_;
            int64_t len = MinI64(hwTile_, bDim_ - h0);
            if (len <= 0) {
                continue;
            }
            for (int64_t n = 0; n < aDim_; ++n) {
                CopyInTile(xGm_, inX_, c0g, cpg, n, h0, len);
                CopyInTile(identityGm_, inIdentity_, c0g, cpg, n, h0, len);
                LocalTensor<float> x = inX_.DeQue<float>();
                LocalTensor<float> id = inIdentity_.DeQue<float>();
                LocalTensor<float> o = outQueue_.AllocTensor<float>();
                ZeroTileTail(x, len, cpg);
                ZeroTileTail(id, len, cpg);

                Sub(o, x, accSum_, static_cast<int32_t>(groupFloats)); // x - mu
                PipeBarrier<PIPE_V>();
                Mul(o, o, matA_, static_cast<int32_t>(groupFloats));   // * (rstd*gamma)
                PipeBarrier<PIPE_V>();
                Add(o, o, matB_, static_cast<int32_t>(groupFloats));   // + beta
                PipeBarrier<PIPE_V>();
                Add(o, o, id, static_cast<int32_t>(groupFloats));      // + identity
                PipeBarrier<PIPE_V>();
                Maxs(o, o, 0.0f, static_cast<int32_t>(groupFloats));
                PipeBarrier<PIPE_V>();

                outQueue_.EnQue(o);
                inX_.FreeTensor(x);
                inIdentity_.FreeTensor(id);

                LocalTensor<float> outLocal = outQueue_.DeQue<float>();
                CopyOutTile(outLocal, c0g, cpg, n, h0, len);
                outQueue_.FreeTensor(outLocal);
            }
        }
    }

    // ------------------------------------------------------------------
    // 空输入（m == 0）：统计量按约定回填，running 不变
    // ------------------------------------------------------------------
    __aicore__ inline void WriteEmptyStats() {
        LoadStatParams();
        const int32_t n = static_cast<int32_t>(ALIGN_FLOATS);
        Duplicate(tmp_, eps_, n);
        PipeBarrier<PIPE_V>();
        Sqrt(tmp_, tmp_, n);
        PipeBarrier<PIPE_V>();
        Duplicate(rowSq_, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Div(rowSq_, rowSq_, tmp_, n);
        PipeBarrier<PIPE_V>();
        SyncEvent<HardEvent::V_S>();
        const float rstd = rowSq_.GetValue(0);
        for (int64_t i = 0; i < cp_; ++i) {
            statMean_.SetValue(i, 0.0f);
            statRstd_.SetValue(i, rstd);
            statRunningMean_.SetValue(i, runningMean_.GetValue(i));
            statRunningVar_.SetValue(i, runningVar_.GetValue(i));
        }
        SyncEvent<HardEvent::S_MTE3>();
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(cp_ * FLOAT_BYTES));
        DataCopyPad(runningMeanOutGm_[c0_], statRunningMean_, cp);
        DataCopyPad(runningVarOutGm_[c0_], statRunningVar_, cp);
        DataCopyPad(saveMeanGm_[c0_], statMean_, cp);
        DataCopyPad(saveRstdGm_[c0_], statRstd_, cp);
        SyncEvent<HardEvent::MTE3_V>();
    }

  private:
    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inX_;
    TQue<TPosition::VECIN, BUFFER_NUM> inIdentity_;
    TQue<TPosition::VECOUT, BUFFER_NUM> outQueue_;

    TBuf<TPosition::VECCALC> matABuf_;
    TBuf<TPosition::VECCALC> matBBuf_;
    TBuf<TPosition::VECCALC> accSumBuf_;
    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> reduceTmpBuf_;
    TBuf<TPosition::VECCALC> rowBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;
    TBuf<TPosition::VECCALC> scaleBuf_;
    TBuf<TPosition::VECCALC> statBuf_;

    LocalTensor<float> matA_;
    LocalTensor<float> matB_;
    LocalTensor<float> accSum_;
    LocalTensor<float> tmp_;
    LocalTensor<uint8_t> reduceTmp_;
    LocalTensor<float> totalSum_;
    LocalTensor<float> totalSq_;
    LocalTensor<float> rowSum_;
    LocalTensor<float> rowSq_;
    LocalTensor<float> ref_;
    LocalTensor<float> gamma_;
    LocalTensor<float> beta_;
    LocalTensor<float> runningMean_;
    LocalTensor<float> runningVar_;
    LocalTensor<float> scale_;
    LocalTensor<float> statMean_;
    LocalTensor<float> statRstd_;
    LocalTensor<float> statRunningMean_;
    LocalTensor<float> statRunningVar_;

    GlobalTensor<float> xGm_;
    GlobalTensor<float> identityGm_;
    GlobalTensor<float> outGm_;
    GlobalTensor<float> gammaGm_;
    GlobalTensor<float> betaGm_;
    GlobalTensor<float> runningMeanGm_;
    GlobalTensor<float> runningVarGm_;
    GlobalTensor<float> runningMeanOutGm_;
    GlobalTensor<float> runningVarOutGm_;
    GlobalTensor<float> saveMeanGm_;
    GlobalTensor<float> saveRstdGm_;

    int64_t aDim_ = 0;
    int64_t bDim_ = 0;
    int64_t cDim_ = 0;
    int64_t totalM_ = 0;
    int64_t cpBase_ = 0;
    int64_t cpTail_ = 0;
    int64_t usedCores_ = 0;
    int64_t hwTile_ = 1;
    int64_t alignedCols_ = ALIGN_FLOATS;
    int64_t hwLoop_ = 0;
    int64_t cp_ = 0;
    int64_t c0_ = 0;
    int64_t cg_ = 1;
    int64_t ncg_ = 1;
    int64_t cpAlign_ = ALIGN_FLOATS;
    int64_t tileFloats_ = 0;
    int64_t tileBytes_ = 0;
    float eps_ = 1e-5f;
    float momentum_ = 0.1f;
};

extern "C" __global__ __aicore__ void ad_driving_batchnorm_addrelu(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta,
    GM_ADDR running_mean, GM_ADDR running_var, GM_ADDR identity, GM_ADDR out, GM_ADDR running_mean_out,
    GM_ADDR running_var_out, GM_ADDR save_mean, GM_ADDR save_rstd, GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(tilingData, tiling);
    BatchnormAddreluKernel kernel;
    kernel.Init(x, gamma, beta, running_mean, running_var, identity, out, running_mean_out, running_var_out,
        save_mean, save_rstd, workspace, tilingData);
    kernel.Process();
}
