/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * ReluGrad + BatchNormGradV3(training) 融合算子 Kernel（两遍计算 + 跨核通道归约）。
 *
 * 数据视图：[aDim, cDim, bDim]，单通道元素数 m = aDim * bDim，
 *           (a, c, b) 的 GM 偏移 = (a * cDim + c) * bDim + b。
 *
 * 阶段 1（reduce）：把每个通道按元素序拆成 splitCore 份，每核处理若干 (channel, part) 任务，
 *                   计算 masked = grad * (relu > 0)、Σ masked、Σ masked*(x-mean)*rstd，
 *                   局部和写入 workspace（每任务 8 float 槽位）。
 * 阶段 2（fold）  ：splitCore > 1 时 SyncAll 后各核协作把 C*splitCore 个局部和折叠成每通道 2 个总数；
 *                   splitCore == 1 时通道不跨核，各核只折叠自己的通道，无需屏障。
 * 阶段 3（update）：重新读 grad/relu/x，按总数计算 dx；part0 的核顺带写 dweight/dbias。
 *
 * 访存量：阶段 1 读 grad/relu/x（3N），阶段 3 读 grad/relu/x + 写 dx（4N），合计 7N。
 *
 * route 分派（host 按 shape 自动选择）：
 *   route 1（图像，默认）：tile 允许跨 aDim 行，一次 2D DataCopyPad 覆盖 rows 行
 *     （rows = min(tileElems / alignUp(bDim,8), 4095)）；bDim > tileElems 时退化为行内切 tile。
 *   route 2（点云 / 极小 bDim）：[C, bDim] 能整体放进 UB 时，每核负责一段连续 a 行，
 *     一次 1D 搬运拿到 rows*C*bDim 个连续元素；归约在 UB 内按位置累加，末尾用
 *     ReduceSum(AR) 按 [rows*C, bDim] 行归约，再经 SyncAll + 跨核标量合并得到每通道总数。
 *   route 3（逐通道 UCache）：通道内两遍计算，DYHAT(+XMU) 常驻 UB，省掉 pass2 的 GM 读。
 *
 * UB 预算由 host 按 44.125 B/元素（含 2 缓冲）反算 tileElems（64 对齐）。
 */
#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

#if defined(__CCE_AICORE__) && (__CCE_AICORE__ == 310) && !defined(BNGR_DISABLE_REGBASE)
#include "relugrad_batchnormgrad_regbase.h"
#define BNGR_REGBASE_ON 1
#else
#define BNGR_REGBASE_ON 0
#endif

using namespace AscendC;

namespace {
constexpr int64_t CMP_ALIGN = 64;      // Compare/Compares 的 calCount 需 256B(64 float) 对齐
constexpr int64_t WS_SLOT = 8;         // workspace 每个局部和槽位占用 8 个 float（32B）
constexpr int64_t PARAM_WIN = 256;     // 参数 / 通道总数常驻窗口（通道数）
constexpr int64_t RED_BATCH = 8;       // 折叠阶段每批处理的通道数
constexpr int64_t PARTIAL_BATCH = 8;   // 局部和批量落盘的任务数
constexpr int32_t BUFFER_NUM = 2;
constexpr int64_t MIN_TILE_ELEMS = 64;
constexpr int64_t RED_BUF_FLOATS = 8 * 256;      // 折叠 / dweight / route2 归约缓冲（float 数）
constexpr int64_t PARTIAL_BUF_FLOATS = PARTIAL_BATCH * WS_SLOT;
constexpr int64_t SCALAR_BUF_FLOATS = 2 * 256;   // 标量 staging（route2 同时放 a1/a2）
constexpr int64_t MAX_BLOCK_COUNT = 4095;        // DataCopyExtParams.blockCount 上限
constexpr int64_t RED_HALF = 1024;               // route2 两个行归约结果在 redT_ 中的间隔
constexpr int64_t ALIGN_FLOATS = 8;              // 32B

// route：1=行优先 2D 跨行 tile；2=按 a 行连续切核；3=逐通道 UCache（4N/5N）
constexpr int64_t ROUTE_ROW_2D = 1;
constexpr int64_t ROUTE_CONTIG = 2;
constexpr int64_t ROUTE_CACHED = 3;

__aicore__ inline int64_t MinI64(int64_t a, int64_t b) { return a < b ? a : b; }
__aicore__ inline int64_t MaxI64(int64_t a, int64_t b) { return a > b ? a : b; }
__aicore__ inline int64_t AlignUpI64(int64_t x, int64_t y) { return (x + y - 1) / y * y; }

// 一次性同步：Set 后立即 Wait（同 pipe 保序 / 跨 pipe 依赖）
template <HardEvent event>
__aicore__ inline void SyncEvent() {
    auto eventId = GetTPipePtr()->FetchEventID(event);
    SetFlag<event>(eventId);
    WaitFlag<event>(eventId);
}

__aicore__ inline void FillNoPadParams(DataCopyPadExtParams<float> &pad) {
    pad.isPad = false;
    pad.leftPadding = 0;
    pad.rightPadding = 0;
    pad.paddingValue = 0.0f;
}

__aicore__ inline void Fill1DCopyParams(DataCopyExtParams &cp, uint32_t blockLen) {
    cp.blockCount = 1;
    cp.blockLen = blockLen;
    cp.srcStride = 0;
    cp.dstStride = 0;
    cp.rsv = 0;
}
} // namespace

class RelugradBatchnormgradKernel {
  public:
    __aicore__ inline RelugradBatchnormgradKernel() = default;

    __aicore__ inline void Init(GM_ADDR gradReluOut, GM_ADDR reluOut, GM_ADDR x, GM_ADDR weight,
        GM_ADDR saveMean, GM_ADDR saveRstd, GM_ADDR dx, GM_ADDR dweight, GM_ADDR dbias, GM_ADDR workspace,
        const RelugradBatchnormgradTilingData &tilingData) {
        aDim_ = tilingData.aDim;
        bDim_ = MaxI64(tilingData.bDim, 1);
        cDim_ = tilingData.cDim;
        totalM_ = tilingData.totalM;
        splitCore_ = MaxI64(tilingData.splitCore, 1);
        totalTasks_ = tilingData.totalTasks;
        tasksPerCore_ = tilingData.tasksPerCore;
        tasksTail_ = tilingData.tasksTail;
        redPerCore_ = tilingData.redPerCore;
        redTail_ = tilingData.redTail;
        route_ = tilingData.route;
        usedCores_ = MaxI64(tilingData.usedCores, 1);
        tileElems_ = MaxI64(tilingData.tileElems, MIN_TILE_ELEMS);
        cacheMode_ = tilingData.cacheMode;
        cacheElems_ = tilingData.cacheElems;
        maskMode_ = tilingData.maskMode;
        maskSlotFloats_ = tilingData.maskSlotFloats;
        maskTiles_ = tilingData.maskTiles;
        maskWsOffset_ = tilingData.maskWsOffset;
        wsPartFloats_ = tilingData.wsPartFloats;
        wsFloats_ = MaxI64(tilingData.userWsFloats, 1);
        invM_ = (totalM_ > 0) ? (1.0f / static_cast<float>(totalM_)) : 0.0f;
        blockIdx_ = static_cast<int64_t>(GetBlockIdx());

        // ---- tile 形状推导 ----
        // route 2：[C, bDim] 一整行连续处理；不满足“整行能放进 UB”时安全回退 route 1
        ctgRow_ = cDim_ * bDim_;
        cDimAlign_ = AlignUpI64(cDim_, ALIGN_FLOATS);
        bool ctgRowsOk = (ctgRow_ > 0) && (ctgRow_ <= tileElems_) &&
                         ((tileElems_ / MaxI64(ctgRow_, 1)) * cDim_ <= 255);
        if (route_ == ROUTE_CONTIG && !ctgRowsOk) {
            route_ = ROUTE_ROW_2D;
        }
        // route 1/3：一个 tile 覆盖 rowsPerTile 个连续行（每行 bDim，UB 行跨度 rowStride）
        rowStride_ = AlignUpI64(bDim_, ALIGN_FLOATS);
        if (bDim_ <= tileElems_) {
            rowMode_ = true;
            int64_t maxRows = tileElems_ / rowStride_;
            rowsPerTile_ = MinI64(MaxI64(maxRows, 1), MAX_BLOCK_COUNT);
            tileCount_ = AlignUpI64(rowsPerTile_ * rowStride_, CMP_ALIGN);
        } else {
            // 行比 UB tile 还长：行内切 tile
            rowMode_ = false;
            rowsPerTile_ = 1;
            tileCount_ = tileElems_;
        }
        // route 3 的累加器只需覆盖“通道长度”和“单 tile”中较小者
        accLen_ = MinI64(tileCount_, AlignUpI64(MaxI64(totalM_, 1), CMP_ALIGN));
        if (route_ == ROUTE_CONTIG && ctgRow_ > 0) {
            ctgRows_ = MaxI64(tileElems_ / ctgRow_, 1);
            ctgTile_ = ctgRows_ * ctgRow_;
            ctgCnt_ = AlignUpI64(ctgTile_, CMP_ALIGN);
        }
        // P1c：accDy/accX 连续排布（accXT_ = accDyT_[accPairStride_]）。行距取“归约行长”，
        // 使双 ReduceSum 可合并成单次 2D ReduceSum(AR, srcInnerPad=false)。route2 不合并
        // （ReduceContigSums 本就是 2D），stride 取 tileElems_ 保证两个累加器（含 phase2
        // 复用 ctgCnt_ 的 BuildDxPatterns）不重叠。
        if (route_ == ROUTE_CACHED) {
            accPairStride_ = accLen_;
        } else if (route_ == ROUTE_CONTIG) {
            accPairStride_ = tileElems_;
        } else {
            accPairStride_ = tileCount_;
        }

        int64_t totalElems = aDim_ * cDim_ * bDim_;
        gradGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(gradReluOut), totalElems);
        reluGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(reluOut), totalElems);
        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(x), totalElems);
        dxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dx), totalElems);
        weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(weight), cDim_);
        saveMeanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(saveMean), cDim_);
        saveRstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(saveRstd), cDim_);
        dweightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dweight), cDim_);
        dbiasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(dbias), cDim_);

        wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(GetUserWorkspace(workspace)), wsFloats_);
        int64_t maskBaseFloats = MaxI64(maskWsOffset_, 0);
        int64_t maskBytesTotal = MaxI64((wsFloats_ - maskBaseFloats) * static_cast<int64_t>(sizeof(float)), 1);
        wsMaskGm_.SetGlobalBuffer(
            reinterpret_cast<__gm__ uint8_t *>(GetUserWorkspace(workspace)) + maskBaseFloats * sizeof(float),
            maskBytesTotal);

        // 统一按 tileElems_ 分配（各 route 的单 tile 元素数都不超过它）
        uint32_t bufBytes = static_cast<uint32_t>(tileElems_ * sizeof(float));
        pipe_.InitBuffer(inGrad_, BUFFER_NUM, bufBytes);
        pipe_.InitBuffer(inRelu_, BUFFER_NUM, bufBytes);
        pipe_.InitBuffer(inX_, BUFFER_NUM, bufBytes);
        pipe_.InitBuffer(tmpBuf_, bufBytes);
        pipe_.InitBuffer(accPairBuf_, static_cast<uint32_t>(2 * accPairStride_) * sizeof(float));
        pipe_.InitBuffer(reduceWorkBuf_, bufBytes);
        pipe_.InitBuffer(maskBuf_, static_cast<uint32_t>(tileElems_ / 8 + 64));
        pipe_.InitBuffer(paramBuf_, static_cast<uint32_t>(3 * PARAM_WIN * sizeof(float)));
        pipe_.InitBuffer(scalarBuf_, static_cast<uint32_t>(SCALAR_BUF_FLOATS * sizeof(float)));
        if (route_ == ROUTE_CACHED) {
            pipe_.InitBuffer(outDx2_, 2, bufBytes);       // cache 路径：输出双缓冲
            pipe_.InitBuffer(chanOutBuf_, static_cast<uint32_t>(2 * PARAM_WIN * sizeof(float)));
            pipe_.InitBuffer(dyHatCacheBuf_, static_cast<uint32_t>(cacheElems_ * sizeof(float)));
            if (cacheMode_ == 2) {
                pipe_.InitBuffer(xmuCacheBuf_, static_cast<uint32_t>(cacheElems_ * sizeof(float)));
            }
        } else {
            pipe_.InitBuffer(outDx_, 1, bufBytes);
            pipe_.InitBuffer(totalBuf_, static_cast<uint32_t>(2 * PARAM_WIN * sizeof(float)));
            pipe_.InitBuffer(redBuf_, static_cast<uint32_t>(RED_BUF_FLOATS * sizeof(float)));
            pipe_.InitBuffer(partialBuf_, static_cast<uint32_t>(PARTIAL_BUF_FLOATS * sizeof(float)));
        }

        tmpT_ = tmpBuf_.Get<float>();
        accDyT_ = accPairBuf_.Get<float>();
        accXT_ = accDyT_[accPairStride_];   // P1c：连续 [2, accPairStride_] 的第二行
        reduceWorkT_ = reduceWorkBuf_.Get<float>();
        reduceWorkU8T_ = reduceWorkBuf_.Get<uint8_t>();
        maskT_ = maskBuf_.Get<uint8_t>();
        paramT_ = paramBuf_.Get<float>();
        scalarT_ = scalarBuf_.Get<float>();
        if (route_ == ROUTE_CACHED) {
            chanOutT_ = chanOutBuf_.Get<float>();
            dyHatCacheT_ = dyHatCacheBuf_.Get<float>();
            if (cacheMode_ == 2) {
                xmuCacheT_ = xmuCacheBuf_.Get<float>();
            }
        } else {
            totalT_ = totalBuf_.Get<float>();
            redT_ = redBuf_.Get<float>();
            partialT_ = partialBuf_.Get<float>();
        }
    }

    __aicore__ inline void Process() {
        if (cDim_ <= 0) {
            return;
        }
        if (route_ == ROUTE_CACHED) {
            ProcessCached();
            return;
        }
        if (route_ == ROUTE_CONTIG) {
            ProcessContig();
            return;
        }
        if (totalTasks_ <= 0) {
            if (blockIdx_ == 0) {
                FillZeroChannelVectors();
            }
            return;
        }

        int64_t taskBegin = blockIdx_ * tasksPerCore_ + MinI64(blockIdx_, tasksTail_);
        int64_t taskCount = tasksPerCore_ + ((blockIdx_ < tasksTail_) ? 1 : 0);
        int64_t taskEnd = taskBegin + taskCount;

        PhaseReduce(taskBegin, taskCount);

        if (splitCore_ > 1) {
            PipeBarrier<PIPE_ALL>();
            SyncAll();                    // 所有核的局部和必须全部落盘
            PipeBarrier<PIPE_ALL>();
            PhaseFoldAll();               // 协作折叠全部通道
            PipeBarrier<PIPE_ALL>();
            SyncAll();
            PipeBarrier<PIPE_ALL>();
        } else {
            PipeBarrier<PIPE_ALL>();
            PhaseFoldOwn(taskBegin, taskCount);
            PipeBarrier<PIPE_ALL>();
        }

        // dweight / dbias：每个通道只有 part0 的持有核写一次
        if (taskCount > 0) {
            int64_t ownLo = (taskBegin + splitCore_ - 1) / splitCore_;
            int64_t ownHi = MinI64(cDim_, (taskEnd - 1) / splitCore_ + 1);
            if (ownLo < ownHi) {
                WriteChannelGradVectors(ownLo, ownHi);
            }
        }

        // pass1 的 mask 是 MTE3 写 GM，pass2 由 MTE2 读回；同核内需要 MTE3_MTE2 事件保序
        if (maskMode_ != 0) {
            SyncEvent<HardEvent::MTE3_MTE2>();
        }

        PhaseUpdate(taskBegin, taskCount);
    }

  private:
    // ---------------- mask 落盘辅助 ----------------
    __aicore__ inline void WaitMaskPending() {
        if (maskPending_) {
            SyncEvent<HardEvent::MTE3_V>();
            maskPending_ = false;
        }
    }

    // route1/2：每个 tile 固定槽位（pass1/pass2 的 tile 顺序一致，槽位一一对应）
    __aicore__ inline int64_t RowMaskByteOffset(int64_t taskIdx, int64_t tileOrd) const {
        if (!maskMode_) {
            return -1;
        }
        return (taskIdx * maskTiles_ + tileOrd) * maskSlotFloats_ * static_cast<int64_t>(sizeof(float));
    }

    __aicore__ inline int64_t CoreMaskByteOffset(int64_t tileOrd) const {
        if (!maskMode_) {
            return -1;
        }
        return (blockIdx_ * maskTiles_ + tileOrd) * maskSlotFloats_ * static_cast<int64_t>(sizeof(float));
    }

    __aicore__ inline void StoreMaskTile(int64_t byteOff, int64_t cnt) {
        if (byteOff < 0) {
            return;
        }
        SyncEvent<HardEvent::V_MTE3>();
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(cnt / 8));
        DataCopyPad(wsMaskGm_[byteOff], maskT_, cp);
        maskPending_ = true;
    }

    __aicore__ inline void LoadMaskTile(int64_t byteOff, int64_t cnt) {
        if (byteOff < 0) {
            return;
        }
        // maskT_ 被逐 tile 复用：上一 tile 的 Select(V) 可能仍在读该 buffer，
        // 必须先等 V 完成再让 MTE2 覆盖，否则会读到下一 tile 的 mask（dx 局部错）。
        SyncEvent<HardEvent::V_MTE2>();
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(cnt / 8));
        DataCopyPadExtParams<uint8_t> pad;
        pad.isPad = false;
        pad.leftPadding = 0;
        pad.rightPadding = 0;
        pad.paddingValue = 0;
        DataCopyPad(maskT_, wsMaskGm_[byteOff], cp, pad);
        SyncEvent<HardEvent::MTE2_V>(); // mask 就绪后再 Select
    }

    // ==================================================================
    // 搬运：行优先，一次覆盖多行
    // ==================================================================
    // GM -> UB：rows 行，每行 [len]，UB 行跨度 ubRowStride（route 1 为 rowStride_；
    //           长行模式传 0，表示单行紧排）。
    //   len % 8 == 0：2D 一次搬运（srcStride 为 GM 字节间隔，UB 侧 rows 紧排）
    //   len % 8 != 0：逐行 1D + rightPadding ≤ 32B（满足硬件单次 padding 上限）
    __aicore__ inline void CopyRowsToUb(const LocalTensor<float> &dst, const GlobalTensor<float> &gm,
        int64_t gmOffset, int64_t rows, int64_t len, int64_t ubRowStride) {
        if (rows > 1 && (len % ALIGN_FLOATS == 0) && (ubRowStride == len)) {
            DataCopyExtParams cp;
            cp.blockCount = static_cast<uint16_t>(rows);
            cp.blockLen = static_cast<uint32_t>(len * sizeof(float));
            cp.srcStride = static_cast<uint32_t>((cDim_ * bDim_ - len) * sizeof(float));
            cp.dstStride = 0;
            cp.rsv = 0;
            DataCopyPadExtParams<float> pad;
            FillNoPadParams(pad);
            DataCopyPad(dst, gm[gmOffset], cp, pad);
            return;
        }
        int64_t padTo32B = AlignUpI64(len, ALIGN_FLOATS);
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(len * sizeof(float)));
        DataCopyPadExtParams<float> pad;
        pad.isPad = true;
        pad.leftPadding = 0;
        pad.rightPadding = static_cast<uint8_t>(padTo32B - len);
        pad.paddingValue = 0.0f;
        for (int64_t r = 0; r < rows; ++r) {
            int64_t dstOff = (ubRowStride > 0) ? r * ubRowStride : 0;
            int64_t srcOff = gmOffset + r * cDim_ * bDim_;
            DataCopyPad(dst[dstOff], gm[srcOff], cp, pad);
        }
    }

    // UB -> GM：与 CopyRowsToUb 对称
    __aicore__ inline void CopyRowsToGm(const GlobalTensor<float> &gm, int64_t gmOffset,
        const LocalTensor<float> &src, int64_t rows, int64_t len, int64_t ubRowStride) {
        if (rows > 1 && (len % ALIGN_FLOATS == 0) && (ubRowStride == len)) {
            DataCopyExtParams cp;
            cp.blockCount = static_cast<uint16_t>(rows);
            cp.blockLen = static_cast<uint32_t>(len * sizeof(float));
            cp.srcStride = 0;                    // UB 行跨度 = len（32B 对齐），紧排
            cp.dstStride = static_cast<uint32_t>((cDim_ * bDim_ - len) * sizeof(float));
            cp.rsv = 0;
            DataCopyPad(gm[gmOffset], src, cp);
            return;
        }
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(len * sizeof(float)));
        for (int64_t r = 0; r < rows; ++r) {
            int64_t srcOff = (ubRowStride > 0) ? r * ubRowStride : 0;
            int64_t dstOff = gmOffset + r * cDim_ * bDim_;
            DataCopyPad(gm[dstOff], src[srcOff], cp);
        }
    }

    // 把 tail 区域补 0，保证 Compare/Select 的 64 元素 calCount 内全部是有效值或 0。
    //   rowStride > 0：先补每行尾部 gap，再补 [rows*rowStride, cnt)；
    //   rowStride == 0（长行模式）：直接补 [alignUp(len,8), cnt)。
    __aicore__ inline void ZeroRowsTail(const LocalTensor<float> &gradLocal, const LocalTensor<float> &reluLocal,
        const LocalTensor<float> &xLocal, int64_t rows, int64_t len, int64_t rowStride, int64_t cnt) {
        int64_t rowEnd = (rowStride > 0) ? rowStride : len;
        int64_t from = AlignUpI64(len, ALIGN_FLOATS);
        if (from < rowEnd) {
            int32_t pad = static_cast<int32_t>(rowEnd - from);
            for (int64_t r = 0; r < rows; ++r) {
                int64_t base = r * rowEnd + from;
                Duplicate(gradLocal[base], 0.0f, pad);
                Duplicate(reluLocal[base], 0.0f, pad);
                Duplicate(xLocal[base], 0.0f, pad);
            }
        }
        int64_t tailFrom = (rowStride > 0) ? rows * rowStride : AlignUpI64(len, ALIGN_FLOATS);
        if (tailFrom < cnt) {
            int32_t pad = static_cast<int32_t>(cnt - tailFrom);
            Duplicate(gradLocal[tailFrom], 0.0f, pad);
            Duplicate(reluLocal[tailFrom], 0.0f, pad);
            Duplicate(xLocal[tailFrom], 0.0f, pad);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInRows(int64_t gmOffset, int64_t rows, int64_t len, int64_t ubRowStride,
        bool needRelu = true) {
        LocalTensor<float> gradLocal = inGrad_.AllocTensor<float>();
        CopyRowsToUb(gradLocal, gradGm_, gmOffset, rows, len, ubRowStride);
        inGrad_.EnQue(gradLocal);

        if (needRelu) {
            LocalTensor<float> reluLocal = inRelu_.AllocTensor<float>();
            CopyRowsToUb(reluLocal, reluGm_, gmOffset, rows, len, ubRowStride);
            inRelu_.EnQue(reluLocal);
        }

        LocalTensor<float> xLocal = inX_.AllocTensor<float>();
        CopyRowsToUb(xLocal, xGm_, gmOffset, rows, len, ubRowStride);
        inX_.EnQue(xLocal);
    }

    // ==================================================================
    // 阶段 1
    // ==================================================================
    __aicore__ inline void PhaseReduce(int64_t taskBegin, int64_t taskCount) {
        paramWinLo_ = -1;
        paramWinHi_ = -1;
        int64_t pending = 0;
        for (int64_t i = 0; i < taskCount; ++i) {
            int64_t taskIdx = taskBegin + i;
            int64_t channel = taskIdx / splitCore_;
            int64_t part = taskIdx - channel * splitCore_;
            EnsureParamWindow(channel);
            int64_t idx = channel - paramWinLo_;
            float mean = paramT_.GetValue(PARAM_WIN + idx);
            float rstd = paramT_.GetValue(2 * PARAM_WIN + idx);

            int64_t begin = totalM_ * part / splitCore_;
            int64_t end = totalM_ * (part + 1) / splitCore_;
            Duplicate(accDyT_, 0.0f, static_cast<int32_t>(tileCount_));
            Duplicate(accXT_, 0.0f, static_cast<int32_t>(tileCount_));
            PipeBarrier<PIPE_V>();

            int64_t tileOrd = 0;
            int64_t pos = begin;
            while (pos < end) {
                int64_t aIndex = pos / bDim_;
                int64_t bOffset = pos - aIndex * bDim_;
                int64_t remainInRow = bDim_ - bOffset;
                if (rowMode_) {
                    if (bOffset == 0) {
                        // 整行块：一次 2D 搬运 rows 行
                        int64_t rows = MinI64((end - pos) / bDim_, rowsPerTile_);
                        if (rows > 0) {
                            int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_;
                            int64_t cnt = AlignUpI64(rows * rowStride_, CMP_ALIGN);
                            CopyInRows(gmOffset, rows, bDim_, rowStride_);
                            ComputeReduceRows(rows, bDim_, rowStride_, cnt, mean,
                                RowMaskByteOffset(taskIdx, tileOrd));
                            ++tileOrd;
                            pos += rows * bDim_;
                            continue;
                        }
                    }
                    // 首/尾非整行：单行搬运
                    int64_t len = MinI64(remainInRow, end - pos);
                    int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_ + bOffset;
                    int64_t cnt = AlignUpI64(rowStride_, CMP_ALIGN);
                    CopyInRows(gmOffset, 1, len, rowStride_);
                    ComputeReduceRows(1, len, rowStride_, cnt, mean,
                        RowMaskByteOffset(taskIdx, tileOrd));
                    ++tileOrd;
                    pos += len;
                } else {
                    // 行内切 tile（bDim 比 UB tile 还长）
                    int64_t len = MinI64(remainInRow, MinI64(end - pos, tileElems_));
                    int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_ + bOffset;
                    int64_t cnt = AlignUpI64(len, CMP_ALIGN);
                    CopyInRows(gmOffset, 1, len, 0);
                    ComputeReduceRows(1, len, 0, cnt, mean,
                        RowMaskByteOffset(taskIdx, tileOrd));
                    ++tileOrd;
                    pos += len;
                }
            }
            WaitMaskPending();          // mask 最后一块写完 UB->GM 读结束，可安全进入下一任务/下一阶段
            StoreTaskSums(pending, rstd);
            pending += 1;
            if (pending == PARTIAL_BATCH) {
                FlushPartials(taskIdx - pending + 1, pending);
                pending = 0;
            }
        }
        if (pending > 0) {
            FlushPartials(taskBegin + taskCount - pending, pending);
        }
    }

    // 只补 grad/x 的尾块（pass2 用预存 mask 时，relu 不再读取）
    __aicore__ inline void ZeroRowsTail2(const LocalTensor<float> &gradLocal, const LocalTensor<float> &xLocal,
        int64_t rows, int64_t len, int64_t rowStride, int64_t cnt) {
        int64_t rowEnd = (rowStride > 0) ? rowStride : len;
        int64_t from = AlignUpI64(len, ALIGN_FLOATS);
        if (from < rowEnd) {
            int32_t pad = static_cast<int32_t>(rowEnd - from);
            for (int64_t r = 0; r < rows; ++r) {
                int64_t base = r * rowEnd + from;
                Duplicate(gradLocal[base], 0.0f, pad);
                Duplicate(xLocal[base], 0.0f, pad);
            }
        }
        int64_t tailFrom = (rowStride > 0) ? rows * rowStride : AlignUpI64(len, ALIGN_FLOATS);
        if (tailFrom < cnt) {
            int32_t pad = static_cast<int32_t>(cnt - tailFrom);
            Duplicate(gradLocal[tailFrom], 0.0f, pad);
            Duplicate(xLocal[tailFrom], 0.0f, pad);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeReduceRows(int64_t rows, int64_t len, int64_t rowStride, int64_t cnt,
        float mean, int64_t maskByteOff) {
        WaitMaskPending();
        LocalTensor<float> gradLocal = inGrad_.DeQue<float>();
        LocalTensor<float> reluLocal = inRelu_.DeQue<float>();
        LocalTensor<float> xLocal = inX_.DeQue<float>();
        ZeroRowsTail(gradLocal, reluLocal, xLocal, rows, len, rowStride, cnt);
#if BNGR_REGBASE_ON
        if (maskByteOff < 0) {
            RelugradBatchnormgradRegbase::ReduceNoCacheVf(
                (__ubuf__ float *)gradLocal.GetPhyAddr(),
                (__ubuf__ float *)reluLocal.GetPhyAddr(),
                (__ubuf__ float *)xLocal.GetPhyAddr(),
                (__ubuf__ float *)accDyT_.GetPhyAddr(),
                (__ubuf__ float *)accXT_.GetPhyAddr(),
                static_cast<uint32_t>(cnt), mean);
            inGrad_.FreeTensor(gradLocal);
            inRelu_.FreeTensor(reluLocal);
            inX_.FreeTensor(xLocal);
            return;
        }
#endif

        int32_t count = static_cast<int32_t>(cnt);
        Compares<float, uint8_t>(maskT_, reluLocal, 0.0f, CMPMODE::GT, count);
        if (maskByteOff >= 0) {
            StoreMaskTile(maskByteOff, cnt);   // 只有 1bit/元素，顺带把 mask 落盘
        }
        PipeBarrier<PIPE_V>();
        Select<float, uint8_t>(tmpT_, maskT_, gradLocal, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
            static_cast<uint32_t>(cnt));
        PipeBarrier<PIPE_V>();
        Add(accDyT_, accDyT_, tmpT_, count);
        Adds(xLocal, xLocal, -mean, count);
        PipeBarrier<PIPE_V>();
        Mul(xLocal, xLocal, tmpT_, count);
        PipeBarrier<PIPE_V>();
        Add(accXT_, accXT_, xLocal, count);
        PipeBarrier<PIPE_V>();

        inGrad_.FreeTensor(gradLocal);
        inRelu_.FreeTensor(reluLocal);
        inX_.FreeTensor(xLocal);
    }

    // 把本任务的累加器归约成 2 个标量并暂存到 partialT_（每 8 个任务批量落盘一次）
    __aicore__ inline void StoreTaskSums(int64_t localIdx, float rstd) {
        // P1c：双 1D ReduceSum 合并为单次 2D ReduceSum(AR, srcInnerPad=false)。
        //   accDyT_/accXT_ 已连续排布为 [2, tileCount_]，单次归约得到 [sumDy, sumXhat]。
        //   [需上板 A/B] 950 上 AR 多行归约 bug 仅 srcInnerPad=true + aBundle>1 触发；
        //   本处 srcInnerPad=false（route2 同款安全路径）且 aBundle=2，理论 bitwise 等价。
        uint32_t srcShape[2] = {2, static_cast<uint32_t>(tileCount_)};
        ReduceSum<float, Pattern::Reduce::AR, true>(scalarT_, accDyT_, reduceWorkU8T_, srcShape, false);
        PipeBarrier<PIPE_V>();
        SyncEvent<HardEvent::V_S>();
        float sumDy = scalarT_.GetValue(0);
        float sumXhat = scalarT_.GetValue(1) * rstd;

        partialT_.SetValue(localIdx * WS_SLOT, sumDy);
        partialT_.SetValue(localIdx * WS_SLOT + 1, sumXhat);
    }

    __aicore__ inline void FlushPartials(int64_t firstTaskIdx, int64_t count) {
        SyncEvent<HardEvent::S_MTE3>();
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(count * WS_SLOT * sizeof(float)));
        DataCopyPad(wsGm_[firstTaskIdx * WS_SLOT], partialT_, cp);
        SyncEvent<HardEvent::MTE3_S>();
    }

    // ==================================================================
    // 阶段 2
    // ==================================================================
    __aicore__ inline void PhaseFoldAll() {
        int64_t cBegin = blockIdx_ * redPerCore_ + MinI64(blockIdx_, redTail_);
        int64_t cCount = redPerCore_ + ((blockIdx_ < redTail_) ? 1 : 0);
        int64_t cEnd = cBegin + cCount;
        int64_t c = cBegin;
        while (c < cEnd) {
            int64_t batch = MinI64(RED_BATCH, cEnd - c);
            FoldBatch(c, batch);
            c += batch;
        }
    }

    // splitCore == 1：任务即通道，各核只折叠自己的通道（无跨核依赖）
    __aicore__ inline void PhaseFoldOwn(int64_t taskBegin, int64_t taskCount) {
        int64_t cEnd = taskBegin + taskCount;
        int64_t c = taskBegin;
        while (c < cEnd) {
            int64_t batch = MinI64(RED_BATCH, cEnd - c);
            FoldBatch(c, batch);
            c += batch;
        }
    }

    __aicore__ inline void FoldBatch(int64_t cStart, int64_t batch) {
        int64_t floats = batch * splitCore_ * WS_SLOT;
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cpIn;
        Fill1DCopyParams(cpIn, static_cast<uint32_t>(floats * sizeof(float)));
        DataCopyPadExtParams<float> pad;
        FillNoPadParams(pad);
        DataCopyPad(redT_, wsGm_[cStart * splitCore_ * WS_SLOT], cpIn, pad);
        SyncEvent<HardEvent::MTE2_S>();

        for (int64_t i = 0; i < batch; ++i) {
            float sumDy = 0.0f;
            float sumXhat = 0.0f;
            int64_t base = i * splitCore_ * WS_SLOT;
            for (int64_t j = 0; j < splitCore_; ++j) {
                sumDy += redT_.GetValue(base + j * WS_SLOT);
                sumXhat += redT_.GetValue(base + j * WS_SLOT + 1);
            }
            scalarT_.SetValue(i * 2, sumDy);
            scalarT_.SetValue(i * 2 + 1, sumXhat);
        }
        SyncEvent<HardEvent::S_MTE3>();
        DataCopyExtParams cpOut;
        Fill1DCopyParams(cpOut, static_cast<uint32_t>(batch * 2 * sizeof(float)));
        DataCopyPad(wsGm_[wsPartFloats_ + cStart * 2], scalarT_, cpOut);
        SyncEvent<HardEvent::MTE3_V>();
    }

    __aicore__ inline void WriteChannelGradVectors(int64_t cLo, int64_t cHi) {
        int64_t c = cLo;
        while (c < cHi) {
            int64_t count = MinI64(PARAM_WIN, cHi - c);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams cpIn;
            Fill1DCopyParams(cpIn, static_cast<uint32_t>(count * 2 * sizeof(float)));
            DataCopyPadExtParams<float> pad;
            FillNoPadParams(pad);
            DataCopyPad(redT_, wsGm_[wsPartFloats_ + c * 2], cpIn, pad);
            SyncEvent<HardEvent::MTE2_S>();

            int64_t dbiasOffset = 2 * PARAM_WIN;
            int64_t dweightOffset = 3 * PARAM_WIN;
            for (int64_t i = 0; i < count; ++i) {
                redT_.SetValue(dbiasOffset + i, redT_.GetValue(i * 2));       // dbias   = sum_dy
                redT_.SetValue(dweightOffset + i, redT_.GetValue(i * 2 + 1)); // dweight = sum_dy_xhat
            }
            SyncEvent<HardEvent::S_MTE3>();
            DataCopyExtParams cpOut;
            Fill1DCopyParams(cpOut, static_cast<uint32_t>(count * sizeof(float)));
            DataCopyPad(dbiasGm_[c], redT_[dbiasOffset], cpOut);
            DataCopyPad(dweightGm_[c], redT_[dweightOffset], cpOut);
            SyncEvent<HardEvent::MTE3_V>();
            c += count;
        }
    }

    // ==================================================================
    // 阶段 3
    // ==================================================================
    __aicore__ inline void PhaseUpdate(int64_t taskBegin, int64_t taskCount) {
        paramWinLo_ = -1;
        paramWinHi_ = -1;
        totalWinLo_ = -1;
        totalWinHi_ = -1;
        for (int64_t i = 0; i < taskCount; ++i) {
            int64_t taskIdx = taskBegin + i;
            int64_t channel = taskIdx / splitCore_;
            int64_t part = taskIdx - channel * splitCore_;
            EnsureParamWindow(channel);
            EnsureTotalWindow(channel);

            int64_t idx = channel - paramWinLo_;
            float weight = paramT_.GetValue(idx);
            float mean = paramT_.GetValue(PARAM_WIN + idx);
            float rstd = paramT_.GetValue(2 * PARAM_WIN + idx);
            float sumDy = totalT_.GetValue(2 * (channel - totalWinLo_));
            float sumXhat = totalT_.GetValue(2 * (channel - totalWinLo_) + 1);

            float meanDy = sumDy * invM_;
            float xhatScale = rstd * (sumXhat * invM_);
            float dxScale = rstd * weight;

            int64_t begin = totalM_ * part / splitCore_;
            int64_t end = totalM_ * (part + 1) / splitCore_;
            bool useMask = (maskMode_ != 0);
            int64_t tileOrd = 0;
            int64_t pos = begin;
            while (pos < end) {
                int64_t aIndex = pos / bDim_;
                int64_t bOffset = pos - aIndex * bDim_;
                int64_t remainInRow = bDim_ - bOffset;
                if (rowMode_) {
                    if (bOffset == 0) {
                        int64_t rows = MinI64((end - pos) / bDim_, rowsPerTile_);
                        if (rows > 0) {
                            int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_;
                            int64_t cnt = AlignUpI64(rows * rowStride_, CMP_ALIGN);
                            CopyInRows(gmOffset, rows, bDim_, rowStride_, !useMask);
                            ComputeDxRows(gmOffset, rows, bDim_, rowStride_, cnt, mean, meanDy, xhatScale,
                                dxScale, RowMaskByteOffset(taskIdx, tileOrd));
                            ++tileOrd;
                            pos += rows * bDim_;
                            continue;
                        }
                    }
                    int64_t len = MinI64(remainInRow, end - pos);
                    int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_ + bOffset;
                    int64_t cnt = AlignUpI64(rowStride_, CMP_ALIGN);
                    CopyInRows(gmOffset, 1, len, rowStride_, !useMask);
                    ComputeDxRows(gmOffset, 1, len, rowStride_, cnt, mean, meanDy, xhatScale, dxScale,
                        RowMaskByteOffset(taskIdx, tileOrd));
                    ++tileOrd;
                    pos += len;
                } else {
                    int64_t len = MinI64(remainInRow, MinI64(end - pos, tileElems_));
                    int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_ + bOffset;
                    int64_t cnt = AlignUpI64(len, CMP_ALIGN);
                    CopyInRows(gmOffset, 1, len, 0, !useMask);
                    ComputeDxRows(gmOffset, 1, len, 0, cnt, mean, meanDy, xhatScale, dxScale,
                        RowMaskByteOffset(taskIdx, tileOrd));
                    ++tileOrd;
                    pos += len;
                }
            }
        }
    }

    __aicore__ inline void ComputeDxRows(int64_t gmOffset, int64_t rows, int64_t len, int64_t rowStride,
        int64_t cnt, float mean, float meanDy, float xhatScale, float dxScale, int64_t maskByteOff) {
        LocalTensor<float> gradLocal = inGrad_.DeQue<float>();
        LocalTensor<float> xLocal = inX_.DeQue<float>();
        LocalTensor<float> reluLocal = gradLocal;   // mask 路径下不使用 relu 的占位
        bool useMask = (maskByteOff >= 0);
        if (!useMask) {
            reluLocal = inRelu_.DeQue<float>();
        }
        LocalTensor<float> dxLocal = outDx_.AllocTensor<float>();
        int32_t count = static_cast<int32_t>(cnt);
        if (!useMask) {
            ZeroRowsTail(gradLocal, reluLocal, xLocal, rows, len, rowStride, cnt);
#if BNGR_REGBASE_ON
            RelugradBatchnormgradRegbase::DxNoCacheVf(
                (__ubuf__ float *)gradLocal.GetPhyAddr(),
                (__ubuf__ float *)reluLocal.GetPhyAddr(),
                (__ubuf__ float *)xLocal.GetPhyAddr(),
                (__ubuf__ float *)dxLocal.GetPhyAddr(),
                static_cast<uint32_t>(cnt), mean, meanDy, xhatScale, dxScale);
            inGrad_.FreeTensor(gradLocal);
            inRelu_.FreeTensor(reluLocal);
            inX_.FreeTensor(xLocal);
            outDx_.EnQue(dxLocal);
            LocalTensor<float> outLocalVf = outDx_.DeQue<float>();
            CopyRowsToGm(dxGm_, gmOffset, outLocalVf, rows, len, rowStride);
            outDx_.FreeTensor(outLocalVf);
            return;
#endif
            Compares<float, uint8_t>(maskT_, reluLocal, 0.0f, CMPMODE::GT, count);
        } else {
            ZeroRowsTail2(gradLocal, xLocal, rows, len, rowStride, cnt);
            LoadMaskTile(maskByteOff, cnt);
        }
        PipeBarrier<PIPE_V>();
        Select<float, uint8_t>(tmpT_, maskT_, gradLocal, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
            static_cast<uint32_t>(cnt));
        PipeBarrier<PIPE_V>();
        Adds(tmpT_, tmpT_, -meanDy, count);                 // masked - sum_dy/m
        Adds(xLocal, xLocal, -mean, count);                 // x - mean
        PipeBarrier<PIPE_V>();
        Muls(xLocal, xLocal, xhatScale, count);             // (x-mean) * rstd * sum_dy_xhat/m
        PipeBarrier<PIPE_V>();
        Sub(tmpT_, tmpT_, xLocal, count);
        PipeBarrier<PIPE_V>();
        Muls(dxLocal, tmpT_, dxScale, count);               // * rstd * weight
        PipeBarrier<PIPE_V>();

        inGrad_.FreeTensor(gradLocal);
        if (!useMask) {
            inRelu_.FreeTensor(reluLocal);
        }
        inX_.FreeTensor(xLocal);
        outDx_.EnQue(dxLocal);

        LocalTensor<float> outLocal = outDx_.DeQue<float>();
        CopyRowsToGm(dxGm_, gmOffset, outLocal, rows, len, rowStride);
        outDx_.FreeTensor(outLocal);
    }

    // ==================================================================
    // route 2：按 a 行连续切核（点云 / 极小 bDim）
    // ==================================================================
    __aicore__ inline void ProcessContig() {
        int64_t aBegin = aDim_ * blockIdx_ / usedCores_;
        int64_t aEnd = aDim_ * (blockIdx_ + 1) / usedCores_;

        LoadContigParams();
        BuildMeanPattern();
        Duplicate(accDyT_, 0.0f, static_cast<int32_t>(ctgCnt_));
        Duplicate(accXT_, 0.0f, static_cast<int32_t>(ctgCnt_));
        PipeBarrier<PIPE_V>();

        int64_t tileOrd = 0;
        int64_t pos = aBegin;
        while (pos < aEnd) {
            int64_t rows = MinI64(ctgRows_, aEnd - pos);
            int64_t len = rows * ctgRow_;
            int64_t cnt = AlignUpI64(len, CMP_ALIGN);
            CopyInContig(pos * ctgRow_, len, true);
            ComputeReduceContig(len, cnt, CoreMaskByteOffset(tileOrd));
            ++tileOrd;
            pos += rows;
        }
        WaitMaskPending();

        ReduceContigSums();                 // -> redT_ 行部分和
        PublishContigSums();                // 写局部和 + SyncAll + 合并 + 写 dweight/dbias
        BuildDxPatterns();                  // 每条通道系数广播成 dx 计算模板
        if (maskMode_ != 0) {
            SyncEvent<HardEvent::MTE3_MTE2>(); // mask：pass1 MTE3 写 -> pass2 MTE2 读
        }
        PhaseUpdateContig(aBegin, aEnd);
    }

    __aicore__ inline void LoadContigParams() {
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(cDim_ * sizeof(float)));
        DataCopyPadExtParams<float> pad;
        FillNoPadParams(pad);
        DataCopyPad(paramT_, weightGm_[0], cp, pad);
        DataCopyPad(paramT_[PARAM_WIN], saveMeanGm_[0], cp, pad);
        DataCopyPad(paramT_[2 * PARAM_WIN], saveRstdGm_[0], cp, pad);
        SyncEvent<HardEvent::MTE2_S>();
    }

    // 每通道 mean 广播成 [rows, C, bDim] 模板，供整块 (x - mean) 使用
    __aicore__ inline void BuildMeanPattern() {
        for (int64_t r = 0; r < ctgRows_; ++r) {
            int64_t base = r * ctgRow_;
            for (int64_t c = 0; c < cDim_; ++c) {
                Duplicate(reduceWorkT_[base + c * bDim_], paramT_.GetValue(PARAM_WIN + c),
                    static_cast<int32_t>(bDim_));
            }
        }
        if (ctgTile_ < ctgCnt_) {
            Duplicate(reduceWorkT_[ctgTile_], 0.0f, static_cast<int32_t>(ctgCnt_ - ctgTile_));
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CopyInContig(int64_t gmOffset, int64_t len, bool needRelu = true) {
        int64_t padTo32B = AlignUpI64(len, ALIGN_FLOATS);
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(len * sizeof(float)));
        DataCopyPadExtParams<float> pad;
        pad.isPad = (padTo32B > len);
        pad.leftPadding = 0;
        pad.rightPadding = static_cast<uint8_t>(padTo32B - len);
        pad.paddingValue = 0.0f;

        LocalTensor<float> gradLocal = inGrad_.AllocTensor<float>();
        DataCopyPad(gradLocal, gradGm_[gmOffset], cp, pad);
        inGrad_.EnQue(gradLocal);

        if (needRelu) {
            LocalTensor<float> reluLocal = inRelu_.AllocTensor<float>();
            DataCopyPad(reluLocal, reluGm_[gmOffset], cp, pad);
            inRelu_.EnQue(reluLocal);
        }

        LocalTensor<float> xLocal = inX_.AllocTensor<float>();
        DataCopyPad(xLocal, xGm_[gmOffset], cp, pad);
        inX_.EnQue(xLocal);
    }

    __aicore__ inline void ZeroContigTail(const LocalTensor<float> &gradLocal,
        const LocalTensor<float> &reluLocal, const LocalTensor<float> &xLocal, int64_t len, int64_t cnt) {
        int64_t from = AlignUpI64(len, ALIGN_FLOATS);
        if (from < cnt) {
            int32_t pad = static_cast<int32_t>(cnt - from);
            Duplicate(gradLocal[from], 0.0f, pad);
            Duplicate(reluLocal[from], 0.0f, pad);
            Duplicate(xLocal[from], 0.0f, pad);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ZeroContigTail2(const LocalTensor<float> &gradLocal, const LocalTensor<float> &xLocal,
        int64_t len, int64_t cnt) {
        int64_t from = AlignUpI64(len, ALIGN_FLOATS);
        if (from < cnt) {
            int32_t pad = static_cast<int32_t>(cnt - from);
            Duplicate(gradLocal[from], 0.0f, pad);
            Duplicate(xLocal[from], 0.0f, pad);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeReduceContig(int64_t len, int64_t cnt, int64_t maskByteOff) {
        WaitMaskPending();
        LocalTensor<float> gradLocal = inGrad_.DeQue<float>();
        LocalTensor<float> reluLocal = inRelu_.DeQue<float>();
        LocalTensor<float> xLocal = inX_.DeQue<float>();
        ZeroContigTail(gradLocal, reluLocal, xLocal, len, cnt);

        int32_t count = static_cast<int32_t>(cnt);
        Compares<float, uint8_t>(maskT_, reluLocal, 0.0f, CMPMODE::GT, count);
        if (maskByteOff >= 0) {
            StoreMaskTile(maskByteOff, cnt);
        }
        PipeBarrier<PIPE_V>();
        Select<float, uint8_t>(tmpT_, maskT_, gradLocal, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
            static_cast<uint32_t>(cnt));
        PipeBarrier<PIPE_V>();
        Add(accDyT_, accDyT_, tmpT_, count);
        Sub(xLocal, xLocal, reduceWorkT_, count);           // x - mean（逐通道模板）
        PipeBarrier<PIPE_V>();
        Mul(xLocal, xLocal, tmpT_, count);
        PipeBarrier<PIPE_V>();
        Add(accXT_, accXT_, xLocal, count);
        PipeBarrier<PIPE_V>();

        inGrad_.FreeTensor(gradLocal);
        inRelu_.FreeTensor(reluLocal);
        inX_.FreeTensor(xLocal);
    }

    // acc 的语义是 [ctgRows, C, bDim] 的位置和。用 AR 沿 bDim 归约得到 ctgRows*C 个
    // (row, channel) 部分和，再按 row 标量累加成每通道 [C] 总和。
    // [fix] P1c 曾改为 RA(跨行)+AR 两段归约，但点云大 m 用例（如 (1000,32,48)）dx 精度异常
    //       （~4% 系统偏差），根因为 RA 多行归约在 dav_c220 上的行为未验证；回退到与算子
    //       同时引入、测试基线验证过的 AR+标量实现。标量开销仅 ctgRows*C（≤480）可忽略。
    __aicore__ inline void ReduceContigSums() {
        uint32_t srcShape[2] = {static_cast<uint32_t>(ctgRows_ * cDim_), static_cast<uint32_t>(bDim_)};

        PipeBarrier<PIPE_V>();
        ReduceSum<float, Pattern::Reduce::AR, true>(redT_, accDyT_, reduceWorkU8T_, srcShape, false);
        PipeBarrier<PIPE_V>();
        ReduceSum<float, Pattern::Reduce::AR, true>(redT_[RED_HALF], accXT_, reduceWorkU8T_, srcShape, false);
        PipeBarrier<PIPE_V>();
        SyncEvent<HardEvent::V_S>();

        // scalarT_ 布局：a1 在 [0,C)，a2 在 [cDimAlign_, cDimAlign_+C)；padding 清零以便整体落盘
        Duplicate(scalarT_, 0.0f, static_cast<int32_t>(2 * cDimAlign_));
        for (int64_t c = 0; c < cDim_; ++c) {
            float sumDy = 0.0f;
            float sumXhat = 0.0f;
            for (int64_t r = 0; r < ctgRows_; ++r) {
                sumDy += redT_.GetValue(r * cDim_ + c);
                sumXhat += redT_.GetValue(RED_HALF + r * cDim_ + c);
            }
            float rstd = paramT_.GetValue(2 * PARAM_WIN + c);
            scalarT_.SetValue(c, sumDy);                              // a1 = sumDy
            scalarT_.SetValue(cDimAlign_ + c, sumXhat * rstd);         // a2 = sumXhat*rstd
        }
        PipeBarrier<PIPE_ALL>();
    }

    // 写每核局部和 -> SyncAll -> 合并出全局每通道总数 -> 写 dweight/dbias 切片
    // perCore=2*cDimAlign_，与 host partials=blocks*2*AlignUpI64(cDim,8) 及 scalarT_/totalT_
    // 的 a2@cDimAlign_ 布局强耦合；跨核累加用标量（S 管线，perCore*usedCores 次，规模小）。
    __aicore__ inline void PublishContigSums() {
        int64_t perCore = 2 * cDimAlign_;
        SyncEvent<HardEvent::S_MTE3>();
        DataCopyExtParams cpOut;
        Fill1DCopyParams(cpOut, static_cast<uint32_t>(perCore * sizeof(float)));
        DataCopyPad(wsGm_[blockIdx_ * perCore], scalarT_, cpOut);
        SyncEvent<HardEvent::MTE3_S>();

        PipeBarrier<PIPE_ALL>();
        SyncAll();
        PipeBarrier<PIPE_ALL>();

        // [fix] 回退为标量跨核累加：P1c 的向量 Add 在分块跨核折叠时缺少 V->MTE2 / V->S 同步，
        //       大 m 点多云用例每核局部和会被下一块 DMA 覆盖或读到未完成的向量结果，导致总和错误。
        for (int64_t k = 0; k < perCore; ++k) {
            totalT_.SetValue(k, 0.0f);
        }

        int64_t chunkCores = MaxI64(1, RED_BUF_FLOATS / perCore);
        int64_t base = 0;
        while (base < usedCores_) {
            int64_t n = MinI64(chunkCores, usedCores_ - base);
            DataCopyExtParams cpIn;
            Fill1DCopyParams(cpIn, static_cast<uint32_t>(n * perCore * sizeof(float)));
            DataCopyPadExtParams<float> pad;
            FillNoPadParams(pad);
            DataCopyPad(redT_, wsGm_[base * perCore], cpIn, pad);
            SyncEvent<HardEvent::MTE2_S>();
            for (int64_t j = 0; j < n; ++j) {
                for (int64_t k = 0; k < perCore; ++k) {
                    totalT_.SetValue(k, totalT_.GetValue(k) + redT_.GetValue(j * perCore + k));
                }
            }
            base += n;
        }

        int64_t cBegin = cDim_ * blockIdx_ / usedCores_;
        int64_t cEnd = cDim_ * (blockIdx_ + 1) / usedCores_;
        int64_t count = cEnd - cBegin;
        if (count > 0) {
            for (int64_t i = 0; i < count; ++i) {
                scalarT_.SetValue(i, totalT_.GetValue(cBegin + i));                              // dbias
                scalarT_.SetValue(PARAM_WIN + i, totalT_.GetValue(cDimAlign_ + cBegin + i));     // dweight
            }
            SyncEvent<HardEvent::S_MTE3>();
            DataCopyExtParams cp;
            Fill1DCopyParams(cp, static_cast<uint32_t>(count * sizeof(float)));
            DataCopyPad(dbiasGm_[cBegin], scalarT_, cp);
            DataCopyPad(dweightGm_[cBegin], scalarT_[PARAM_WIN], cp);
            SyncEvent<HardEvent::MTE3_S>();
        }
        PipeBarrier<PIPE_ALL>();
    }

    // dx = A*tmp + B + C*x，A/B/C 为每条通道的标量，广播成 [rows, C, bDim] 模板；
    // 复用 accDyT_ / accXT_ / reduceWorkT_（阶段 1 已结束）
    __aicore__ inline void BuildDxPatterns() {
        for (int64_t r = 0; r < ctgRows_; ++r) {
            int64_t base = r * ctgRow_;
            for (int64_t c = 0; c < cDim_; ++c) {
                float weight = paramT_.GetValue(c);
                float mean = paramT_.GetValue(PARAM_WIN + c);
                float rstd = paramT_.GetValue(2 * PARAM_WIN + c);
                float meanDy = totalT_.GetValue(c) * invM_;
                float xhatScale = rstd * (totalT_.GetValue(cDimAlign_ + c) * invM_);
                float a = rstd * weight;
                float b = a * (mean * xhatScale - meanDy);
                float cc = -a * xhatScale;
                int32_t cnt = static_cast<int32_t>(bDim_);
                Duplicate(accDyT_[base + c * bDim_], a, cnt);
                Duplicate(accXT_[base + c * bDim_], b, cnt);
                Duplicate(reduceWorkT_[base + c * bDim_], cc, cnt);
            }
        }
        if (ctgTile_ < ctgCnt_) {
            int32_t pad = static_cast<int32_t>(ctgCnt_ - ctgTile_);
            Duplicate(accDyT_[ctgTile_], 0.0f, pad);
            Duplicate(accXT_[ctgTile_], 0.0f, pad);
            Duplicate(reduceWorkT_[ctgTile_], 0.0f, pad);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void PhaseUpdateContig(int64_t aBegin, int64_t aEnd) {
        bool useMask = (maskMode_ != 0);
        int64_t tileOrd = 0;
        int64_t pos = aBegin;
        while (pos < aEnd) {
            int64_t rows = MinI64(ctgRows_, aEnd - pos);
            int64_t len = rows * ctgRow_;
            int64_t cnt = AlignUpI64(len, CMP_ALIGN);
            int64_t gmOffset = pos * ctgRow_;
            CopyInContig(gmOffset, len, !useMask);

            LocalTensor<float> gradLocal = inGrad_.DeQue<float>();
            LocalTensor<float> xLocal = inX_.DeQue<float>();
            LocalTensor<float> reluLocal = gradLocal;   // mask 路径占位
            if (!useMask) {
                reluLocal = inRelu_.DeQue<float>();
            }
            LocalTensor<float> dxLocal = outDx_.AllocTensor<float>();

            int32_t count = static_cast<int32_t>(cnt);
            if (!useMask) {
                ZeroContigTail(gradLocal, reluLocal, xLocal, len, cnt);
                Compares<float, uint8_t>(maskT_, reluLocal, 0.0f, CMPMODE::GT, count);
            } else {
                ZeroContigTail2(gradLocal, xLocal, len, cnt);
                LoadMaskTile(CoreMaskByteOffset(tileOrd), cnt);
            }
            PipeBarrier<PIPE_V>();
            Select<float, uint8_t>(tmpT_, maskT_, gradLocal, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
                static_cast<uint32_t>(cnt));
            PipeBarrier<PIPE_V>();
            Mul(dxLocal, accDyT_, tmpT_, count);          // A * masked
            PipeBarrier<PIPE_V>();
            Add(dxLocal, dxLocal, accXT_, count);         // + B
            Mul(tmpT_, reduceWorkT_, xLocal, count);      // C * x
            PipeBarrier<PIPE_V>();
            Add(dxLocal, dxLocal, tmpT_, count);          // dx
            PipeBarrier<PIPE_V>();

            inGrad_.FreeTensor(gradLocal);
            if (!useMask) {
                inRelu_.FreeTensor(reluLocal);
            }
            inX_.FreeTensor(xLocal);
            outDx_.EnQue(dxLocal);

            LocalTensor<float> outLocal = outDx_.DeQue<float>();
            DataCopyExtParams cp;
            Fill1DCopyParams(cp, static_cast<uint32_t>(len * sizeof(float)));
            DataCopyPad(dxGm_[gmOffset], outLocal, cp);
            outDx_.FreeTensor(outLocal);
            ++tileOrd;
            pos += rows;
        }
    }

    // ==================================================================
    // route 3：逐通道 UCache（cache2=4N，cache1=5N）
    // ==================================================================
    __aicore__ inline void ProcessCached() {
        int64_t cBegin = cDim_ * blockIdx_ / usedCores_;
        int64_t cEnd = cDim_ * (blockIdx_ + 1) / usedCores_;
        for (int64_t c0 = cBegin; c0 < cEnd; c0 += PARAM_WIN) {
            int64_t g = MinI64(PARAM_WIN, cEnd - c0);
            LoadParamGroup(c0, g);
            for (int64_t i = 0; i < g; ++i) {
                ProcessChannelCached(c0 + i, paramT_.GetValue(PARAM_WIN + i),
                    paramT_.GetValue(2 * PARAM_WIN + i), paramT_.GetValue(i), i);
            }
            StoreChanOut(c0, g);
        }
    }

    __aicore__ inline void LoadParamGroup(int64_t c0, int64_t g) {
        PipeBarrier<PIPE_ALL>();
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(g * sizeof(float)));
        DataCopyPadExtParams<float> pad;
        FillNoPadParams(pad);
        DataCopyPad(paramT_, weightGm_[c0], cp, pad);
        DataCopyPad(paramT_[PARAM_WIN], saveMeanGm_[c0], cp, pad);
        DataCopyPad(paramT_[2 * PARAM_WIN], saveRstdGm_[c0], cp, pad);
        SyncEvent<HardEvent::MTE2_S>();
    }

    __aicore__ inline void StoreChanOut(int64_t c0, int64_t g) {
        SyncEvent<HardEvent::S_MTE3>();
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(g * sizeof(float)));
        DataCopyPad(dweightGm_[c0], chanOutT_, cp);
        DataCopyPad(dbiasGm_[c0], chanOutT_[PARAM_WIN], cp);
        SyncEvent<HardEvent::MTE3_S>();
    }

    __aicore__ inline void CopyInXOnly(int64_t gmOffset, int64_t rows, int64_t len, int64_t ubRowStride) {
        LocalTensor<float> xLocal = inX_.AllocTensor<float>();
        CopyRowsToUb(xLocal, xGm_, gmOffset, rows, len, ubRowStride);
        inX_.EnQue(xLocal);
    }

    __aicore__ inline void ComputeReduceCached(int64_t rows, int64_t len, int64_t rowStride, int64_t cnt,
        int64_t pos, float mean) {
        LocalTensor<float> gradLocal = inGrad_.DeQue<float>();
        LocalTensor<float> reluLocal = inRelu_.DeQue<float>();
        LocalTensor<float> xLocal = inX_.DeQue<float>();
        ZeroRowsTail(gradLocal, reluLocal, xLocal, rows, len, rowStride, cnt);
#if BNGR_REGBASE_ON
        if (cacheMode_ == 2) {
            RelugradBatchnormgradRegbase::ReduceCache2Vf(
                (__ubuf__ float *)gradLocal.GetPhyAddr(),
                (__ubuf__ float *)reluLocal.GetPhyAddr(),
                (__ubuf__ float *)xLocal.GetPhyAddr(),
                (__ubuf__ float *)accDyT_.GetPhyAddr(),
                (__ubuf__ float *)accXT_.GetPhyAddr(),
                (__ubuf__ float *)dyHatCacheT_.GetPhyAddr(),
                (__ubuf__ float *)xmuCacheT_.GetPhyAddr(),
                static_cast<uint32_t>(cnt), static_cast<uint32_t>(pos), mean);
        } else {
            RelugradBatchnormgradRegbase::ReduceCache1Vf(
                (__ubuf__ float *)gradLocal.GetPhyAddr(),
                (__ubuf__ float *)reluLocal.GetPhyAddr(),
                (__ubuf__ float *)xLocal.GetPhyAddr(),
                (__ubuf__ float *)accDyT_.GetPhyAddr(),
                (__ubuf__ float *)accXT_.GetPhyAddr(),
                (__ubuf__ float *)dyHatCacheT_.GetPhyAddr(),
                static_cast<uint32_t>(cnt), static_cast<uint32_t>(pos), mean);
        }
        inGrad_.FreeTensor(gradLocal);
        inRelu_.FreeTensor(reluLocal);
        inX_.FreeTensor(xLocal);
        return;
#endif

        int32_t count = static_cast<int32_t>(cnt);
        Compares<float, uint8_t>(maskT_, reluLocal, 0.0f, CMPMODE::GT, count);
        PipeBarrier<PIPE_V>();
        // dyhat 直接写进 cache（pos 为通道内元素偏移，64/32B 对齐）
        Select<float, uint8_t>(dyHatCacheT_[pos], maskT_, gradLocal, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE,
            static_cast<uint32_t>(cnt));
        PipeBarrier<PIPE_V>();
        if (cacheMode_ == 2) {
            Adds(xmuCacheT_[pos], xLocal, -mean, count);
            PipeBarrier<PIPE_V>();
            Mul(tmpT_, xmuCacheT_[pos], dyHatCacheT_[pos], count);
        } else {
            Adds(tmpT_, xLocal, -mean, count);
            PipeBarrier<PIPE_V>();
            Mul(tmpT_, tmpT_, dyHatCacheT_[pos], count);
        }
        PipeBarrier<PIPE_V>();
        Add(accDyT_, accDyT_, dyHatCacheT_[pos], count);
        Add(accXT_, accXT_, tmpT_, count);
        PipeBarrier<PIPE_V>();

        inGrad_.FreeTensor(gradLocal);
        inRelu_.FreeTensor(reluLocal);
        inX_.FreeTensor(xLocal);
    }

    __aicore__ inline void ComputeDxCached(int64_t gmOffset, int64_t rows, int64_t len, int64_t rowStride,
        int64_t cnt, int64_t pos, float mean, float a, float b, float c) {
        LocalTensor<float> dxLocal = outDx2_.AllocTensor<float>();
#if BNGR_REGBASE_ON
        if (cacheMode_ == 2) {
            RelugradBatchnormgradRegbase::DxCache2Vf(
                (__ubuf__ float *)dyHatCacheT_.GetPhyAddr(),
                (__ubuf__ float *)xmuCacheT_.GetPhyAddr(),
                (__ubuf__ float *)dxLocal.GetPhyAddr(),
                static_cast<uint32_t>(cnt), static_cast<uint32_t>(pos), a, b, c);
        } else {
            LocalTensor<float> xLocalVf = inX_.DeQue<float>();
            RelugradBatchnormgradRegbase::DxCache1Vf(
                (__ubuf__ float *)dyHatCacheT_.GetPhyAddr(),
                (__ubuf__ float *)xLocalVf.GetPhyAddr(),
                (__ubuf__ float *)dxLocal.GetPhyAddr(),
                static_cast<uint32_t>(cnt), static_cast<uint32_t>(pos), mean, a, b, c);
            inX_.FreeTensor(xLocalVf);
        }
        PipeBarrier<PIPE_V>();
        outDx2_.EnQue(dxLocal);
        LocalTensor<float> outLocalVf = outDx2_.DeQue<float>();
        CopyRowsToGm(dxGm_, gmOffset, outLocalVf, rows, len, rowStride);
        outDx2_.FreeTensor(outLocalVf);
        return;
#endif
        int32_t count = static_cast<int32_t>(cnt);
        if (cacheMode_ == 2) {
            Muls(dxLocal, dyHatCacheT_[pos], a, count);
            PipeBarrier<PIPE_V>();
            Adds(dxLocal, dxLocal, b, count);
            Muls(tmpT_, xmuCacheT_[pos], c, count);
            PipeBarrier<PIPE_V>();
            Add(dxLocal, dxLocal, tmpT_, count);
        } else {
            LocalTensor<float> xLocal = inX_.DeQue<float>();
            Adds(tmpT_, xLocal, -mean, count);
            PipeBarrier<PIPE_V>();
            Muls(tmpT_, tmpT_, c, count);
            Muls(dxLocal, dyHatCacheT_[pos], a, count);
            PipeBarrier<PIPE_V>();
            Adds(dxLocal, dxLocal, b, count);
            Add(dxLocal, dxLocal, tmpT_, count);
            inX_.FreeTensor(xLocal);
        }
        PipeBarrier<PIPE_V>();
        outDx2_.EnQue(dxLocal);

        LocalTensor<float> outLocal = outDx2_.DeQue<float>();
        CopyRowsToGm(dxGm_, gmOffset, outLocal, rows, len, rowStride);
        outDx2_.FreeTensor(outLocal);
    }

    __aicore__ inline void ProcessChannelCached(int64_t channel, float mean, float rstd, float weight,
        int64_t outIdx) {
        Duplicate(accDyT_, 0.0f, static_cast<int32_t>(accLen_));
        Duplicate(accXT_, 0.0f, static_cast<int32_t>(accLen_));
        PipeBarrier<PIPE_V>();

        int64_t ubStride = rowMode_ ? rowStride_ : 0;
        // ---- pass1：读 dy/y/x，缓存 dyhat(+xmu)，并累加 ----
        int64_t pos = 0;
        while (pos < totalM_) {
            int64_t aIndex = pos / bDim_;
            int64_t bOffset = pos - aIndex * bDim_;
            int64_t remainInRow = bDim_ - bOffset;
            if (rowMode_ && bOffset == 0) {
                int64_t rows = MinI64((totalM_ - pos) / bDim_, rowsPerTile_);
                if (rows > 0) {
                    int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_;
                    int64_t cnt = AlignUpI64(rows * rowStride_, CMP_ALIGN);
                    CopyInRows(gmOffset, rows, bDim_, rowStride_);
                    ComputeReduceCached(rows, bDim_, rowStride_, cnt, pos, mean);
                    pos += rows * bDim_;
                    continue;
                }
            }
            int64_t len = rowMode_ ? MinI64(remainInRow, totalM_ - pos) :
                MinI64(remainInRow, MinI64(totalM_ - pos, tileElems_));
            int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_ + bOffset;
            int64_t cnt = AlignUpI64(len, CMP_ALIGN);
            CopyInRows(gmOffset, 1, len, ubStride);
            ComputeReduceCached(1, len, ubStride, cnt, pos, mean);
            pos += len;
        }

        // P1c：双 1D ReduceSum 合并为单次 2D ReduceSum(AR, srcInnerPad=false)。
        //   accDyT_/accXT_ 连续排布为 [2, accLen_]，单次归约得到 [sumDy, sumXmu]。
        //   [需上板 A/B] 与 StoreTaskSums 同款安全路径（srcInnerPad=false，aBundle=2）。
        uint32_t srcShape[2] = {2, static_cast<uint32_t>(accLen_)};
        ReduceSum<float, Pattern::Reduce::AR, true>(scalarT_, accDyT_, reduceWorkU8T_, srcShape, false);
        PipeBarrier<PIPE_V>();
        SyncEvent<HardEvent::V_S>();
        float sumDy = scalarT_.GetValue(0);
        float sumXmu = scalarT_.GetValue(1);          // Σ dyhat*(x-mean)
        float meanDy = sumDy * invM_;
        float xhatScale = rstd * (rstd * sumXmu * invM_);
        float a = rstd * weight;                             // dxScale
        float b = -a * meanDy;                               // 注意：pass2 用的是 xmu=(x-mean)，b 不含 mean 项
        float c = -a * xhatScale;
        chanOutT_.SetValue(outIdx, rstd * sumXmu);           // dweight
        chanOutT_.SetValue(PARAM_WIN + outIdx, sumDy);       // dbias

        // ---- pass2：cache2 零 GM 读；cache1 只读 x ----
        pos = 0;
        while (pos < totalM_) {
            int64_t aIndex = pos / bDim_;
            int64_t bOffset = pos - aIndex * bDim_;
            int64_t remainInRow = bDim_ - bOffset;
            if (rowMode_ && bOffset == 0) {
                int64_t rows = MinI64((totalM_ - pos) / bDim_, rowsPerTile_);
                if (rows > 0) {
                    int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_;
                    int64_t cnt = AlignUpI64(rows * rowStride_, CMP_ALIGN);
                    if (cacheMode_ == 1) {
                        CopyInXOnly(gmOffset, rows, bDim_, rowStride_);
                    }
                    ComputeDxCached(gmOffset, rows, bDim_, rowStride_, cnt, pos, mean, a, b, c);
                    pos += rows * bDim_;
                    continue;
                }
            }
            int64_t len = rowMode_ ? MinI64(remainInRow, totalM_ - pos) :
                MinI64(remainInRow, MinI64(totalM_ - pos, tileElems_));
            int64_t gmOffset = (aIndex * cDim_ + channel) * bDim_ + bOffset;
            int64_t cnt = AlignUpI64(len, CMP_ALIGN);
            if (cacheMode_ == 1) {
                CopyInXOnly(gmOffset, 1, len, ubStride);
            }
            ComputeDxCached(gmOffset, 1, len, ubStride, cnt, pos, mean, a, b, c);
            pos += len;
        }
    }

    // ==================================================================
    // 参数 / 通道总数窗口
    // ==================================================================
    __aicore__ inline void EnsureParamWindow(int64_t channel) {
        if (channel >= paramWinLo_ && channel < paramWinHi_) {
            return;
        }
        int64_t hi = MinI64(cDim_, channel + PARAM_WIN);
        int64_t count = hi - channel;
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(count * sizeof(float)));
        DataCopyPadExtParams<float> pad;
        FillNoPadParams(pad);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(paramT_, weightGm_[channel], cp, pad);
        DataCopyPad(paramT_[PARAM_WIN], saveMeanGm_[channel], cp, pad);
        DataCopyPad(paramT_[2 * PARAM_WIN], saveRstdGm_[channel], cp, pad);
        SyncEvent<HardEvent::MTE2_S>();
        paramWinLo_ = channel;
        paramWinHi_ = hi;
    }

    __aicore__ inline void EnsureTotalWindow(int64_t channel) {
        if (channel >= totalWinLo_ && channel < totalWinHi_) {
            return;
        }
        int64_t hi = MinI64(cDim_, channel + PARAM_WIN);
        int64_t count = hi - channel;
        DataCopyExtParams cp;
        Fill1DCopyParams(cp, static_cast<uint32_t>(count * 2 * sizeof(float)));
        DataCopyPadExtParams<float> pad;
        FillNoPadParams(pad);
        PipeBarrier<PIPE_ALL>();
        DataCopyPad(totalT_, wsGm_[wsPartFloats_ + channel * 2], cp, pad);
        SyncEvent<HardEvent::MTE2_S>();
        totalWinLo_ = channel;
        totalWinHi_ = hi;
    }

    // m == 0 且 C > 0：只写 [C] 的零向量
    __aicore__ inline void FillZeroChannelVectors() {
        int64_t pos = 0;
        while (pos < cDim_) {
            int64_t len = MinI64(tileCount_, cDim_ - pos);
            Duplicate(tmpT_, 0.0f, static_cast<int32_t>(len));
            PipeBarrier<PIPE_V>();
            SyncEvent<HardEvent::V_MTE3>();
            DataCopyExtParams cp;
            Fill1DCopyParams(cp, static_cast<uint32_t>(len * sizeof(float)));
            DataCopyPad(dweightGm_[pos], tmpT_, cp);
            DataCopyPad(dbiasGm_[pos], tmpT_, cp);
            SyncEvent<HardEvent::MTE3_V>();
            pos += len;
        }
    }

  private:
    TPipe pipe_;
    TQue<TPosition::VECIN, BUFFER_NUM> inGrad_;
    TQue<TPosition::VECIN, BUFFER_NUM> inRelu_;
    TQue<TPosition::VECIN, BUFFER_NUM> inX_;
    TQue<TPosition::VECOUT, 1> outDx_;
    TQue<TPosition::VECOUT, 2> outDx2_;

    TBuf<TPosition::VECCALC> tmpBuf_;
    TBuf<TPosition::VECCALC> accPairBuf_;   // P1c：accDy/accX 连续 [2, accPairStride_]
    TBuf<TPosition::VECCALC> reduceWorkBuf_;
    TBuf<TPosition::VECCALC> maskBuf_;
    TBuf<TPosition::VECCALC> paramBuf_;
    TBuf<TPosition::VECCALC> totalBuf_;
    TBuf<TPosition::VECCALC> redBuf_;
    TBuf<TPosition::VECCALC> partialBuf_;
    TBuf<TPosition::VECCALC> scalarBuf_;
    TBuf<TPosition::VECCALC> chanOutBuf_;
    TBuf<TPosition::VECCALC> dyHatCacheBuf_;
    TBuf<TPosition::VECCALC> xmuCacheBuf_;

    LocalTensor<float> tmpT_;
    LocalTensor<float> accDyT_;
    LocalTensor<float> accXT_;
    LocalTensor<float> reduceWorkT_;
    LocalTensor<uint8_t> reduceWorkU8T_;
    LocalTensor<uint8_t> maskT_;
    LocalTensor<float> paramT_;
    LocalTensor<float> totalT_;
    LocalTensor<float> redT_;
    LocalTensor<float> partialT_;
    LocalTensor<float> scalarT_;
    LocalTensor<float> chanOutT_;
    LocalTensor<float> dyHatCacheT_;
    LocalTensor<float> xmuCacheT_;

    GlobalTensor<float> gradGm_;
    GlobalTensor<float> reluGm_;
    GlobalTensor<float> xGm_;
    GlobalTensor<float> dxGm_;
    GlobalTensor<float> weightGm_;
    GlobalTensor<float> saveMeanGm_;
    GlobalTensor<float> saveRstdGm_;
    GlobalTensor<float> dweightGm_;
    GlobalTensor<float> dbiasGm_;
    GlobalTensor<float> wsGm_;
    GlobalTensor<uint8_t> wsMaskGm_;

    int64_t aDim_ = 0;
    int64_t bDim_ = 1;
    int64_t cDim_ = 0;
    int64_t totalM_ = 0;
    int64_t splitCore_ = 1;
    int64_t totalTasks_ = 0;
    int64_t tasksPerCore_ = 0;
    int64_t tasksTail_ = 0;
    int64_t redPerCore_ = 0;
    int64_t redTail_ = 0;
    int64_t route_ = ROUTE_ROW_2D;
    int64_t usedCores_ = 1;
    int64_t tileElems_ = MIN_TILE_ELEMS;
    int64_t tileCount_ = MIN_TILE_ELEMS;
    int64_t accLen_ = MIN_TILE_ELEMS;
    int64_t accPairStride_ = MIN_TILE_ELEMS;
    int64_t rowsPerTile_ = 1;
    int64_t rowStride_ = 0;
    bool rowMode_ = false;
    int64_t ctgRow_ = 0;
    int64_t ctgRows_ = 1;
    int64_t ctgTile_ = 0;
    int64_t ctgCnt_ = 0;
    int64_t cDimAlign_ = ALIGN_FLOATS;
    int64_t cacheMode_ = 0;
    int64_t cacheElems_ = 0;
    int64_t maskMode_ = 0;
    int64_t maskSlotFloats_ = 0;
    int64_t maskTiles_ = 0;
    int64_t maskWsOffset_ = 0;
    bool maskPending_ = false;
    int64_t blockIdx_ = 0;
    int64_t wsPartFloats_ = 0;
    int64_t wsFloats_ = 0;
    int64_t paramWinLo_ = -1;
    int64_t paramWinHi_ = -1;
    int64_t totalWinLo_ = -1;
    int64_t totalWinHi_ = -1;
    float invM_ = 0.0f;
};

extern "C" __global__ __aicore__ void ad_driving_relugrad_batchnormgrad(GM_ADDR grad_relu_out, GM_ADDR relu_out, GM_ADDR x,
    GM_ADDR weight, GM_ADDR running_mean, GM_ADDR running_var, GM_ADDR save_mean, GM_ADDR save_rstd, GM_ADDR dx,
    GM_ADDR dweight, GM_ADDR dbias, GM_ADDR workspace, GM_ADDR tiling) {
    // 只在 A5(310) 上声明纯 AIV_ONLY；910B/910_93(DAV_C220) 上必须留空，
    // 否则构建走 _gen_non_mix_sub_json 分支（intercoreSync 硬编码 0、不注入 ffts_addr），
    // 而 kernel 内的 AscendC::SyncAll() 会编译成 ffts_cross_core_sync + wait_flag_dev，
    // 缺少 FFTS_BASE_ADDR 初始化 -> 全核 SyncAll 时 "scalar instruction accesses an invalid GM address"。
    // 参考同仓库 batched_nms.cpp 的同款守卫写法。
#if __CCE_AICORE__ == 310
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
#endif
    (void)running_mean;
    (void)running_var;
    GET_TILING_DATA(tilingData, tiling);
    RelugradBatchnormgradKernel kernel;
    kernel.Init(grad_relu_out, relu_out, x, weight, save_mean, save_rstd, dx, dweight, dbias, workspace, tilingData);
    kernel.Process();
}
