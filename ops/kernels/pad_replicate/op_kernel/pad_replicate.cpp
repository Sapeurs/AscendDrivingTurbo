/*

Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
*/
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t C0 = 8;

/**
 * @brief PadReplicate 算子前向 Kernel（策略0：hcnt批量模式）
 *
 * 算法原理：
 *   - 输入[N, C1, H, W, C0]，输出[N, C1, HOut, WOut, C0]
 *   - 对边缘像素进行复制填充（而非常量填充）
 *   - 按 hIn 分组处理，同一个 hIn 映射到多个连续的 hOut，只需 CopyIn 一次
 *
 * 处理流程（分为3个阶段）：
 *   1. Pad-Top：hIn=0 映射到 hOut=0..padHLeft（复制第一行）
 *   2. Interior：hIn=1..H-2 一一映射到 hOut=padHLeft+1..padHLeft+H-2
 *   3. Pad-Bottom：hIn=H-1 映射到 hOut=padHLeft+H-1..HOut-1（复制最后一行）
 *
 * UB布局（每行 WOut*C0 字节）：
 *   [pad_left(W*C0偏移) | data区 | pad_right]
 *   - 左填充：复制第一列（w=0）的值
 *   - 右填充：复制最后一列（w=W-1）的值
 *
 * 双缓冲：
 *   - 使用 ping-pong 双缓冲，交替使用两个 UB 缓冲区
 *   - 当前批次计算时，下一批次可以预加载数据
 */
template <typename T>
class KernelPadReplicate {
public:
    __aicore__ inline KernelPadReplicate() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                GM_ADDR workspace, GM_ADDR tiling) {
        __gm__ uint32_t* t = (__gm__ uint32_t*)tiling;
        N_ = t[0];
        C1_ = t[1];
        H_ = t[2];
        W_ = t[3];
        padHLeft_ = t[4];
        padHRight_ = t[5];
        padWLeft_ = t[6];
        padWRight_ = t[7];
        HOut_ = t[8];
        WOut_ = t[9];
        blockNum_ = t[10];
        rowPerCore_ = t[11];
        tailRow_ = t[12];
        hcnt_ = t[17];

        xGm_.SetGlobalBuffer((__gm__ T*)x);
        yGm_.SetGlobalBuffer((__gm__ T*)y);

        // 核级: 确定当前核处理的行区间 [rowStart, rowEnd)
        coreId_ = GetBlockIdx();
        if (coreId_ >= blockNum_) return;
        rowStart_ = coreId_ * rowPerCore_;
        uint32_t myRows = (coreId_ == blockNum_ - 1 && tailRow_ > 0) ? tailRow_ : rowPerCore_;
        rowEnd_ = rowStart_ + myRows;
        uint32_t total = N_ * C1_ * HOut_;
        if (rowEnd_ > total) rowEnd_ = total;

        // UB 布局参数:
        // rowStride_:   每行字节数 = WOut * C0
        // dataOffset_:  数据区在 UB 行中的起始偏移 = padWLeft * C0
        // dataEnd_:     数据区结束偏移 = (padWLeft + W) * C0
        // groupSize_:   每组 hcnt 行的总 UB 大小 = hcnt * rowStride_
        rowStride_ = WOut_ * C0;
        dataOffset_ = padWLeft_ * C0;
        dataEnd_ = (padWLeft_ + W_) * C0;
        groupSize_ = hcnt_ * rowStride_;

        // UB 分配: 2 份 groupSize (ping-pong 双缓冲)
        pipe.InitBuffer(buf_, 2 * groupSize_ * sizeof(T));
        ub_ = buf_.Get<T>();
    }

    __aicore__ inline void Process() {
        if (coreId_ >= blockNum_ || rowStart_ >= rowEnd_) return;
        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        uint8_t ping = 0;
        uint32_t i = rowStart_;

        // while 循环遍历当前核的所有 hOut 行, 但按 hIn 分组处理
        while (i < rowEnd_) {
            // 步骤 1: decode 行号得到 (n, c1, hOutStart)
            uint32_t nc1HOut = C1_ * HOut_;
            uint32_t n = i / nc1HOut;
            uint32_t rem = i % nc1HOut;
            uint32_t c1 = rem / HOut_;
            uint32_t hOutStart = rem % HOut_;
            int64_t nc1 = (int64_t)n * C1_ + c1;

            // 步骤 2: 计算当前核处理范围内同一个 (n,c1) 的 hOut 上界
            // 确保 blockEnd 不越界, hOutEnd 是连续区间 [hOutStart, hOutEnd)
            uint32_t blockEnd = (n * C1_ + c1 + 1) * HOut_;
            if (blockEnd > rowEnd_) blockEnd = rowEnd_;
            uint32_t hOutEnd = hOutStart + (blockEnd - i);

            // ---- Phase 1: pad-top (h_in=0) ----
            // hOut=0..padHLeft 映射到 hIn=0
            uint32_t padTopEnd = padHLeft_ + 1;
            if (hOutStart < padTopEnd) {
                uint32_t end = padTopEnd < hOutEnd ? padTopEnd : hOutEnd;
                ProcessPadRegion(nc1, hOutStart, end, 0, ping);
                ping = 1 - ping;
                i += end - hOutStart;
                hOutStart = end;
            }

            // ---- Phase 2: interior (h_in=1..H-2) ----
            // hOut=padHLeft+1..padHLeft+H-2 一一映射到 hIn=1..H-2
            uint32_t interiorStart = padHLeft_ + 1;
            uint32_t interiorEnd = padHLeft_ + H_ - 1;
            if (hOutStart < interiorEnd && hOutEnd > interiorStart) {
                uint32_t start = hOutStart > interiorStart ? hOutStart : interiorStart;
                uint32_t end = interiorEnd < hOutEnd ? interiorEnd : hOutEnd;
                ProcessInterior(nc1, start, end, ping);
                i += end - start;
                hOutStart = end;
            }

            // ---- Phase 3: pad-bottom (h_in=H-1) ----
            // hOut=padHLeft+H-1..HOut-1 映射到 hIn=H-1
            if (hOutStart < hOutEnd) {
                ProcessPadRegion(nc1, hOutStart, hOutEnd, H_ - 1, ping);
                ping = 1 - ping;
                i += hOutEnd - hOutStart;
            }
        }

        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
    }

private:
    // ProcessPadRegion: 处理顶部/底部填充区域
    // 特点: 同一 hIn 映射到多个连续的 hOut, 只需 CopyIn 一次, 循环 CopyOut 多次
    // 步骤: CopyIn(1行) → FillPad(原地填充) → 循环 CopyOut(多行)
    __aicore__ inline void ProcessPadRegion(int64_t nc1, uint32_t hOutStart, uint32_t hOutEnd,
                                            uint32_t hIn, uint8_t ping) {
        int64_t ubBase = (int64_t)ping * groupSize_;
        WaitFlag<HardEvent::MTE3_MTE2>(ping);

        // 1. CopyIn: 从 GM 读 1 行数据到 UB 的 dataOffset 位置
        int64_t xBase = (nc1 * H_ * W_ + (int64_t)hIn * W_) * C0;
        DataCopy(ub_[ubBase + dataOffset_], xGm_[xBase], W_ * C0);
        SetFlag<HardEvent::MTE2_V>(ping);   // MTE2 完成后触发 Vector
        WaitFlag<HardEvent::MTE2_V>(ping);

        // 2. FillPad: 用 Adds 指令原地填充左右 pad 区域
        // Adds(dst, src, 0, len): 将 src 的值复制 len 个元素到 dst
        // 左填充: 用 w=0 的值填充 padWLeft 次
        // 右填充: 用 w=W-1 的值填充 padWRight 次
        FillPadRow(ubBase);

        SetFlag<HardEvent::V_MTE3>(ping);
        WaitFlag<HardEvent::V_MTE3>(ping);

        // 3. CopyOut: 循环写多个 hOut 行 (每个 hOut 都复用同一 UB 数据)
        for (uint32_t hOut = hOutStart; hOut < hOutEnd; hOut++) {
            int64_t yBase = (nc1 * HOut_ * WOut_ + (int64_t)hOut * WOut_) * C0;
            DataCopy(yGm_[yBase], ub_[ubBase], rowStride_);
        }
        SetFlag<HardEvent::MTE3_MTE2>(ping);
    }

    // ProcessInterior: 处理内部区域 (h_in=1..H-2, 一一映射)
    // 特点: strided CopyIn 批量读取 hcnt 行, FillPad 多行, 批量 CopyOut
    // 步骤: strided CopyIn(hcnt行) → FillPad(多行) → 批量 CopyOut(hcnt行)
    __aicore__ inline void ProcessInterior(int64_t nc1, uint32_t hOutStart, uint32_t hOutEnd,
                                           uint8_t ping) {
        uint32_t hOut = hOutStart;
        while (hOut < hOutEnd) {
            // 当前批次处理的行数 (取 hcnt 和剩余行数的较小值)
            uint32_t hcnt = hcnt_;
            if (hOutEnd - hOut < hcnt) hcnt = hOutEnd - hOut;

            int64_t ubBase = (int64_t)ping * groupSize_;
            WaitFlag<HardEvent::MTE3_MTE2>(ping);

            // 1. strided CopyIn: 批量读取 hcnt 行数据到 UB
            // hInStart = hOut - padHLeft (一一映射关系)
            uint32_t hInStart = hOut - padHLeft_;
            int64_t xBase = (nc1 * H_ * W_ + (int64_t)hInStart * W_) * C0;

            if (hcnt == 1) {
                // 单行: 普通 DataCopy
                DataCopy(ub_[ubBase + dataOffset_], xGm_[xBase], W_ * C0);
            } else {
                // 多行: strided DataCopy
                // blockCount=hcnt: 拷贝 hcnt 块
                // blockLen=W: 每块 W 个 C0 向量 (W*C0 字节)
                // srcStride=0: GM 中每块连续
                // dstStride=WOut-W: UB 中每行间隔 (跳过左右 pad 区域)
                DataCopyParams params;
                params.blockCount = hcnt;
                params.blockLen = W_;
                params.srcStride = 0;
                params.dstStride = WOut_ - W_;
                DataCopy(ub_[ubBase + dataOffset_], xGm_[xBase], params);
            }
            SetFlag<HardEvent::MTE2_V>(ping);
            WaitFlag<HardEvent::MTE2_V>(ping);

            // 2. FillPad: 对每行原地填充左右 pad 区域
            for (uint32_t r = 0; r < hcnt; r++) {
                FillPadRow(ubBase + (int64_t)r * rowStride_);
            }
            SetFlag<HardEvent::V_MTE3>(ping);
            WaitFlag<HardEvent::V_MTE3>(ping);

            // 3. CopyOut: 批量写入 hcnt 行到 GM (单次 DataCopy)
            int64_t yBase = (nc1 * HOut_ * WOut_ + (int64_t)hOut * WOut_) * C0;
            DataCopy(yGm_[yBase], ub_[ubBase], hcnt * rowStride_);
            SetFlag<HardEvent::MTE3_MTE2>(ping);

            ping = 1 - ping;
            hOut += hcnt;
        }
    }

    // FillPadRow: 对一行 UB 数据原地填充左右 pad 区域
    // Adds(dst, src, 0, len): 将 src 的值复制 len 个元素到 dst (相当于原地复制)
    // 左填充: 从 dataOffset 位置 (w=0) 复制到 [0, padWLeft) 区间
    // 右填充: 从 (dataEnd - C0) 位置 (w=W-1) 复制到 [dataEnd, dataEnd+padWRight) 区间
    __aicore__ inline void FillPadRow(int64_t rowBase) {
        for (uint32_t i = 0; i < padWLeft_; i++) {
            Adds(ub_[rowBase + (int64_t)i * C0],
                 ub_[rowBase + dataOffset_], (T)0, C0);
        }
        for (uint32_t i = 0; i < padWRight_; i++) {
            Adds(ub_[rowBase + dataEnd_ + (int64_t)i * C0],
                 ub_[rowBase + dataOffset_ + (int64_t)(W_ - 1) * C0], (T)0, C0);
        }
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_;
    LocalTensor<T> ub_;
    GlobalTensor<T> xGm_, yGm_;
    uint32_t N_, C1_, H_, W_, padHLeft_, padHRight_, padWLeft_, padWRight_;
    uint32_t HOut_, WOut_, blockNum_, rowPerCore_, tailRow_, hcnt_;
    uint32_t coreId_, rowStart_, rowEnd_;
    uint32_t rowStride_, dataOffset_, dataEnd_, groupSize_;
};

/**
 * @brief PadReplicate 算子前向 Kernel（策略1：blockW分块模式）
 *
 * 适用场景：
 *   - UB空间不足以支持hcnt批量模式时使用
 *   - 逐行处理，但宽度方向分blockW块传输
 *
 * 与策略0（KernelPadReplicate）的区别：
 *   - 策略0：一次性批量读取hcnt行，减少GM访问但需要更多UB空间
 *   - 策略1：逐行处理，宽度分块传输，UB空间需求更小
 *
 * 缓冲区设计：
 *   - edgeBuf：存储左右边缘的1列数据（2*C0），用于填充边界
 *   - interiorBuf：存储中间数据块（2*blockWC0），双缓冲
 *
 * 处理流程：
 *   1. ProcessEdge：先处理左右边缘的pad列
 *   2. ProcessInterior：再处理中间数据（可能分多个block）
 */
template <typename T>
class KernelPadReplicateV2 {
public:
    __aicore__ inline KernelPadReplicateV2() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y,
                                GM_ADDR workspace, GM_ADDR tiling) {
        __gm__ uint32_t* t = (__gm__ uint32_t*)tiling;
        N_ = t[0]; C1_ = t[1]; H_ = t[2]; W_ = t[3];
        padHLeft_ = t[4]; padHRight_ = t[5]; padWLeft_ = t[6]; padWRight_ = t[7];
        HOut_ = t[8]; WOut_ = t[9];
        blockNum_ = t[10]; rowPerCore_ = t[11]; tailRow_ = t[12];
        blockW_ = t[13]; wSplitNum_ = t[14]; tailW_ = t[15];
        blockWC0_ = blockW_ * C0;

        xGm_.SetGlobalBuffer((__gm__ T*)x);
        yGm_.SetGlobalBuffer((__gm__ T*)y);

        coreId_ = GetBlockIdx();
        if (coreId_ >= blockNum_) return;
        rowStart_ = coreId_ * rowPerCore_;
        uint32_t myRows = (coreId_ == blockNum_ - 1 && tailRow_ > 0) ? tailRow_ : rowPerCore_;
        rowEnd_ = rowStart_ + myRows;
        uint32_t total = N_ * C1_ * HOut_;
        if (rowEnd_ > total) rowEnd_ = total;

        pipe.InitBuffer(edgeBuf_, 2 * C0 * 2 * sizeof(T));
        pipe.InitBuffer(interiorBuf_, 2 * blockWC0_ * sizeof(T));

        edgeL_ = edgeBuf_.Get<T>();
        edgeR_ = edgeL_[C0 * 2];
        interior_ = interiorBuf_.Get<T>();
    }

    __aicore__ inline void Process() {
        if (coreId_ >= blockNum_ || rowStart_ >= rowEnd_) return;

        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(2);
        SetFlag<HardEvent::MTE3_MTE2>(3);
        SetFlag<HardEvent::MTE3_MTE2>(4);
        SetFlag<HardEvent::MTE3_MTE2>(5);

        uint8_t ping = 0, pingInt = 0;
        for (uint32_t i = rowStart_; i < rowEnd_; i++) {
            ProcessRow(i, ping, pingInt);
            ping = 1 - ping;
        }

        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
        WaitFlag<HardEvent::MTE3_MTE2>(2);
        WaitFlag<HardEvent::MTE3_MTE2>(3);
        WaitFlag<HardEvent::MTE3_MTE2>(4);
        WaitFlag<HardEvent::MTE3_MTE2>(5);
    }

private:
    __aicore__ inline void ProcessRow(uint32_t rowIdx, uint8_t ping, uint8_t pingInt) {
        uint32_t nc1HOut = C1_ * HOut_;
        uint32_t n = rowIdx / nc1HOut;
        uint32_t rem = rowIdx % nc1HOut;
        uint32_t c1 = rem / HOut_;
        uint32_t hOut = rem % HOut_;

        int32_t hInSigned = (int32_t)hOut - (int32_t)padHLeft_;
        uint32_t hIn = (hInSigned < 0) ? 0 :
                       (hInSigned >= (int32_t)H_) ? (H_ - 1) : (uint32_t)hInSigned;

        int64_t nc1 = ((int64_t)n * C1_ + c1);
        int64_t xBase = (nc1 * H_ * W_ + (int64_t)hIn * W_) * C0;
        int64_t yBase = (nc1 * HOut_ * WOut_ + (int64_t)hOut * WOut_) * C0;

        ProcessEdge(xBase, yBase, ping);
        if (W_ > 0) {
            ProcessInterior(xBase, yBase, pingInt);
        }
    }

    __aicore__ inline void ProcessEdge(int64_t xBase, int64_t yBase, uint8_t ping) {
        WaitFlag<HardEvent::MTE3_MTE2>(ping);
        DataCopy(edgeL_[ping * C0], xGm_[xBase], C0);
        SetFlag<HardEvent::MTE2_MTE3>(ping);

        WaitFlag<HardEvent::MTE3_MTE2>(ping + 2);
        DataCopy(edgeR_[ping * C0], xGm_[xBase + (W_ - 1) * C0], C0);
        SetFlag<HardEvent::MTE2_MTE3>(ping + 2);

        WaitFlag<HardEvent::MTE2_MTE3>(ping);
        for (uint32_t i = 0; i < padWLeft_; i++) {
            DataCopy(yGm_[yBase + i * C0], edgeL_[ping * C0], C0);
        }
        SetFlag<HardEvent::MTE3_MTE2>(ping);

        WaitFlag<HardEvent::MTE2_MTE3>(ping + 2);
        for (uint32_t i = 0; i < padWRight_; i++) {
            DataCopy(yGm_[yBase + (padWLeft_ + W_ + i) * C0], edgeR_[ping * C0], C0);
        }
        SetFlag<HardEvent::MTE3_MTE2>(ping + 2);
    }

    __aicore__ inline void ProcessInterior(int64_t xBase, int64_t yBase, uint8_t ping) {
        uint32_t wOutStart = padWLeft_;
        uint32_t interiorEnd = padWLeft_ + W_;

        for (uint32_t blk = 0; blk < wSplitNum_; blk++) {
            uint32_t outStart = wOutStart + blk * blockW_;
            uint32_t outEnd = outStart + blockW_;
            if (outEnd > interiorEnd) outEnd = interiorEnd;
            if (outEnd <= outStart) break;
            uint32_t cnt = outEnd - outStart;

            uint32_t inStart = outStart - padWLeft_;

            WaitFlag<HardEvent::MTE3_MTE2>(ping + 4);
            DataCopy(interior_[ping * blockWC0_], xGm_[xBase + (int64_t)inStart * C0], cnt * C0);
            SetFlag<HardEvent::MTE2_MTE3>(ping + 4);

            WaitFlag<HardEvent::MTE2_MTE3>(ping + 4);
            DataCopy(yGm_[yBase + (int64_t)outStart * C0], interior_[ping * blockWC0_], cnt * C0);
            SetFlag<HardEvent::MTE3_MTE2>(ping + 4);
            ping = 1 - ping;
        }
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> edgeBuf_, interiorBuf_;
    LocalTensor<T> edgeL_, edgeR_, interior_;
    GlobalTensor<T> xGm_, yGm_;
    uint32_t N_, C1_, H_, W_, padHLeft_, padHRight_, padWLeft_, padWRight_;
    uint32_t HOut_, WOut_, blockNum_, rowPerCore_, tailRow_, blockW_, wSplitNum_, tailW_;
    uint32_t coreId_, rowStart_, rowEnd_, blockWC0_;
};

extern "C" __global__ __aicore__ void pad_replicate(GM_ADDR x, GM_ADDR y,
                                                    GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(padTiling, tiling);

    if (TILING_KEY_IS(0)) {
        KernelPadReplicate<float> op;
        op.Init(x, y, workspace, tiling);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        KernelPadReplicateV2<float> op;
        op.Init(x, y, workspace, tiling);
        op.Process();
    }
}
