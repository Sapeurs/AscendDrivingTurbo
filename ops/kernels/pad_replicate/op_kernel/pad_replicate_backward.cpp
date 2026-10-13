/*

Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
*/
#include "kernel_operator.h"

using namespace AscendC;

constexpr int32_t C0 = 8;

/**
 * @brief PadReplicate 算子反向 Kernel（策略0：hcnt批量模式）
 *
 * 功能说明：
 *   - 反向传播时，将梯度从填充区域聚合回原始输入区域
 *   - 输入：grad_y [N, C1, HOut, WOut, C0]
 *   - 输出：grad_x [N, C1, H, W, C0]
 *
 * 梯度聚合逻辑：
 *   - 填充区域的梯度需要累加到对应的原始像素
 *   - 例如：hOut=0 的梯度累加到 hIn=0（因为前向时 hIn=0 复制到了 hOut=0）
 *
 * UB布局分配：
 *   - inBase1：用于批量CopyIn的缓冲区1
 *   - inBase2：用于批量CopyIn的缓冲区2（ping-pong）
 *   - accBase：用于累加pad区域的梯度
 *   - tmp0/tmp1：临时缓冲区
 *
 * 处理流程：
 *   1. Pad-Top区域：将 hOut=0..padHLeft 的梯度累加到 hIn=0
 *   2. Interior区域：一一映射累加（hOut 与 hIn 对应）
 *   3. Pad-Bottom区域：将 hOut=HOut-padHRight..HOut-1 的梯度累加到 hIn=H-1
 */
template <typename T>
class KernelPadReplicateBackward {
public:
    __aicore__ inline KernelPadReplicateBackward() {}

    __aicore__ inline void Init(GM_ADDR gradY, GM_ADDR gradX,
                                GM_ADDR workspace, GM_ADDR tiling) {
        __gm__ uint32_t* t = (__gm__ uint32_t*)tiling;
        N_ = t[0]; C1_ = t[1]; H_ = t[2]; W_ = t[3];
        padHLeft_ = t[4]; padHRight_ = t[5]; padWLeft_ = t[6]; padWRight_ = t[7];
        HOut_ = t[8]; WOut_ = t[9];
        blockNum_ = t[10]; rowPerCore_ = t[11]; tailRow_ = t[12];
        hcnt_ = t[17];

        gradYGm_.SetGlobalBuffer((__gm__ T*)gradY);
        gradXGm_.SetGlobalBuffer((__gm__ T*)gradX);

        coreId_ = GetBlockIdx();
        if (coreId_ >= blockNum_) return;
        rowStart_ = coreId_ * rowPerCore_;
        uint32_t myRows = (coreId_ == blockNum_ - 1 && tailRow_ > 0) ? tailRow_ : rowPerCore_;
        rowEnd_ = rowStart_ + myRows;
        uint32_t total = N_ * C1_ * H_;
        if (rowEnd_ > total) rowEnd_ = total;

        rowStride_ = WOut_ * C0;

        uint32_t ubSize = (2 * hcnt_ * rowStride_ + rowStride_ + rowStride_) * sizeof(T);
        pipe.InitBuffer(buf_, ubSize);
        ub_ = buf_.Get<T>();

        inBase1_ = 0;
        inBase2_ = (int64_t)hcnt_ * rowStride_;
        accBase_ = 2 * (int64_t)hcnt_ * rowStride_;
        tmp0_ = accBase_ + rowStride_;
        tmp1_ = tmp0_ + C0;
    }

    __aicore__ inline void Process() {
        if (coreId_ >= blockNum_ || rowStart_ >= rowEnd_) return;
        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(2);
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::V_MTE2>(2);
        uint8_t ping = 0;
        uint32_t i = rowStart_;

        while (i < rowEnd_) {
            uint32_t nc1H = C1_ * H_;
            uint32_t n = i / nc1H;
            uint32_t rem = i % nc1H;
            uint32_t c1 = rem / H_;
            uint32_t hInStart = rem % H_;
            int64_t nc1 = (int64_t)n * C1_ + c1;

            uint32_t blockEnd = (n * C1_ + c1 + 1) * H_;
            if (blockEnd > rowEnd_) blockEnd = rowEnd_;
            uint32_t hInEnd = hInStart + (blockEnd - i);

            if (hInStart == 0) {
                if (H_ > 1) {
                    ProcessPadRegion(nc1, 0, padHLeft_ + 1, 0, ping);
                } else {
                    ProcessPadRegion(nc1, 0, HOut_, 0, ping);
                }
                i += 1;
                hInStart = 1;
            }

            uint32_t interiorEnd = H_ - 1;
            if (hInStart < interiorEnd && hInEnd > 1) {
                uint32_t start = hInStart > 1 ? hInStart : 1;
                uint32_t end = interiorEnd < hInEnd ? interiorEnd : hInEnd;
                ProcessInterior(nc1, start, end, ping);
                i += end - start;
                hInStart = end;
            }

            if (hInStart < hInEnd && hInStart == H_ - 1) {
                ProcessPadRegion(nc1, padHLeft_ + H_ - 1, padHRight_ + 1, H_ - 1, ping);
                i += 1;
            }
        }

        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
        WaitFlag<HardEvent::MTE3_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(2);
    }

private:
    // Pad region: H accumulate in accBase_ (slot 2), W accumulate in-place, CopyOut
    // inBase[ping] used for CopyIn rows 1..hOutCount-1 with MTE2_V pingpong
    __aicore__ inline void ProcessPadRegion(int64_t nc1, uint32_t hOutStart, uint32_t hOutCount,
                                            uint32_t hIn, uint8_t& ping) {
        int64_t gyBase = (nc1 * HOut_ * WOut_ + (int64_t)hOutStart * WOut_) * C0;
        WaitFlag<HardEvent::MTE3_MTE2>(2);
        DataCopy(ub_[accBase_], gradYGm_[gyBase], rowStride_);
        SetFlag<HardEvent::MTE2_V>(2);
        WaitFlag<HardEvent::MTE2_V>(2);
        for (uint32_t r = 1; r < hOutCount; r++) {
            WaitFlag<HardEvent::V_MTE2>(2);
            DataCopy(ub_[tmp0_], gradYGm_[gyBase + (int64_t)r * rowStride_], rowStride_);
            SetFlag<HardEvent::MTE2_V>(2);
            WaitFlag<HardEvent::MTE2_V>(2);
            Add(ub_[accBase_], ub_[accBase_], ub_[tmp0_], rowStride_);
            SetFlag<HardEvent::V_MTE2>(2);
        }
        WAccumulateInPlace(accBase_);
        //PipeBarrier<PIPE_ALL>();
        SetFlag<HardEvent::V_MTE3>(2);
        WaitFlag<HardEvent::V_MTE3>(2);
        int64_t gxBase = (nc1 * H_ * W_ + (int64_t)hIn * W_) * C0;
        DataCopy(gradXGm_[gxBase], ub_[accBase_ + (int64_t)padWLeft_ * C0], W_ * C0);
        SetFlag<HardEvent::MTE3_MTE2>(2);
    }

    // ProcessInterior: 内部区域处理，使用 ping-pong 双缓冲
    // 流水线阶段：MTE3_MTE2(上一批次CopyOut) -> MTE2(当前批次CopyIn) -> Vector(逐元素累加) -> V_MTE3 -> MTE3_MTE2(当前批次CopyOut)
    // CopyIn(MTE2) on buffer[ping] overlaps with Vector+CopyOut of previous group on buffer[1-ping]
    __aicore__ inline void ProcessInterior(int64_t nc1, uint32_t hInStart, uint32_t hInEnd, uint8_t& ping) {
        uint32_t hIn = hInStart;
        while (hIn < hInEnd) {
            uint32_t hcnt = hcnt_;
            if (hInEnd - hIn < hcnt) hcnt = hInEnd - hIn;

            uint32_t hOutStart = hIn + padHLeft_;
            int64_t gyBase = (nc1 * HOut_ * WOut_ + (int64_t)hOutStart * WOut_) * C0;
            int64_t ubBase = (ping == 0) ? inBase1_ : inBase2_;

            // 1. Wait for previous MTE3 (CopyOut) on same buffer
            WaitFlag<HardEvent::MTE3_MTE2>(ping);
            // 2. CopyIn HCNT rows (MTE2) �?single contiguous DataCopy
            DataCopy(ub_[ubBase], gradYGm_[gyBase], hcnt * rowStride_);
            SetFlag<HardEvent::MTE2_V>(ping);
            WaitFlag<HardEvent::MTE2_V>(ping);

            // 3. W accumulate per row (Vector, PIPE_V)
            for (uint32_t r = 0; r < hcnt; r++) {
                int64_t off = ubBase + (int64_t)r * rowStride_;
                WAccumulateInPlace(off);
            }
            //PipeBarrier<PIPE_ALL>();
            SetFlag<HardEvent::V_MTE3>(ping);
            WaitFlag<HardEvent::V_MTE3>(ping);

            // 4. CopyOut: single strided DataCopy (hcnt rows, W*C0 per row)
            int64_t gxBase = (nc1 * H_ * W_ + (int64_t)hIn * W_) * C0;
            int64_t ubOff = ubBase + (int64_t)padWLeft_ * C0;
            DataCopyParams params;
            params.blockCount = hcnt;
            params.blockLen = W_;               // W*C0*4/32 = W (32B blocks)
            params.srcStride = WOut_ - W_;      // gap in UB between rows
            params.dstStride = 0;               // contiguous in GM
            DataCopy(gradXGm_[gxBase], ub_[ubOff], params);
            SetFlag<HardEvent::MTE3_MTE2>(ping);

            ping = 1 - ping;
            hIn += hcnt;
        }
    }

    // W accumulate in-place (PIPE_ALL version for ProcessPadRegion)
    __aicore__ inline void WAccumulateInPlace(int64_t off) {
        int64_t leftTarget = off + (int64_t)padWLeft_ * C0;
        for (int32_t i = (int32_t)padWLeft_ - 1; i >= 0; i--) {
            Add(ub_[leftTarget], ub_[leftTarget], ub_[off + (int64_t)i * C0], C0);
            PipeBarrier<PIPE_V>();
        }
        int64_t rightTarget = off + (int64_t)(padWLeft_ + W_ - 1) * C0;
        for (uint32_t i = 1; i <= padWRight_; i++) {
            Add(ub_[rightTarget], ub_[rightTarget],
                ub_[rightTarget + (int64_t)i * C0], C0);
            PipeBarrier<PIPE_V>();
        }
    }

    // CopyOut: single contiguous copy from offset padWLeft*C0, size W*C0
    __aicore__ inline void CopyOutStrided(int64_t gxBase, int64_t ubOff) {
        DataCopy(gradXGm_[gxBase], ub_[ubOff + (int64_t)padWLeft_ * C0], W_ * C0);
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> buf_;
    LocalTensor<T> ub_;
    GlobalTensor<T> gradYGm_, gradXGm_;
    uint32_t N_, C1_, H_, W_, padHLeft_, padHRight_, padWLeft_, padWRight_;
    uint32_t HOut_, WOut_, blockNum_, rowPerCore_, tailRow_, hcnt_;
    uint32_t coreId_, rowStart_, rowEnd_, rowStride_;
    int64_t inBase1_, inBase2_, accBase_, tmp0_, tmp1_;
};

/**
 * @brief PadReplicate 算子反向 Kernel（策略1：blockW分块模式）
 *
 * 适用场景：
 *   - UB空间不足以支持hcnt批量模式时使用
 *   - 与前向V2版本对应，逐行分块处理
 *
 * 与策略0的区别：
 *   - 策略0：批量处理多行，减少GM访问
 *   - 策略1：逐行处理，宽度分块传输
 *
 * 缓冲区设计：
 *   - edgeBuf：存储左右边缘累加结果（2*C0）
 *   - xBuf：临时存储单列数据（C0）
 *   - interiorBuf：存储中间数据块（双缓冲）
 *
 * 处理流程：
 *   1. GetHOutRange：根据hIn计算对应的hOut范围
 *   2. ProcessEdge：累加左右边缘列的梯度
 *   3. ProcessInterior：累加中间列的梯度（可能分多块）
 */
template <typename T>
class KernelPadReplicateBackwardV2 {
public:
    __aicore__ inline KernelPadReplicateBackwardV2() {}

    __aicore__ inline void Init(GM_ADDR gradY, GM_ADDR gradX,
                                GM_ADDR workspace, GM_ADDR tiling) {
        __gm__ uint32_t* t = (__gm__ uint32_t*)tiling;
        N_ = t[0]; C1_ = t[1]; H_ = t[2]; W_ = t[3];
        padHLeft_ = t[4]; padHRight_ = t[5]; padWLeft_ = t[6]; padWRight_ = t[7];
        HOut_ = t[8]; WOut_ = t[9];
        blockNum_ = t[10]; rowPerCore_ = t[11]; tailRow_ = t[12];
        blockW_ = t[13]; wSplitNum_ = t[14]; tailW_ = t[15];
        blockWC0_ = blockW_ * C0;

        gradYGm_.SetGlobalBuffer((__gm__ T*)gradY);
        gradXGm_.SetGlobalBuffer((__gm__ T*)gradX);

        coreId_ = GetBlockIdx();
        if (coreId_ >= blockNum_) return;
        rowStart_ = coreId_ * rowPerCore_;
        uint32_t myRows = (coreId_ == blockNum_ - 1 && tailRow_ > 0) ? tailRow_ : rowPerCore_;
        rowEnd_ = rowStart_ + myRows;
        uint32_t total = N_ * C1_ * H_;
        if (rowEnd_ > total) rowEnd_ = total;

        pipe.InitBuffer(edgeBuf_, 2 * C0 * 2 * sizeof(T));
        pipe.InitBuffer(xBuf_, C0 * sizeof(T));
        pipe.InitBuffer(interiorBuf_, 2 * blockWC0_ * sizeof(T));

        edgeL_ = edgeBuf_.Get<T>();
        edgeR_ = edgeL_[C0 * 2];
        x_ = xBuf_.Get<T>();
        interior_ = interiorBuf_.Get<T>();
    }

    __aicore__ inline void Process() {
        if (coreId_ >= blockNum_ || rowStart_ >= rowEnd_) return;
        uint8_t ping = 0;
        SetFlag<HardEvent::MTE3_MTE2>(0);
        SetFlag<HardEvent::MTE3_MTE2>(1);
        SetFlag<HardEvent::MTE3_MTE2>(2);
        SetFlag<HardEvent::MTE3_MTE2>(3);
        for (uint32_t i = rowStart_; i < rowEnd_; i++) {
            ProcessRow(i, ping);
            ping = 1 - ping;
        }
        WaitFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(1);
        WaitFlag<HardEvent::MTE3_MTE2>(2);
        WaitFlag<HardEvent::MTE3_MTE2>(3);
    }

private:
    __aicore__ inline void ProcessRow(uint32_t rowIdx, uint8_t ping) {
        uint32_t nc1H = C1_ * H_;
        uint32_t n = rowIdx / nc1H;
        uint32_t rem = rowIdx % nc1H;
        uint32_t c1 = rem / H_;
        uint32_t hIn = rem % H_;
        int64_t nc1 = ((int64_t)n * C1_ + c1);

        uint32_t hOutStart, hOutCount;
        GetHOutRange(hIn, hOutStart, hOutCount);

        int64_t gxBase = (nc1 * H_ * W_ + (int64_t)hIn * W_) * C0;

        ProcessEdge(nc1, hOutStart, hOutCount, gxBase, ping);
        if (W_ > 2) {
            ProcessInterior(nc1, hOutStart, hOutCount, gxBase, ping);
        }
    }

    __aicore__ inline void GetHOutRange(uint32_t hIn, uint32_t& hStart, uint32_t& hCount) {
        if (H_ <= 1) {
            hStart = 0; hCount = HOut_;
        } else if (hIn == 0) {
            hStart = 0; hCount = padHLeft_ + 1;
        } else if (hIn == H_ - 1) {
            hStart = padHLeft_ + H_ - 1; hCount = padHRight_ + 1;
        } else {
            hStart = hIn + padHLeft_; hCount = 1;
        }
    }

    __aicore__ inline void ProcessEdge(int64_t nc1, uint32_t hOutStart, uint32_t hOutCount,
                                        int64_t gxBase, uint8_t ping) {
        uint32_t wLCount = (W_ > 1) ? (padWLeft_ + 1) : WOut_;
        WaitFlag<HardEvent::MTE3_MTE2>(ping);
        bool first = true;
        for (uint32_t hi = 0; hi < hOutCount; hi++) {
            uint32_t hOut = hOutStart + hi;
            int64_t gyRow = (nc1 * HOut_ * WOut_ + (int64_t)hOut * WOut_) * C0;
            for (uint32_t wi = 0; wi < wLCount; wi++) {
                DataCopy(x_, gradYGm_[gyRow + (int64_t)wi * C0], C0);
                PipeBarrier<PIPE_ALL>();
                if (first) { DataCopy(edgeL_[ping * C0], x_, C0); first = false; }
                else { Add(edgeL_[ping * C0], edgeL_[ping * C0], x_, C0); }
                PipeBarrier<PIPE_ALL>();
            }
        }
        DataCopy(gradXGm_[gxBase], edgeL_[ping * C0], C0);
        SetFlag<HardEvent::MTE3_MTE2>(ping);

        if (W_ > 1) {
            uint32_t wRStart = padWLeft_ + W_ - 1;
            WaitFlag<HardEvent::MTE3_MTE2>(ping + 2);
            first = true;
            for (uint32_t hi = 0; hi < hOutCount; hi++) {
                uint32_t hOut = hOutStart + hi;
                int64_t gyRow = (nc1 * HOut_ * WOut_ + (int64_t)hOut * WOut_) * C0;
                for (uint32_t wi = 0; wi < padWRight_ + 1; wi++) {
                    DataCopy(x_, gradYGm_[gyRow + (int64_t)(wRStart + wi) * C0], C0);
                    PipeBarrier<PIPE_ALL>();
                    if (first) { DataCopy(edgeR_[ping * C0], x_, C0); first = false; }
                    else { Add(edgeR_[ping * C0], edgeR_[ping * C0], x_, C0); }
                    PipeBarrier<PIPE_ALL>();
                }
            }
            DataCopy(gradXGm_[gxBase + (int64_t)(W_ - 1) * C0], edgeR_[ping * C0], C0);
            SetFlag<HardEvent::MTE3_MTE2>(ping + 2);
        }
    }

    __aicore__ inline void ProcessInterior(int64_t nc1, uint32_t hOutStart, uint32_t hOutCount,
                                            int64_t gxBase, uint8_t ping) {
        uint32_t wInStart = 1;
        uint32_t wInEnd = W_ - 1;

        for (uint32_t blk = 0; blk < wSplitNum_; blk++) {
            uint32_t inStart = wInStart + blk * blockW_;
            uint32_t inEnd = inStart + blockW_;
            if (inEnd > wInEnd) inEnd = wInEnd;
            if (inEnd <= inStart) break;
            uint32_t cnt = inEnd - inStart;

            uint32_t outStart = inStart + padWLeft_;
            uint32_t hOut0 = hOutStart;
            int64_t gyRow0 = (nc1 * HOut_ * WOut_ + (int64_t)hOut0 * WOut_) * C0;
            DataCopy(interior_[ping * blockWC0_],
                     gradYGm_[gyRow0 + (int64_t)outStart * C0], cnt * C0);

            for (uint32_t hi = 1; hi < hOutCount; hi++) {
                PipeBarrier<PIPE_ALL>();
                uint32_t hOuti = hOutStart + hi;
                int64_t gyRowi = (nc1 * HOut_ * WOut_ + (int64_t)hOuti * WOut_) * C0;
                DataCopy(interior_[(1 - ping) * blockWC0_],
                         gradYGm_[gyRowi + (int64_t)outStart * C0], cnt * C0);
                PipeBarrier<PIPE_ALL>();
                Add(interior_[ping * blockWC0_], interior_[ping * blockWC0_],
                    interior_[(1 - ping) * blockWC0_], cnt * C0);
            }

            PipeBarrier<PIPE_ALL>();
            DataCopy(gradXGm_[gxBase + (int64_t)inStart * C0],
                     interior_[ping * blockWC0_], cnt * C0);
            ping = 1 - ping;
        }
    }

    TPipe pipe;
    TBuf<TPosition::VECCALC> edgeBuf_, xBuf_, interiorBuf_;
    LocalTensor<T> edgeL_, edgeR_, x_, interior_;
    GlobalTensor<T> gradYGm_, gradXGm_;
    uint32_t N_, C1_, H_, W_, padHLeft_, padHRight_, padWLeft_, padWRight_;
    uint32_t HOut_, WOut_, blockNum_, rowPerCore_, tailRow_, blockW_, wSplitNum_, tailW_;
    uint32_t coreId_, rowStart_, rowEnd_, blockWC0_;
};

extern "C" __global__ __aicore__ void pad_replicate_backward(GM_ADDR gradY, GM_ADDR gradX,
                                                             GM_ADDR workspace, GM_ADDR tiling) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    GET_TILING_DATA(padBwdTiling, tiling);

    if (TILING_KEY_IS(0)) {
        KernelPadReplicateBackward<float> op;
        op.Init(gradY, gradX, workspace, tiling);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        KernelPadReplicateBackwardV2<float> op;
        op.Init(gradY, gradX, workspace, tiling);
        op.Process();
    }
}