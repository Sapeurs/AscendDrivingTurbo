/**
 * @file SolveTriangular_kernel.cpp
 * @brief SolveTriangular算子的Kernel端实现
 * @description 实现三角线性方程组求解 AX=B 或 XA=B
 *              采用多Batch并行 + 三级流水(CopyIn/Compute/CopyOut)
 */

#include "kernel_operator.h"

using namespace AscendC;

constexpr uint32_t BUFFER_NUM = 2;  // 双缓冲

template <typename T>
class SolveTriangular {
public:
    __aicore__ inline SolveTriangular()
    {}

    __aicore__ inline void Init(GM_ADDR gmA, GM_ADDR gmB, GM_ADDR gmX, SolveTriangularTilingData &tiling_data)
    {
        batchSize_ = tiling_data.batchSize;
        matrixN_ = tiling_data.matrixN;
        matrixK_ = tiling_data.matrixK;
        isUpper_ = tiling_data.isUpper;
        isUnitriangular_ = tiling_data.isUnitriangular;
        coreNum_ = tiling_data.coreNum;
        batchPerCore_ = tiling_data.batchPerCore;
        batchRemainder_ = tiling_data.batchRemainder;
        singleLoopTask_ = tiling_data.singleLoopTask;
        alignedN_ = tiling_data.alignedN;
        alignedK_ = tiling_data.alignedK;

        uint32_t blockIdx = GetBlockIdx();
        uint32_t startBatch, endBatch;

        if (blockIdx < batchRemainder_) {
            startBatch = blockIdx * (batchPerCore_ + 1);
            endBatch = startBatch + batchPerCore_ + 1;
        } else {
            startBatch = batchRemainder_ * (batchPerCore_ + 1) + (blockIdx - batchRemainder_) * batchPerCore_;
            endBatch = startBatch + batchPerCore_;
        }
        localBatchNum_ = endBatch - startBatch;
        localStartBatch_ = startBatch;

        // 确保singleLoopTask_不超过该核的实际batch数
        if (singleLoopTask_ > localBatchNum_) {
            singleLoopTask_ = localBatchNum_;
        }

        matrixAElements_ = matrixN_ * matrixN_;
        matrixBElements_ = matrixN_ * matrixK_;

        gmA_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(gmA), batchSize_ * matrixAElements_);
        gmB_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(gmB), batchSize_ * matrixBElements_);
        gmX_.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(gmX), batchSize_ * matrixBElements_);

        byteSizePerElement_ = sizeof(T);

        uint32_t alignedKBufferSize = alignedK_ * byteSizePerElement_;
        uint32_t alignedNBufferSize = alignedN_ * byteSizePerElement_;

        pipe_.InitBuffer(inQueueB_, BUFFER_NUM * singleLoopTask_ * alignedKBufferSize);
        pipe_.InitBuffer(outQueueX_, BUFFER_NUM * singleLoopTask_ * alignedKBufferSize);
        pipe_.InitBuffer(aRowQueue_, BUFFER_NUM * singleLoopTask_ * alignedNBufferSize);
        pipe_.InitBuffer(tmpQueue_, BUFFER_NUM * alignedKBufferSize);

        bLocal_ = inQueueB_.Get<T>();
        xLocal_ = outQueueX_.Get<T>();
        aRowLocal_ = aRowQueue_.Get<T>();
        tmpLocal_ = tmpQueue_.Get<T>();
    }

    __aicore__ inline void Process()
    {
        if (isUpper_ == 1) {
            ProcessUpper();
        } else {
            ProcessLower();
        }
    }

private:
    __aicore__ inline void ProcessLower()
    {
        for (uint32_t batchStart = 0; batchStart < localBatchNum_; batchStart += singleLoopTask_) {
            uint32_t currentBatch =
                (batchStart + singleLoopTask_ <= localBatchNum_) ? singleLoopTask_ : (localBatchNum_ - batchStart);

            uint8_t ping = 0;
            for (uint32_t row = 0; row < matrixN_; ++row) {
                CopyIn(ping, batchStart, currentBatch, row);

                SetFlag<HardEvent::MTE3_V>(ping);
                WaitFlag<HardEvent::MTE3_V>(ping);
                SetFlag<HardEvent::MTE2_V>(ping);
                WaitFlag<HardEvent::MTE2_V>(ping);
                ComputeLower(ping, batchStart, currentBatch, row);

                SetFlag<HardEvent::V_MTE3>(ping);
                WaitFlag<HardEvent::V_MTE3>(ping);
                CopyOut(ping, batchStart, currentBatch, row);

                ping = 1 - ping;
            }
        }
    }

    __aicore__ inline void ProcessUpper()
    {
        for (uint32_t batchStart = 0; batchStart < localBatchNum_; batchStart += singleLoopTask_) {
            uint32_t currentBatch =
                (batchStart + singleLoopTask_ <= localBatchNum_) ? singleLoopTask_ : (localBatchNum_ - batchStart);

            uint8_t ping = 0;
            for (int32_t rowSigned = static_cast<int32_t>(matrixN_) - 1; rowSigned >= 0; --rowSigned) {
                uint32_t row = static_cast<uint32_t>(rowSigned);
                CopyIn(ping, batchStart, currentBatch, row);

                SetFlag<HardEvent::MTE3_V>(ping);
                WaitFlag<HardEvent::MTE3_V>(ping);
                SetFlag<HardEvent::MTE2_V>(ping);
                WaitFlag<HardEvent::MTE2_V>(ping);
                ComputeUpper(ping, batchStart, currentBatch, row);

                SetFlag<HardEvent::V_MTE3>(ping);
                WaitFlag<HardEvent::V_MTE3>(ping);
                CopyOut(ping, batchStart, currentBatch, row);

                ping = 1 - ping;
            }
        }
    }

    __aicore__ inline void CopyIn(uint8_t ping, uint32_t batchStart, uint32_t numBatch, uint32_t row)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = numBatch;
        copyParams.blockLen = matrixK_ * byteSizePerElement_;
        // 间隔: 矩阵数量 - 单次搬运数量
        copyParams.srcStride = (matrixBElements_ - matrixK_) * byteSizePerElement_;
        copyParams.dstStride = 0;

        DataCopyPadExtParams<T> padParams;
        padParams.isPad = true;
        padParams.leftPadding = 0;
        padParams.rightPadding = alignedK_ - matrixK_;
        padParams.paddingValue = 0;

        uint32_t bOffset = (localStartBatch_ + batchStart) * matrixBElements_ + row * matrixK_;
        DataCopyPad(bLocal_[ping * singleLoopTask_ * alignedK_], gmB_[bOffset], copyParams, padParams);
    }

    __aicore__ inline void copyARow(uint8_t ping, LocalTensor<T> &aRowLocal_, uint32_t batchStart, uint32_t numBatch,
                                    uint32_t row)
    {
        DataCopyExtParams aCopyParams;
        aCopyParams.blockCount = numBatch;
        aCopyParams.blockLen = matrixN_ * byteSizePerElement_;
        aCopyParams.srcStride = (matrixAElements_ - matrixN_) * byteSizePerElement_;
        aCopyParams.dstStride = 0;

        DataCopyPadExtParams<T> aPadParams;
        aPadParams.isPad = true;
        aPadParams.leftPadding = 0;
        aPadParams.rightPadding = alignedN_ - matrixN_;
        aPadParams.paddingValue = 0;

        uint32_t aRowBaseOffset = (localStartBatch_ + batchStart) * matrixAElements_ + row * matrixN_;
        DataCopyPad(aRowLocal_[ping * singleLoopTask_ * alignedN_], gmA_[aRowBaseOffset], aCopyParams, aPadParams);
    }

    __aicore__ inline void ComputeLower(uint8_t ping, uint32_t batchStart, uint32_t numBatch, uint32_t row)
    {
        Adds(xLocal_[ping * singleLoopTask_ * alignedK_],
             bLocal_[ping * singleLoopTask_ * alignedK_],
             static_cast<T>(0),
             numBatch * alignedK_);

        if (row > 0) {
            copyARow(ping, aRowLocal_, batchStart, numBatch, row);

            DataCopyExtParams copyParams;
            copyParams.blockCount = numBatch;
            copyParams.blockLen = matrixK_ * byteSizePerElement_;
            copyParams.srcStride = (matrixBElements_ - matrixK_) * byteSizePerElement_;
            copyParams.dstStride = 0;

            DataCopyPadExtParams<T> padParams;
            padParams.isPad = true;
            padParams.leftPadding = 0;
            padParams.rightPadding = alignedK_ - matrixK_;
            padParams.paddingValue = 0;

            for (uint32_t j = 0; j < row; ++j) {
                uint32_t xjOffset = (localStartBatch_ + batchStart) * matrixBElements_ + j * matrixK_;

                SetFlag<HardEvent::V_MTE2>(ping);
                WaitFlag<HardEvent::V_MTE2>(ping);
                DataCopyPad(bLocal_[ping * singleLoopTask_ * alignedK_], gmX_[xjOffset], copyParams, padParams);
                SetFlag<HardEvent::MTE2_S>(ping);
                WaitFlag<HardEvent::MTE2_S>(ping);

                for (uint32_t i = 0; i < numBatch; ++i) {
                    T aVal = aRowLocal_.GetValue(ping * singleLoopTask_ * alignedN_ + i * alignedN_ + j);
                    uint32_t localOffset = i * alignedK_;

                    Muls(bLocal_[ping * singleLoopTask_ * alignedK_ + localOffset],
                         bLocal_[ping * singleLoopTask_ * alignedK_ + localOffset],
                         aVal,
                         alignedK_);
                }

                PipeBarrier<PIPE_V>();

                Sub(xLocal_[ping * singleLoopTask_ * alignedK_],
                    xLocal_[ping * singleLoopTask_ * alignedK_],
                    bLocal_[ping * singleLoopTask_ * alignedK_],
                    numBatch * alignedK_);
            }
        }

        if (isUnitriangular_ == 0) {
            if (row == 0) {
                copyARow(ping, aRowLocal_, batchStart, numBatch, row);
                SetFlag<HardEvent::MTE2_S>(ping);
                WaitFlag<HardEvent::MTE2_S>(ping);
            }
            for (uint32_t i = 0; i < numBatch; ++i) {
                T diagVal = aRowLocal_.GetValue(ping * singleLoopTask_ * alignedN_ + i * alignedN_ + row);
                Duplicate(tmpLocal_[ping * alignedK_], diagVal, alignedK_);
                PipeBarrier<PIPE_V>();
                Div(xLocal_[ping * singleLoopTask_ * alignedK_ + i * alignedK_],
                    xLocal_[ping * singleLoopTask_ * alignedK_ + i * alignedK_],
                    tmpLocal_[ping * alignedK_],
                    alignedK_);
            }
        }
    }

    __aicore__ inline void ComputeUpper(uint8_t ping, uint32_t batchStart, uint32_t numBatch, uint32_t row)
    {
        Adds(xLocal_[ping * singleLoopTask_ * alignedK_],
             bLocal_[ping * singleLoopTask_ * alignedK_],
             static_cast<T>(0),
             numBatch * alignedK_);

        // 减去已知解的贡献: x[row] -= sum(A[row,j] * x[j]) for j > row
        if (row < matrixN_ - 1) {
            copyARow(ping, aRowLocal_, batchStart, numBatch, row);

            DataCopyExtParams copyParams;
            copyParams.blockCount = numBatch;
            copyParams.blockLen = matrixK_ * byteSizePerElement_;
            copyParams.srcStride = (matrixBElements_ - matrixK_) * byteSizePerElement_;
            copyParams.dstStride = 0;

            DataCopyPadExtParams<T> padParams;
            padParams.isPad = true;
            padParams.leftPadding = 0;
            padParams.rightPadding = alignedK_ - matrixK_;
            padParams.paddingValue = 0;

            for (uint32_t j = row + 1; j < matrixN_; ++j) {
                uint32_t xjOffset = (localStartBatch_ + batchStart) * matrixBElements_ + j * matrixK_;

                SetFlag<HardEvent::V_MTE2>(ping);
                WaitFlag<HardEvent::V_MTE2>(ping);
                DataCopyPad(bLocal_[ping * singleLoopTask_ * alignedK_], gmX_[xjOffset], copyParams, padParams);
                SetFlag<HardEvent::MTE2_S>(ping);
                WaitFlag<HardEvent::MTE2_S>(ping);

                // 从aRowLocal读取A[row,j]
                for (uint32_t i = 0; i < numBatch; ++i) {
                    T aVal = aRowLocal_.GetValue(ping * singleLoopTask_ * alignedN_ + i * alignedN_ + j);
                    Muls(bLocal_[ping * singleLoopTask_ * alignedK_ + i * alignedK_],
                         bLocal_[ping * singleLoopTask_ * alignedK_ + i * alignedK_],
                         aVal,
                         alignedK_);
                }

                PipeBarrier<PIPE_V>();

                Sub(xLocal_[ping * singleLoopTask_ * alignedK_],
                    xLocal_[ping * singleLoopTask_ * alignedK_],
                    bLocal_[ping * singleLoopTask_ * alignedK_],
                    numBatch * alignedK_);
            }
        }

        if (isUnitriangular_ == 0) {
            if (row == matrixN_ - 1) {
                copyARow(ping, aRowLocal_, batchStart, numBatch, row);
                SetFlag<HardEvent::MTE2_S>(ping);
                WaitFlag<HardEvent::MTE2_S>(ping);
            }
            for (uint32_t i = 0; i < numBatch; ++i) {
                T diagVal = aRowLocal_.GetValue(ping * singleLoopTask_ * alignedN_ + i * alignedN_ + row);
                Duplicate(tmpLocal_[ping * alignedK_], diagVal, alignedK_);
                PipeBarrier<PIPE_V>();
                Div(xLocal_[ping * singleLoopTask_ * alignedK_ + i * alignedK_],
                    xLocal_[ping * singleLoopTask_ * alignedK_ + i * alignedK_],
                    tmpLocal_[ping * alignedK_],
                    alignedK_);
            }
        }
    }

    __aicore__ inline void CopyOut(uint8_t ping, uint32_t batchStart, uint32_t numBatch, uint32_t row)
    {
        DataCopyExtParams outParams;
        outParams.blockCount = numBatch;
        outParams.blockLen = matrixK_ * byteSizePerElement_;
        outParams.srcStride = 0;
        outParams.dstStride = (matrixBElements_ - matrixK_) * byteSizePerElement_;

        uint32_t xOffset = (localStartBatch_ + batchStart) * matrixBElements_ + row * matrixK_;
        DataCopyPad(gmX_[xOffset], xLocal_[ping * singleLoopTask_ * alignedK_], outParams);
    }

    TPipe pipe_;
    TBuf<TPosition::VECCALC> inQueueB_;
    TBuf<TPosition::VECCALC> outQueueX_;
    TBuf<TPosition::VECCALC> aRowQueue_;
    TBuf<TPosition::VECCALC> tmpQueue_;

    GlobalTensor<T> gmA_;
    GlobalTensor<T> gmB_;
    GlobalTensor<T> gmX_;

    LocalTensor<T> bLocal_;
    LocalTensor<T> xLocal_;
    LocalTensor<T> aRowLocal_;
    LocalTensor<T> tmpLocal_;

    uint32_t batchSize_;
    uint32_t matrixN_;
    uint32_t matrixK_;
    uint32_t isUpper_;
    uint32_t isUnitriangular_;
    uint32_t coreNum_;
    uint32_t batchPerCore_;
    uint32_t batchRemainder_;
    uint32_t singleLoopTask_;
    uint32_t alignedN_;
    uint32_t alignedK_;

    uint32_t localBatchNum_;
    uint32_t localStartBatch_;
    uint32_t matrixAElements_;
    uint32_t matrixBElements_;
    uint32_t byteSizePerElement_;
};

// ==================== Kernel入口函数 ====================
extern "C" __global__ __aicore__ void solve_triangular(GM_ADDR gmA, GM_ADDR gmB, GM_ADDR gmX, GM_ADDR workspace,
                                                       GM_ADDR tiling)
{

    GET_TILING_DATA(tiling_data, tiling);

    if (TILING_KEY_IS(0)) {
        SolveTriangular<float> op;
        op.Init(gmA, gmB, gmX, tiling_data);
        op.Process();
    } else if (TILING_KEY_IS(1)) {
        SolveTriangular<half> op;
        op.Init(gmA, gmB, gmX, tiling_data);
        op.Process();
    }
}