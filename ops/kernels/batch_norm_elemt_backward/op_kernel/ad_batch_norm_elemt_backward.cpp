/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"

using namespace AscendC;

namespace AdBatchNormElemtBackward {

template <typename T_IN, typename T_OUT>
class AdBatchNormElemtBackwardKernel {
public:
    __aicore__ inline AdBatchNormElemtBackwardKernel() {}

    __aicore__ inline void Init(
        GM_ADDR gradOut, GM_ADDR input, GM_ADDR mean, GM_ADDR invstd, GM_ADDR weight,
        GM_ADDR sumDy, GM_ADDR sumDyXmu, GM_ADDR count, GM_ADDR gradInput,
        GM_ADDR workspace, const AdBatchNormElemtBackwardTilingData* tilingData)
    {
        totalElements_ = tilingData->totalElements;
        channelNum_ = tilingData->channelNum;
        hwNum_ = tilingData->hwNum;
        usedCoreNum_ = tilingData->usedCoreNum;
        isHalf_ = (tilingData->inputDtype == 1);
        tileSize_ = tilingData->tileSize;

        elementSize_ = isHalf_ ? 2 : 4;

        // Compute N from totalElements = N * C * H * W
        nNum_ = totalElements_ / (channelNum_ * hwNum_);

        gradOutGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T_IN*>(gradOut), totalElements_);
        inputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T_IN*>(input), totalElements_);
        gradInputGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T_OUT*>(gradInput), totalElements_);

        meanGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(mean), channelNum_);
        invstdGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(invstd), channelNum_);
        // GM inputs sumDy/sumDyXmu are already meanDy/meanDyXmu
        // (pre-divided by count in C++ binding layer via PyTorch ops)
        meanDyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumDy), channelNum_);
        meanDyXmuGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(sumDyXmu), channelNum_);

        if (weight != nullptr) {
            weightGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(weight), channelNum_);
            hasWeight_ = true;
        } else {
            hasWeight_ = false;
        }
        // count is no longer used in kernel — division done in C++ binding layer

        int64_t alignedTile = AlignUp32(tileSize_);
        pipe.InitBuffer(inQueueGradOut_, BUFFER_NUM, alignedTile * elementSize_);
        pipe.InitBuffer(inQueueInput_, BUFFER_NUM, alignedTile * elementSize_);
        pipe.InitBuffer(outQueueGradInput_, BUFFER_NUM, alignedTile * elementSize_);

        int64_t alignedC = AlignUp32(channelNum_);
        // Per-channel coefficient buffers
        pipe.InitBuffer(invstdSqBuf_, alignedC * FLOAT_SIZE);
        pipe.InitBuffer(scaleBuf_, alignedC * FLOAT_SIZE);
        // Temp buffers for DataCopy from GM
        pipe.InitBuffer(invstdBuf_, alignedC * FLOAT_SIZE);
        pipe.InitBuffer(weightBuf_, alignedC * FLOAT_SIZE);
        pipe.InitBuffer(meanDyCopyBuf_, alignedC * FLOAT_SIZE);
        pipe.InitBuffer(meanBuf_, alignedC * FLOAT_SIZE);
        pipe.InitBuffer(meanDyXmuCopyBuf_, alignedC * FLOAT_SIZE);
        // Temp buffers for tile computation
        pipe.InitBuffer(tmpBuf_, alignedTile * FLOAT_SIZE);
        pipe.InitBuffer(tmp2Buf_, alignedTile * FLOAT_SIZE);

        meanDyCopyTensor_ = meanDyCopyBuf_.Get<float>();
        meanTensor_ = meanBuf_.Get<float>();
        meanDyXmuCopyTensor_ = meanDyXmuCopyBuf_.Get<float>();
        invstdSqTensor_ = invstdSqBuf_.Get<float>();
        scaleTensor_ = scaleBuf_.Get<float>();
        invstdTensor_ = invstdBuf_.Get<float>();
        weightTensor_ = weightBuf_.Get<float>();
        tmpTensor_ = tmpBuf_.Get<float>();
        tmp2Tensor_ = tmp2Buf_.Get<float>();
    }

    __aicore__ inline void Process()
    {
        if (GetBlockIdx() >= usedCoreNum_) {
            return;
        }
        PrecomputeCoefficients();
        ProcessPerCore();
    }

private:
    __aicore__ inline void PrecomputeCoefficients()
    {
        int64_t alignedC = AlignUp32(channelNum_);

        // DataCopy all coefficient vectors from GM to UB first (MTE2 pipe)
        DataCopy(invstdTensor_, invstdGm_, alignedC);
        DataCopy(meanTensor_, meanGm_, alignedC);
        if (hasWeight_) {
            DataCopy(weightTensor_, weightGm_, alignedC);
        }
        DataCopy(meanDyCopyTensor_, meanDyGm_, alignedC);
        DataCopy(meanDyXmuCopyTensor_, meanDyXmuGm_, alignedC);

        // MTE2 -> S synchronization
        event_t eventId = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_S));
        SetFlag<HardEvent::MTE2_S>(eventId);
        WaitFlag<HardEvent::MTE2_S>(eventId);

        // Precompute per-channel coefficients (S pipe: GetValue/SetValue).
        // These are reused across all (N,C) blocks for the same channel.
        //   invstdSq = invstd * invstd
        //   scale    = invstd * weight  (or invstd if no weight)
        //
        // mean_dy and mean_dy_xmu are already pre-divided by count
        // (via PyTorch ops in C++ binding layer)
        for (int64_t i = 0; i < channelNum_; i++) {
            float invstdVal = invstdTensor_.GetValue(i);
            float w = 1.0f;
            if (hasWeight_) {
                w = weightTensor_.GetValue(i);
            }
            float invstdSq = invstdVal * invstdVal;
            float scale = invstdVal * w;

            invstdSqTensor_.SetValue(i, invstdSq);
            scaleTensor_.SetValue(i, scale);
        }

        // S -> V synchronization
        event_t eventIdSV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::S_V));
        SetFlag<HardEvent::S_V>(eventIdSV);
        WaitFlag<HardEvent::S_V>(eventIdSV);
    }

    __aicore__ inline void ProcessPerCore()
    {
        int64_t totalBlocks = nNum_ * channelNum_;
        int64_t blocksPerCore = totalBlocks / usedCoreNum_;
        int64_t bigCoreNum = totalBlocks % usedCoreNum_;

        int64_t blockIdx = GetBlockIdx();
        int64_t myBlockStart;
        int64_t myBlockCount;

        if (blockIdx < bigCoreNum) {
            myBlockStart = blockIdx * (blocksPerCore + 1);
            myBlockCount = blocksPerCore + 1;
        } else {
            myBlockStart = blockIdx * blocksPerCore + bigCoreNum;
            myBlockCount = blocksPerCore;
        }

        for (int64_t b = 0; b < myBlockCount; b++) {
            int64_t globalBlockIdx = myBlockStart + b;
            int64_t c = globalBlockIdx % channelNum_;
            int64_t baseOffset = globalBlockIdx * hwNum_;

            float meanDy = meanDyCopyTensor_.GetValue(c);
            float meanVal = meanTensor_.GetValue(c);
            float meanDyXmu = meanDyXmuCopyTensor_.GetValue(c);
            float invstdSq = invstdSqTensor_.GetValue(c);
            float scale = scaleTensor_.GetValue(c);

            int64_t remaining = hwNum_;
            int64_t offset = baseOffset;
            while (remaining > 0) {
                int64_t curTile = (remaining > tileSize_) ? tileSize_ : remaining;
                CopyIn(offset, curTile);
                Compute(offset, curTile, meanDy, meanVal, meanDyXmu, invstdSq, scale);
                CopyOut(offset, curTile);
                offset += curTile;
                remaining -= curTile;
            }
        }
    }

    __aicore__ inline void CopyIn(int64_t offset, int64_t count)
    {
        LocalTensor<T_IN> gradOutLocal = inQueueGradOut_.AllocTensor<T_IN>();
        LocalTensor<T_IN> inputLocal = inQueueInput_.AllocTensor<T_IN>();

        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint16_t>(count * elementSize_);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadParams padParams{false, 0, 0, 0};
        DataCopyPad(gradOutLocal, gradOutGm_[offset], copyParams, padParams);
        DataCopyPad(inputLocal, inputGm_[offset], copyParams, padParams);

        inQueueGradOut_.EnQue(gradOutLocal);
        inQueueInput_.EnQue(inputLocal);
    }

    __aicore__ inline void Compute(int64_t offset, int64_t count,
                                   float meanDy, float meanVal, float meanDyXmu,
                                   float invstdSq, float scale)
    {
        LocalTensor<T_IN> gradOutLocal = inQueueGradOut_.DeQue<T_IN>();
        LocalTensor<T_IN> inputLocal = inQueueInput_.DeQue<T_IN>();
        LocalTensor<T_OUT> gradInputLocal = outQueueGradInput_.AllocTensor<T_OUT>();

        int64_t alignedCount = AlignUp32(count);

        if (isHalf_) {
            // Match CANN official DAG (all in FP32, cast at end):
            //   sub1 = grad_out - mean_dy
            //   sub2 = input - mean
            //   mul3 = sub2 * (mean_dy_xmu * invstd_sq)
            //   sub3 = sub1 - mul3
            //   grad_input = sub3 * scale
            Cast(tmpTensor_, gradOutLocal, RoundMode::CAST_NONE, alignedCount);
            PipeBarrier<PIPE_V>();

            Cast(tmp2Tensor_, inputLocal, RoundMode::CAST_NONE, alignedCount);
            PipeBarrier<PIPE_V>();

            // sub1 = grad_out - mean_dy
            Adds(tmpTensor_, tmpTensor_, -meanDy, alignedCount);
            PipeBarrier<PIPE_V>();

            // sub2 = input - mean
            Adds(tmp2Tensor_, tmp2Tensor_, -meanVal, alignedCount);
            PipeBarrier<PIPE_V>();

            // mul3 = sub2 * (mean_dy_xmu * invstd_sq)
            Muls(tmp2Tensor_, tmp2Tensor_, meanDyXmu * invstdSq, alignedCount);
            PipeBarrier<PIPE_V>();

            // sub3 = sub1 - mul3
            Sub(tmpTensor_, tmpTensor_, tmp2Tensor_, alignedCount);
            PipeBarrier<PIPE_V>();

            // grad_input = sub3 * scale
            Muls(tmpTensor_, tmpTensor_, scale, alignedCount);
            PipeBarrier<PIPE_V>();

            Cast(gradInputLocal, tmpTensor_, RoundMode::CAST_RINT, alignedCount);
            PipeBarrier<PIPE_V>();
        } else {
            LocalTensor<float>& gradOutF32 = reinterpret_cast<LocalTensor<float>&>(gradOutLocal);
            LocalTensor<float>& inputF32 = reinterpret_cast<LocalTensor<float>&>(inputLocal);
            LocalTensor<float>& gradInputF32 = reinterpret_cast<LocalTensor<float>&>(gradInputLocal);

            // sub1 = grad_out - mean_dy
            Adds(gradInputF32, gradOutF32, -meanDy, alignedCount);
            PipeBarrier<PIPE_V>();

            // sub2 = input - mean
            Adds(tmpTensor_, inputF32, -meanVal, alignedCount);
            PipeBarrier<PIPE_V>();

            // mul3 = sub2 * (mean_dy_xmu * invstd_sq)
            Muls(tmpTensor_, tmpTensor_, meanDyXmu * invstdSq, alignedCount);
            PipeBarrier<PIPE_V>();

            // sub3 = sub1 - mul3
            Sub(gradInputF32, gradInputF32, tmpTensor_, alignedCount);
            PipeBarrier<PIPE_V>();

            // grad_input = sub3 * scale
            Muls(gradInputF32, gradInputF32, scale, alignedCount);
            PipeBarrier<PIPE_V>();
        }

        inQueueGradOut_.FreeTensor(gradOutLocal);
        inQueueInput_.FreeTensor(inputLocal);
        outQueueGradInput_.EnQue(gradInputLocal);
    }

    __aicore__ inline void CopyOut(int64_t offset, int64_t count)
    {
        LocalTensor<T_OUT> gradInputLocal = outQueueGradInput_.DeQue<T_OUT>();

        DataCopyParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = static_cast<uint16_t>(count * elementSize_);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPad(gradInputGm_[offset], gradInputLocal, copyParams);
        outQueueGradInput_.FreeTensor(gradInputLocal);
    }

    __aicore__ inline int64_t AlignUp32(int64_t n)
    {
        return (n + 31) & ~31;
    }

private:
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr uint64_t FLOAT_SIZE = 4;

    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueGradOut_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueInput_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueGradInput_;
    TBuf<QuePosition::VECCALC> invstdSqBuf_;
    TBuf<QuePosition::VECCALC> scaleBuf_;
    TBuf<QuePosition::VECCALC> invstdBuf_;
    TBuf<QuePosition::VECCALC> weightBuf_;
    TBuf<QuePosition::VECCALC> meanDyCopyBuf_;
    TBuf<QuePosition::VECCALC> meanBuf_;
    TBuf<QuePosition::VECCALC> meanDyXmuCopyBuf_;
    TBuf<QuePosition::VECCALC> tmpBuf_;
    TBuf<QuePosition::VECCALC> tmp2Buf_;

    GlobalTensor<T_IN> gradOutGm_;
    GlobalTensor<T_IN> inputGm_;
    GlobalTensor<T_OUT> gradInputGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> invstdGm_;
    GlobalTensor<float> weightGm_;
    GlobalTensor<float> meanDyGm_;
    GlobalTensor<float> meanDyXmuGm_;

    LocalTensor<float> invstdSqTensor_;
    LocalTensor<float> scaleTensor_;
    LocalTensor<float> invstdTensor_;
    LocalTensor<float> weightTensor_;
    LocalTensor<float> meanDyCopyTensor_;
    LocalTensor<float> meanTensor_;
    LocalTensor<float> meanDyXmuCopyTensor_;
    LocalTensor<float> tmpTensor_;
    LocalTensor<float> tmp2Tensor_;

    int64_t totalElements_ = 0;
    int64_t channelNum_ = 0;
    int64_t hwNum_ = 0;
    int64_t nNum_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t tileSize_ = 0;
    int64_t elementSize_ = 2;
    bool isHalf_ = true;
    bool hasWeight_ = false;
};

} // namespace AdBatchNormElemtBackward

extern "C" __global__ __aicore__ void ad_batch_norm_elemt_backward(
    GM_ADDR grad_out, GM_ADDR input, GM_ADDR mean, GM_ADDR invstd, GM_ADDR weight,
    GM_ADDR sum_dy, GM_ADDR sum_dy_xmu, GM_ADDR count, GM_ADDR grad_input,
    GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (workspace != nullptr) {
        SetSysWorkspace(workspace);
    }
    GET_TILING_DATA(tilingData, tiling);

    uint8_t inputDtype = tilingData.inputDtype;
    if (inputDtype == 1) {
        AdBatchNormElemtBackward::AdBatchNormElemtBackwardKernel<half, half> op;
        op.Init(grad_out, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count,
                grad_input, workspace, &tilingData);
        op.Process();
    } else {
        AdBatchNormElemtBackward::AdBatchNormElemtBackwardKernel<float, float> op;
        op.Init(grad_out, input, mean, invstd, weight, sum_dy, sum_dy_xmu, count,
                grad_input, workspace, &tilingData);
        op.Process();
    }
}
