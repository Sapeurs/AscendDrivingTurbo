/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
using namespace AscendC;
 
namespace {
constexpr int32_t INT32_BYTE_SIZE = 4;
constexpr int32_t BYTE_SIZE_PER_BLOCK = 32;
};
 
template<typename T>
class KernelSparseMax {
public:
    __aicore__ inline KernelSparseMax() {}
    __aicore__ inline void Init(GM_ADDR features, GM_ADDR unique_indices_offset, GM_ADDR former_sorted_indices,
        GM_ADDR sparse_value, SparseMaxTilingData *tilingData, TPipe *pipe)
    {
        pipe_ = pipe;
        blkIdx_ = GetBlockIdx();
        InitTiling(tilingData);
        InitGM(features, unique_indices_offset, former_sorted_indices, sparse_value);
        InitUB();
    }
 
    __aicore__ inline void Process()
    {
        for (int32_t taskOffset = 0; taskOffset < outputCoreTaskCount_; taskOffset += outputSingleLoopTask_) {
            uint32_t taskCount = min(outputSingleLoopTask_, outputCoreTaskCount_ - taskOffset);
 
            // CopyIn UniqueIndices
            DataCopyPad(uniqueIndicesLocal_, uniqueIndicesGM_[(outputTaskStartOffset_ + taskOffset)],
                {1, static_cast<uint32_t>((taskCount + 1) * INT32_BYTE_SIZE), 0, 0, 0}, {false, 0, 0, 0});
 
            int32_t copyOffset = uniqueIndicesLocal_.GetValue(0);
            int32_t copyLength = uniqueIndicesLocal_.GetValue(taskCount) - copyOffset;
 
            // CopyIn sortedIndices
            DataCopyPad(sortedIndicesLocal_, sortedIndicesGM_[copyOffset],
                {1, static_cast<uint32_t>(copyLength * INT32_BYTE_SIZE), 0, 0, 0}, {false, 0, 0, 0});
            
            PipeBarrier<PIPE_ALL>();
 
            HandleFeatures(taskCount, taskOffset);
        }
 
    }
 
    __aicore__ inline void HandleFeatures(const int32_t &taskCount, const int32_t &taskOffset)
    {
        // copyin feature
        int32_t start = 0;
        for (int32_t i = 0; i < taskCount; i++) {
            int32_t length = uniqueIndicesLocal_.GetValue(i + 1) - uniqueIndicesLocal_.GetValue(i);
            length = Min(length, kernelSize_);
 
            for (int32_t sortIndicesOffset = 0; sortIndicesOffset < length; sortIndicesOffset++) {
                int32_t sortIndicesVal = sortedIndicesLocal_.GetValue(sortIndicesOffset + start);
 
                DataCopyPad(inputFeatureLocal_[(i*kernelSize_+sortIndicesOffset)*inChannelsAligned_], inputFeatureGM_[(sortIndicesVal / kernelSize_) * inChannels_],
                        {1, static_cast<uint32_t>(inChannels_ * byteSizePerElements_), 0, 0, 0}, {false, 0, 0, 0});
            }
            start += length;
        }
        PipeBarrier<PIPE_ALL>();
 
        // Computer max
        for (int32_t i = 0; i < taskCount; i++) {
            int32_t length = uniqueIndicesLocal_.GetValue(i + 1) - uniqueIndicesLocal_.GetValue(i);
            length = Min(length, kernelSize_);
            // 与 spconv indice_maxpool 对齐：累加器初值 0，max(out, inp) -> max(0, 激活特征)。
            Duplicate(sparseValueLocal_[i*inChannelsAligned_], (T)0.0f, inChannels_);
            for (int32_t sortIndicesOffset = 0; sortIndicesOffset < length; sortIndicesOffset++) {
                AscendC::Max(sparseValueLocal_[i*inChannelsAligned_], sparseValueLocal_[i*inChannelsAligned_], inputFeatureLocal_[(i*kernelSize_+sortIndicesOffset)*inChannelsAligned_], inChannels_);
            }
        }
        PipeBarrier<PIPE_ALL>();
 
        // copy out
        for (int32_t i = 0; i < taskCount; i++) {
            DataCopyPad(sparseValueGM_[(outputTaskStartOffset_ + taskOffset + i)*inChannels_], sparseValueLocal_[i*inChannelsAligned_],
                {1, static_cast<uint32_t>(inChannels_ * byteSizePerElements_), 0, 0 ,0 });
        }
    }
 
private:
    __aicore__ inline void InitTiling(SparseMaxTilingData *tilingData)
    {
        byteSizePerElements_ = sizeof(T);
        k0_ = tilingData->k0;
        k1_ = tilingData->k1;
        k2_ = tilingData->k2;
        kernelSize_ = k0_ * k1_ * k2_;
        inChannels_ = tilingData->inChannels;
        availableUBSize_ = tilingData->availableUBSize;
        outputCoreTaskCount_ = tilingData->outputCoreTaskCount;
        outputBigCoreCount_ = tilingData->outputBigCoreCount;
        outputSingleLoopTask_ = tilingData->outputSingleLoopTask;
        outputTaskCount_ = tilingData->outputTaskCount;
 
        if (blkIdx_ < tilingData->outputBigCoreCount) {
            outputTaskStartOffset_ = (tilingData->outputCoreTaskCount + 1) * blkIdx_;
            outputCoreTaskCount_ = tilingData->outputCoreTaskCount + 1;
        } else {
            outputTaskStartOffset_ = (tilingData->outputCoreTaskCount + 1) * tilingData->outputBigCoreCount +
                                tilingData->outputCoreTaskCount * (blkIdx_ - tilingData->outputBigCoreCount);
            outputCoreTaskCount_ = tilingData->outputCoreTaskCount;
        }
 
        outputSingleLoopTaskAligned_ = AlignUp(outputSingleLoopTask_, BYTE_SIZE_PER_BLOCK / INT32_BYTE_SIZE);
        outputSingleLoopTaskPlusOneAligned_ = AlignUp(outputSingleLoopTask_ + 1, BYTE_SIZE_PER_BLOCK / INT32_BYTE_SIZE);
        inChannelsAligned_ = AlignUp(inChannels_, BYTE_SIZE_PER_BLOCK / byteSizePerElements_);
    }
 
    __aicore__ inline void InitGM(GM_ADDR features, GM_ADDR unique_indices_offset, GM_ADDR former_sorted_indices,
        GM_ADDR sparse_value)
    {
        inputFeatureGM_.SetGlobalBuffer((__gm__ T*) features);
        sortedIndicesGM_.SetGlobalBuffer((__gm__ int32_t*) former_sorted_indices);
        uniqueIndicesGM_.SetGlobalBuffer((__gm__ int32_t*) unique_indices_offset);
        sparseValueGM_.SetGlobalBuffer((__gm__ T*) sparse_value);
    }
 
    __aicore__ inline void InitUB()
    {
        pipe_->InitBuffer(UbBuf_, availableUBSize_);
 
        uniqueIndicesLocal_ = UbBuf_.Get<int32_t>();
        sortedIndicesLocal_ = uniqueIndicesLocal_[outputSingleLoopTaskPlusOneAligned_];
        inputFeatureLocal_ = sortedIndicesLocal_[outputSingleLoopTaskAligned_ * kernelSize_].template ReinterpretCast<T>();
        sparseValueLocal_ = inputFeatureLocal_[outputSingleLoopTaskAligned_ * kernelSize_ * inChannelsAligned_].template ReinterpretCast<T>();
 
        PipeBarrier<PIPE_ALL>();
    }
 
    __aicore__ inline uint32_t Min(int32_t a, int32_t b)
    {
        if (a > b)  return b;
        return a;
    }
 
private:
    TPipe* pipe_;
    TBuf<TPosition::VECCALC> UbBuf_;
 
    GlobalTensor<T> inputFeatureGM_;
    GlobalTensor<T> sparseValueGM_;
    GlobalTensor<int32_t> uniqueIndicesGM_;
    GlobalTensor<int32_t> sortedIndicesGM_;
    LocalTensor<int32_t> uniqueIndicesLocal_;
    LocalTensor<int32_t> sortedIndicesLocal_;
    LocalTensor<T> inputFeatureLocal_;
    LocalTensor<T> sparseValueLocal_;
 
    int8_t k0_;
    int8_t k1_;
    int8_t k2_;
    int32_t blkIdx_;
    int32_t byteSizePerElements_;
    int32_t kernelSize_;
    int32_t inChannels_;
    int32_t inChannelsAligned_;
    int32_t outputSingleLoopTaskPlusOneAligned_;
    int32_t outputSingleLoopTaskAligned_;
    int32_t availableUBSize_;
    int32_t outputTaskStartOffset_;
    int32_t outputCoreTaskCount_;
    int32_t outputBigCoreCount_;
    int32_t outputSingleLoopTask_;
    int32_t outputTaskCount_;
};
 
extern "C" __global__ __aicore__ void sparse_max(GM_ADDR features, GM_ADDR unique_indices_offset, GM_ADDR former_sorted_indices,
    GM_ADDR sparse_value, GM_ADDR workspace, GM_ADDR tiling) {
    GET_TILING_DATA(tiling_data, tiling);
    TPipe pipe;
    KernelSparseMax<DTYPE_FEATURES> op;
    op.Init(features, unique_indices_offset, former_sorted_indices, sparse_value, &tiling_data, &pipe);
    op.Process();
}