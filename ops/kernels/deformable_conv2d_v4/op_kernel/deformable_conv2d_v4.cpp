/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
using namespace AscendC;

namespace {
    constexpr int32_t INT32_BYTE_SIZE = 4;
    constexpr int32_t FLOAT_BYTE_SIZE = 4;
    constexpr uint32_t TASK_STEP = 8;
    constexpr uint32_t BUFFER_NUM = 2;
    constexpr int64_t MAX_CAL_GROUPS = 40;
}

class DeformableConv2dV4Kernel {
public:
    __aicore__ inline DeformableConv2dV4Kernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR offset, GM_ADDR mask, GM_ADDR kernel_start, GM_ADDR kernel_offset,
        GM_ADDR y, GM_ADDR workspace, const DeformableConv2dV4TilingData* tilingData, TPipe* pipe)

    {
        pipe_ = pipe;
        blkIdx_ = GetBlockIdx();
        InitTiling(tilingData);

        inputGm_.SetGlobalBuffer((__gm__ DTYPE_X*)x);
        offsetGm_.SetGlobalBuffer((__gm__ DTYPE_X*)offset);
        maskGm_.SetGlobalBuffer((__gm__ DTYPE_X*)mask);
        kernelStartGm_.SetGlobalBuffer((__gm__ DTYPE_X*)kernel_start);
        kernelOffsetGm_.SetGlobalBuffer((__gm__ DTYPE_X*)kernel_offset);
        outGm_.SetGlobalBuffer((__gm__ DTYPE_X*)y);

        InitTask();
        InitBuffer();
    }

protected:
    TPipe* pipe_;

    TBuf<TPosition::VECCALC> kernelOffsetBuf_, kernelStartBuf_, taskOffsetBuf_, taskMaskBuf_;
    TBuf<TPosition::VECCALC> hOffsetBuf_, wOffsetBuf_, locHBuf_, locWBuf_;
    TBuf<TPosition::VECCALC> hLowBuf_, wLowBuf_, hHighBuf_, wHighBuf_, ptrOffsetBuf_, ptrIntOffsetBuf_;
    TBuf<TPosition::VECCALC> hLowFpBuf_, wLowFpBuf_, hHighFpBuf_, wHighFpBuf_;
    TBuf<TPosition::VECCALC> lhBuf_, lwBuf_, hhBuf_, hwBuf_;
    TBuf<TPosition::VECCALC> samplingW1Buf_, samplingW2Buf_, samplingW3Buf_, samplingW4Buf_, samplingW1BrcbBuf_;
    TBuf<TPosition::VECCALC> resLocalBuf_, v1LocalBuf_, v2LocalBuf_, v3LocalBuf_, v4LocalBuf_, outLocalBuf_;
    TBuf<TPosition::VECCALC> dupOneBuf_, validFlagBuf_, validIntFlagBuf_, validFlagMinBuf_;
    
    TBuf<TPosition::VECCALC> mask1Buf_;

    GlobalTensor<DTYPE_X> inputGm_, offsetGm_, maskGm_, kernelStartGm_, kernelOffsetGm_, outGm_;
    LocalTensor<DTYPE_X> kernelOffset_, kernelStart_, taskOffset_, taskMask_;
    LocalTensor<DTYPE_X> hOffset_, wOffset_, locH_, locW_;
    LocalTensor<int32_t> hLow_, wLow_, hHigh_, wHigh_;
    LocalTensor<int32_t> ptrOffset1_, ptrOffset2_, ptrOffset3_, ptrOffset4_;
    LocalTensor<int32_t> ptrIntOffset1_, ptrIntOffset2_, ptrIntOffset3_, ptrIntOffset4_;
    LocalTensor<DTYPE_X> hLowFp_, wLowFp_, hHighFp_, wHighFp_;
    LocalTensor<DTYPE_X> lh_, lw_, hh_, hw_;
    LocalTensor<DTYPE_X> samplingW1_, samplingW2_, samplingW3_, samplingW4_;
    LocalTensor<DTYPE_X> samplingW1Brcb_, samplingW2Brcb_, samplingW3Brcb_, samplingW4Brcb_;
    LocalTensor<DTYPE_X> resLocal_, v1Local_, outLocal_;

    LocalTensor<uint8_t> selMask1_, selMask2_, selMask3_, selMask4_, selMask5_;
    LocalTensor<uint16_t> int8ToInt16Mask1_, int8ToInt16Mask2_, int8ToInt16Mask3_, int8ToInt16Mask4_, int8ToInt16Mask5_;
    LocalTensor<DTYPE_X> dupOneTensor_, validFlag_, validFlagMin_, validFlagAll_;
    LocalTensor<int32_t> validIntFlag_;
    
    DTYPE_X hInFloat_, wInFloat_;

    uint64_t n_, hIn_, wIn_, hOut_, wOut_, kH_, kW_, kernelSize_;
    uint32_t usedCoreNum_, coreNum0_, taskNum0_, taskNum1_, tailTaskNum_;
    int64_t padH_, padW_, strideH_, strideW_, dilationH_, dilationW_, groups_;
    int32_t wStride_, hStride_, groupChannels_;
    DTYPE_X wStrideFp_, hStrideFp_;
    
    float offsetScale_;
    int64_t groupkernelSize_, groupkernelXYSize_, groupkernelAlignSize_, groupkernelXYAlignSize_, gkernelDoubleAlignSize_, gKernelCAlignSize_, kernelCAlignSize_;
    int64_t cAligned_, inputBatchSize_, hOutSize_, inputOffset_;
    uint32_t v1Offset_ = 0, v2Offset_ = 1, v3Offset_ = 2, v4Offset_ = 3, pingPongOffset_ = 4;
    uint32_t blkIdx_;
    uint32_t start_, end_;
    DataCopyParams cpOutGroupChannelsParams_;

    uint32_t alignedMaskNum_, alignedCompareNumPerCore_;

    uint32_t srcShape_[2], dstShape_[2], tailSrcShape_[2], tailDstShape_[2];

    int64_t groupSteps_, tailGroups_, limitGroups_;

public:
    __aicore__ inline void InitBuffer()
    {
        pipe_->InitBuffer(kernelOffsetBuf_, groupkernelXYAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(kernelStartBuf_, 2 * TASK_STEP * sizeof(DTYPE_X));
        pipe_->InitBuffer(taskOffsetBuf_, BUFFER_NUM * groupkernelXYAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(taskMaskBuf_, BUFFER_NUM * groupkernelAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(dupOneBuf_, groupkernelAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(validFlagBuf_, 2 * groupkernelAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(validFlagMinBuf_, 8 * sizeof(DTYPE_X));
        pipe_->InitBuffer(hOffsetBuf_, gkernelDoubleAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(locHBuf_, gkernelDoubleAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(hLowBuf_, 4 * groupkernelAlignSize_ * sizeof(int32_t));
        pipe_->InitBuffer(hLowFpBuf_, 4 * groupkernelAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(lhBuf_, 4 * groupkernelAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(samplingW1Buf_, 4 * groupkernelAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(samplingW1BrcbBuf_, 4 * gKernelCAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(v1LocalBuf_, BUFFER_NUM * 4 * kernelCAlignSize_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(outLocalBuf_, BUFFER_NUM * 4 * cAligned_ * sizeof(DTYPE_X));
        pipe_->InitBuffer(resLocalBuf_, BUFFER_NUM * cAligned_ * sizeof(DTYPE_X));

        pipe_->InitBuffer(mask1Buf_, 5 * alignedCompareNumPerCore_ * sizeof(uint8_t));

        kernelOffset_ = kernelOffsetBuf_.Get<DTYPE_X>();
        kernelStart_ = kernelStartBuf_.Get<DTYPE_X>();
        taskOffset_ = taskOffsetBuf_.Get<DTYPE_X>();
        taskMask_ = taskMaskBuf_.Get<DTYPE_X>();

        hOffset_ = hOffsetBuf_.Get<DTYPE_X>();
        wOffset_ = hOffset_[groupkernelAlignSize_];
        locH_ = locHBuf_.Get<DTYPE_X>();
        locW_ = locH_[groupkernelAlignSize_];

        hLow_ = hLowBuf_.Get<int32_t>();
        wLow_ = hLow_[groupkernelAlignSize_];
        hHigh_ = hLow_[2 * groupkernelAlignSize_];
        wHigh_ = hLow_[3 * groupkernelAlignSize_];

        hLowFp_ = hLowFpBuf_.Get<DTYPE_X>();
        wLowFp_ = hLowFp_[groupkernelAlignSize_];
        hHighFp_ = hLowFp_[2 * groupkernelAlignSize_];
        wHighFp_ = hLowFp_[3 * groupkernelAlignSize_];

        lh_ = lhBuf_.Get<DTYPE_X>();
        lw_ = lh_[groupkernelAlignSize_];
        hh_ = lh_[2 * groupkernelAlignSize_];
        hw_ = lh_[3 * groupkernelAlignSize_];
         
        samplingW1_ = samplingW1Buf_.Get<DTYPE_X>();
        samplingW2_ = samplingW1_[groupkernelAlignSize_];
        samplingW3_ = samplingW1_[2 * groupkernelAlignSize_];
        samplingW4_ = samplingW1_[3 * groupkernelAlignSize_];

        samplingW1Brcb_ = samplingW1BrcbBuf_.Get<DTYPE_X>();
        samplingW2Brcb_ = samplingW1Brcb_[gKernelCAlignSize_];
        samplingW3Brcb_ = samplingW1Brcb_[2 * gKernelCAlignSize_];
        samplingW4Brcb_ = samplingW1Brcb_[3 * gKernelCAlignSize_];

        v1Local_ = v1LocalBuf_.Get<DTYPE_X>();

        dupOneTensor_ = dupOneBuf_.Get<DTYPE_X>();
        Duplicate(dupOneTensor_, 1.0f, groupkernelSize_);
        validFlag_ = validFlagBuf_.Get<DTYPE_X>();
        validFlagAll_ = validFlag_[groupkernelAlignSize_];
        validFlagMin_ = validFlagMinBuf_.Get<DTYPE_X>();

        resLocal_ = resLocalBuf_.Get<DTYPE_X>();
        outLocal_ = outLocalBuf_.Get<DTYPE_X>();

        selMask1_ = mask1Buf_.Get<uint8_t>();
        selMask2_ = selMask1_[alignedCompareNumPerCore_];
        selMask3_ = selMask2_[alignedCompareNumPerCore_];
        selMask4_ = selMask3_[alignedCompareNumPerCore_];
        selMask5_ = selMask4_[alignedCompareNumPerCore_];

        int8ToInt16Mask1_ = selMask1_.ReinterpretCast<uint16_t>();
        int8ToInt16Mask2_ = selMask2_.ReinterpretCast<uint16_t>();
        int8ToInt16Mask3_ = selMask3_.ReinterpretCast<uint16_t>();
        int8ToInt16Mask4_ = selMask4_.ReinterpretCast<uint16_t>();
        int8ToInt16Mask5_ = selMask5_.ReinterpretCast<uint16_t>();
    }
    __aicore__ inline void InitTiling(const DeformableConv2dV4TilingData* tilingData)
    {
        n_ = tilingData->n;
        hIn_ = tilingData->hIn;
        wIn_ = tilingData->wIn;
        hOut_ = tilingData->hOut;
        wOut_ = tilingData->wOut;
        kH_ = tilingData->kH;
        kW_ = tilingData->kW;
        kernelSize_ = kH_ * kW_ - tilingData->removeCenter;
        padH_ = tilingData->padH;
        padW_ = tilingData->padW;
        strideH_ = tilingData->strideH;
        strideW_ = tilingData->strideW;
        dilationH_ = tilingData->dilationH;
        dilationW_ = tilingData->dilationW;
        groups_ = tilingData->groups;
        groupChannels_ = tilingData->groupChannels;
        usedCoreNum_ = tilingData->usedCoreNum;
        coreNum0_ = tilingData->coreNum0;
        taskNum0_ = tilingData->taskNum0;
        taskNum1_ = tilingData->taskNum1;
        tailTaskNum_ = tilingData->tailTaskNum;
        offsetScale_ = tilingData->offsetScale;

        wStride_ = groups_ * groupChannels_;
        hStride_ = wIn_ * wStride_;
        wStrideFp_ = static_cast<DTYPE_X>(wStride_);
        hStrideFp_ = static_cast<DTYPE_X>(hStride_);
        groupkernelSize_ = groups_ * kernelSize_;
        groupkernelXYSize_ = groupkernelSize_ * 2;
        groupkernelAlignSize_ = AlignUp(groupkernelSize_, 8);
        groupkernelXYAlignSize_ = AlignUp(groupkernelXYSize_, 8);
        gkernelDoubleAlignSize_ = 2 * groupkernelAlignSize_;

        inputBatchSize_ = hIn_ * wIn_ * groups_ * groupChannels_;
        hOutSize_ = hOut_ * wOut_;

        cAligned_ = AlignUp(groupChannels_, 8);
        kernelCAlignSize_ = kernelSize_ * cAligned_;
        v1Offset_ = 0;
        v2Offset_ = kernelCAlignSize_;
        v3Offset_ = 2 * kernelCAlignSize_;
        v4Offset_ = 3 * kernelCAlignSize_;
        pingPongOffset_ = 4 * kernelCAlignSize_;
        cpOutGroupChannelsParams_ = {1, static_cast<uint16_t>(groupChannels_ * FLOAT_BYTE_SIZE), 0, 0};

        alignedMaskNum_ = AlignUp(groupkernelAlignSize_, 32 / sizeof(uint8_t));
        alignedCompareNumPerCore_ = AlignUp(groupkernelAlignSize_, 256 / sizeof(float));
        hInFloat_ = static_cast<float>(static_cast<int64_t>(hIn_));
        wInFloat_ = static_cast<float>(static_cast<int64_t>(wIn_));

        limitGroups_ = min(groups_, MAX_CAL_GROUPS);
        groupSteps_ = groups_ / limitGroups_;
        tailGroups_ = groups_ % limitGroups_;
        gKernelCAlignSize_ = limitGroups_ * kernelSize_ * cAligned_;
        srcShape_[0] = limitGroups_ * kernelSize_;
        srcShape_[1] = 1;
        dstShape_[0] = limitGroups_ * kernelSize_;
        dstShape_[1] = cAligned_;
        tailSrcShape_[0] = tailGroups_ * kernelSize_;
        tailSrcShape_[1] = 1;
        tailDstShape_[0] = tailGroups_ * kernelSize_;
        tailDstShape_[1] = cAligned_;
    }

    __aicore__ inline void InitTask()
    {
        if (blkIdx_ < coreNum0_) {
            start_ = blkIdx_ * taskNum0_;
            end_ = start_ + taskNum0_;
        } else {
            start_ = coreNum0_ * taskNum0_ + (blkIdx_ - coreNum0_) * taskNum1_;
            end_ = start_ + taskNum1_;
        }
        start_ *= TASK_STEP;
        end_ *= TASK_STEP;
    }

    __aicore__ inline void WithinBounds() 
    {
        CompareScalar(selMask1_, hLowFp_, 0.f, CMPMODE::GE, alignedCompareNumPerCore_);
        CompareScalar(selMask2_, wLowFp_, 0.f, CMPMODE::GE, alignedCompareNumPerCore_);
        And(int8ToInt16Mask5_, int8ToInt16Mask1_, int8ToInt16Mask2_, alignedMaskNum_ / 2);
        Select(samplingW1_, int8ToInt16Mask5_, samplingW1_, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);
        Select(validFlagAll_, int8ToInt16Mask5_, validFlag_, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);

        CompareScalar(selMask3_, wHighFp_, wInFloat_ - 1, CMPMODE::LE, alignedCompareNumPerCore_);
        And(int8ToInt16Mask5_, int8ToInt16Mask1_, int8ToInt16Mask3_, alignedMaskNum_ / 2);
        Select(samplingW2_, int8ToInt16Mask5_, samplingW2_, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);
        Select(validFlagAll_, int8ToInt16Mask5_, validFlagAll_, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);

        CompareScalar(selMask4_, hHighFp_, hInFloat_ - 1, CMPMODE::LE, alignedCompareNumPerCore_);
        And(int8ToInt16Mask5_, int8ToInt16Mask4_, int8ToInt16Mask2_, alignedMaskNum_ / 2);
        Select(samplingW3_, int8ToInt16Mask5_, samplingW3_, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);
        Select(validFlagAll_, int8ToInt16Mask5_, validFlagAll_, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);

        And(int8ToInt16Mask5_, int8ToInt16Mask4_, int8ToInt16Mask3_, alignedMaskNum_ / 2);
        Select(samplingW4_, int8ToInt16Mask5_, samplingW4_, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);
        Select(validFlagAll_, int8ToInt16Mask5_, validFlagAll_, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);
    }

    __aicore__ inline void CalFullPoint(int32_t &inputOffset, uint64_t &outOffset, int64_t groups, uint32_t startIndex, uint32_t srcShape[2], uint32_t dstShape[2])
    {
        BroadCast<DTYPE_X, 2, 1>(samplingW1Brcb_, samplingW1_[startIndex * kernelSize_], dstShape, srcShape);
        BroadCast<DTYPE_X, 2, 1>(samplingW2Brcb_, samplingW2_[startIndex * kernelSize_], dstShape, srcShape);
        BroadCast<DTYPE_X, 2, 1>(samplingW3Brcb_, samplingW3_[startIndex * kernelSize_], dstShape, srcShape);
        BroadCast<DTYPE_X, 2, 1>(samplingW4Brcb_, samplingW4_[startIndex * kernelSize_], dstShape, srcShape);
        uint8_t outPing = 0;
        uint32_t gOff = 0;
        uint32_t shape[] = {static_cast<uint32_t>(kernelSize_), static_cast<uint32_t>(cAligned_)};
        for (uint32_t g = startIndex, idx = startIndex * kernelSize_; g < startIndex + groups; g++) {
            WaitFlag<HardEvent::V_MTE2>(outPing);
            LocalTensor<DTYPE_X> value = v1Local_[outPing * pingPongOffset_];
            for (uint32_t k = 0; k < kernelSize_; k++, idx++) {
                BilinearInterpolationDataCopy(idx, inputOffset, k, value);
            }
            SetFlag<HardEvent::MTE2_V>(outPing);
            WaitFlag<HardEvent::MTE2_V>(outPing);
            
            Mul(value[v1Offset_], value[v1Offset_], samplingW1Brcb_[gOff], kernelCAlignSize_);   // {K*K , C}
            Mul(value[v2Offset_], value[v2Offset_], samplingW2Brcb_[gOff], kernelCAlignSize_);
            Mul(value[v3Offset_], value[v3Offset_], samplingW3Brcb_[gOff], kernelCAlignSize_);
            Mul(value[v4Offset_], value[v4Offset_], samplingW4Brcb_[gOff], kernelCAlignSize_);

            Add(value[v1Offset_], value[v1Offset_], value[v3Offset_], 2 * kernelCAlignSize_);
            Add(value[v1Offset_], value[v1Offset_], value[v2Offset_], kernelCAlignSize_);
            
            WaitFlag<HardEvent::MTE3_V>(outPing);
            AscendC::ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(resLocal_[outPing*cAligned_], value[v1Offset_], shape, true);
            SetFlag<HardEvent::V_MTE2>(outPing);
            SetFlag<HardEvent::V_MTE3>(outPing);

            WaitFlag<HardEvent::V_MTE3>(outPing);
            DataCopyPad(outGm_[outOffset], resLocal_[outPing*cAligned_], cpOutGroupChannelsParams_);
            SetFlag<HardEvent::MTE3_V>(outPing);
            inputOffset += groupChannels_;
            outOffset += groupChannels_;
            gOff += kernelCAlignSize_;
            outPing = 1 - outPing;
        }
    }

    __aicore__ inline void CalNoFullPoint(int32_t inputOffset, uint64_t outOffset)
    {
        uint8_t outPing = 0, pingpong = 0;
        for (uint32_t g = 0, idx = 0; g < groups_; g++) {
            WaitFlag<HardEvent::MTE3_V>(outPing);
            Duplicate(resLocal_[outPing*cAligned_], 0.0f, cAligned_);
            for (uint32_t k = 0; k < kernelSize_; k++, idx++) {
                BilinearInterpolation(
                    pingpong, idx, inputOffset, 
                    resLocal_[outPing*cAligned_], 
                    v1Local_[pingpong * 4 * cAligned_]);
                pingpong = 1 - pingpong;
            }
            SetFlag<HardEvent::V_MTE3>(outPing);
            WaitFlag<HardEvent::V_MTE3>(outPing);
            DataCopyPad(outGm_[outOffset], resLocal_[outPing*cAligned_], cpOutGroupChannelsParams_);
            SetFlag<HardEvent::MTE3_V>(outPing);
            inputOffset += groupChannels_;
            outOffset += groupChannels_;
            outPing = 1 - outPing;
        }
    }

    __aicore__ inline uint32_t ProcessBatch(uint32_t taskStartIdx, uint32_t taskCnt)
    {
        
        uint64_t rsvdCnt = 0;
        int32_t s = 1;
        uint8_t ping = 0;
        uint32_t W = taskStartIdx % wOut_;
        uint32_t tmp = taskStartIdx / wOut_;
        uint32_t H = tmp % hOut_;
        DTYPE_X hStart, wStart;
        uint32_t index = H * wOut_ + W;
        uint32_t offset = index * 2;

        uint32_t tailCnt = hOutSize_ - index;
        uint32_t copySize = taskCnt * 2;
        if (tailCnt < taskCnt) {
            taskCnt = tailCnt;
            copySize = AlignUp(taskCnt * 2 * sizeof(DTYPE_X), 32) / sizeof(DTYPE_X);
        }

        DataCopy(kernelStart_, kernelStartGm_[offset], copySize);
        for (uint32_t i = 0, j = 0; i < taskCnt; ++i) {
            uint32_t taskIdx = taskStartIdx + i;
            uint64_t outOffset = taskIdx * wStride_;
            uint64_t N = taskIdx / hOutSize_;
            int32_t inputOffset = N * inputBatchSize_;
            DataCopy(taskOffset_[ping * groupkernelXYAlignSize_], offsetGm_[taskIdx * groupkernelXYSize_], groupkernelXYAlignSize_);
            DataCopy(taskMask_[ping * groupkernelAlignSize_], maskGm_[taskIdx * groupkernelSize_], groupkernelAlignSize_);
            SetFlag<HardEvent::MTE2_V>(ping);
            WaitFlag<HardEvent::MTE2_V>(ping);

            Add(taskOffset_[ping * groupkernelXYAlignSize_], taskOffset_[ping * groupkernelXYAlignSize_], kernelOffset_, groupkernelXYSize_);
            Muls(taskOffset_[ping * groupkernelXYAlignSize_], taskOffset_[ping * groupkernelXYAlignSize_], offsetScale_, groupkernelXYSize_);

            uint8_t repeatTimes = AlignUp(groupkernelXYSize_ * sizeof(DTYPE_X), 256) / (256);
            GatherMask(hOffset_, taskOffset_[ping * groupkernelXYAlignSize_], 2, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);
            GatherMask(wOffset_, taskOffset_[ping * groupkernelXYAlignSize_], 1, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);
            
            Adds(locH_, hOffset_, kernelStart_.GetValue(j++), groupkernelSize_);
            Adds(locW_, wOffset_, kernelStart_.GetValue(j++), groupkernelSize_);

            Cast(hLow_, locH_, RoundMode::CAST_FLOOR, gkernelDoubleAlignSize_);
            Adds(hHigh_, hLow_, s, gkernelDoubleAlignSize_);

            Cast(hLowFp_, hLow_, RoundMode::CAST_NONE, 2 * gkernelDoubleAlignSize_);
            Sub(lh_, locH_, hLowFp_, gkernelDoubleAlignSize_);
            Sub(hh_, hHighFp_, locH_, gkernelDoubleAlignSize_);

            CompareScalar(selMask1_, locH_, -1.f, CMPMODE::GT, alignedCompareNumPerCore_);
            CompareScalar(selMask2_, locW_, -1.f, CMPMODE::GT, alignedCompareNumPerCore_);
            CompareScalar(selMask3_, locH_, hInFloat_, CMPMODE::LT, alignedCompareNumPerCore_);
            CompareScalar(selMask4_, locW_, wInFloat_, CMPMODE::LT, alignedCompareNumPerCore_);

            And(int8ToInt16Mask1_, int8ToInt16Mask1_, int8ToInt16Mask3_, alignedMaskNum_ / 2);
            And(int8ToInt16Mask2_, int8ToInt16Mask2_, int8ToInt16Mask4_, alignedMaskNum_ / 2);
            And(int8ToInt16Mask1_, int8ToInt16Mask1_, int8ToInt16Mask2_, alignedMaskNum_ / 2);
            
            Select(validFlag_, int8ToInt16Mask1_, dupOneTensor_, 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);
            Select(taskMask_[ping * groupkernelAlignSize_], int8ToInt16Mask1_, taskMask_[ping * groupkernelAlignSize_], 0.f, SELMODE::VSEL_TENSOR_SCALAR_MODE, groupkernelAlignSize_);

            Mul(samplingW1_, hh_, hw_, groupkernelSize_);
            Mul(samplingW2_, hh_, lw_, groupkernelSize_);
            Mul(samplingW3_, lh_, hw_, groupkernelSize_);
            Mul(samplingW4_, lh_, lw_, groupkernelSize_);

            WithinBounds();

            Mul(samplingW1_, samplingW1_, taskMask_[ping * groupkernelAlignSize_], groupkernelSize_);
            Mul(samplingW2_, samplingW2_, taskMask_[ping * groupkernelAlignSize_], groupkernelSize_);
            Mul(samplingW3_, samplingW3_, taskMask_[ping * groupkernelAlignSize_], groupkernelSize_);
            Mul(samplingW4_, samplingW4_, taskMask_[ping * groupkernelAlignSize_], groupkernelSize_);

            ReduceMin(validFlagMin_, validFlagAll_, validFlagAll_, groupkernelSize_, false);
            DTYPE_X fullValid = validFlagMin_.GetValue(0);

            if (fullValid == 0) {
                CalNoFullPoint(inputOffset, outOffset);
            } else {
                for (uint32_t groupIdx = 0; groupIdx < groupSteps_; groupIdx++) {
                    CalFullPoint(inputOffset, outOffset, limitGroups_, groupIdx * limitGroups_, srcShape_, dstShape_);
                }
                if (tailGroups_ > 0) {
                    CalFullPoint(inputOffset, outOffset, tailGroups_, groupSteps_ * limitGroups_, tailSrcShape_, tailDstShape_);
                }
            }
            ping = 1 - ping;
        }
        return taskCnt;
    }


    __aicore__ inline void BilinearInterpolationDataCopy(uint32_t idx, int32_t inputOffset, int32_t k,
                const LocalTensor<DTYPE_X>& value)
    {

        const int32_t hLow = hLow_.GetValue(idx);
        const int32_t wLow = wLow_.GetValue(idx);

        const int32_t hLowPtrOffset = hLow * hStride_;
        const int32_t hHighPtrOffset = hLowPtrOffset + hStride_;
        const int32_t wLowPtrOffset = wLow * wStride_;
        const int32_t wHighPtrOffset = wLowPtrOffset + wStride_;
        
        const int32_t valOff = k * cAligned_;
        const int32_t off1 = inputOffset + hLowPtrOffset + wLowPtrOffset;
        const int32_t off2 = inputOffset + hLowPtrOffset + wHighPtrOffset;
        const int32_t off3 = inputOffset + hHighPtrOffset + wLowPtrOffset;
        const int32_t off4 = inputOffset + hHighPtrOffset + wHighPtrOffset;

        DataCopy(value[v1Offset_ + valOff], inputGm_[off1], cAligned_);
        DataCopy(value[v2Offset_ + valOff], inputGm_[off2], cAligned_);
        DataCopy(value[v3Offset_ + valOff], inputGm_[off3], cAligned_);
        DataCopy(value[v4Offset_ + valOff], inputGm_[off4], cAligned_);

    }

__aicore__ inline void BilinearInterpolation(uint8_t pingpong, uint32_t idx, int32_t inputOffset,
                const LocalTensor<DTYPE_X>& res, const LocalTensor<DTYPE_X>& value)
    {
        DTYPE_X w1 = 0, w2 = 0, w3 = 0, w4 = 0;

        const int32_t validFlag = validFlag_.GetValue(idx);
        if (validFlag == 0) {
            return;
        }

        const int32_t hLow = hLow_.GetValue(idx);
        const int32_t wLow = wLow_.GetValue(idx);
        const int32_t hHigh = hHigh_.GetValue(idx);
        const int32_t wHigh = wHigh_.GetValue(idx);

        const int32_t hLowPtrOffset = hLow * hStride_;
        const int32_t hHighPtrOffset = hLowPtrOffset + hStride_;
        const int32_t wLowPtrOffset = wLow * wStride_;
        const int32_t wHighPtrOffset = wLowPtrOffset + wStride_;

        const int32_t off1 = inputOffset + hLowPtrOffset + wLowPtrOffset;
        const int32_t off2 = inputOffset + hLowPtrOffset + wHighPtrOffset;
        const int32_t off3 = inputOffset + hHighPtrOffset + wLowPtrOffset;
        const int32_t off4 = inputOffset + hHighPtrOffset + wHighPtrOffset;

        w1 = samplingW1_.GetValue(idx);
        w2 = samplingW2_.GetValue(idx);
        w3 = samplingW3_.GetValue(idx);
        w4 = samplingW4_.GetValue(idx);
        
        if (hLow >= 0) {
            if (wLow >= 0) {
                WaitFlag<HardEvent::V_MTE2>(0 + pingpong);
                DataCopy(value[v1Offset_], inputGm_[off1], cAligned_);
                SetFlag<HardEvent::MTE2_V>(0 + pingpong);
                WaitFlag<HardEvent::MTE2_V>(0 + pingpong);
                
                Axpy(res, value[v1Offset_], w1, cAligned_);
                SetFlag<HardEvent::V_MTE2>(0 + pingpong);
            }
            if (wHigh <= wIn_ - 1) {
                WaitFlag<HardEvent::V_MTE2>(2 + pingpong);
                DataCopy(value[v2Offset_], inputGm_[off2], cAligned_);
                SetFlag<HardEvent::MTE2_V>(2 + pingpong);
                WaitFlag<HardEvent::MTE2_V>(2 + pingpong);
                
                Axpy(res, value[v2Offset_], w2, cAligned_);
                SetFlag<HardEvent::V_MTE2>(2 + pingpong);
            }
        }

        if (hHigh <= hIn_ - 1) {
            if (wLow >= 0) {
                WaitFlag<HardEvent::V_MTE2>(4 + pingpong);
                DataCopy(value[v3Offset_], inputGm_[off3], cAligned_);
                SetFlag<HardEvent::MTE2_V>(4 + pingpong);
                WaitFlag<HardEvent::MTE2_V>(4 + pingpong);
                
                Axpy(res, value[v3Offset_], w3, cAligned_);
                SetFlag<HardEvent::V_MTE2>(4 + pingpong);
            }
            if (wHigh <= wIn_ - 1) {
                WaitFlag<HardEvent::V_MTE2>(6 + pingpong);
                DataCopy(value[v4Offset_], inputGm_[off4], cAligned_);
                SetFlag<HardEvent::MTE2_V>(6 + pingpong);
                WaitFlag<HardEvent::MTE2_V>(6 + pingpong);
                
                Axpy(res, value[v4Offset_], w4, cAligned_);
                SetFlag<HardEvent::V_MTE2>(6 + pingpong);
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (blkIdx_ >= usedCoreNum_) {
            return;
        }
        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::V_MTE2>(2);
        SetFlag<HardEvent::V_MTE2>(3);
        SetFlag<HardEvent::V_MTE2>(4);
        SetFlag<HardEvent::V_MTE2>(5);
        SetFlag<HardEvent::V_MTE2>(6);
        SetFlag<HardEvent::V_MTE2>(7);

        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);

        DataCopy(kernelOffset_, kernelOffsetGm_, groupkernelXYAlignSize_);
        for (uint32_t taskStartIdx = start_; taskStartIdx < end_;) {
            uint32_t taskCnt = ProcessBatch(taskStartIdx, TASK_STEP);
            taskStartIdx += taskCnt;
        }

        if (tailTaskNum_ > 0 && (blkIdx_ == usedCoreNum_ - 1)) {
            uint32_t taskStartIdx = (coreNum0_ * taskNum0_ + (usedCoreNum_ - coreNum0_) * taskNum1_) * TASK_STEP;
            uint32_t taskCnt = ProcessBatch(taskStartIdx, tailTaskNum_);
        }
        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(2);
        WaitFlag<HardEvent::V_MTE2>(3);
        WaitFlag<HardEvent::V_MTE2>(4);
        WaitFlag<HardEvent::V_MTE2>(5);
        WaitFlag<HardEvent::V_MTE2>(6);
        WaitFlag<HardEvent::V_MTE2>(7);

        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
    }

};

extern "C" __global__ __aicore__ void deformable_conv2d_v4(GM_ADDR x, GM_ADDR offset, GM_ADDR mask, GM_ADDR kernel_start,
    GM_ADDR kernel_offset, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    DeformableConv2dV4Kernel op;
    op.Init(x, offset, mask, kernel_start, kernel_offset, y, workspace, &tilingData, &pipe);
    op.Process();
}