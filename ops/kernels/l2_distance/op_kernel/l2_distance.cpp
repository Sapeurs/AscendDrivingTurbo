/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 */

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "kernel_utils.h"

using namespace AscendC;

namespace {
    constexpr int32_t INT32_BYTE_SIZE = 4;
    constexpr int32_t FLOAT_BYTE_SIZE = 4;
    constexpr uint32_t BUFFER_NUM = 2;

    constexpr uint32_t X1AvgPointPerTask = 8;
    constexpr uint32_t X2AvgPointPerTask = 1024;
} 

class L2DistanceKernel {
public:
    __aicore__ inline L2DistanceKernel() = default;

    __aicore__ inline void Init(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, 
    GM_ADDR workspace, const L2DistanceTilingData* tilingData, TPipe* pipe)
    {
        pipe_ = pipe;
        blkIdx_ = GetBlockIdx();

        x1Gm_.SetGlobalBuffer((__gm__ DTYPE_X1*)x1);
        x2Gm_.SetGlobalBuffer((__gm__ DTYPE_X1*)x2);
        outGm_.SetGlobalBuffer((__gm__ DTYPE_X1*)y);
        
        InitTiling(tilingData);


        InitTask();
        InitBuffer();
    }

protected:
    TPipe* pipe_;

 
    TBuf<TPosition::VECCALC> x1TmpBuf_, x2TmpBuf_;
    TBuf<TPosition::VECCALC> x1Buf_, x2Buf_, yBuf_;
    
    GlobalTensor<DTYPE_X1> x1Gm_, x2Gm_, outGm_;

    LocalTensor<DTYPE_X1> x1Tmp_, x2Tmp_, x1GatherTmp_, x2GatherTmp_;
    LocalTensor<DTYPE_X1> x1_, x2_, y_;

    uint64_t b_, n_, p_, r_;

    uint32_t x1AvgTask_, x1AvgPoint_, x1TailPoint_;
    uint32_t x2AvgTask_, x2AvgPoint_, x2TailPoint_;
    
    uint32_t x2PointAlign_;
    uint32_t taskXCnt_, taskXYCnt_, batchX_, batchXY_;

    uint32_t usedCoreNum_, coreNum0_, taskNum0_, taskNum1_, tailTaskNum_;
    uint32_t start_, end_;
    uint32_t blkIdx_;
    
    uint32_t srcX1Shape_[2], dstX1Shape_[2];
    uint32_t srcX2Shape_[2], dstX2Shape_[2];
    DataCopyParams dataCopyOutParams;


public:
    __aicore__ inline void InitBuffer() 
    {
        pipe_->InitBuffer(x1TmpBuf_, (BUFFER_NUM + 1) * x1AvgPoint_ * 2 * sizeof(DTYPE_X1));
        pipe_->InitBuffer(x2TmpBuf_, x2PointAlign_ * 2 * sizeof(DTYPE_X1));
        pipe_->InitBuffer(x1Buf_, 2 * taskXYCnt_ * sizeof(DTYPE_X1));
        pipe_->InitBuffer(yBuf_, BUFFER_NUM * taskXCnt_ * sizeof(DTYPE_X1));

        x1Tmp_ = x1TmpBuf_.Get<DTYPE_X1>();
        x1GatherTmp_ = x1Tmp_[BUFFER_NUM * x1AvgPoint_ * 2];
        x2Tmp_ = x2TmpBuf_.Get<DTYPE_X1>();
        x1_ = x1Buf_.Get<DTYPE_X1>();
        x2_ = x1_[taskXYCnt_];
        y_ = yBuf_.Get<DTYPE_X1>();

    }
    __aicore__ inline void InitTiling(const L2DistanceTilingData* tilingData)
    {
        b_ = tilingData->b;
        n_ = tilingData->n;
        p_ = tilingData->p;
        r_ = tilingData->r;
        usedCoreNum_ = tilingData->usedCoreNum;
        coreNum0_ = tilingData->coreNum0;
        taskNum0_ = tilingData->taskNum0;
        taskNum1_ = tilingData->taskNum1;
        tailTaskNum_ = tilingData->tailTaskNum;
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
        
        if (p_ < X1AvgPointPerTask) {
            x1AvgTask_ = 1;
            x1AvgPoint_ = p_;
            x1TailPoint_ = 0;
        } else {
            x1AvgTask_ = p_ / X1AvgPointPerTask;
            x1AvgPoint_ = X1AvgPointPerTask;
            x1TailPoint_ = p_ % X1AvgPointPerTask;
        }

        x2AvgTask_ = 1;
        x2AvgPoint_ = X2AvgPointPerTask > r_ ? r_ : X2AvgPointPerTask;
        x2TailPoint_ = 0;
        
        x2PointAlign_ = AlignUp(x2AvgPoint_, 8); //B32_DATA_NUM_PER_BLOCK

        taskXCnt_ = x2PointAlign_ * x1AvgPoint_;    
        taskXYCnt_ = taskXCnt_ * 2;

        dataCopyOutParams.blockCount = x1AvgPoint_;
        dataCopyOutParams.blockLen = x2AvgPoint_ * sizeof(DTYPE_X1);
        dataCopyOutParams.srcStride = 0;
        dataCopyOutParams.dstStride = 0;
    }
    
 
    // __aicore__ inline void GatherX2()
    // {
    //     uint64_t rsvdCnt = 0;
    //     uint8_t repeatTimes = AlignUp(x2AvgPoint_ * sizeof(DTYPE_X1), 256) / (256);
        
    //     WaitFlag<HardEvent::MTE2_V>(3);

    //     GatherMask(x2GatherTmp_, x2Tmp_, 1, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);
    //     GatherMask(x2GatherTmp_[x2PointAlign_], x2Tmp_, 2, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);
        
    //     SetFlag<HardEvent::V_MTE2>(3);

    //     BroadCast<DTYPE_F, 2, 0>(x2_, x2GatherTmp_, {x1AvgPoint_, x2PointAlign_ * 2}, {1, x2PointAlign_ * 2});

    // }

    // __aicore__ inline void GatherX2()
    // {
    //     uint64_t rsvdCnt = 0;
    //     uint8_t repeatTimes = AlignUp(x2AvgPoint_ * sizeof(DTYPE_X1), 256) / (256);
        
    //     WaitFlag<HardEvent::MTE2_V>(3);
    //     //DumpTensor(x2Tmp_, 0, 80);
    //     GatherMask(x2_, x2Tmp_, 1, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);
    //     GatherMask(x2_[x2PointAlign_], x2Tmp_, 2, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);
        
    //     SetFlag<HardEvent::V_MTE2>(3);

    //     if (unlikely(x1AvgPoint_ > 1)) {
    //         uint64_t off = x2PointAlign_ * 2;
    //         srcX2Shape_[0] = off;
    //         srcX2Shape_[1] = off;
    //         dstX2Shape_[0] = x1AvgPoint_ - 1;
    //         dstX2Shape_[1] = off;
    //         BroadCast<DTYPE_X1, 2, 0>(x2_[off], x2_, dstX2Shape_, srcX2Shape_);
    //     }
    // }

    __aicore__ inline void GatherX2()
    {
        uint64_t rsvdCnt = 0;
        uint8_t repeatTimes = AlignUp(2 * x2AvgPoint_ * sizeof(DTYPE_X1), 256) / (256);
        
        WaitFlag<HardEvent::MTE2_V>(3);
        //DumpTensor(x2Tmp_, 0, 80);
        GatherMask(x2_, x2Tmp_, 1, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);
        GatherMask(x2_[taskXCnt_], x2Tmp_, 2, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);
        
        SetFlag<HardEvent::V_MTE2>(3);

        if (unlikely(x1AvgPoint_ > 1)) {
            srcX2Shape_[0] = 1;
            srcX2Shape_[1] = x2PointAlign_;
            dstX2Shape_[0] = x1AvgPoint_ - 1;
            dstX2Shape_[1] = x2PointAlign_;
            BroadCast<DTYPE_X1, 2, 0>(x2_[x2PointAlign_], x2_, dstX2Shape_, srcX2Shape_);
            BroadCast<DTYPE_X1, 2, 0>(x2_[taskXCnt_ + x2PointAlign_], x2_[taskXCnt_], dstX2Shape_, srcX2Shape_);
        }
    }


    __aicore__ inline void BroadCastX1(uint8_t ping, uint32_t cnt)
    {
        uint64_t rsvdCnt = 0;
        uint8_t repeatTimes = AlignUp(2 * x1AvgPoint_ * sizeof(DTYPE_X1), 256) / (256);
        WaitFlag<HardEvent::MTE2_V>(ping);

        GatherMask(x1GatherTmp_, x1Tmp_[ping * x1AvgPoint_ * 2], 1, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);
        GatherMask(x1GatherTmp_[x1AvgPoint_], x1Tmp_[ping * x1AvgPoint_ * 2], 2, false, 0, { 1, repeatTimes, 8, 0 }, rsvdCnt);

        SetFlag<HardEvent::V_MTE2>(ping);

        srcX1Shape_[0] = x1AvgPoint_ * 2;
        srcX1Shape_[1] = 1;
        dstX1Shape_[0] = x1AvgPoint_ * 2;
        dstX1Shape_[1] = x2PointAlign_;
        BroadCast<DTYPE_X1, 2, 1>(x1_, x1GatherTmp_, dstX1Shape_, srcX1Shape_);
    }


    // __aicore__ inline void BroadCastX1(uint8_t ping, uint32_t cnt)
    // {
    //     srcX1Shape_[0] = cnt * 2;
    //     srcX1Shape_[1] = 1;
    //     dstX1Shape_[0] = cnt * 2;
    //     dstX1Shape_[1] = x2PointAlign_;
    //     BroadCast<DTYPE_X1, 2, 1>(x1_, x1Tmp_[ping * x1AvgPoint_], dstX1Shape_, srcX1Shape_);
    // }

    __aicore__ inline void ProcessX1Batch(uint8_t ping, uint32_t tIdx, uint32_t x1Off, uint32_t x1TaskId, uint32_t cnt)
    {
        WaitFlag<HardEvent::V_MTE2>(ping);
        DataCopy(x1Tmp_[ping * x1AvgPoint_ * 2], x1Gm_[x1Off], X1AvgPointPerTask * 2);
        SetFlag<HardEvent::MTE2_V>(ping);
        
        batchX_ = x2PointAlign_ * x1AvgPoint_;    
        batchXY_ = batchX_ * 2;

        uint32_t yOff = (tIdx * p_  + x1TaskId * x1AvgPoint_) * r_;

        if (unlikely(x1TaskId == 0)) {
            GatherX2();
        }

        //DumpTensor(x2_, 1, 80);

        BroadCastX1(ping, cnt);

        //DumpTensor(x1_, 2, 80);

        Sub(x1_, x2_, x1_, batchXY_);
        
        //DumpTensor(x1_, 3, 80);
        Mul(x1_, x1_, x1_, batchXY_);

        //DumpTensor(x1_, 4, 80);
        Add(x1_, x1_, x1_[batchX_], batchX_);

        //DumpTensor(x1_, 5, 80);
        WaitFlag<HardEvent::MTE3_V>(ping);
        
        Sqrt(y_[ping * taskXCnt_], x1_, batchX_);
        //DumpTensor(y_[ping * taskXCnt_], 6, 80);
        
        SetFlag<HardEvent::V_MTE3>(ping);
        WaitFlag<HardEvent::V_MTE3>(ping);
        DataCopyPad(outGm_[yOff], y_[ping * taskXCnt_], dataCopyOutParams);
        SetFlag<HardEvent::MTE3_V>(ping);
    }

    __aicore__ inline void ProcessBatch(uint32_t taskStartIdx)
    {
        uint32_t b = taskStartIdx / n_;
        uint32_t n = taskStartIdx % n_;
        
        uint32_t x1Off = taskStartIdx * p_ * 2;
        uint32_t x2Off = b * r_ * 2;
        dataCopyOutParams.blockCount = x1AvgPoint_;

        WaitFlag<HardEvent::V_MTE2>(3);
        DataCopy(x2Tmp_, x2Gm_[x2Off], x2PointAlign_ * 2);
        SetFlag<HardEvent::MTE2_V>(3);
        
        uint8_t ping = 0;
        for (uint32_t i = 0; i < x1AvgTask_; ++i) {
            ProcessX1Batch(ping, taskStartIdx, x1Off, i, x1AvgPoint_);
            x1Off = x1Off + x1AvgPoint_ * 2;
            ping = 1 - ping;
        }

        if (x1TailPoint_ > 0) {
            dataCopyOutParams.blockCount = x1TailPoint_;
            ProcessX1Batch(ping, taskStartIdx, x1Off, x1AvgTask_, x1TailPoint_);
        }
    }

    __aicore__ inline void Process()
    {
        if (blkIdx_ >= usedCoreNum_) {
            return;
        }    
        // printf("Process1 %ld, %ld, %ld %ld \n", b_, n_, p_, r_);
        // printf("Process2 %d, %d, %d %d, %d\n", usedCoreNum_, coreNum0_, taskNum0_, taskNum1_, tailTaskNum_);
    

        // printf("Process3 %d, %d, %d\n", x1AvgTask_, x1AvgPoint_, x1TailPoint_);
        // printf("Process4 %d, %d, %d\n", x2AvgTask_, x2AvgPoint_, x2TailPoint_);
        // printf("Process5 %d, %d, %d\n", x2PointAlign_, taskXCnt_, taskXYCnt_);

        // printf("Process5 %d, %d\n", start_, end_);

        SetFlag<HardEvent::V_MTE2>(0);
        SetFlag<HardEvent::V_MTE2>(1);
        SetFlag<HardEvent::V_MTE2>(3);

        SetFlag<HardEvent::MTE3_V>(0);
        SetFlag<HardEvent::MTE3_V>(1);

        for (uint32_t taskStartIdx = start_; taskStartIdx < end_; taskStartIdx += 1) {
            ProcessBatch(taskStartIdx);
        }


        WaitFlag<HardEvent::V_MTE2>(0);
        WaitFlag<HardEvent::V_MTE2>(1);
        WaitFlag<HardEvent::V_MTE2>(3);

        WaitFlag<HardEvent::MTE3_V>(0);
        WaitFlag<HardEvent::MTE3_V>(1);
    }

};

extern "C" __global__ __aicore__ void l2_distance(GM_ADDR x1, GM_ADDR x2, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    TPipe pipe;
    L2DistanceKernel op;
    op.Init(x1, x2, y, workspace, &tilingData, &pipe);
    op.Process();
}