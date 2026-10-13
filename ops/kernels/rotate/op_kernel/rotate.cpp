 /*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 */
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
using namespace AscendC;
 
constexpr int32_t BUFFER_NUM = 2;
constexpr int32_t BYTE_ALIGnSize_SIZE = 32;
 
template<typename T>
class RotateKernel {
public:
    __aicore__ inline RotateKernel() {}
 
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR resX, GM_ADDR resY, const RotateTilingData *tilingData)
    {
        blkIdx_ = GetBlockIdx();
        cosAngle_ = tilingData->cosAngle;
        sinAngle_ = tilingData->sinAngle;
        auto ubSize = tilingData->availableUBSize;
        auto totalBufferSize = (4*BUFFER_NUM) * sizeof(T);
        auto nAlignedMax = ubSize / totalBufferSize;
        nAligned_ = (nAlignedMax / BYTE_ALIGnSize_SIZE) * BYTE_ALIGnSize_SIZE;
 
        if (blkIdx_ < tilingData->bigCoreCount) {
            coreTaskCount_ = tilingData->blockCount+1 ;
            globalTaskOffset_ = blkIdx_ * coreTaskCount_;
        } else{
            coreTaskCount_ = tilingData->blockCount;
            globalTaskOffset_ = blkIdx_ * coreTaskCount_ + tilingData->bigCoreCount;
        }
 
        xGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x)+globalTaskOffset_);
        yGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y)+globalTaskOffset_);
        resXGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(resX)+globalTaskOffset_);
        resYGM_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(resY)+globalTaskOffset_);
 
        pipe_.InitBuffer(xQue_, BUFFER_NUM, nAligned_* sizeof(T));
        pipe_.InitBuffer(yQue_, BUFFER_NUM, nAligned_* sizeof(T));
        pipe_.InitBuffer(resXQue_, BUFFER_NUM, nAligned_* sizeof(T));
        pipe_.InitBuffer(resYQue_, BUFFER_NUM, nAligned_* sizeof(T));
        pipe_.InitBuffer(tmpBuf_,  nAligned_ * sizeof(T));
    }
 
    __aicore__ inline void Process()
    {
        auto taskCount = coreTaskCount_;
        int32_t offset = 0;
        int32_t length = 0;
        while( taskCount > 0){
            if (taskCount > nAligned_) {
                length = nAligned_;
            }else{
                length = taskCount;
            }
            CopyIn(offset, length);
            Compute(length);
            CopyOut(offset, length);
            offset += length;
            taskCount -= nAligned_;
        }
    }
 
private:
    __aicore__ inline void CopyIn(int32_t offset, int32_t length){
        LocalTensor<T> xLocal = xQue_.AllocTensor<T>();
        LocalTensor<T> yLocal = yQue_.AllocTensor<T>();
        DataCopyPad(xLocal, xGM_[offset], {1, length* static_cast<uint32_t>(sizeof(T)), 0, 0 ,0}, {false, 0, 0, 0});
        DataCopyPad(yLocal, yGM_[offset], {1, length* static_cast<uint32_t>(sizeof(T)), 0, 0 ,0}, {false, 0, 0, 0});
        xQue_.EnQue(xLocal);
        yQue_.EnQue(yLocal);
    }
 
    __aicore__ inline void Compute(int32_t length){
        LocalTensor<T> xLocal = xQue_.DeQue<T>();
        LocalTensor<T> yLocal = yQue_.DeQue<T>();
        LocalTensor<T> resXT = resXQue_.AllocTensor<T>();
        LocalTensor<T> resYT = resYQue_.AllocTensor<T>();
 
        LocalTensor<T> tmpT = tmpBuf_.Get<T>();
        // res_x = x * cos_a - y * sin_a
        AscendC::Muls(tmpT, yLocal, sinAngle_, length);
        AscendC::Muls(resXT, xLocal, cosAngle_, length);
        AscendC::Sub(resXT, resXT, tmpT, length);
 
        // res_y = x * sin_a + y * cos_a
        AscendC::Muls(resYT, yLocal, cosAngle_, length);
        AscendC::Muls(tmpT, xLocal, sinAngle_, length);
        AscendC::Add(resYT, resYT, tmpT, length);
 
        resXQue_.EnQue(resXT);
        resYQue_.EnQue(resYT);
        xQue_.FreeTensor(xLocal);
        yQue_.FreeTensor(yLocal);
    }
 
    __aicore__ inline void CopyOut(int32_t offset, int32_t length){
        LocalTensor<T> resXT = resXQue_.DeQue<T>();
        LocalTensor<T> resYT = resYQue_.DeQue<T>();
        DataCopyPad(resXGM_[offset], resXT, {1, length* static_cast<uint32_t>(sizeof(T)), 0, 0 ,0});
        DataCopyPad(resYGM_[offset], resYT, {1, length* static_cast<uint32_t>(sizeof(T)), 0, 0 ,0});
        resXQue_.FreeTensor(resXT);
        resYQue_.FreeTensor(resYT);
    }
 
private:
    int32_t blkIdx_;
    int32_t coreTaskCount_;
    int64_t globalTaskOffset_;
    int32_t nAligned_;
    T cosAngle_;
    T sinAngle_;
 
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> xQue_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> yQue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> resXQue_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> resYQue_;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> tmpBuf_;
 
    AscendC::GlobalTensor<T> xGM_, yGM_, resXGM_, resYGM_;
};
 
extern "C" __global__ __aicore__ void rotate(GM_ADDR x, GM_ADDR y, GM_ADDR resX, GM_ADDR resY,
    GM_ADDR workspace, GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    RotateKernel<float> op;
    op.Init(x, y,resX, resY, &tilingData);
    op.Process();
}