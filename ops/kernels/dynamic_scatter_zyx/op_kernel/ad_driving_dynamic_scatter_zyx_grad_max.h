/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 */

#ifndef _DYNAMIC_SCATTER_GRAD_MAX_H_
#define _DYNAMIC_SCATTER_GRAD_MAX_H_

#include "ad_driving_dynamic_scatter_zyx_grad_base.h"

namespace AdDrivingDynamicScatterZyxGrad {
using namespace AscendC;

template <typename T> class AdDrivingDynamicScatterZyxGradMax : public AdDrivingDynamicScatterZyxGradBase<T> {
 public:
    __aicore__ inline AdDrivingDynamicScatterZyxGradMax() {}
    __aicore__ inline void Init(GM_ADDR grad_voxel_feats, GM_ADDR prefix_sum_point_per_voxel, GM_ADDR argsort_coor,
        GM_ADDR compare_mask, GM_ADDR grad_point_feats, AdDrivingDynamicScatterZyxGradTilingData *tilingData,
        TPipe *in_pipe) {
        this->BaseInit(grad_voxel_feats, prefix_sum_point_per_voxel, argsort_coor, grad_point_feats, tilingData,
            in_pipe);
        maskStride = tilingData->maskDimAligned; // bytes per point: one 32-byte block per 64 features
        compareMaskGm.SetGlobalBuffer((__gm__ uint8_t *)compare_mask, this->totalPointNum * maskStride);
        this->pipe->InitBuffer(cmpBuf, this->rowsPerChunk * maskStride);
        this->pipe->InitBuffer(zeroBuf, this->rowPitch * sizeof(T));
        this->pipe->InitBuffer(outBuf, this->rowsPerChunk * this->rowPitch * sizeof(T));
        selMask[0] = ~0ULL;
        selMask[1] = 0; // 64 elements per repeat
        selParams.dstBlkStride = 1;
        selParams.src0BlkStride = 1;
        selParams.src1BlkStride = 1;
        selParams.dstRepStride = 8;
        selParams.src0RepStride = 8;
        selParams.src1RepStride = 1;
        copyMaskParams.blockLen = maskStride / 32;
        copyMaskParams.srcStride = 0;
        copyMaskParams.dstStride = 0;
    }

    __aicore__ inline void Process() {
        Compute();
        this->ReleaseEvent();
    }

 private:
    __aicore__ inline void Compute() {
        LocalTensor<int32_t> prefLocal = this->prefBuf.template Get<int32_t>();
        LocalTensor<int32_t> idxLocal = this->idxBuf.template Get<int32_t>();
        LocalTensor<T> accLocal = this->accBuf.template Get<T>();
        LocalTensor<T> outLocal = outBuf.template Get<T>();
        LocalTensor<uint8_t> cmpLocal = cmpBuf.template Get<uint8_t>();
        LocalTensor<T> zeroLocal = zeroBuf.template Get<T>();
        Duplicate(zeroLocal, static_cast<T>(0), this->rowPitch);

        while (this->NextChunk(prefLocal)) {
            this->LoadVoxelGrads(accLocal);
            // A chunk holding more points than rowsPerChunk (single big voxel) is handled in several batches.
            uint32_t base = 0;
            while (base < this->curRows) {
                uint32_t rows = this->curRows - base;
                if (rows > this->rowsPerChunk) {
                    rows = this->rowsPerChunk;
                }
                copyMaskParams.blockCount = rows;
                DataCopy(cmpLocal, compareMaskGm[(this->curStart + base) * maskStride], copyMaskParams);
                SetFlag<HardEvent::MTE2_V>(this->evMte2V);
                WaitFlag<HardEvent::MTE2_V>(this->evMte2V);

                for (uint32_t k = 0; k < this->curNv; k++) {
                    uint32_t st = this->VoxelStart(prefLocal, k);
                    uint32_t en = this->VoxelEnd(prefLocal, k);
                    if (st < base) {
                        st = base;
                    }
                    if (en > base + rows) {
                        en = base + rows;
                    }
                    for (uint32_t i = st; i < en; i++) {
                        Select<T, uint8_t>(outLocal[(i - base) * this->rowPitch],
                            cmpLocal[(i - base) * maskStride], accLocal[k * this->rowPitch], zeroLocal,
                            SELMODE::VSEL_TENSOR_TENSOR_MODE, selMask, this->rowPitch / 64, selParams);
                    }
                }
                SetFlag<HardEvent::V_MTE3>(this->evVMte3);
                WaitFlag<HardEvent::V_MTE3>(this->evVMte3);
                for (uint32_t k = 0; k < this->curNv; k++) {
                    uint32_t st = this->VoxelStart(prefLocal, k);
                    uint32_t en = this->VoxelEnd(prefLocal, k);
                    if (st < base) {
                        st = base;
                    }
                    if (en > base + rows) {
                        en = base + rows;
                    }
                    for (uint32_t i = st; i < en; i++) {
                        this->CopyRowOut(this->PointIdx(idxLocal, i), outLocal[(i - base) * this->rowPitch]);
                    }
                }
                this->WaitStoreDone();
                base += rows;
            }
        }
    }

 private:
    uint32_t maskStride = 32;
    uint64_t selMask[2] = {0, 0};
    BinaryRepeatParams selParams;
    GlobalTensor<uint8_t> compareMaskGm;
    TBuf<TPosition::VECCALC> cmpBuf, zeroBuf, outBuf;
    DataCopyParams copyMaskParams;
};
} // namespace AdDrivingDynamicScatterZyxGrad
#endif // _DYNAMIC_SCATTER_GRAD_MAX_H_
