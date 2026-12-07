/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 */

#ifndef _DYNAMIC_SCATTER_MAX_H_
#define _DYNAMIC_SCATTER_MAX_H_

#include "ad_driving_dynamic_scatter_zyx_base.h"

namespace AdDrivingDynamicScatterZyx {
using namespace AscendC;

template <typename T> class AdDrivingDynamicScatterZyxMax : public AdDrivingDynamicScatterZyxBase<T> {
 public:
    __aicore__ inline AdDrivingDynamicScatterZyxMax() {}
    __aicore__ inline void Init(GM_ADDR point_feats, GM_ADDR prefix_sum_point_per_voxel, GM_ADDR argsort_coor,
        GM_ADDR voxel_feats, GM_ADDR compare_mask, AdDrivingDynamicScatterZyxTilingData *tilingData, TPipe *in_pipe) {
        this->BaseInit(point_feats, prefix_sum_point_per_voxel, argsort_coor, voxel_feats, tilingData, in_pipe);
        maskStride = tilingData->maskDimAligned; // bytes per point, 32-byte aligned
        // Bitwise ops run on the whole mask row; padding bits are never consumed by the grad kernel.
        maskU16 = maskStride / 2;
        // One compare repeat covers 64 elements; for larger rows every repeat owns one 32-byte mask block.
        cmpMask[0] = ~0ULL;
        cmpMask[1] = 0; // 64 elements per repeat
        cmpRepeat = this->rowPitch / 64;
        cmpParams.dstBlkStride = 1;
        cmpParams.src0BlkStride = 1;
        cmpParams.src1BlkStride = 1;
        cmpParams.dstRepStride = 1;
        cmpParams.src0RepStride = 8;
        cmpParams.src1RepStride = 8;
        compareMaskGm.SetGlobalBuffer((__gm__ uint8_t *)compare_mask, this->totalPointNum * maskStride);
        this->pipe->InitBuffer(cmpBuf, this->rowsPerChunk * maskStride);
        this->pipe->InitBuffer(recBuf, this->rowsPerChunk * maskStride);
        this->pipe->InitBuffer(tmpBuf, maskStride);
    }

    __aicore__ inline void Process() {
        Compute();
        this->ReleaseEvent();
    }

 private:
    // mask = (cmp == acc) & ~rec ; rec |= mask. cmp holds EQ(acc, row) of one point row.
    __aicore__ inline void UpdateMask(const LocalTensor<uint8_t> &cmp, const LocalTensor<uint16_t> &rec,
        const LocalTensor<uint16_t> &tmpLocal) {
        PipeBarrier<PIPE_V>(); // Compare -> And
        Not(tmpLocal, rec, maskU16);
        PipeBarrier<PIPE_V>();
        LocalTensor<uint16_t> cmpB16 = cmp.ReinterpretCast<uint16_t>();
        And(cmpB16, cmpB16, tmpLocal, maskU16);
        PipeBarrier<PIPE_V>();
        Or(rec, cmpB16, rec, maskU16);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Compute() {
        LocalTensor<int32_t> prefLocal = this->prefBuf.template Get<int32_t>();
        LocalTensor<int32_t> idxLocal = this->idxBuf.template Get<int32_t>();
        LocalTensor<T> accLocal = this->accBuf.template Get<T>();
        LocalTensor<T> rowLocal = this->rowBuf.template Get<T>();
        LocalTensor<uint8_t> cmpLocal = cmpBuf.template Get<uint8_t>();
        LocalTensor<uint16_t> recLocal = recBuf.template Get<uint16_t>();
        LocalTensor<uint16_t> tmpLocal = tmpBuf.template Get<uint16_t>();
        constexpr T NEG_INF = static_cast<T>(-3.4e38);

        copyMaskParams.blockLen = maskStride / 32;
        copyMaskParams.srcStride = 0;
        copyMaskParams.dstStride = 0;

        while (this->NextChunk(prefLocal)) {
            if (this->chunkIsBig) {
                // One voxel with more points than a chunk holds: point-by-point atomic path.
                LocalTensor<uint8_t> cmpRow0 = cmpLocal[0];
                LocalTensor<uint16_t> recRow0 = recLocal[0];
                LocalTensor<T> accRow0 = accLocal[0];
                LocalTensor<T> rowRow0 = rowLocal[0];
                Duplicate(accRow0, NEG_INF, this->rowPitch);
                SetFlag<HardEvent::V_MTE3>(this->evVMte3);
                WaitFlag<HardEvent::V_MTE3>(this->evVMte3);
                this->CopyRowOut(this->voxelFeatsGm, this->VoxelIdx(0), accRow0);
                this->WaitStoreDone();
                SetAtomicMax<T>();
                for (uint32_t i = 0; i < this->curRows; i++) {
                    this->CopyRowIn(rowRow0, this->PointIdx(idxLocal, i));
                    SetFlag<HardEvent::MTE2_MTE3>(this->evMte2Mte3);
                    WaitFlag<HardEvent::MTE2_MTE3>(this->evMte2Mte3);
                    this->CopyRowOut(this->voxelFeatsGm, this->VoxelIdx(0), rowRow0);
                    this->WaitStoreDone();
                }
                SetAtomicNone();
                this->CopyVoxelRowIn(accRow0, this->VoxelIdx(0));
                SetFlag<HardEvent::MTE2_V>(this->evMte2V);
                WaitFlag<HardEvent::MTE2_V>(this->evMte2V);
                Duplicate(recRow0, static_cast<uint16_t>(0), maskU16);
                copyMaskParams.blockCount = 1;
                for (uint32_t i = 0; i < this->curRows; i++) {
                    this->CopyRowIn(rowRow0, this->PointIdx(idxLocal, i));
                    SetFlag<HardEvent::MTE2_V>(this->evMte2V);
                    WaitFlag<HardEvent::MTE2_V>(this->evMte2V);
                    Compare(cmpRow0, accRow0, rowRow0, CMPMODE::EQ, cmpMask, cmpRepeat, cmpParams);
                    UpdateMask(cmpRow0, recRow0, tmpLocal);
                    SetFlag<HardEvent::V_MTE3>(this->evVMte3);
                    WaitFlag<HardEvent::V_MTE3>(this->evVMte3);
                    DataCopy(compareMaskGm[(this->curStart + i) * maskStride], cmpRow0, copyMaskParams);
                    this->WaitStoreDone();
                }
                continue;
            }

            this->GatherRows(idxLocal, prefLocal, accLocal, rowLocal);

            for (uint32_t k = 0; k < this->curNv; k++) {
                uint32_t st = this->VoxelStart(prefLocal, k);
                uint32_t en = this->VoxelEnd(prefLocal, k);
                LocalTensor<T> acc = accLocal[k * this->rowPitch];
                LocalTensor<uint16_t> rec = recLocal[k * maskStride / 2];
                Duplicate(rec, static_cast<uint16_t>(0), maskU16);
                if (en - st > 1) {
                    // Keep the first row: the accumulator is about to be overwritten by the running max.
                    Adds(rowLocal[st * this->rowPitch], acc, static_cast<T>(0), this->rowPitch);
                    PipeBarrier<PIPE_V>();
                }
                for (uint32_t i = st + 1; i < en; i++) {
                    Max(acc, acc, rowLocal[i * this->rowPitch], this->rowPitch);
                    PipeBarrier<PIPE_V>();
                }
                // Same rule as mx_driving: the gradient goes to the first row (in sorted order) equal to the
                // final voxel maximum, so every row is compared against the finished accumulator.
                // A single-row voxel keeps its only row in the accumulator (nothing was copied into rowBuf).
                LocalTensor<T> row0 = (en - st > 1) ? rowLocal[st * this->rowPitch] : acc;
                for (uint32_t i = st; i < en; i++) {
                    LocalTensor<uint8_t> cmp = cmpLocal[i * maskStride];
                    Compare(cmp, acc, (i == st) ? row0 : rowLocal[i * this->rowPitch], CMPMODE::EQ, cmpMask,
                        cmpRepeat, cmpParams);
                    UpdateMask(cmp, rec, tmpLocal);
                }
            }

            SetFlag<HardEvent::V_MTE3>(this->evVMte3);
            WaitFlag<HardEvent::V_MTE3>(this->evVMte3);
            this->CopyRowsOut(this->voxelFeatsGm, this->VoxelIdx(0), accLocal, this->curNv);
            copyMaskParams.blockCount = this->curRows;
            DataCopy(compareMaskGm[this->curStart * maskStride], cmpLocal, copyMaskParams);
            this->WaitStoreDone();
        }
    }

 private:
    uint32_t maskStride = 32;
    uint32_t maskU16 = 1;
    uint64_t cmpMask[2] = {0, 0};
    uint64_t cmpRepeat = 1;
    BinaryRepeatParams cmpParams;
    GlobalTensor<uint8_t> compareMaskGm;
    TBuf<TPosition::VECCALC> cmpBuf, recBuf, tmpBuf;
    DataCopyParams copyMaskParams;
};
} // namespace AdDrivingDynamicScatterZyx
#endif // _DYNAMIC_SCATTER_MAX_H_
