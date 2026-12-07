/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 */

#ifndef _DYNAMIC_SCATTER_MEAN_H_
#define _DYNAMIC_SCATTER_MEAN_H_

#include "ad_driving_dynamic_scatter_zyx_base.h"

namespace AdDrivingDynamicScatterZyx {
using namespace AscendC;

template <typename T> class AdDrivingDynamicScatterZyxMean : public AdDrivingDynamicScatterZyxBase<T> {
 public:
    __aicore__ inline AdDrivingDynamicScatterZyxMean() {}
    __aicore__ inline void Init(GM_ADDR point_feats, GM_ADDR prefix_sum_point_per_voxel, GM_ADDR argsort_coor,
        GM_ADDR voxel_feats, AdDrivingDynamicScatterZyxTilingData *tilingData, TPipe *in_pipe) {
        this->BaseInit(point_feats, prefix_sum_point_per_voxel, argsort_coor, voxel_feats, tilingData, in_pipe);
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
        LocalTensor<T> rowLocal = this->rowBuf.template Get<T>();

        while (this->NextChunk(prefLocal)) {
            if (this->chunkIsBig) {
                // One voxel with more points than a chunk holds: point-by-point atomic path.
                LocalTensor<T> accRow0 = accLocal[0];
                LocalTensor<T> rowRow0 = rowLocal[0];
                T invNum = static_cast<T>(1) / static_cast<T>(this->curRows);
                Duplicate(accRow0, static_cast<T>(0), this->rowPitch);
                SetFlag<HardEvent::V_MTE3>(this->evVMte3);
                WaitFlag<HardEvent::V_MTE3>(this->evVMte3);
                this->CopyRowOut(this->voxelFeatsGm, this->VoxelIdx(0), accRow0);
                this->WaitStoreDone();
                SetAtomicAdd<T>();
                for (uint32_t i = 0; i < this->curRows; i++) {
                    this->CopyRowIn(rowRow0, this->PointIdx(idxLocal, i));
                    SetFlag<HardEvent::MTE2_V>(this->evMte2V);
                    WaitFlag<HardEvent::MTE2_V>(this->evMte2V);
                    Muls(rowRow0, rowRow0, invNum, this->rowPitch);
                    SetFlag<HardEvent::V_MTE3>(this->evVMte3);
                    WaitFlag<HardEvent::V_MTE3>(this->evVMte3);
                    this->CopyRowOut(this->voxelFeatsGm, this->VoxelIdx(0), rowRow0);
                    this->WaitStoreDone();
                }
                SetAtomicNone();
                continue;
            }

            this->GatherRows(idxLocal, prefLocal, accLocal, rowLocal);

            for (uint32_t k = 0; k < this->curNv; k++) {
                uint32_t st = this->VoxelStart(prefLocal, k);
                uint32_t en = this->VoxelEnd(prefLocal, k);
                LocalTensor<T> acc = accLocal[k * this->rowPitch];
                for (uint32_t i = st + 1; i < en; i++) {
                    Add(acc, acc, rowLocal[i * this->rowPitch], this->rowPitch);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_V>();
                T invNum = static_cast<T>(1) / static_cast<T>(en - st);
                Muls(acc, acc, invNum, this->rowPitch);
            }

            SetFlag<HardEvent::V_MTE3>(this->evVMte3);
            WaitFlag<HardEvent::V_MTE3>(this->evVMte3);
            this->CopyRowsOut(this->voxelFeatsGm, this->VoxelIdx(0), accLocal, this->curNv);
            this->WaitStoreDone();
        }
    }
};
} // namespace AdDrivingDynamicScatterZyx
#endif // _DYNAMIC_SCATTER_MEAN_H_
