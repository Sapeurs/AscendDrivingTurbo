/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 */

#ifndef _DYNAMIC_SCATTER_GRAD_MEAN_H_
#define _DYNAMIC_SCATTER_GRAD_MEAN_H_

#include "ad_driving_dynamic_scatter_zyx_grad_base.h"

namespace AdDrivingDynamicScatterZyxGrad {
using namespace AscendC;

template <typename T> class AdDrivingDynamicScatterZyxGradMean : public AdDrivingDynamicScatterZyxGradBase<T> {
 public:
    __aicore__ inline AdDrivingDynamicScatterZyxGradMean() {}
    __aicore__ inline void Init(GM_ADDR grad_voxel_feats, GM_ADDR prefix_sum_point_per_voxel, GM_ADDR argsort_coor,
        GM_ADDR grad_point_feats, AdDrivingDynamicScatterZyxGradTilingData *tilingData, TPipe *in_pipe) {
        this->BaseInit(grad_voxel_feats, prefix_sum_point_per_voxel, argsort_coor, grad_point_feats, tilingData,
            in_pipe);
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

        while (this->NextChunk(prefLocal)) {
            this->LoadVoxelGrads(accLocal);
            SetFlag<HardEvent::MTE2_V>(this->evMte2V);
            WaitFlag<HardEvent::MTE2_V>(this->evMte2V);

            for (uint32_t k = 0; k < this->curNv; k++) {
                uint32_t cnt = this->VoxelEnd(prefLocal, k) - this->VoxelStart(prefLocal, k);
                Muls(accLocal[k * this->rowPitch], accLocal[k * this->rowPitch],
                    static_cast<T>(1) / static_cast<T>(cnt), this->rowPitch);
            }
            SetFlag<HardEvent::V_MTE3>(this->evVMte3);
            WaitFlag<HardEvent::V_MTE3>(this->evVMte3);

            // A chunk holding more points than rowsPerChunk is a single voxel whose index buffer is re-read per point.
            uint32_t base = 0;
            while (base < this->curRows) {
                uint32_t rows = this->curRows - base;
                if (rows > this->rowsPerChunk) {
                    rows = this->rowsPerChunk;
                }
                uint32_t st = base;
                uint32_t en = base + rows;
                for (uint32_t k = 0; k < this->curNv; k++) {
                    uint32_t s = this->VoxelStart(prefLocal, k);
                    uint32_t e = this->VoxelEnd(prefLocal, k);
                    if (s < st) {
                        s = st;
                    }
                    if (e > en) {
                        e = en;
                    }
                    for (uint32_t i = s; i < e; i++) {
                        this->CopyRowOut(this->PointIdx(idxLocal, i), accLocal[k * this->rowPitch]);
                    }
                }
                this->WaitStoreDone();
                base += rows;
            }
        }
    }
};
} // namespace AdDrivingDynamicScatterZyxGrad
#endif // _DYNAMIC_SCATTER_GRAD_MEAN_H_
