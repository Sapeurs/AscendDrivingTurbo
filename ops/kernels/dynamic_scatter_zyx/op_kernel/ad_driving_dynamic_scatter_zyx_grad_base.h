/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2023-2024. All rights reserved.
 */

#ifndef _DYNAMIC_SCATTER_GRAD_BASE_H_
#define _DYNAMIC_SCATTER_GRAD_BASE_H_

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"

namespace AdDrivingDynamicScatterZyxGrad {
using namespace AscendC;

// Chunked dynamic scatter grad. Same voxel / chunk partition as the forward kernel:
// voxel gradients of a chunk are loaded to UB with one copy and scattered to the points of the chunk.
template <typename T> class AdDrivingDynamicScatterZyxGradBase {
 public:
    __aicore__ inline AdDrivingDynamicScatterZyxGradBase() {}
    __aicore__ inline void BaseInit(GM_ADDR grad_voxel_feats, GM_ADDR prefix_sum_point_per_voxel,
        GM_ADDR argsort_coor, GM_ADDR grad_point_feats, AdDrivingDynamicScatterZyxGradTilingData *tilingData,
        TPipe *in_pipe) {
        pipe = in_pipe;
        totalPointNum = tilingData->totalPointNum;
        totalVoxelNum = tilingData->totalVoxelNum;
        featDim = tilingData->featDim;
        featDimAligned = tilingData->featDimAligned;
        rowPitch = (featDimAligned + 63) / 64 * 64;
        rowsPerChunk = tilingData->rowsPerChunk;
        isFeatsAligned = tilingData->isFeatsAligned;
        if (GetBlockIdx() < tilingData->usedCoreNum - 1) {
            voxelOffset = tilingData->voxelNumPerCore * GetBlockIdx();
            voxelNum = tilingData->voxelNumPerCore;
        } else {
            voxelOffset = tilingData->voxelNumPerCore * (tilingData->usedCoreNum - 1);
            voxelNum = tilingData->voxelNumLastCore;
        }

        voxelGradGm.SetGlobalBuffer((__gm__ T *)grad_voxel_feats, totalVoxelNum * featDim);
        prefixSumGm.SetGlobalBuffer((__gm__ int32_t *)prefix_sum_point_per_voxel, totalVoxelNum);
        argsortCoorGm.SetGlobalBuffer((__gm__ int32_t *)argsort_coor, totalPointNum);
        pointGradGm.SetGlobalBuffer((__gm__ T *)grad_point_feats, totalPointNum * featDim);

        copyRowParams.blockCount = 1;
        copyRowParams.blockLen = featDimAligned / (32 / sizeof(T));
        copyRowParams.srcStride = 0;
        copyRowParams.dstStride = 0;
        copyRowsInParams.blockCount = 1;
        copyRowsInParams.blockLen = featDimAligned / (32 / sizeof(T));
        copyRowsInParams.srcStride = 0;
        copyRowsInParams.dstStride = (rowPitch - featDimAligned) / (32 / sizeof(T));
        copyRowExtParams.blockCount = 1;
        copyRowExtParams.blockLen = featDim * sizeof(T);
        copyRowExtParams.srcStride = 0;
        copyRowExtParams.dstStride = 0;
        copyRowPadParams.isPad = false;
        copyRowPadParams.leftPadding = 0;
        copyRowPadParams.rightPadding = 0;
        copyRowPadParams.paddingValue = 0;

        pipe->InitBuffer(prefBuf, AlignUp(rowsPerChunk + 1, 8) * sizeof(int32_t));
        pipe->InitBuffer(idxBuf, AlignUp(rowsPerChunk, 8) * sizeof(int32_t));
        pipe->InitBuffer(idxOneBuf, 32); // scratch of PointIdx for rows beyond the window
        pipe->InitBuffer(accBuf, rowsPerChunk * rowPitch * sizeof(T));

        evMte2S = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_S>());
        evMte2V = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_V>());
        evMte2Mte3 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE2_MTE3>());
        evMte3Mte2 = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_MTE2>());
        evMte3V = static_cast<event_t>(pipe->AllocEventID<HardEvent::MTE3_V>());
        evVMte3 = static_cast<event_t>(pipe->AllocEventID<HardEvent::V_MTE3>());
    }

    __aicore__ inline void ReleaseEvent() {
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_S>(evMte2S);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(evMte2V);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_MTE3>(evMte2Mte3);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(evMte3Mte2);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(evMte3V);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(evVMte3);
    }

    // Plans the next chunk, see AdDrivingDynamicScatterZyxBase::NextChunk.
    __aicore__ inline bool NextChunk(const LocalTensor<int32_t> &prefLocal) {
        if (chunkVoxel >= voxelNum) {
            return false;
        }
        // At most rowsPerChunk voxels (each has >= 1 point); the window needs one more entry for the end
        // of the last voxel of the core, which is not the last voxel overall.
        uint32_t kMax = voxelNum - chunkVoxel;
        if (kMax > rowsPerChunk) {
            kMax = rowsPerChunk;
        }
        uint32_t winNum = kMax + 1;
        if (voxelOffset + chunkVoxel + winNum > totalVoxelNum) {
            winNum = totalVoxelNum - (voxelOffset + chunkVoxel);
        }
        copyIdxExtParams.blockCount = 1;
        copyIdxExtParams.srcStride = 0;
        copyIdxExtParams.dstStride = 0;
        copyIdxPadParams.isPad = false;
        copyIdxPadParams.leftPadding = 0;
        copyIdxPadParams.rightPadding = 0;
        copyIdxPadParams.paddingValue = 0;
        LocalTensor<int32_t> idxLocal = idxBuf.Get<int32_t>();
        copyIdxExtParams.blockLen = winNum * sizeof(int32_t);
        DataCopyPad(prefLocal, prefixSumGm[voxelOffset + chunkVoxel], copyIdxExtParams, copyIdxPadParams);
        if (chunkStart == CHUNK_START_UNDEF) {
            // First chunk of the core: its first row is the first row of the core's first voxel.
            SetFlag<HardEvent::MTE2_S>(evMte2S);
            WaitFlag<HardEvent::MTE2_S>(evMte2S);
            chunkStart = static_cast<uint32_t>(prefLocal.GetValue(0));
        }
        uint32_t idxNum = totalPointNum - chunkStart;
        if (idxNum > rowsPerChunk) {
            idxNum = rowsPerChunk;
        }
        copyIdxExtParams.blockLen = idxNum * sizeof(int32_t);
        DataCopyPad(idxLocal, argsortCoorGm[chunkStart], copyIdxExtParams, copyIdxPadParams);

        SetFlag<HardEvent::MTE2_S>(evMte2S);
        WaitFlag<HardEvent::MTE2_S>(evMte2S);

        curVox = chunkVoxel;
        curStart = chunkStart;
        uint32_t rows = 0;
        uint32_t k = 0;
        chunkIsBig = false;
        while (k < kMax && rows < rowsPerChunk) {
            uint32_t st = prefLocal.GetValue(k) - curStart;
            uint32_t en = (voxelOffset + chunkVoxel + k + 1 < totalVoxelNum) ?
                (prefLocal.GetValue(k + 1) - curStart) : (totalPointNum - curStart);
            // Rows are contiguous, so st == rows: the voxel must fit in the remaining room of the chunk.
            if (en > rowsPerChunk) {
                if (k == 0) {
                    rows = en;
                    chunkIsBig = true;
                }
                break;
            }
            rows = en;
            k++;
        }
        curNv = (chunkIsBig ? 1 : k);
        curRows = rows;
        chunkVoxel += curNv;
        chunkStart = curStart + curRows;
        return true;
    }

    // Start row (relative to the chunk) of voxel k of the current chunk.
    __aicore__ inline uint32_t VoxelStart(const LocalTensor<int32_t> &prefLocal, uint32_t k) {
        return prefLocal.GetValue(k) - curStart;
    }

    // End row (relative to the chunk, exclusive) of voxel k of the current chunk.
    __aicore__ inline uint32_t VoxelEnd(const LocalTensor<int32_t> &prefLocal, uint32_t k) {
        if (voxelOffset + curVox + k + 1 < totalVoxelNum) {
            return prefLocal.GetValue(k + 1) - curStart;
        }
        return totalPointNum - curStart;
    }

    // Global voxel index of voxel k of the current chunk.
    __aicore__ inline uint32_t VoxelIdx(uint32_t k) {
        return voxelOffset + curVox + k;
    }

    // Loads the voxel gradients of the current chunk to accLocal (row k = voxel k).
    __aicore__ inline void LoadVoxelGrads(const LocalTensor<T> &accLocal) {
        if (isFeatsAligned) {
            copyRowsInParams.blockCount = curNv;
            DataCopy(accLocal, voxelGradGm[VoxelIdx(0) * featDim], copyRowsInParams);
        } else {
            for (uint32_t k = 0; k < curNv; k++) {
                DataCopyPad(accLocal[k * rowPitch], voxelGradGm[VoxelIdx(k) * featDim], copyRowExtParams,
                    copyRowPadParams);
            }
        }
    }

    // Copies one row UB -> GM.
    __aicore__ inline void CopyRowOut(uint32_t pointIdx, const LocalTensor<T> &src) {
        if (isFeatsAligned) {
            DataCopy(pointGradGm[pointIdx * featDim], src, copyRowParams);
        } else {
            DataCopyPad(pointGradGm[pointIdx * featDim], src, copyRowExtParams);
        }
    }

    // Loads one point index of the current chunk. Re-reads GM when the index is beyond the preloaded window.
    __aicore__ inline uint32_t PointIdx(const LocalTensor<int32_t> &idxLocal, uint32_t i) {
        if (i < rowsPerChunk) {
            return idxLocal.GetValue(i);
        }
        // A dedicated scratch buffer: a DataCopyPad fills 32 bytes on UB, so reusing idxLocal here would
        // destroy the first 8 entries of the argsort window.
        LocalTensor<int32_t> idxOneLocal = idxOneBuf.Get<int32_t>();
        copyIdxExtParams.blockLen = sizeof(int32_t);
        DataCopyPad(idxOneLocal, argsortCoorGm[curStart + i], copyIdxExtParams, copyIdxPadParams);
        SetFlag<HardEvent::MTE2_S>(evMte2S);
        WaitFlag<HardEvent::MTE2_S>(evMte2S);
        return idxOneLocal.GetValue(0);
    }

    // Waits until every store of the current chunk has left MTE3, so UB can be reused.
    __aicore__ inline void WaitStoreDone() {
        SetFlag<HardEvent::MTE3_V>(evMte3V);
        WaitFlag<HardEvent::MTE3_V>(evMte3V);
        SetFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
        WaitFlag<HardEvent::MTE3_MTE2>(evMte3Mte2);
    }

 protected:
    TPipe *pipe = nullptr;

    GlobalTensor<T> voxelGradGm, pointGradGm;
    GlobalTensor<int32_t> prefixSumGm, argsortCoorGm;

    TBuf<TPosition::VECCALC> prefBuf, idxBuf, idxOneBuf, accBuf;

    uint64_t totalPointNum = 0;
    uint64_t totalVoxelNum = 0;
    uint64_t featDim = 0;
    uint64_t featDimAligned = 0;
    uint64_t rowPitch = 64; // UB row pitch in elements: whole 64-element groups
    uint32_t rowsPerChunk = 1;
    uint32_t voxelOffset = 0;
    uint32_t voxelNum = 0;
    bool isFeatsAligned = false;

    uint32_t chunkVoxel = 0;
    static constexpr uint32_t CHUNK_START_UNDEF = 0xFFFFFFFF; // chunkStart of a core before its first chunk
    uint32_t chunkStart = CHUNK_START_UNDEF; // sorted position of the first row of the next chunk
    uint32_t curVox = 0;
    uint32_t curStart = 0;
    uint32_t curNv = 0;
    uint32_t curRows = 0;
    bool chunkIsBig = false;

    DataCopyParams copyRowParams, copyRowsInParams;
    DataCopyExtParams copyIdxExtParams;
    DataCopyPadExtParams<int32_t> copyIdxPadParams;
    DataCopyExtParams copyRowExtParams;
    DataCopyPadExtParams<T> copyRowPadParams;

    event_t evMte2S, evMte2V, evMte2Mte3, evMte3Mte2, evMte3V, evVMte3;
};
} // namespace AdDrivingDynamicScatterZyxGrad
#endif // _DYNAMIC_SCATTER_GRAD_BASE_H_
