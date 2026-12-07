#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t TILE = 1024;
constexpr int32_t XY_SHIFT = 11;
constexpr int32_t Z_SHIFT = 22;
constexpr int32_t XY_MASK = 2047;
} // namespace

// voxel_idx: [M] int32 -> coors: [3, M] int32, coors[c][v] = coordinate c of voxel v, c = 0/1/2 -> z/y/x.
class AdDrivingVoxelDecodeZyxKernel {
public:
    __aicore__ inline AdDrivingVoxelDecodeZyxKernel(GM_ADDR voxelIdx, GM_ADDR coors,
        const AdDrivingVoxelDecodeZyxTilingData &tiling)
        : totalVoxels_(tiling.totalVoxels), start_(GetBlockIdx() * tiling.voxelsPerBlk)
    {
        end_ = start_ + tiling.voxelsPerBlk;
        if (end_ > totalVoxels_) {
            end_ = totalVoxels_;
        }
        voxelIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(voxelIdx));
        coorsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(coors), 3 * totalVoxels_);
    }

    __aicore__ inline void Process()
    {
        TPipe pipe;
        TBuf<TPosition::VECCALC> tBuf, zBuf, yBuf, xBuf, cBuf, mBuf;
        pipe.InitBuffer(tBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(zBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(yBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(xBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(cBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(mBuf, TILE * sizeof(int32_t));
        LocalTensor<int32_t> t = tBuf.Get<int32_t>();
        LocalTensor<int32_t> z = zBuf.Get<int32_t>();
        LocalTensor<int32_t> y = yBuf.Get<int32_t>();
        LocalTensor<int32_t> x = xBuf.Get<int32_t>();
        LocalTensor<int32_t> c = cBuf.Get<int32_t>();
        LocalTensor<int32_t> m = mBuf.Get<int32_t>();
        Duplicate(c, static_cast<int32_t>(XY_MASK), TILE);
        for (int32_t start = start_; start < end_; start += TILE) {
            int32_t n = end_ - start;
            if (n > TILE) {
                n = TILE;
            }
            DataCopyExtParams inParam;
            inParam.blockCount = 1;
            inParam.blockLen = static_cast<uint32_t>(n * sizeof(int32_t));
            inParam.srcStride = 0;
            inParam.dstStride = 0;
            inParam.rsv = 0;
            DataCopyPad(t, voxelIdxGm_[start], inParam, DataCopyPadExtParams<int32_t>());
            PipeBarrier<PIPE_ALL>();
            ShiftRight(m, t, static_cast<int32_t>(31), n);  // all ones for an invalid (-1) voxel
            ShiftRight(z, t, Z_SHIFT, n);
            ShiftRight(y, t, XY_SHIFT, n);
            And(y, y, c, n);
            And(x, t, c, n);
            // m is all ones for an invalid voxel: v | m == -1; otherwise m == 0: v | m == v
            Or(z, z, m, n);
            Or(y, y, m, n);
            Or(x, x, m, n);
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outParam;
            outParam.blockCount = 1;
            outParam.blockLen = static_cast<uint32_t>(n * sizeof(int32_t));
            outParam.srcStride = 0;
            outParam.dstStride = 0;
            outParam.rsv = 0;
            DataCopyPad(coorsGm_[start], z, outParam);
            DataCopyPad(coorsGm_[totalVoxels_ + start], y, outParam);
            DataCopyPad(coorsGm_[2 * totalVoxels_ + start], x, outParam);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    GlobalTensor<int32_t> voxelIdxGm_, coorsGm_;
    int32_t totalVoxels_, start_, end_;
};

extern "C" __global__ __aicore__ void ad_driving_voxel_decode_zyx(GM_ADDR voxel_idx, GM_ADDR coors, GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    AdDrivingVoxelDecodeZyxKernel op(voxel_idx, coors, tilingData);
    op.Process();
}
