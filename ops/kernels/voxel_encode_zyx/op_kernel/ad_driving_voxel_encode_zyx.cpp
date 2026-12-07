#include "kernel_operator.h"

using namespace AscendC;

namespace {
constexpr int32_t TILE = 1024;
// voxel_idx = (z << 22) + (y << 11) + x, i.e. x, y in [0, 2048), z in [0, 512)
constexpr int32_t XY_SHIFT = 11;
constexpr int32_t Z_SHIFT = 22;
// Bit pattern of -1.0f, so that invalid points sort as one group ahead of all valid voxels.
constexpr int32_t INVALID_VOXEL = -1082130432;
} // namespace

// coors: [N, 3] int32 (z, y, x) -> voxel_idx: [N] int32. Any negative coordinate -> INVALID_VOXEL.
class AdDrivingVoxelEncodeZyxKernel {
public:
    __aicore__ inline AdDrivingVoxelEncodeZyxKernel(GM_ADDR coors, GM_ADDR voxelIdx,
        const AdDrivingVoxelEncodeZyxTilingData &tiling)
        : totalRows_(tiling.totalRows), rowStart_(GetBlockIdx() * tiling.rowsPerBlk)
    {
        rowEnd_ = rowStart_ + tiling.rowsPerBlk;
        if (rowEnd_ > totalRows_) {
            rowEnd_ = totalRows_;
        }
        coorsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(coors));
        voxelIdxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(voxelIdx));
    }

    __aicore__ inline void Process()
    {
        TPipe pipe;
        TBuf<TPosition::VECCALC> flatBuf, zBuf, yBuf, xBuf, rowBuf, offBuf, tBuf, sBuf, mBuf;
        pipe.InitBuffer(flatBuf, 3 * TILE * sizeof(int32_t));
        pipe.InitBuffer(zBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(yBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(xBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(rowBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(offBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(tBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(sBuf, TILE * sizeof(int32_t));
        pipe.InitBuffer(mBuf, TILE * sizeof(int32_t));
        LocalTensor<int32_t> flat = flatBuf.Get<int32_t>();
        LocalTensor<int32_t> z = zBuf.Get<int32_t>();
        LocalTensor<int32_t> y = yBuf.Get<int32_t>();
        LocalTensor<int32_t> x = xBuf.Get<int32_t>();
        LocalTensor<int32_t> row = rowBuf.Get<int32_t>();
        LocalTensor<int32_t> off = offBuf.Get<int32_t>();
        LocalTensor<int32_t> t = tBuf.Get<int32_t>();
        LocalTensor<int32_t> s = sBuf.Get<int32_t>();
        LocalTensor<int32_t> m = mBuf.Get<int32_t>();
        for (int32_t start = rowStart_; start < rowEnd_; start += TILE) {
            int32_t n = rowEnd_ - start;
            if (n > TILE) {
                n = TILE;
            }
            DataCopyExtParams inParam;
            inParam.blockCount = 1;
            inParam.blockLen = static_cast<uint32_t>(n * 3 * sizeof(int32_t));
            inParam.srcStride = 0;
            inParam.dstStride = 0;
            inParam.rsv = 0;
            DataCopyPad(flat, coorsGm_[start * 3], inParam, DataCopyPadExtParams<int32_t>());
            PipeBarrier<PIPE_ALL>();
            // deinterleave: row r -> (z, y, x) = flat[3r], flat[3r + 1], flat[3r + 2]
            CreateVecIndex(row, static_cast<int32_t>(0), n);
            ShiftLeft(off, row, static_cast<int32_t>(1), n);  // 2r
            Add(off, off, row, n);                           // 3r
            ShiftLeft(off, off, static_cast<int32_t>(2), n); // Gather offsets are in bytes: 12r
            Gather(z, flat, off.ReinterpretCast<uint32_t>(), 0, n);
            Adds(off, off, static_cast<int32_t>(4), n);
            Gather(y, flat, off.ReinterpretCast<uint32_t>(), 0, n);
            Adds(off, off, static_cast<int32_t>(4), n);
            Gather(x, flat, off.ReinterpretCast<uint32_t>(), 0, n);
            Or(s, z, y, n);
            Or(s, s, x, n);
            ShiftRight(m, s, static_cast<int32_t>(31), n);  // all ones if any coordinate is negative
            Duplicate(s, INVALID_VOXEL + 1, n);
            And(s, s, m, n);
            ShiftLeft(t, z, Z_SHIFT, n);
            ShiftLeft(y, y, XY_SHIFT, n);
            Add(t, t, y, n);
            Add(t, t, x, n);
            Or(t, t, m, n);  // invalid -> -1
            Add(t, t, s, n);    // invalid -> INVALID_VOXEL
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outParam;
            outParam.blockCount = 1;
            outParam.blockLen = static_cast<uint32_t>(n * sizeof(int32_t));
            outParam.srcStride = 0;
            outParam.dstStride = 0;
            outParam.rsv = 0;
            DataCopyPad(voxelIdxGm_[start], t, outParam);
            PipeBarrier<PIPE_ALL>();
        }
    }

private:
    GlobalTensor<int32_t> coorsGm_, voxelIdxGm_;
    int32_t totalRows_, rowStart_, rowEnd_;
};

extern "C" __global__ __aicore__ void ad_driving_voxel_encode_zyx(GM_ADDR coors, GM_ADDR voxel_idx, GM_ADDR workspace,
    GM_ADDR tiling)
{
    GET_TILING_DATA(tilingData, tiling);
    AdDrivingVoxelEncodeZyxKernel op(coors, voxel_idx, tilingData);
    op.Process();
}
