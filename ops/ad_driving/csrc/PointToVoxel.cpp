#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

at::Tensor point_to_voxel(const at::Tensor &coords, const std::string &order) {
    auto coordsCpu = coords.cpu().view(at::kInt).contiguous();
    int64_t n = coordsCpu.size(0);
    auto outCpu = at::empty({n}, at::kInt);
    auto coordsPtr = coordsCpu.data_ptr<int32_t>();
    auto outPtr = outCpu.data_ptr<int32_t>();

    constexpr int32_t INVALID_VOXEL = -1082130432;
    for (int64_t i = 0; i < n; i++) {
        int32_t x = coordsPtr[i * 3];
        int32_t y = coordsPtr[i * 3 + 1];
        int32_t z = coordsPtr[i * 3 + 2];
        if (x < 0 || y < 0 || z < 0) {
            outPtr[i] = INVALID_VOXEL;
        } else {
            outPtr[i] = x * 2048 * 256 + y * 256 + z;
        }
    }
    return outCpu.to(coords.device());
}

at::Tensor voxel_to_point(const at::Tensor &voxels, const std::string &order) {
    auto voxelsCpu = voxels.cpu().to(at::kInt).contiguous();
    int64_t m = voxelsCpu.size(0);
    auto outCpu = at::empty({m, 3}, at::kInt);
    auto voxelsPtr = voxelsCpu.data_ptr<int32_t>();
    auto outPtr = outCpu.data_ptr<int32_t>();

    constexpr int32_t INVALID_VOXEL = -1082130432;
    for (int64_t i = 0; i < m; i++) {
        int32_t v = voxelsPtr[i];
        if (v == INVALID_VOXEL) {
            outPtr[i * 3] = -1;
            outPtr[i * 3 + 1] = -1;
            outPtr[i * 3 + 2] = -1;
        } else {
            outPtr[i * 3] = v / (2048 * 256);
            outPtr[i * 3 + 1] = (v / 256) % 2048;
            outPtr[i * 3 + 2] = v % 256;
        }
    }
    return outCpu.to(voxels.device());
}
