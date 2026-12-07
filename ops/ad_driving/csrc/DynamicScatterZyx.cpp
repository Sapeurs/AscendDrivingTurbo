// DynamicScatter whose kernels take (z, y, x) voxel coordinates directly (no flip / permute on host).
#include <tuple>
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr uint32_t BITS_OF_B8 = 8;
inline void dynamic_scatter_zyx_check(const at::Tensor &feats, const at::Tensor &coors)
{
    TORCH_CHECK_NPU(feats);
    TORCH_CHECK_NPU(coors);
    TORCH_CHECK(coors.dim() == 2 && coors.size(1) == 3, "dynamic_scatter_zyx: coors must be [N, 3] (z, y, x).");
    TORCH_CHECK(coors.scalar_type() == at::kInt, "dynamic_scatter_zyx: coors must be int32.");
    TORCH_CHECK(feats.dim() == 2, "dynamic_scatter_zyx: feats must be [N, C].");
    TORCH_CHECK(feats.size(0) == coors.size(0), "dynamic_scatter_zyx: feats.size(0) must equal coors.size(0).");
    TORCH_CHECK(feats.size(1) <= 2048, "dynamic_scatter_zyx: feats.size(1) should be <= 2048.");
    TORCH_CHECK(feats.scalar_type() == at::kFloat, "dynamic_scatter_zyx: feats must be float32.");
}
} // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> dynamic_scatter_zyx(
    const at::Tensor &feats, const at::Tensor &coors, const char *reduce_type)
{
    dynamic_scatter_zyx_check(feats, coors);
    int64_t point_num = feats.size(0);
    int64_t feats_dim = feats.size(1);
    TORCH_CHECK(point_num > 0 && feats_dim > 0, "dynamic_scatter_zyx: empty input is not supported.");
    auto opts_int = coors.options().dtype(at::kInt);
    // 1. (z, y, x) -> voxel index, on device.
    at::Tensor voxel_idx = at::empty({point_num}, opts_int);
    EXEC_NPU_CMD_SYNC(aclnnAdDrivingVoxelEncodeZyx, coors, voxel_idx);
    // 2. sort + unique (reuse the existing AdDrivingUniqueVoxel kernel).
    std::tuple<int32_t, at::Tensor, at::Tensor, at::Tensor, at::Tensor> uniq = unique_voxel(voxel_idx);
    int64_t num_voxels = std::get<0>(uniq);
    at::Tensor uniqued_voxel_idx = std::get<1>(uniq);
    at::Tensor prefix_sum_point_per_voxel = std::get<2>(uniq);
    at::Tensor argsort_coor = std::get<3>(uniq);
    // 3. voxel index -> (z, y, x), on device. The kernel writes [3, M] (z plane, y plane, x plane).
    at::Tensor voxel_coors_t = at::empty({3, num_voxels}, opts_int);
    EXEC_NPU_CMD_SYNC(aclnnAdDrivingVoxelDecodeZyx, uniqued_voxel_idx, voxel_coors_t);
    // 4. scatter point features to voxels.
    // The scatter kernel writes every voxel row and every mask row exactly once, no zero filling is needed.
    uint32_t mask_dim = (feats_dim + BITS_OF_B8 - 1) / BITS_OF_B8;
    uint32_t mask_stride = (feats_dim + 63) / 64 * 32; // one 32-byte block per 64 features
    at::Tensor voxel_feats = at::empty({num_voxels, feats_dim}, feats.options());
    at::Tensor compare_mask = at::empty({point_num, mask_stride}, feats.options().dtype(at::kByte));
    EXEC_NPU_CMD_SYNC(aclnnAdDrivingDynamicScatterZyx, feats, prefix_sum_point_per_voxel, argsort_coor, reduce_type,
        voxel_feats, compare_mask);
    return std::make_tuple(voxel_feats, voxel_coors_t.t().contiguous(), compare_mask, prefix_sum_point_per_voxel,
        argsort_coor);
}

void dynamic_scatter_zyx_grad(at::Tensor &grad_point_feats, const at::Tensor &grad_voxel_feats,
    const at::Tensor &prefix_sum_point_per_voxel, const at::Tensor &argsort_coor, const at::Tensor &compare_mask,
    const char *reduce_type)
{
    if (grad_point_feats.size(0) > 0 && grad_point_feats.size(1) > 0) {
        TORCH_CHECK(grad_voxel_feats.size(0) > 0, "grad_voxel_feats must have at least 1 voxel.");
        EXEC_NPU_CMD(aclnnAdDrivingDynamicScatterZyxGrad, grad_voxel_feats, prefix_sum_point_per_voxel, argsort_coor,
            compare_mask, reduce_type, grad_point_feats);
    }
}
