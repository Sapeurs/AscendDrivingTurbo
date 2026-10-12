// Copyright (c) 2024-2025 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
 
#include <limits>
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"
 
namespace {
constexpr int32_t EGO_DIM_BM = 0, EGO_DIM_ONE = 1, EGO_DIM_T = 2, EGO_DIM_FIELDS = 3;
constexpr int32_t POLY_DIM_B = 0, POLY_DIM_L = 1, POLY_DIM_FIELDS = 2, POLY_DIM_N = 3;
constexpr int32_t MASK_DIM_B = 0, MASK_DIM_M = 1, MASK_DIM_L = 2, MASK_DIM_T = 3;
 
void check_npu(const at::Tensor &a, const at::Tensor &b, const at::Tensor &c) {
    TORCH_CHECK_NPU(a); TORCH_CHECK_NPU(b); TORCH_CHECK_NPU(c);
}
} // namespace
 
at::Tensor npu_collision_segment(const at::Tensor &ego_traj, const at::Tensor &seg_pack,
                                 const at::Tensor &mask, double zero_compat_m, double default_value,
                                 bool latch_after_zero)
{
    check_npu(ego_traj, seg_pack, mask);
    TORCH_CHECK(ego_traj.dim() == 4, "ego_traj must be 4D [BM, 1, T, 7]");
    TORCH_CHECK(ego_traj.size(EGO_DIM_ONE) == 1, "ego_traj.size(1) must be 1");
    TORCH_CHECK(ego_traj.size(EGO_DIM_FIELDS) == 7, "ego_traj.size(3) must be 7");
    TORCH_CHECK(seg_pack.dim() == 4, "seg_pack must be 4D [B, L, 5, N-1]");
    TORCH_CHECK(seg_pack.size(POLY_DIM_FIELDS) == 5, "seg_pack.size(2) must be 5");
    TORCH_CHECK(mask.dim() == 4, "mask must be 4D [B, M, L, T]");
    TORCH_CHECK(mask.scalar_type() == at::kBool, "mask must be bool");
    TORCH_CHECK(ego_traj.scalar_type() == at::kFloat, "only float32 is supported");
    TORCH_CHECK(seg_pack.scalar_type() == at::kFloat, "only float32 is supported");
 
    auto BM = ego_traj.size(EGO_DIM_BM), T = ego_traj.size(EGO_DIM_T);
    auto B = seg_pack.size(POLY_DIM_B), L = seg_pack.size(POLY_DIM_L), N = seg_pack.size(POLY_DIM_N);
    auto M = mask.size(MASK_DIM_M);
    TORCH_CHECK(BM == B * M, "ego_traj.size(0) must equal B * M");
    TORCH_CHECK(mask.size(MASK_DIM_B) == B, "mask.size(0) must equal seg_pack.size(0)");
    TORCH_CHECK(mask.size(MASK_DIM_L) == L, "mask.size(2) must equal seg_pack.size(1)");
    TORCH_CHECK(mask.size(MASK_DIM_T) == T, "mask.size(3) must equal ego_traj.size(2)");
    TORCH_CHECK(N >= 1, "seg_pack.size(3) must be >= 1");
 
    c10::SmallVector<int64_t, 4> output_size = {B, M, L, T};
    at::Tensor distance = at::zeros(output_size, ego_traj.options());
    EXEC_NPU_CMD(aclnnCollisionSegment, ego_traj, seg_pack, mask, zero_compat_m, default_value, distance);
 
    const float neg_inf = std::numeric_limits<float>::infinity();
    distance.masked_fill_(~mask, neg_inf);
 
    if (latch_after_zero) {
        at::Tensor collision = distance <= 0;
        at::Tensor blocked = at::cumsum(collision.to(at::kInt), -1) > 0;
        distance.masked_fill_(blocked, 0.0);
    }
    return distance;
}