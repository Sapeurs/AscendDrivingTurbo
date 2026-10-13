// Copyright (c) 2026 Huawei Technologies Co., Ltd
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

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int64_t FPS_DIM = 2;
constexpr int64_t FPS_COORD_DIM = 3;
constexpr float TMP_INIT_DIST = 1e10f; // fp32 精确可表示（9765625 * 2^10），对齐 pointops py:19
} // namespace

at::Tensor npu_farthest_point_sampling(const at::Tensor &xyz, const at::Tensor &offset,
    const at::Tensor &new_offset) {
    TORCH_CHECK_NPU(xyz);
    TORCH_CHECK_NPU(offset);
    TORCH_CHECK_NPU(new_offset);
    // xyz 为 (3, n) 转置布局（python 侧 t().contiguous()；2D 跨块搬运在本机 MTE2 不可用，见 kernel 注释）
    TORCH_CHECK(xyz.dim() == FPS_DIM && xyz.size(0) == FPS_COORD_DIM, "xyz must be contiguous (3, n) float32 tensor.");
    TORCH_CHECK(offset.scalar_type() == at::kInt && new_offset.scalar_type() == at::kInt,
        "offset/new_offset must be int32 cumulative cloud boundaries.");
    auto n = xyz.size(1);
    auto m = new_offset[-1].item<int64_t>();
    // NPU Fill/Transpose 算子在动态 shape 下缺 kernel，CPU 创建再搬到 NPU
    auto tmp = at::full({n}, TMP_INIT_DIST, at::device(at::kCPU).dtype(at::kFloat)).to(xyz.device());
    auto idx = at::zeros({m}, at::device(at::kCPU).dtype(at::kInt)).to(xyz.device());
    // OD-15: 实参序 = 输入张量(xyz/offset/new_offset/tmp) → Attr 标量(m) → 输出张量(idx)
    EXEC_NPU_CMD(aclnnFarthestPointSampling, xyz, offset, new_offset, tmp, m, idx);
    return idx;
}
