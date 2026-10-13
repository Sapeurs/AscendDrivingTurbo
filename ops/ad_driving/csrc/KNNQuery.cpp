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
constexpr int64_t KNN_COORD_DIM = 3;
constexpr int64_t MIN_NSAMPLE = 1;
constexpr int64_t MAX_NSAMPLE = 128;
} // namespace

std::tuple<at::Tensor, at::Tensor> npu_knn_query(const at::Tensor &xyz, const at::Tensor &new_xyz,
    const at::Tensor &offset, const at::Tensor &new_offset, int64_t nsample, bool pad_start) {
    TORCH_CHECK_NPU(xyz);
    TORCH_CHECK_NPU(new_xyz);
    TORCH_CHECK_NPU(offset);
    TORCH_CHECK_NPU(new_offset);
    // xyz/new_xyz 为 (3, n)/(3, m) 转置布局（python 侧 t().contiguous()；同 FPS 先例）
    TORCH_CHECK(xyz.dim() == 2 && xyz.size(0) == KNN_COORD_DIM, "xyz must be contiguous (3, n) float32 tensor.");
    TORCH_CHECK(new_xyz.dim() == 2 && new_xyz.size(0) == KNN_COORD_DIM,
        "new_xyz must be contiguous (3, m) float32 tensor.");
    TORCH_CHECK(offset.scalar_type() == at::kInt && new_offset.scalar_type() == at::kInt,
        "offset/new_offset must be int32 cumulative boundaries.");
    TORCH_CHECK(nsample >= MIN_NSAMPLE && nsample <= MAX_NSAMPLE, "nsample must be in [1, 128].");
    auto m = new_xyz.size(1);
    TORCH_CHECK(m > 0, "new_xyz must not be empty.");
    auto idx = at::zeros({m, nsample}, xyz.options().dtype(at::kInt));
    auto dist2 = at::zeros({m, nsample}, xyz.options());
    // pad_start: false=v1（未满位 idx=-1 哨兵, 向后兼容）/ true=v2（未满位 idx=批首全局索引 start,
    // dist2=1e10 不变, queryandgroup D4）。Python 组合用法见 ad_driving/ops/queryandgroup.py
    //（QueryAndGroup 内部恒 pad_start=true → npu_grouping）。
    // OD-15: 实参序 = 输入张量(xyz/new_xyz/offset/new_offset) → Attr 标量(nsample, pad_start) →
    // 输出张量(idx/dist2)；pad_start 为 v2 新增 Attr, 插 Attr 区尾（nsample 之后、idx 之前）
    EXEC_NPU_CMD(aclnnKnnQuery, xyz, new_xyz, offset, new_offset, nsample, pad_start, idx, dist2);
    return {idx, dist2};
}
