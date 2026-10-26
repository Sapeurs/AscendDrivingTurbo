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
constexpr int64_t KAG_COORD_DIM = 3;
constexpr int64_t KAG_MIN_NSAMPLE = 1;
constexpr int64_t KAG_MAX_NSAMPLE = 128;
} // namespace

// 单 OpDef 融合 KNN+分组桥接（Python 封装层已做 xyz/new_xyz 转置与 offset 收拢;
// idx≠None 路径由 Python 层路由至 npu_grouping, 不进入本桥接）
std::tuple<at::Tensor, at::Tensor> npu_knn_query_and_group(const at::Tensor &feat, const at::Tensor &xyz,
    const at::Tensor &new_xyz, const at::Tensor &offset, const at::Tensor &new_offset, int64_t nsample, bool with_xyz) {
    TORCH_CHECK_NPU(feat);
    TORCH_CHECK_NPU(xyz);
    TORCH_CHECK_NPU(new_xyz);
    TORCH_CHECK_NPU(offset);
    TORCH_CHECK_NPU(new_offset);
    TORCH_CHECK(feat.dim() == 2, "feat must be 2D (n, c).");
    // xyz/new_xyz 为 (3, n)/(3, m) 转置布局（python 侧 t().contiguous(); 同 KNNQuery 先例）
    TORCH_CHECK(xyz.dim() == 2 && xyz.size(0) == KAG_COORD_DIM, "xyz must be contiguous (3, n) float32 tensor.");
    TORCH_CHECK(new_xyz.dim() == 2 && new_xyz.size(0) == KAG_COORD_DIM,
        "new_xyz must be contiguous (3, m) float32 tensor.");
    TORCH_CHECK(feat.scalar_type() == at::kFloat, "feat must be float32.");
    TORCH_CHECK(xyz.scalar_type() == at::kFloat && new_xyz.scalar_type() == at::kFloat,
        "xyz/new_xyz must be float32.");
    TORCH_CHECK(offset.scalar_type() == at::kInt && new_offset.scalar_type() == at::kInt,
        "offset/new_offset must be int32 cumulative boundaries.");
    TORCH_CHECK(feat.is_contiguous() && xyz.is_contiguous() && new_xyz.is_contiguous(),
        "feat/xyz/new_xyz must be contiguous.");
    TORCH_CHECK(offset.is_contiguous() && new_offset.is_contiguous(), "offset/new_offset must be contiguous.");
    // nsample 双层防护之外层（内层在 op_host TilingFunc）
    TORCH_CHECK(nsample >= KAG_MIN_NSAMPLE && nsample <= KAG_MAX_NSAMPLE, "nsample must be in [1, 128].");
    auto m = new_xyz.size(1);
    TORCH_CHECK(m > 0, "new_xyz must not be empty.");
    auto c = feat.size(1);
    auto grouped_feat = at::zeros({m, nsample, c + (with_xyz ? KAG_COORD_DIM : 0)}, feat.options());
    auto idx = at::zeros({m, nsample}, xyz.options().dtype(at::kInt));
    // 实参序 = 输入张量(feat/xyz/new_xyz/offset/new_offset) → Attr 标量(nsample/with_xyz)
    //        → 输出张量(grouped_feat/idx)
    EXEC_NPU_CMD(aclnnKnnQueryAndGroup, feat, xyz, new_xyz, offset, new_offset, nsample, with_xyz, grouped_feat, idx);
    return {grouped_feat, idx};
}
