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
constexpr int64_t GROUPING_COORD_DIM = 3;
} // namespace

at::Tensor npu_grouping(const at::Tensor &idx, const at::Tensor &feat, const c10::optional<at::Tensor> &xyz,
    const c10::optional<at::Tensor> &new_xyz, bool with_xyz) {
    TORCH_CHECK_NPU(idx);
    TORCH_CHECK_NPU(feat);
    TORCH_CHECK(idx.dim() == 2, "idx must be 2D (m, nsample).");
    TORCH_CHECK(feat.dim() == 2, "feat must be 2D (n, c).");
    // idx int32 原生（CUDA 载体 data_ptr<int> 同口径; int64 由 Python 封装层 idx.int() cast 后进入）
    TORCH_CHECK(idx.scalar_type() == at::kInt, "idx must be int32 (cast via idx.int() in Python wrapper).");
    TORCH_CHECK(feat.scalar_type() == at::kFloat, "feat must be float32.");
    TORCH_CHECK(idx.is_contiguous() && feat.is_contiguous(), "idx/feat must be contiguous.");
    auto m = idx.size(0);
    auto nsample = idx.size(1);
    auto n = feat.size(0);
    auto c = feat.size(1);
    TORCH_CHECK(m > 0 && nsample > 0 && n > 0 && c > 0, "grouping: empty tensor is not supported (knn m>0 同款).");
    c10::optional<at::Tensor> xyzIn = xyz;
    c10::optional<at::Tensor> newXyzIn = new_xyz;
    if (with_xyz) {
        TORCH_CHECK(xyzIn.has_value(), "with_xyz=true requires xyz.");
        TORCH_CHECK_NPU(xyzIn.value());
        TORCH_CHECK(xyzIn.value().dim() == 2 && xyzIn.value().size(0) == n &&
                xyzIn.value().size(1) == GROUPING_COORD_DIM,
            "xyz must be contiguous (n, 3) float32 tensor.");
        if (!newXyzIn.has_value()) {
            newXyzIn = xyzIn; // 缺省回退 xyz（自分组, T1 boundary_conditions）
        } else {
            TORCH_CHECK_NPU(newXyzIn.value());
            TORCH_CHECK(newXyzIn.value().dim() == 2 && newXyzIn.value().size(0) == m &&
                    newXyzIn.value().size(1) == GROUPING_COORD_DIM,
                "new_xyz must be contiguous (m, 3) float32 tensor.");
        }
    }
    auto out = at::zeros({m, nsample, c + (with_xyz ? GROUPING_COORD_DIM : 0)}, feat.options());
    // OD-15: 实参序 = 输入张量(idx/feat/xyz/new_xyz, 含 optional) → Attr 标量(with_xyz) → 输出张量(grouped_feat)
    EXEC_NPU_CMD(aclnnGrouping, idx, feat, xyzIn, newXyzIn, with_xyz, out);
    return out;
}
