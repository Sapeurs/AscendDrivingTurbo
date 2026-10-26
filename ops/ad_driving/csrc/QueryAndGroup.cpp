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
constexpr int64_t QAG_COORD_DIM = 3;
constexpr int64_t QAG_MIN_NSAMPLE = 1;
constexpr int64_t QAG_MAX_NSAMPLE = 128;
} // namespace

// queryandgroup 原生融合桥接（KNN+分组单 OpDef, 4 次启动 → 1 次; C++ 纯前向,
// autograd 留 Python 层 ad_driving/ops/queryandgroup.py）。
// - xyz 双布局（attr xyz_plane 显式选通）: true = (3, n) 分量平面连续（ops 层独立 Transpose
//   kernel 预转置承担——knn_query.py 同款独立 kernel 姿势, KAG 竞态先例 + 连跑 gate 履约;
//   kernel 侧 GatherMask 解交织全链消除）; false = (n, 3) 行主直读
//   （D-布局裁决 ROW_MAJOR_DIRECT 兼容原路径, 默认值向后兼容直调 _C 的既有调用者）。
//   new_xyz 恒 (m, 3) 行主
// - idx 输出 OPTIONAL: return_idx=false 桥接不产出 idx、省 m×nsample×4B GM 写
//   （kernel 侧经 tiling reserve0 开关联动裁剪）; return_idx=true 时 idx 由 backward 消费
//   （ad_driving/ops/queryandgroup.py ctx.idx, int32 不回流）
// - idx≠None 外传场景由 Python 封装层路由至 npu_grouping, 不进入本桥接（D-融合 §3-5）
std::tuple<at::Tensor, c10::optional<at::Tensor>> npu_query_and_group_forward(int64_t nsample,
    const at::Tensor &xyz, const at::Tensor &new_xyz, const at::Tensor &feat, const at::Tensor &offset,
    const at::Tensor &new_offset, bool with_xyz, bool return_idx, bool xyz_plane) {
    TORCH_CHECK_NPU(xyz);
    TORCH_CHECK_NPU(new_xyz);
    TORCH_CHECK_NPU(feat);
    TORCH_CHECK_NPU(offset);
    TORCH_CHECK_NPU(new_offset);
    // ★H1 双布局校验: xyz_plane=true → (3, n) 分量平面; false → (n, 3) 行主（默认, 兼容原调用）
    if (xyz_plane) {
        TORCH_CHECK(xyz.dim() == 2 && xyz.size(0) == QAG_COORD_DIM,
            "xyz must be contiguous (3, n) plane-layout float32 tensor when xyz_plane=true.");
    } else {
        TORCH_CHECK(xyz.dim() == 2 && xyz.size(1) == QAG_COORD_DIM,
            "xyz must be contiguous (n, 3) float32 tensor.");
    }
    TORCH_CHECK(new_xyz.dim() == 2 && new_xyz.size(1) == QAG_COORD_DIM,
        "new_xyz must be contiguous (m, 3) float32 tensor.");
    TORCH_CHECK(feat.dim() == 2, "feat must be 2D (n, c).");
    TORCH_CHECK(xyz.size(xyz_plane ? 1 : 0) == feat.size(0), "xyz points (n) and feat rows must agree.");
    TORCH_CHECK(feat.scalar_type() == at::kFloat && xyz.scalar_type() == at::kFloat &&
            new_xyz.scalar_type() == at::kFloat,
        "xyz/new_xyz/feat must be float32.");
    TORCH_CHECK(offset.scalar_type() == at::kInt && new_offset.scalar_type() == at::kInt,
        "offset/new_offset must be int32 cumulative boundaries.");
    TORCH_CHECK(xyz.is_contiguous() && new_xyz.is_contiguous() && feat.is_contiguous(),
        "xyz/new_xyz/feat must be contiguous.");
    TORCH_CHECK(offset.is_contiguous() && new_offset.is_contiguous(), "offset/new_offset must be contiguous.");
    // nsample 双层防护之外层（内层在 op_host TilingFunc）
    TORCH_CHECK(nsample >= QAG_MIN_NSAMPLE && nsample <= QAG_MAX_NSAMPLE, "nsample must be in [1, 128].");
    auto m = new_xyz.size(0);
    TORCH_CHECK(m > 0, "new_xyz must not be empty.");
    auto c = feat.size(1);
    TORCH_CHECK(c > 0, "feat must not be empty.");
    auto grouped_feat = at::zeros({m, nsample, c + (with_xyz ? QAG_COORD_DIM : 0)}, feat.options());
    c10::optional<at::Tensor> idx;
    if (return_idx) {
        idx = at::zeros({m, nsample}, xyz.options().dtype(at::kInt));
    }
    // 实参序 = 输入张量(xyz/new_xyz/feat/offset/new_offset) → Attr 标量(nsample/with_xyz/
    //        return_idx/xyz_plane) → 输出张量(grouped_feat/idx, idx OPTIONAL 空值裁剪)
    EXEC_NPU_CMD(aclnnQueryAndGroup, xyz, new_xyz, feat, offset, new_offset, nsample, with_xyz, return_idx,
        xyz_plane, grouped_feat, idx);
    return {grouped_feat, idx};
}
