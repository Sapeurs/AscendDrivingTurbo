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
constexpr int64_t Q_DIM = 3;      // q: (N, h, hdim)
constexpr int64_t INDEX_DIM = 1;  // index: (M,)
constexpr int64_t TABLE_DIM = 4;  // table: (L, h, hdim, 3)
constexpr int64_t REL_IDX_DIM = 2;
constexpr int64_t REL_IDX_INNER = 3;
} // namespace

at::Tensor npu_dot_prod_with_idx(const at::Tensor &q, const at::Tensor &index, const at::Tensor &table,
    const at::Tensor &rel_idx) {
    TORCH_CHECK_NPU(q);
    TORCH_CHECK_NPU(index);
    TORCH_CHECK_NPU(table);
    TORCH_CHECK_NPU(rel_idx);
    TORCH_CHECK(q.dim() == Q_DIM, "q must be (N, h, hdim) float32 tensor.");
    TORCH_CHECK(index.dim() == INDEX_DIM, "index must be (M,) int32 tensor.");
    TORCH_CHECK(table.dim() == TABLE_DIM && table.size(TABLE_DIM - 1) == REL_IDX_INNER,
        "table must be (L, h, hdim, 3) float32 tensor.");
    TORCH_CHECK(rel_idx.dim() == REL_IDX_DIM && rel_idx.size(1) == REL_IDX_INNER,
        "rel_idx must be (M, 3) int32 tensor.");
    TORCH_CHECK(q.scalar_type() == at::kFloat && table.scalar_type() == at::kFloat,
        "q/table must be float32.");
    TORCH_CHECK(index.scalar_type() == at::kInt && rel_idx.scalar_type() == at::kInt,
        "index/rel_idx must be int32.");
    auto n = q.size(0);
    auto h = q.size(1);
    auto hdim = q.size(2);
    auto m = index.size(0);
    auto l = table.size(0);
    TORCH_CHECK(rel_idx.size(0) == m, "rel_idx size(0) must equal index size(0).");
    TORCH_CHECK(table.size(1) == h && table.size(2) == hdim, "table (h, hdim) must match q.");
    // 零初始化责任在桥接侧（D5：kernel 内清零与跨核原子散射顺序不可控，设计上禁止）
    auto output = at::zeros({m, h}, q.options());
    // OD-15: 实参序 = 输入张量(q/index/table/rel_idx) → Attr 标量(n/m/h/hdim/l) → 输出张量(output)
    EXEC_NPU_CMD(aclnnDotProdWithIdx, q, index, table, rel_idx, n, m, h, hdim, l, output);
    return output;
}

std::tuple<at::Tensor, at::Tensor> npu_dot_prod_with_idx_backward(const at::Tensor &grad_out, const at::Tensor &q,
    const at::Tensor &index, const at::Tensor &table, const at::Tensor &rel_idx) {
    TORCH_CHECK_NPU(grad_out);
    TORCH_CHECK_NPU(q);
    TORCH_CHECK_NPU(index);
    TORCH_CHECK_NPU(table);
    TORCH_CHECK_NPU(rel_idx);
    TORCH_CHECK(grad_out.dim() == Q_DIM - 1, "grad_out must be (M, h) float32 tensor.");
    TORCH_CHECK(q.dim() == Q_DIM, "q must be (N, h, hdim) float32 tensor.");
    TORCH_CHECK(index.dim() == INDEX_DIM, "index must be (M,) int32 tensor.");
    TORCH_CHECK(table.dim() == TABLE_DIM && table.size(TABLE_DIM - 1) == REL_IDX_INNER,
        "table must be (L, h, hdim, 3) float32 tensor.");
    TORCH_CHECK(rel_idx.dim() == REL_IDX_DIM && rel_idx.size(1) == REL_IDX_INNER,
        "rel_idx must be (M, 3) int32 tensor.");
    TORCH_CHECK(grad_out.scalar_type() == at::kFloat && q.scalar_type() == at::kFloat &&
            table.scalar_type() == at::kFloat,
        "grad_out/q/table must be float32.");
    TORCH_CHECK(index.scalar_type() == at::kInt && rel_idx.scalar_type() == at::kInt,
        "index/rel_idx must be int32.");
    auto n = q.size(0);
    auto h = q.size(1);
    auto hdim = q.size(2);
    auto m = index.size(0);
    auto l = table.size(0);
    TORCH_CHECK(grad_out.size(0) == m && grad_out.size(1) == h, "grad_out (M, h) must match index/q.");
    TORCH_CHECK(rel_idx.size(0) == m, "rel_idx size(0) must equal index size(0).");
    TORCH_CHECK(table.size(1) == h && table.size(2) == hdim, "table (h, hdim) must match q.");
    // 零初始化责任在桥接侧（D5）
    auto grad_q = at::zeros({n, h, hdim}, q.options());
    auto grad_table = at::zeros({l, h, hdim, REL_IDX_INNER}, q.options());
    // OD-15: 实参序 = 输入张量(grad_out/q/index/table/rel_idx) → Attr 标量 → 输出张量(grad_q/grad_table)
    EXEC_NPU_CMD(aclnnDotProdWithIdxGrad, grad_out, q, index, table, rel_idx, n, m, h, hdim, l, grad_q, grad_table);
    return std::make_tuple(grad_q, grad_table);
}
