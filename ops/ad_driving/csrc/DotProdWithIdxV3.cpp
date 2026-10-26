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

// dot_prod_with_idx_v3 ATen 桥接（v1 同族先例 DotProdWithIdx.cpp 形态）
// ⛔ EXEC_NPU_CMD 实参序 = 输入张量 → Attr 标量(int64_t) → 输出张量，≠ OpDef 声明序
// 零初始化责任在桥接侧（at::zeros 契约 = 参考实现 zero_() 等价，v1 先例同款）

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int64_t Q_DIM = 3;          // q/k: (N, h, hdim)
constexpr int64_t OFFSETS_DIM = 1;    // index_q_offsets: (N+1,)
constexpr int64_t TABLE_DIM = 4;      // table_q/table_k: (L, h, hdim, 3)
constexpr int64_t REL_IDX_DIM = 2;
constexpr int64_t REL_IDX_INNER = 3;
} // namespace

at::Tensor npu_dot_prod_with_idx_v3(const at::Tensor &q, const at::Tensor &index_q_offsets, int64_t n_max,
    const at::Tensor &k, const at::Tensor &index_k, const at::Tensor &table_q, const at::Tensor &table_k,
    const at::Tensor &rel_idx) {
    TORCH_CHECK_NPU(q);
    TORCH_CHECK_NPU(index_q_offsets);
    TORCH_CHECK_NPU(k);
    TORCH_CHECK_NPU(index_k);
    TORCH_CHECK_NPU(table_q);
    TORCH_CHECK_NPU(table_k);
    TORCH_CHECK_NPU(rel_idx);
    TORCH_CHECK(q.dim() == Q_DIM, "q must be (N, h, hdim) float32 tensor.");
    TORCH_CHECK(k.dim() == Q_DIM, "k must be (N, h, hdim) float32 tensor.");
    TORCH_CHECK(index_q_offsets.dim() == OFFSETS_DIM, "index_q_offsets must be (N+1,) int32 tensor.");
    TORCH_CHECK(index_k.dim() == 1, "index_k must be (M,) int32 tensor.");
    TORCH_CHECK(table_q.dim() == TABLE_DIM && table_q.size(TABLE_DIM - 1) == REL_IDX_INNER,
        "table_q must be (L, h, hdim, 3) float32 tensor.");
    TORCH_CHECK(table_k.dim() == TABLE_DIM && table_k.size(TABLE_DIM - 1) == REL_IDX_INNER,
        "table_k must be (L, h, hdim, 3) float32 tensor.");
    TORCH_CHECK(rel_idx.dim() == REL_IDX_DIM && rel_idx.size(1) == REL_IDX_INNER,
        "rel_idx must be (M, 3) int32 tensor.");
    TORCH_CHECK(q.scalar_type() == at::kFloat && k.scalar_type() == at::kFloat &&
            table_q.scalar_type() == at::kFloat && table_k.scalar_type() == at::kFloat,
        "q/k/table_q/table_k must be float32.");
    TORCH_CHECK(index_q_offsets.scalar_type() == at::kInt && index_k.scalar_type() == at::kInt &&
            rel_idx.scalar_type() == at::kInt,
        "index_q_offsets/index_k/rel_idx must be int32.");
    auto n = q.size(0);
    auto h = q.size(1);
    auto hdim = q.size(2);
    auto m = index_k.size(0);
    auto l = table_q.size(0);
    // 加固校验（对 CUDA 未防御边界的加固，design 边界矩阵 #11/#5）：offsets 长度 N+1 / L 一致
    TORCH_CHECK(index_q_offsets.size(0) == n + 1, "index_q_offsets size(0) must equal q size(0) + 1.");
    TORCH_CHECK(table_k.size(0) == l, "table_k size(0) must equal table_q size(0).");
    TORCH_CHECK(k.size(0) == n && k.size(1) == h && k.size(2) == hdim, "k (N, h, hdim) must match q.");
    TORCH_CHECK(table_q.size(1) == h && table_q.size(2) == hdim, "table_q (h, hdim) must match q.");
    TORCH_CHECK(table_k.size(1) == h && table_k.size(2) == hdim, "table_k (h, hdim) must match q.");
    TORCH_CHECK(rel_idx.size(0) == m, "rel_idx size(0) must equal index_k size(0).");
    // 零初始化责任在桥接侧（D1）
    auto output = at::zeros({m, h}, q.options());
    if (m == 0) {
        return output; // 边界矩阵 #10：全 q 空/M=0 → 桥接 zeros 直接产出，kernel 全核空转路径不必要
    }
    // 实参序 = 输入张量(q/index_q_offsets/k/index_k/table_q/table_k/rel_idx)
    //        → Attr 标量(n/m/h/hdim/l/n_max, int64_t) → 输出张量(output)
    EXEC_NPU_CMD(aclnnDotProdWithIdxV3, q, index_q_offsets, k, index_k, table_q, table_k, rel_idx, n, m, h, hdim, l,
        n_max, output);
    return output;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_dot_prod_with_idx_v3_grad(
    const at::Tensor &grad_out, const at::Tensor &q, const at::Tensor &index_q_offsets, int64_t n_max,
    const at::Tensor &k, const at::Tensor &index_k, const at::Tensor &table_q, const at::Tensor &table_k,
    const at::Tensor &rel_idx) {
    TORCH_CHECK_NPU(grad_out);
    TORCH_CHECK_NPU(q);
    TORCH_CHECK_NPU(index_q_offsets);
    TORCH_CHECK_NPU(k);
    TORCH_CHECK_NPU(index_k);
    TORCH_CHECK_NPU(table_q);
    TORCH_CHECK_NPU(table_k);
    TORCH_CHECK_NPU(rel_idx);
    TORCH_CHECK(grad_out.dim() == Q_DIM - 1, "grad_out must be (M, h) float32 tensor.");
    TORCH_CHECK(q.dim() == Q_DIM, "q must be (N, h, hdim) float32 tensor.");
    TORCH_CHECK(k.dim() == Q_DIM, "k must be (N, h, hdim) float32 tensor.");
    TORCH_CHECK(index_q_offsets.dim() == OFFSETS_DIM, "index_q_offsets must be (N+1,) int32 tensor.");
    TORCH_CHECK(index_k.dim() == 1, "index_k must be (M,) int32 tensor.");
    TORCH_CHECK(table_q.dim() == TABLE_DIM && table_q.size(TABLE_DIM - 1) == REL_IDX_INNER,
        "table_q must be (L, h, hdim, 3) float32 tensor.");
    TORCH_CHECK(table_k.dim() == TABLE_DIM && table_k.size(TABLE_DIM - 1) == REL_IDX_INNER,
        "table_k must be (L, h, hdim, 3) float32 tensor.");
    TORCH_CHECK(rel_idx.dim() == REL_IDX_DIM && rel_idx.size(1) == REL_IDX_INNER,
        "rel_idx must be (M, 3) int32 tensor.");
    TORCH_CHECK(grad_out.scalar_type() == at::kFloat && q.scalar_type() == at::kFloat &&
            k.scalar_type() == at::kFloat && table_q.scalar_type() == at::kFloat &&
            table_k.scalar_type() == at::kFloat,
        "grad_out/q/k/table_q/table_k must be float32.");
    TORCH_CHECK(index_q_offsets.scalar_type() == at::kInt && index_k.scalar_type() == at::kInt &&
            rel_idx.scalar_type() == at::kInt,
        "index_q_offsets/index_k/rel_idx must be int32.");
    auto n = q.size(0);
    auto h = q.size(1);
    auto hdim = q.size(2);
    auto m = index_k.size(0);
    auto l = table_q.size(0);
    TORCH_CHECK(grad_out.size(0) == m && grad_out.size(1) == h, "grad_out (M, h) must match index_k/q.");
    TORCH_CHECK(index_q_offsets.size(0) == n + 1, "index_q_offsets size(0) must equal q size(0) + 1.");
    TORCH_CHECK(table_k.size(0) == l, "table_k size(0) must equal table_q size(0).");
    TORCH_CHECK(k.size(0) == n && k.size(1) == h && k.size(2) == hdim, "k (N, h, hdim) must match q.");
    TORCH_CHECK(table_q.size(1) == h && table_q.size(2) == hdim, "table_q (h, hdim) must match q.");
    TORCH_CHECK(table_k.size(1) == h && table_k.size(2) == hdim, "table_k (h, hdim) must match q.");
    TORCH_CHECK(rel_idx.size(0) == m, "rel_idx size(0) must equal index_k size(0).");
    // 零初始化责任在桥接侧（D1：grad_q 空段行为 0、原子累加项有零基线）
    auto grad_q = at::zeros({n, h, hdim}, q.options());
    auto grad_k = at::zeros({n, h, hdim}, k.options());
    auto grad_table_q = at::zeros({l, h, hdim, REL_IDX_INNER}, table_q.options());
    auto grad_table_k = at::zeros({l, h, hdim, REL_IDX_INNER}, table_k.options());
    if (m == 0 || n == 0) {
        return std::make_tuple(grad_q, grad_k, grad_table_q, grad_table_k); // 边界矩阵 #10
    }
    // 实参序 = 输入张量(grad_out/q/index_q_offsets/k/index_k/table_q/table_k/rel_idx)
    //        → Attr 标量 → 输出张量(grad_q/grad_k/grad_table_q/grad_table_k)
    EXEC_NPU_CMD(aclnnDotProdWithIdxV3Grad, grad_out, q, index_q_offsets, k, index_k, table_q, table_k, rel_idx, n, m,
        h, hdim, l, n_max, grad_q, grad_k, grad_table_q, grad_table_k);
    return std::make_tuple(grad_q, grad_k, grad_table_q, grad_table_k);
}
