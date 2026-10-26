// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// attention_step1_v2 ATen 桥接（对照 AttentionStep2.cpp 同家族先例 + FPS.cpp 实参序注释先例）。
// 报错契约：hdim∉{16,32} 抛 "d != 16 and d != 32"（源码 throw 语义）、
// n_max>1024 抛断言异常——OpDef GRAPH_FAILED 为双保险非首道。
// 零初始化责任：attn/grad_q kernel 全覆盖直写、桥接侧 zeros 行为对齐参考实现
// （防 kernel 实现遗漏时的静默脏数据）；grad_k 桥接 zeros 必需
// （kernel 仅散写被 index1 引用的行，未被引用 k 行必须保持 0）。
// N_q/M 由桥接内推导（N_q = index0_offsets.size(0)-1；M = index1.size(0)），
// Python API 形态不变（5 输入 1 输出）。
// csrc/CMakeLists.txt 为 file(GLOB) 自动收录——⛔ 本文件新增无需且禁止改 CMake。

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int64_t QK_DIM = 3;      // q/k (N, h, hdim)
constexpr int64_t ATTN_DIM = 2;    // attn/grad_out (M, h)
constexpr int64_t INDEX_DIM = 1;   // index1 (M,) / index0_offsets (N_q+1,)
constexpr int64_t HDIM_16 = 16;
constexpr int64_t HDIM_32 = 32;
constexpr int64_t N_MAX_LIMIT = 1024;
} // namespace

at::Tensor npu_attention_step1_v2(const at::Tensor &q, const at::Tensor &k, const at::Tensor &index1,
    const at::Tensor &index0_offsets, int64_t n_max) {
    TORCH_CHECK_NPU(q);
    TORCH_CHECK_NPU(k);
    TORCH_CHECK_NPU(index1);
    TORCH_CHECK_NPU(index0_offsets);
    TORCH_CHECK(q.dim() == QK_DIM && k.dim() == QK_DIM && index1.dim() == INDEX_DIM &&
            index0_offsets.dim() == INDEX_DIM,
        "attention_step1_v2 expects q (N_q, h, hdim), k (N_k, h, hdim), index1 (M,), index0_offsets (N_q+1,).");
    TORCH_CHECK(q.scalar_type() == at::kFloat && k.scalar_type() == at::kFloat &&
            index1.scalar_type() == at::kInt && index0_offsets.scalar_type() == at::kInt,
        "attention_step1_v2 expects float32 q/k and int32 index1/index0_offsets.");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && index1.is_contiguous() &&
            index0_offsets.is_contiguous(),
        "attention_step1_v2 inputs must be contiguous."); // 参考实现断言同构
    auto hdim = q.size(2);
    // D4：源码 throw "d != 16 and d != 32" 的 ATen 对应物（host Tiling GRAPH_FAILED 为双保险）
    TORCH_CHECK(hdim == HDIM_16 || hdim == HDIM_32, "d != 16 and d != 32");
    // n_max ≤ 1024 上限断言（参考实现 assert 同构）
    TORCH_CHECK(n_max >= 0 && n_max <= N_MAX_LIMIT, "n_max must be <= 1024.");
    auto h = q.size(1);
    auto m = index1.size(0);
    auto n_q = index0_offsets.size(0) - 1; // N_q 语义锚 = len(index0_offsets) - 1
    TORCH_CHECK(q.size(0) == n_q && k.size(0) == n_q,
        "attention_step1_v2 expects q/k dim0 == len(index0_offsets) - 1.");
    TORCH_CHECK(k.size(1) == h && k.size(2) == hdim, "attention_step1_v2 expects k with same h/hdim as q.");
    // attn 全覆盖直写路线下 zeros 非正确性必需，保留对齐参考实现 zeros 行为
    auto attn = at::zeros({m, h}, q.options());
    // 实参序 = 输入张量(q/k/index1/index0_offsets) → Attr 标量(n_max/m) → 输出张量(attn)
    EXEC_NPU_CMD(aclnnAttentionStep1V2, q, k, index1, index0_offsets, n_max, m, attn);
    return attn;
}

std::tuple<at::Tensor, at::Tensor> npu_attention_step1_v2_backward(const at::Tensor &grad_out,
    const at::Tensor &index1, const at::Tensor &index0_offsets, const at::Tensor &q, const at::Tensor &k,
    int64_t n_max) {
    TORCH_CHECK_NPU(grad_out);
    TORCH_CHECK_NPU(index1);
    TORCH_CHECK_NPU(index0_offsets);
    TORCH_CHECK_NPU(q);
    TORCH_CHECK_NPU(k);
    TORCH_CHECK(grad_out.dim() == ATTN_DIM && index1.dim() == INDEX_DIM && index0_offsets.dim() == INDEX_DIM &&
            q.dim() == QK_DIM && k.dim() == QK_DIM,
        "attention_step1_v2_backward expects grad_out (M, h), index1 (M,), index0_offsets (N_q+1,), "
        "q/k (N, h, hdim).");
    TORCH_CHECK(grad_out.scalar_type() == at::kFloat && q.scalar_type() == at::kFloat &&
            k.scalar_type() == at::kFloat && index1.scalar_type() == at::kInt &&
            index0_offsets.scalar_type() == at::kInt,
        "attention_step1_v2_backward expects float32 grad_out/q/k and int32 indices.");
    TORCH_CHECK(grad_out.is_contiguous() && index1.is_contiguous() && index0_offsets.is_contiguous() &&
            q.is_contiguous() && k.is_contiguous(),
        "attention_step1_v2_backward inputs must be contiguous."); // 参考实现断言同构
    auto hdim = q.size(2);
    TORCH_CHECK(hdim == HDIM_16 || hdim == HDIM_32, "d != 16 and d != 32");
    TORCH_CHECK(n_max >= 0 && n_max <= N_MAX_LIMIT, "n_max must be <= 1024.");
    auto h = q.size(1);
    auto m = index1.size(0);
    auto n_q = index0_offsets.size(0) - 1;
    TORCH_CHECK(grad_out.size(0) == m && grad_out.size(1) == h,
        "attention_step1_v2_backward expects grad_out (M, h).");
    TORCH_CHECK(q.size(0) == n_q && k.size(0) == n_q,
        "attention_step1_v2_backward expects q/k dim0 == len(index0_offsets) - 1.");
    TORCH_CHECK(k.size(1) == h && k.size(2) == hdim, "attention_step1_v2_backward expects k with same h/hdim as q.");
    // grad_q kernel 全覆盖直写（zeros 双保险对齐参考实现）；
    // grad_k 桥接 zeros 必需——kernel 仅散写被 index1 引用的行，未被引用 k 行必须保持 0
    auto grad_q = at::zeros(q.sizes(), q.options());
    auto grad_k = at::zeros(k.sizes(), k.options());
    // 实参序 = 输入张量(grad_out/index1/index0_offsets/q/k) → Attr 标量(n_max/m) → 输出张量(grad_q/grad_k)
    EXEC_NPU_CMD(aclnnAttentionStep1V2Grad, grad_out, index1, index0_offsets, q, k, n_max, m, grad_q, grad_k);
    return std::make_tuple(grad_q, grad_k);
}
