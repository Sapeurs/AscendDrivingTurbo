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

// attention_step2 ATen 桥接（对照 BEVPool.cpp 命名/形态先例 + FPS.cpp 实参序注释先例）。
// 零初始化责任在桥接侧 at::zeros（design D5.1 裁决 A，bev_pool_v3 先例同构）；
// csrc/CMakeLists.txt 为 file(GLOB) 自动收录——⛔ 本文件新增无需且禁止改 CMake。

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int64_t ATTN_DIM = 2;          // attn (M, h)
constexpr int64_t V_DIM = 3;             // v (N_v, h, hdim)
constexpr int64_t INDEX_DIM = 1;         // index0/index1 (M,)
} // namespace

at::Tensor npu_attention_step2(const at::Tensor &attn, const at::Tensor &v, const at::Tensor &index0,
    const at::Tensor &index1, int64_t n_q, int64_t m, int64_t h, int64_t c) {
    TORCH_CHECK_NPU(attn);
    TORCH_CHECK_NPU(v);
    TORCH_CHECK_NPU(index0);
    TORCH_CHECK_NPU(index1);
    TORCH_CHECK(attn.dim() == ATTN_DIM && v.dim() == V_DIM && index0.dim() == INDEX_DIM && index1.dim() == INDEX_DIM,
        "attention_step2 expects attn (M, h), v (N, h, C/h), index0 (M,), index1 (M,).");
    TORCH_CHECK(attn.scalar_type() == at::kFloat && v.scalar_type() == at::kFloat &&
            index0.scalar_type() == at::kInt && index1.scalar_type() == at::kInt,
        "attention_step2 expects float32 attn/v and int32 index0/index1.");
    TORCH_CHECK(attn.is_contiguous() && v.is_contiguous() && index0.is_contiguous() && index1.is_contiguous(),
        "attention_step2 inputs must be contiguous."); // 参考实现断言同构
    TORCH_CHECK(c % h == 0, "c must be divisible by h (C = h * hdim).");
    auto hdim = c / h;
    // D5.1：零初始化在桥接侧（kernel 纯散射累加；N_q 语义 = 输出行数 = max(index0)+1，Python 层传入）
    auto output = at::zeros({n_q, h, hdim}, v.options());
    // 实参序 = 输入张量(attn/v/index0/index1) → Attr 标量(n_q/m/h/c) → 输出张量(output)
    EXEC_NPU_CMD(aclnnAttentionStep2, attn, v, index0, index1, n_q, m, h, c, output);
    return output;
}

std::tuple<at::Tensor, at::Tensor> npu_attention_step2_backward(const at::Tensor &grad_output,
    const at::Tensor &attn, const at::Tensor &v, const at::Tensor &index0, const at::Tensor &index1, int64_t n_q,
    int64_t m, int64_t h, int64_t c) {
    TORCH_CHECK_NPU(grad_output);
    TORCH_CHECK_NPU(attn);
    TORCH_CHECK_NPU(v);
    TORCH_CHECK_NPU(index0);
    TORCH_CHECK_NPU(index1);
    TORCH_CHECK(grad_output.dim() == V_DIM, "grad_output must be (N_q, h, C/h).");
    TORCH_CHECK(grad_output.scalar_type() == at::kFloat && attn.scalar_type() == at::kFloat &&
            v.scalar_type() == at::kFloat && index0.scalar_type() == at::kInt && index1.scalar_type() == at::kInt,
        "attention_step2_backward expects float32 grads/attn/v and int32 indices.");
    TORCH_CHECK(grad_output.is_contiguous() && attn.is_contiguous() && v.is_contiguous() &&
            index0.is_contiguous() && index1.is_contiguous(),
        "attention_step2_backward inputs must be contiguous."); // 参考实现断言同构
    TORCH_CHECK(c % h == 0, "c must be divisible by h (C = h * hdim).");
    auto hdim = c / h;
    // grad_attn 直写路线下 zeros 语义冗余但保留（与参考实现逐点同构 + 回退防御）
    auto grad_attn = at::zeros({m, h}, attn.options());
    auto grad_v = at::zeros({v.size(0), h, hdim}, v.options());
    // 实参序 = 输入张量(grad_output/attn/v/index0/index1) → Attr 标量(n_q/m/h/c) → 输出张量(grad_attn/grad_v)
    EXEC_NPU_CMD(aclnnAttentionStep2Grad, grad_output, attn, v, index0, index1, n_q, m, h, c, grad_attn, grad_v);
    return std::make_tuple(grad_attn, grad_v);
}
