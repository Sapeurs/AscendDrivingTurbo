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
constexpr int64_t MIN_K = 1;
constexpr int64_t MAX_K = 128;
constexpr int64_t C_ALIGN = 8;  // c % 8 == 0 契约（OD-34; c%8≠0 由 python 组合层端到端零填充消化, 不落此层）
constexpr int64_t MAX_C = 512;  // UB 预算守卫（kernels 侧 tiling 同款常量, 双层防护之外层）
} // namespace

at::Tensor npu_interpolation_forward(const at::Tensor &feat, const at::Tensor &idx, const at::Tensor &weight) {
    TORCH_CHECK_NPU(feat);
    TORCH_CHECK_NPU(idx);
    TORCH_CHECK_NPU(weight);
    TORCH_CHECK(feat.scalar_type() == at::kFloat, "feat must be float32.");
    TORCH_CHECK(idx.scalar_type() == at::kInt, "idx must be int32 (knn_query output).");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be float32.");
    TORCH_CHECK(feat.dim() == 2 && idx.dim() == 2 && weight.dim() == 2,
        "feat/idx/weight must be 2D (m, c)/(n, k)/(n, k).");
    TORCH_CHECK(idx.sizes() == weight.sizes(), "idx and weight must have the same shape (n, k).");
    auto n = idx.size(0);
    auto k = idx.size(1);
    auto m = feat.size(0);
    auto c = feat.size(1);
    TORCH_CHECK(k >= MIN_K && k <= MAX_K, "k must be in [1, 128].");
    TORCH_CHECK(c % C_ALIGN == 0, "channel c must be divisible by 8 (pad at python layer).");
    TORCH_CHECK(c > 0 && c <= MAX_C, "channel c must be in (0, 512].");
    // 输出预零化（与 CUDA 载体 torch.zeros 同构; kernel 整行全覆盖写, 预零为冗余但保留）
    auto out = at::zeros({n, c}, feat.options());
    // OD-15: 实参序 = 输入张量(feat/idx/weight) → 输出张量(out)（无 Attr, KNNQuery.cpp:45-47 同款注释义务）
    EXEC_NPU_CMD(aclnnInterpolation, feat, idx, weight, out);
    return out;
}

at::Tensor npu_interpolation_backward(const at::Tensor &grad_out, const at::Tensor &idx, const at::Tensor &weight,
    int64_t m) {
    TORCH_CHECK_NPU(grad_out);
    TORCH_CHECK_NPU(idx);
    TORCH_CHECK_NPU(weight);
    TORCH_CHECK(grad_out.scalar_type() == at::kFloat, "grad_out must be float32.");
    TORCH_CHECK(idx.scalar_type() == at::kInt, "idx must be int32 (knn_query output).");
    TORCH_CHECK(weight.scalar_type() == at::kFloat, "weight must be float32.");
    TORCH_CHECK(grad_out.dim() == 2 && idx.dim() == 2 && weight.dim() == 2,
        "grad_out/idx/weight must be 2D (n, c)/(n, k)/(n, k).");
    TORCH_CHECK(idx.sizes() == weight.sizes(), "idx and weight must have the same shape (n, k).");
    TORCH_CHECK(grad_out.size(0) == idx.size(0), "grad_out and idx must agree on n (dim0).");
    auto k = idx.size(1);
    auto c = grad_out.size(1);
    TORCH_CHECK(k >= MIN_K && k <= MAX_K, "k must be in [1, 128].");
    TORCH_CHECK(c % C_ALIGN == 0, "channel c must be divisible by 8 (pad at python layer).");
    TORCH_CHECK(c > 0 && c <= MAX_C, "channel c must be in (0, 512].");
    TORCH_CHECK(m >= 0, "m (grad_input rows) must be >= 0.");
    // GM 预零化（api-atomic §3.2 前置条件「GM 不会自动清零」——kernel 侧 SetAtomicAdd 原子累加
    // 依赖预零底板; 与 CUDA 载体 torch.zeros 同构; m==0 时全 idx 必无效 → 零散射全零输出）
    auto grad_input = at::zeros({m, c}, grad_out.options());
    // OD-15: 实参序 = 输入张量(grad_out/idx/weight) → Attr 标量(m, int64_t 形参) → 输出张量(grad_input)
    //（≠ OpDef 声明序 Input→Output→Attr; EXEC_NPU_CMD 错位无编译期报错, 逐位核对）
    EXEC_NPU_CMD(aclnnInterpolationGrad, grad_out, idx, weight, m, grad_input);
    return grad_input;
}
