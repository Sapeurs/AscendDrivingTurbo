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

// attention_step2_with_rel_pos_value_v2 ATen 桥接（对照同家族先例 AttentionStep1V2.cpp +
// AttentionStep2.cpp；缩写命名对照 FPS.cpp/BEVPool.cpp 先例）。
// 报错契约（design D4 双道报错之首道）：hdim∉{16,32} 抛 "d != 16 and d != 32"
// （源码 throw 语义对齐 relative_pos_encoding_cuda_kernel_v2.cu L504/L525）；
// op_host Tiling GRAPH_FAILED 为双保险非首道。
// 零初始化责任（D5 裁决）：output/grad_attn/grad_v/grad_table 桥接侧 at::zeros ×4
// （grad_v/grad_table 原子散射累加语义必需；output/grad_attn 全覆盖直写语义冗余但保留
// ——与参考实现 zero_() 逐点同构 + 覆盖不变式依赖 CSR 良构的可诊断性考量）。
// M/h/N/hdim/L 全部由桥接内从张量形状推导（Python API 形态不变，7 输入 1 输出）。
// csrc/CMakeLists.txt 为 file(GLOB) 自动收录——⛔ 本文件新增无需且禁止改 CMake。

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

namespace {
constexpr int64_t ATTN_DIM = 2;    // attn (M, h)
constexpr int64_t V_DIM = 3;       // v (N, h, hdim)
constexpr int64_t INDEX_DIM = 1;   // index0_offsets (N+1,) / index1 (M,)
constexpr int64_t TABLE_DIM = 4;   // table (L, h, hdim, 3)
constexpr int64_t REL_IDX_DIM = 2; // rel_idx (M, 3)
constexpr int64_t HDIM_16 = 16;
constexpr int64_t HDIM_32 = 32;
} // namespace

at::Tensor npu_attention_step2_with_rel_pos_value_v2(const at::Tensor &attn, const at::Tensor &v,
    const at::Tensor &index0_offsets, const at::Tensor &index1, const at::Tensor &table, const at::Tensor &rel_idx,
    int64_t n_max) {
    TORCH_CHECK_NPU(attn);
    TORCH_CHECK_NPU(v);
    TORCH_CHECK_NPU(index0_offsets);
    TORCH_CHECK_NPU(index1);
    TORCH_CHECK_NPU(table);
    TORCH_CHECK_NPU(rel_idx);
    TORCH_CHECK(attn.dim() == ATTN_DIM && v.dim() == V_DIM && index0_offsets.dim() == INDEX_DIM &&
            index1.dim() == INDEX_DIM && table.dim() == TABLE_DIM && rel_idx.dim() == REL_IDX_DIM,
        "attention_step2_with_rel_pos_value_v2 expects attn (M, h), v (N, h, hdim), index0_offsets (N+1,), "
        "index1 (M,), table (L, h, hdim, 3), rel_idx (M, 3).");
    TORCH_CHECK(attn.scalar_type() == at::kFloat && v.scalar_type() == at::kFloat &&
            table.scalar_type() == at::kFloat && index0_offsets.scalar_type() == at::kInt &&
            index1.scalar_type() == at::kInt && rel_idx.scalar_type() == at::kInt,
        "attention_step2_with_rel_pos_value_v2 expects float32 attn/v/table and int32 index0_offsets/index1/rel_idx.");
    TORCH_CHECK(attn.is_contiguous() && v.is_contiguous() && index0_offsets.is_contiguous() &&
            index1.is_contiguous() && table.is_contiguous() && rel_idx.is_contiguous(),
        "attention_step2_with_rel_pos_value_v2 inputs must be contiguous."); // 参考实现断言同构
    auto hdim = v.size(2);
    // D4：源码 throw "d != 16 and d != 32" 的 ATen 对应物（主报错道；host Tiling GRAPH_FAILED 为双保险）
    TORCH_CHECK(hdim == HDIM_16 || hdim == HDIM_32, "d != 16 and d != 32");
    TORCH_CHECK(n_max >= 0, "n_max must be >= 0.");
    auto m = attn.size(0);
    auto h = attn.size(1);
    auto n = v.size(0);
    TORCH_CHECK(v.size(1) == h, "attention_step2_with_rel_pos_value_v2 expects v with same h as attn.");
    TORCH_CHECK(index0_offsets.size(0) == n + 1,
        "attention_step2_with_rel_pos_value_v2 expects index0_offsets dim0 == N+1.");
    TORCH_CHECK(index1.size(0) == m && rel_idx.size(0) == m,
        "attention_step2_with_rel_pos_value_v2 expects index1/rel_idx dim0 == M.");
    // output 全覆盖直写路线下 zeros 语义冗余但保留（参考实现 zero_() 逐点同构 +
    // 覆盖不变式依赖 CSR 良构的可诊断性考量，design D5 表）
    auto output = at::zeros(v.sizes(), v.options());
    // 实参序 = 输入张量(attn/v/index0_offsets/index1/table/rel_idx) → Attr 标量(n_max) → 输出张量(output)
    //（≠ OpDef 声明序 Input→Output→Attr；EXEC_NPU_CMD dlsym 直调错位无编译期报错）
    EXEC_NPU_CMD(aclnnAttentionStep2WithRelPosValueV2, attn, v, index0_offsets, index1, table, rel_idx, n_max, output);
    return output;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_attention_step2_with_rel_pos_value_v2_backward(
    const at::Tensor &grad_output, const at::Tensor &attn, const at::Tensor &v, const at::Tensor &index0_offsets,
    const at::Tensor &index1, const at::Tensor &table, const at::Tensor &rel_idx, int64_t n_max) {
    TORCH_CHECK_NPU(grad_output);
    TORCH_CHECK_NPU(attn);
    TORCH_CHECK_NPU(v);
    TORCH_CHECK_NPU(index0_offsets);
    TORCH_CHECK_NPU(index1);
    TORCH_CHECK_NPU(table);
    TORCH_CHECK_NPU(rel_idx);
    TORCH_CHECK(grad_output.dim() == V_DIM && attn.dim() == ATTN_DIM && v.dim() == V_DIM &&
            index0_offsets.dim() == INDEX_DIM && index1.dim() == INDEX_DIM && table.dim() == TABLE_DIM &&
            rel_idx.dim() == REL_IDX_DIM,
        "attention_step2_with_rel_pos_value_v2_backward expects grad_output/v (N, h, hdim), attn (M, h), "
        "index0_offsets (N+1,), index1 (M,), table (L, h, hdim, 3), rel_idx (M, 3).");
    TORCH_CHECK(grad_output.scalar_type() == at::kFloat && attn.scalar_type() == at::kFloat &&
            v.scalar_type() == at::kFloat && table.scalar_type() == at::kFloat &&
            index0_offsets.scalar_type() == at::kInt && index1.scalar_type() == at::kInt &&
            rel_idx.scalar_type() == at::kInt,
        "attention_step2_with_rel_pos_value_v2_backward expects float32 grad_output/attn/v/table and int32 "
        "index0_offsets/index1/rel_idx.");
    TORCH_CHECK(grad_output.is_contiguous() && attn.is_contiguous() && v.is_contiguous() &&
            index0_offsets.is_contiguous() && index1.is_contiguous() && table.is_contiguous() &&
            rel_idx.is_contiguous(),
        "attention_step2_with_rel_pos_value_v2_backward inputs must be contiguous."); // 参考实现断言同构
    auto hdim = v.size(2);
    TORCH_CHECK(hdim == HDIM_16 || hdim == HDIM_32, "d != 16 and d != 32");
    TORCH_CHECK(n_max >= 0, "n_max must be >= 0.");
    auto m = attn.size(0);
    auto h = attn.size(1);
    auto n = v.size(0);
    TORCH_CHECK(grad_output.size(0) == n && grad_output.size(1) == h && grad_output.size(2) == hdim,
        "attention_step2_with_rel_pos_value_v2_backward expects grad_output (N, h, hdim).");
    TORCH_CHECK(v.size(1) == h, "attention_step2_with_rel_pos_value_v2_backward expects v with same h as attn.");
    TORCH_CHECK(index0_offsets.size(0) == n + 1,
        "attention_step2_with_rel_pos_value_v2_backward expects index0_offsets dim0 == N+1.");
    TORCH_CHECK(index1.size(0) == m && rel_idx.size(0) == m,
        "attention_step2_with_rel_pos_value_v2_backward expects index1/rel_idx dim0 == M.");
    // D5：grad_attn 直写（每 (m,h) 唯一写者）zeros 冗余但保留；grad_v/grad_table 原子散射累加 zeros 必需
    //（未被 index1/rel_idx 引用的行必须保持 0，参考实现同构）
    auto grad_attn = at::zeros(attn.sizes(), attn.options());
    auto grad_v = at::zeros(v.sizes(), v.options());
    auto grad_table = at::zeros(table.sizes(), table.options());
    // 实参序 = 输入张量(grad_output/attn/v/index0_offsets/index1/table/rel_idx) → Attr 标量(n_max)
    // → 输出张量(grad_attn/grad_v/grad_table)
    EXEC_NPU_CMD(aclnnAttentionStep2WithRelPosValueV2Grad, grad_output, attn, v, index0_offsets, index1, table,
        rel_idx, n_max, grad_attn, grad_v, grad_table);
    return std::make_tuple(grad_attn, grad_v, grad_table);
}
