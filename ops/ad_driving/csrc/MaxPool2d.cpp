// Copyright (c) 2026, Huawei Technologies.All rights reserved.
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

/*
 * MaxPool2d 调用层。
 * 迁移说明（ad-driving/max_pool2d -> AscendDrivingTurbo/ops）：
 *   原工程 python 层经 libtorch_adapter.so（torch.ops.max_pool2d.forward）调用，
 *   本仓统一走 aclnn L2 + pybind(_C.so) 链路（PadReplicate 先例），aclnn 符号由
 *   op_build 从 op_host 的 OpDef 自动生成并导出于 libcust_opapi.so。
 * 属性传参顺序（EXEC_NPU_CMD）与 def 声明序一致：x -> kh, kw, sh, sw -> y。
 */
#include <torch/extension.h>
#include <ATen/ATen.h>
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

at::Tensor npu_max_pool2d(const at::Tensor &self, int64_t kernel_size_h, int64_t kernel_size_w,
                          int64_t stride_h, int64_t stride_w)
{
    TORCH_CHECK(self.dim() == 4, "npu_max_pool2d: input must be 4D NCHW, got dim ", self.dim());
    TORCH_CHECK(kernel_size_h > 0 && kernel_size_w > 0, "npu_max_pool2d: kernel_size must be > 0, got (",
                kernel_size_h, ", ", kernel_size_w, ")");
    TORCH_CHECK(stride_h > 0 && stride_w > 0, "npu_max_pool2d: stride must be > 0, got (",
                stride_h, ", ", stride_w, ")");
    TORCH_CHECK(self.scalar_type() == at::kFloat, "npu_max_pool2d: only float32 is supported, got ",
                self.scalar_type());
    TORCH_CHECK(self.size(2) >= kernel_size_h && self.size(3) >= kernel_size_w,
                "npu_max_pool2d: input H/W (", self.size(2), ", ", self.size(3),
                ") smaller than kernel (", kernel_size_h, ", ", kernel_size_w, ")");

    const at::Tensor &self_contiguous = self.contiguous();

    // out = (in - k) / stride + 1（padding = 0）
    const int64_t out_h = (self_contiguous.size(2) - kernel_size_h) / stride_h + 1;
    const int64_t out_w = (self_contiguous.size(3) - kernel_size_w) / stride_w + 1;
    at::Tensor out = at::empty({self_contiguous.size(0), self_contiguous.size(1), out_h, out_w},
                               self_contiguous.options());

    EXEC_NPU_CMD(aclnnMaxPool2d, self_contiguous,
                 kernel_size_h, kernel_size_w, stride_h, stride_w, out);
    return out;
}
