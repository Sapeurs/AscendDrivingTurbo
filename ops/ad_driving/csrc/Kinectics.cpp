// Copyright (c) 2026 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file in compliance with the License.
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

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
npu_kinectics(const at::Tensor& x, const at::Tensor& y, const at::Tensor& theta,
              const at::Tensor& v_r, const at::Tensor& a_steer,
              const at::Tensor& a_accl, const at::Tensor& dt,
              double eps, double l_whl, double spd_min, double spd_max)
{
    TORCH_CHECK_NPU(x);
    TORCH_CHECK_NPU(y);
    TORCH_CHECK_NPU(theta);
    TORCH_CHECK_NPU(v_r);
    TORCH_CHECK_NPU(a_steer);
    TORCH_CHECK_NPU(a_accl);
    TORCH_CHECK_NPU(dt);

    // Broadcast all inputs to a common shape in C++ (avoids Python→C++ round-trip).
    // Uses at::broadcast_tensors for PyTorch-native broadcast semantics.
    auto broadcasted = at::broadcast_tensors({x, y, theta, v_r, a_steer, a_accl, dt});
    auto x_c       = broadcasted[0].contiguous();
    auto y_c       = broadcasted[1].contiguous();
    auto theta_c   = broadcasted[2].contiguous();
    auto v_r_c     = broadcasted[3].contiguous();
    auto a_steer_c = broadcasted[4].contiguous();
    auto a_accl_c  = broadcasted[5].contiguous();
    auto dt_c      = broadcasted[6].contiguous();

    // Allocate outputs with 32-byte aligned padding.
    // The kernel's MTE write instruction requires 32-byte aligned blockLen;
    // for small tensors (e.g. 3 elements = 12 bytes) the aligned write
    // would overflow a tightly-allocated buffer, so we pad to 8 elements.
    auto numElements = x_c.numel();
    auto paddedElements = (numElements + 7) / 8 * 8;
    auto opts = x_c.options();
    auto x_new = at::empty({paddedElements}, opts);
    auto y_new = at::empty({paddedElements}, opts);
    auto theta_new = at::empty({paddedElements}, opts);
    auto v_new = at::empty({paddedElements}, opts);

    EXEC_NPU_CMD(aclnnKinectics, x_c, y_c, theta_c, v_r_c, a_steer_c, a_accl_c, dt_c,
                 eps, l_whl, spd_min, spd_max,
                 x_new, y_new, theta_new, v_new);

    // Narrow to original element count and reshape to broadcast shape.
    x_new = x_new.narrow(0, 0, numElements).view(x_c.sizes());
    y_new = y_new.narrow(0, 0, numElements).view(y_c.sizes());
    theta_new = theta_new.narrow(0, 0, numElements).view(theta_c.sizes());
    v_new = v_new.narrow(0, 0, numElements).view(v_r_c.sizes());
    return std::make_tuple(x_new, y_new, theta_new, v_new);
}
