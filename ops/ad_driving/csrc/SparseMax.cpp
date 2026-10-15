// Copyright (c) 2026 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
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
    constexpr uint32_t DIM_SIZE = 2;
};
 
at::Tensor npu_sparse_max(const at::Tensor& features,
    const at::Tensor& unique_indices_offset, const at::Tensor& sorted_idx_to_former_indices,
    at::IntArrayRef kernel_size)
{
    TORCH_CHECK_NPU(features);
    TORCH_CHECK_NPU(unique_indices_offset);
    TORCH_CHECK_NPU(sorted_idx_to_former_indices); // actual_num*kernel_size
 
    auto features_size = features.sizes();  // actual_num, c_in
    auto indices_size = unique_indices_offset.sizes(); // new_actrual_num + 1
    TORCH_CHECK(indices_size[0] > 1,
        "indices_size zeros dim must be greater than 1 expected but got indices_size[0] value: ", indices_size[0]);
 
    c10::SmallVector<int64_t, DIM_SIZE> out_size = {indices_size[0] -1 , features_size[1]}; // new_actrual_num, c_in
    at::Tensor sparse_value = at::zeros(out_size, features.options()).contiguous();
 
    EXEC_NPU_CMD_SYNC(aclnnSparseMax, features,unique_indices_offset, sorted_idx_to_former_indices, kernel_size,
        sparse_value);
    return sparse_value;
}