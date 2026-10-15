# Copyright (c) 2026 Huawei Technologies Co., Ltd. All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import ad_driving._C

def bincount(input, weights=None, minlength=0):
    # 1. 动态确定输出的实际长度（兼容原生 PyTorch 的边界逻辑）
    max_id = input.max().item() if input.numel() > 0 else -1
    actual_length = max(max_id + 1, minlength)

    if actual_length == 0:
        # 边界处理：如果输入为空且 minlength 为 0，直接返回空张量
        out_dtype = torch.float32 if weights is not None else torch.long
        return torch.empty(0, dtype=out_dtype, device=input.device)

    # 2. 准备数据源载体 (src) 和 输出精度 (dtype)
    if weights is not None:
        # 确保 weights 的形状与 input 完全一致
        if weights.shape != input.shape:
            raise ValueError("weights 必须与 input 具有相同的形状")
        # 强制转换为 float32，因为底层 mx_driving 的 scatter_add 通常对 float32 硬件支持最完美
        src_tensor = weights.to(torch.float32)
        out_dtype = weights.dtype  # 记录原始权重精度，用于最后还原
    else:
        # 构造计数基本单位 1 并 expand 铺满整个输入长度
        src_one = torch.tensor([1.0], dtype=torch.float32, device=input.device)
        src_tensor = src_one.expand(input.size())
        out_dtype = torch.long      # 标准计数最终应返回整型

    # 3. 显式创建输出张量载体（初始化为全 0 浮点矩阵）
    out_tensor = torch.zeros(actual_length, dtype=torch.float32, device=input.device)
    
    # 4. 调用 ad_driving 硬化算子进行高性能原子累加
    out_counts = ad_driving._C.npu_scatter_add(src_tensor.float(), input.int(), out_tensor, 0, actual_length)
    
    # 5. 类型安全转换并返回
    return out_counts.to(out_dtype)