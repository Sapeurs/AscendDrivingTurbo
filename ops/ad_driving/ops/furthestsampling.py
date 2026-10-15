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
"""FurthestSampling NPU 接口：对齐 Pointcept pointops2 命名（v2 入口）。

语义锚（一份实现 + 双命名绑定, 真源 workflow/FPS算子对比与迁移建议.md §三/§4.1）:
  - pointops2 FurthestSampling 类:        libs/pointops2/functions/pointops.py L16-L34
  - pointops2 模块级别名:                 同文件 L34 (furthestsampling = FurthestSampling.apply)
  - 调用方 Divide2Patch:                  同文件 L1004-L1021 (L1015 函数式调用 furthestsampling)
  - v1/v2 为同一算子（CUDA kernel 逐行相同, 仅命名差异）→ 复用共享核心 FarthestPointSampling,
    不新建 NPU 实现、不重复分发逻辑。
覆盖声明: 本模块与 farthest_point_sampling 共同覆盖 pointops(v1) farthest_point_sampling 与
pointops2(v2) furthestsampling / FurthestSampling / Divide2Patch 的全部上游调用约定。

签名: xyz (n, 3) float32, offset (b) int32, new_offset (b) int32 -> idx (m) int32, m = new_offset[-1]
tmp (n,) float32 全局索引工作区在算子实现内部分配（内部化, 不暴露为参数）。
"""

from .farthest_point_sampling import FarthestPointSampling

# 同一实现的类别名（保持 .apply 类式调用形态可用, 见 pointops2 两种调用形态）
FurthestSampling = FarthestPointSampling

# 与 pointops2 functions/pointops.py L34 逐字一致: 函数式调用形态
furthestsampling = FurthestSampling.apply
