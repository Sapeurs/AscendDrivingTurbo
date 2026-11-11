# Copyright (c) 2026, Huawei Technologies.
#
# Licensed under the BSD 3-Clause License;
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# max_pool2d 算子 Python 接口（迁移自 ad-driving/max_pool2d 单算子工程）。
# 原工程经 libtorch_adapter.so（torch.ops.max_pool2d.forward）调用，
# 本仓统一走 ad_driving._C pybind 链路（aclnn L2 自动生成符号）。

from typing import Tuple

import torch
import torch.nn.functional as F
from torch.autograd import Function

from ad_driving import _C

# 白名单：仅 (7,7,1,1)（上游 labelling 局部极值场景）放行自定义算子。
# 其余配置 kernel 已支持（泛化 kh/kw/sh/sw），但未做同等级的精度/性能验证，先回退 torch。
_RELEASED_CONFIGS = {(7, 7, 1, 1)}

# 白名单外的 (sh, sw) 大步长走 strided 稀疏通路，其 UB 开销 = outW*8 元素/行，
# 这里同步收口一个与 tiling 校验一致的上限，保证回退发生在 python 层而非 C 层报错。
_MAX_STRIDED_OUT_W = 4095


def _use_custom(kh: int, kw: int, sh: int, sw: int) -> bool:
    """(kh,kw,sh,sw) 是否放行自定义算子。"""
    return (kh, kw, sh, sw) in _RELEASED_CONFIGS


class MaxPool2dFunction(Function):
    """max_pool2d 的 autograd 包装（推理场景：不注册 backward）。"""

    @staticmethod
    def forward(ctx, x: torch.Tensor, kh: int, kw: int, sh: int, sw: int) -> torch.Tensor:
        return _C.npu_max_pool2d(x, kh, kw, sh, sw)


def npu_max_pool2d(x: torch.Tensor, kernel_size_h: int = 7,
                   kernel_size_w: int = None, stride_h: int = 1, stride_w: int = 1) -> torch.Tensor:
    """kh x kw 滑窗 max，pooling 步长 (stride_h, stride_w)，padding=0。

    输入 x 应为已经 pad 好的张量，输出 H/W 各为 (H-kh)/sh+1 / (W-kw)/sw+1。
    kernel_size_w 缺省时取 kernel_size_h（正方形窗口）。

    分流规则（见 `_use_custom`）：
      - (kh,kw,sh,sw) == (7,7,1,1)：走自定义 NPU 算子，性能最优
      - 其他任何配置：回退 torch `F.max_pool2d`（padding=0），结果等价但无算子加速
    """
    if kernel_size_w is None:
        kernel_size_w = kernel_size_h
    kh, kw = int(kernel_size_h), int(kernel_size_w)
    sh, sw = int(stride_h), int(stride_w)
    if x.dtype != torch.float32:
        raise TypeError(f"npu_max_pool2d 仅支持 float32，收到 {x.dtype}")
    if x.dim() != 4:
        raise ValueError(f"npu_max_pool2d 仅支持 4D NCHW，收到 {x.dim()}D")

    if not _use_custom(kh, kw, sh, sw):
        # 未放行的配置：回退 torch 原生实现，语义完全一致（padding=0）
        return F.max_pool2d(x, kernel_size=(kh, kw), stride=(sh, sw), padding=0)

    return MaxPool2dFunction.apply(x, kh, kw, sh, sw)


def npu_lmax(lab: torch.Tensor, kernel_size: int = 7, pad: int = None) -> torch.Tensor:
    """端到端局部最大值：replicate-pad 后 kh x kw 滑窗 max（stride=1），输出与输入同 H/W。

    pad 缺省为 kernel_size // 2（配合 stride=1 保证输出尺寸不变）。

    只有 kernel_size=7（默认）才真正走自定义算子；其余窗口大小会按 `_use_custom`
    的规则回退到 torch `F.max_pool2d`，结果一致但没有算子加速。
    """
    if lab.dim() != 4:
        raise ValueError(f"npu_lmax 仅支持 4D NCHW，收到 {lab.dim()}D")
    if pad is None:
        pad = kernel_size // 2
    padded = F.pad(lab, (pad, pad, pad, pad), mode="replicate")
    return npu_max_pool2d(padded, kernel_size, kernel_size)


def npu_lmin(lab: torch.Tensor, kernel_size: int = 7, pad: int = None) -> torch.Tensor:
    """端到端局部最小值：min_pool2d(x) = -max_pool2d(-x)，复用同一 max kernel。"""
    return -npu_lmax(-lab, kernel_size=kernel_size, pad=pad)


def npu_local_max_min(lab: torch.Tensor, kernel_size: int = 7, pad: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """一次返回 (lmax, lmin)，对齐上游 local_max_min 接口。"""
    return npu_lmax(lab, kernel_size, pad), npu_lmin(lab, kernel_size, pad)
