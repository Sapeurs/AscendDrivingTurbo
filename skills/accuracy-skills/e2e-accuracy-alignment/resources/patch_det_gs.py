"""DET_GRID_SAMPLE — 消除 GPU grid_sampler 非确定反向

patch torch.nn.functional.grid_sample: CUDA 输入时 input/grid .cpu() 调原函数再 .to(dev)。
env DET_GRID_SAMPLE=1 开启，默认关。
"""

import os
import torch
import torch.nn.functional as F

_ORIG_GRID_SAMPLE = F.grid_sample

def _cpu_offload_grid_sample(input, grid, *args, **kwargs):
    if input.is_cuda:
        out = _ORIG_GRID_SAMPLE(input.cpu(), grid.cpu(), *args, **kwargs)
        return out.to(input.device)
    return _ORIG_GRID_SAMPLE(input, grid, *args, **kwargs)

def install():
    if os.environ.get("DET_GRID_SAMPLE") == "1":
        F.grid_sample = _cpu_offload_grid_sample
        print("[DET_GRID_SAMPLE] installed (CPU offload for CUDA grid_sample)")

def uninstall():
    global F
    F.grid_sample = _ORIG_GRID_SAMPLE
    print("[DET_GRID_SAMPLE] uninstalled")

if __name__ == "__main__":
    # 自测
    install()
    x = torch.randn(1, 1, 4, 4)
    g = torch.randn(1, 1, 4, 4, 2)
    out = F.grid_sample(x, g, mode='bilinear', padding_mode='zeros')
    print(f"output shape: {out.shape}, ok")
