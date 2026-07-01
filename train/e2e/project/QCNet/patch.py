# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
import os
from types import ModuleType
from typing import Dict

import torch
import torch_npu

import mx_driving
from mx_driving.patcher import PatcherBuilder, Patch


def lightning_fabric_distributed(module: ModuleType, options: Dict):
    def _sync_ddp(result, group=None, reduce_op=None):
        from torch.distributed import ReduceOp
        divide_by_world_size = False
        group = torch.distributed.group.WORLD if group is None else group
        op = ReduceOp.SUM
        torch.distributed.barrier(group=group)
        torch.distributed.all_reduce(result, op=op, group=group, async_op=False)
        world_size = torch.distributed.get_world_size(group)
        if not divide_by_world_size:
            return result
        if not torch.is_floating_point(result):
            return result.copy_(result / world_size)
        return result.div_(world_size)

    module._sync_ddp = _sync_ddp


def lightning_fabric_cuda(module: ModuleType, options: Dict):
    from functools import lru_cache
    from lightning_fabric.utilities.rank_zero import rank_zero_info

    @lru_cache(1)
    def _check_cuda_matmul_precision(device: torch.device) -> None:
        if torch.get_float32_matmul_precision() == "highest":
            rank_zero_info(
                f"You are using a CUDA device ({torch.cuda.get_device_name(device)!r}) that has Tensor Cores. To properly"
                " utilize them, you should set `torch.set_float32_matmul_precision('medium' | 'high')` which will trade-off"
                " precision for performance. For more details, read https://pytorch.org/docs/stable/generated/"
                "torch.set_float32_matmul_precision.html#torch.set_float32_matmul_precision"
            )

    module._check_cuda_matmul_precision = _check_cuda_matmul_precision


def pytorch_lightning_cuda(module: ModuleType, options: Dict):
    CUDAAccelerator = module.CUDAAccelerator

    def setup_device(self, device: torch.device) -> None:
        torch.cuda.set_device(device)

    @staticmethod
    def get_parallel_devices(devices):
        return [torch.device("npu", i) for i in devices]

    CUDAAccelerator.setup_device = setup_device
    CUDAAccelerator.get_parallel_devices = get_parallel_devices


def _make_scatter_fn():
    import torch_geometric.typing
    from torch_geometric.typing import torch_scatter

    def scatter(src, index, dim=0, dim_size=None, reduce='sum'):
        if src.numel() == 0 or index.numel() == 0:
            cpu_scatter = torch_scatter.scatter(src.cpu(), index.cpu(), dim, dim_size=dim_size,
                                                reduce=reduce)
            return cpu_scatter.to(src.device)
        if not torch_geometric.typing.WITH_TORCH_SCATTER:
            raise ImportError("'scatter' requires the 'torch-scatter' package")
        if reduce == 'sum' or reduce == 'add':
            return mx_driving.scatter_add(src.float(), index.to(torch.int32), None, dim, dim_size)
        elif reduce == 'mean':
            return mx_driving.scatter_mean(src.float(), index.to(torch.int32), None, dim, dim_size)
        elif reduce == 'max':
            return mx_driving.scatter_max(src.float(), index.to(torch.int32), None)[0]
        else:
            raise ImportError("not supported type")

    return scatter


def _make_softmax_fn():
    from torch_geometric.utils import segment

    def softmax(src, index=None, ptr=None, num_nodes=None, dim=0):
        if ptr is not None:
            dim = dim + src.dim() if dim < 0 else dim
            size = ([1] * dim) + [-1]
            count = ptr[1:] - ptr[:-1]
            ptr = ptr.view(size)
            src_max = segment(src.detach(), ptr, reduce='max')
            src_max = src_max.repeat_interleave(count, dim=dim)
            out = (src - src_max).exp()
            out_sum = segment(out, ptr, reduce='sum') + 1e-16
            out_sum = out_sum.repeat_interleave(count, dim=dim)
            return out / out_sum
        elif index is not None:
            if src.numel() == 0:
                return src
            return mx_driving.graph_softmax(src, index)
        else:
            raise NotImplementedError

    return softmax


def torch_geometric_scatter(module: ModuleType, options: Dict):
    import torch_geometric.utils
    import torch_geometric.utils.softmax as softmax_module

    new_scatter = _make_scatter_fn()
    module.scatter = new_scatter
    torch_geometric.utils.scatter = new_scatter
    softmax_module.scatter = new_scatter


def torch_geometric_softmax(module: ModuleType, options: Dict):
    import torch_geometric.utils

    new_softmax = _make_softmax_fn()
    module.softmax = new_softmax
    torch_geometric.utils.softmax = new_softmax


def generate_patcher_builder():
    patcher_builder = (
        PatcherBuilder()
        .add_module_patch("lightning_fabric.utilities.distributed", Patch(lightning_fabric_distributed))
        .add_module_patch("lightning_fabric.accelerators.cuda", Patch(lightning_fabric_cuda))
        .add_module_patch("pytorch_lightning.accelerators.cuda", Patch(pytorch_lightning_cuda))
        .add_module_patch("torch_geometric.utils.scatter", Patch(torch_geometric_scatter))
        .add_module_patch("torch_geometric.utils.softmax", Patch(torch_geometric_softmax))
    )
    if os.environ.get("QCNET_PERFORMANCE_FLAG"):
        patcher_builder.brake_at(500)
    return patcher_builder
