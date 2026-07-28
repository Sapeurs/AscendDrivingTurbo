"""
    multi_apply常用于深度学习中批量处理数据
    它接收一个目标函数 func，以及多组参数（*args 里的每一个可迭代对象代表一个维度的参数）。通过 map 将函数应用到这些参数组合上，最后通过 zip(*...) 进行转置。
    举个例子：如果 func 返回 (a, b)，且传入了 3 组参数，最终结果会被整理成 ([a1, a2, a3], [b1, b2, b3]) 的形式。
"""

import torch
from functools import partial
from concurrent.futures import ThreadPoolExecutor

# 原始版本
"""
    核心特点：
    ● 基于 Python 内置 map 实现，串行执行，无并行加速能力；
    ● 仅完成 “批量调用函数 + 结果结构化” 的基础功能；
"""
def multi_apply(func, *args, **kwargs):
    # 绑定关键字参数到目标函数，生成偏函数
    pfunc = partial(func, **kwargs) if kwargs else func
    # 批量执行函数（map 为串行执行）
    map_results = map(pfunc, *args)
    # 转置结果并转换为列表
    return tuple(map(list, zip(*map_results)))


# 线程池 + NPU 流并行版本
"""
    核心升级：
    1. 多线程 + 多流并行：
    ● 引入 ThreadPoolExecutor 实现 CPU 侧多线程分发任务，结合硬件流（CUDA/NPU）实现 “CPU 线程并行 + GPU/NPU 异步执行” 的双层并行；
    ● 线程数与批次大小一致，最大化利用硬件并行处理能力。
    2. 模块化设计：
    ● 抽离 single_apply_with_stream 函数，单独处理 “流绑定 + 单样本执行” 逻辑，降低代码耦合度，提升可维护性。
"""
# --- 1. 核心执行单元：单样本执行函数 ---
def single_apply_with_stream(func, stream, device_id, *args, **kwargs):
    """单样本执行函数，绑定指定的计算流与设备"""
    # 强制对齐设备上下文，防止线程复用时设备漂移
    torch.npu.set_device(device_id)
    
    # 使用 NPU 专属的 stream 上下文管理器
    with torch.npu.stream(stream):
        result = func(*args, **kwargs)
    return result

# --- 2. 线程池初始化器 ---
def _npu_device_initializer(device_id):
    """线程池工作线程初始化，确保每个线程启动时绑定正确的 NPU 设备"""
    torch.npu.set_device(device_id)

# --- 3. 批量并行执行主函数 ---
def multi_apply_npu(func, *args, max_workers=None, **kwargs):
    """
    基于线程池 + NPU 多流的批量并行执行函数
    :param func: 目标执行函数
    :param args: 位置参数（每个参数的第一个维度必须是 batch_size）
    :param max_workers: 线程池最大工作线程数，默认与 batch_size 一致
    :param kwargs: 关键字参数
    """
    device = torch.npu.current_device()
    batch_size = len(args[0])
    
    # 动态确定线程数（默认与批次大小一致，最大化并行度）
    max_workers = max_workers or batch_size
    
    # 动态创建计算流（避免硬编码 max_batchs 导致越界或资源浪费）
    streams = [torch.npu.Stream(device=device) for _ in range(batch_size)]
    
    # 绑定关键字参数生成偏函数
    pfunc = partial(func, **kwargs) if kwargs else func

    # 封装执行逻辑：将流、设备ID和参数打包传入
    def wrapped_func(stream_and_args):
        stream, *func_args = stream_and_args
        return single_apply_with_stream(pfunc, stream, device, *func_args)

    # 实例化线程池（按需创建，用完即毁，避免全局状态污染）
    with ThreadPoolExecutor(
        max_workers=max_workers,
        initializer=_npu_device_initializer,
        initargs=(device,)
    ) as executor:
        # 线程池并行执行：zip(streams, *args) 生成 (流, 样本1参数1, 样本1参数2...) 的元组
        map_results = executor.map(wrapped_func, zip(streams, *args))
        
        # 结果收集（executor.map 会阻塞直到所有任务完成，但为了 NPU 异步执行彻底落盘，需显式同步）
        results = list(map_results)

    # NPU 全局同步，确保所有流上的异步计算全部完成
    torch.npu.synchronize()

    # 转置结果并结构化
    return tuple(map(list, zip(*results)))