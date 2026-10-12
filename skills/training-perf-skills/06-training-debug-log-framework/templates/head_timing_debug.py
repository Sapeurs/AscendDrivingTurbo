"""
模板：Head 级别计时 DEBUG 日志注入（register_forward_hook 方式）
================================================================
注入目标: 模型 forward 方法中的各 head 模块
注入方式: register_forward_hook（PyTorch 原生 hook 机制，完全非侵入）
日志标签: [HEAD HOOK] [HEAD TIMING]

使用方式:
  1. 通过 inject_debug_hooks.py 统一注入（推荐）:
     import inject_debug_hooks
     inject_debug_hooks.inject_all(level="L3", model=model)

  2. 延迟注入（模型构建后）:
     from inject_debug_hooks import inject_head_hooks
     timings, hooks = inject_head_hooks(model)

  3. 单独使用:
     from head_timing_debug import patch_head_timing
     timings, hooks = patch_head_timing(model)

  4. 指定 head 配置:
     head_configs = {
         'perception_head': 'perception_head',
         'pnp_model': 'pnp_model',
     }
     timings, hooks = patch_head_timing(model, head_configs)

适配要点:
  - 完全非侵入，无需修改模型文件
  - 自动探测模型中的 head 模块（基于命名规则）
  - 支持多级 head（主 head + 子 head）
  - Hook 在 train_step 结束后读取 timings 并打印日志
  - 训练结束后可移除所有 hooks
"""

import time as _tmod


# ============================================================================
# 核心: register_forward_hook 方式（方案 C，完全非侵入）
# ============================================================================

def patch_head_timing(model, head_configs=None):
    """为指定的 head 模块注册 forward timing hooks。

    注入方式: register_forward_hook（PyTorch 原生机制，最安全）
    日志标签:
      [HEAD HOOK]    各 head forward 耗时（per-step 打印）
      [HEAD TIMING]  各 head 汇总（每 10 步或慢步打印）

    Args:
        model: nn.Module, 训练模型
        head_configs: dict, {head_name: module_attr_path}
            例如: {
                'perception_head': 'perception_head',
                'pnp_model': 'pnp_model',
            }
            如果为 None，则自动探测模型中的 head 模块。

    Returns:
        (timings, hooks):
            timings: dict, 存储各 head 耗时
                {
                    'perception_head_start': 1695000000.123,
                    'perception_head': 1.234,
                    'pnp_model_start': ...,
                    'pnp_model': 0.567,
                }
            hooks: list, hook handles（用于后续移除）

    使用示例:
        timings, hooks = patch_head_timing(model)

        # 在 train_step 结束后读取耗时
        if timings:
            parts = [f"{k}={v:.3f}s" for k, v in timings.items()
                     if not k.endswith('_start') and v > 0.01]
            if parts:
                print(f"[HEAD HOOK] " + " ".join(parts), flush=True)

        # 训练结束后移除 hooks
        for h in hooks:
            h.remove()
    """
    if head_configs is None:
        head_configs = _auto_detect_heads(model)

    if not head_configs:
        print("[HEAD_TIMING] WARNING: No head modules detected. "
              "Please provide head_configs manually.", flush=True)
        return {}, []

    timings = {}
    hooks = []

    for name, attr_path in head_configs.items():
        module = _resolve_attr(model, attr_path)
        if module is None:
            print(f"[HEAD_TIMING] WARNING: Module '{attr_path}' not found. "
                  f"Skipping.", flush=True)
            continue

        # 注册 pre-hook (记录开始时间)
        def make_pre_hook(_name):
            def pre_hook(module, input):
                timings[f'{_name}_start'] = _tmod.time()
            return pre_hook

        # 注册 post-hook (计算耗时)
        def make_post_hook(_name):
            def post_hook(module, input, output):
                start = timings.pop(f'{_name}_start', None)
                if start is not None:
                    timings[_name] = _tmod.time() - start
            return post_hook

        h1 = module.register_forward_pre_hook(make_pre_hook(name))
        h2 = module.register_forward_hook(make_post_hook(name))
        hooks.extend([h1, h2])

    # 注册 train_step 级别的打印 hook（在最后一个 hook 之后触发）
    if hooks:
        _register_timing_printer(model, timings, hooks)

    print(f"[HEAD_TIMING] Registered {len(hooks)//2} head hooks: "
          f"{list(head_configs.keys())}", flush=True)

    return timings, hooks


def _auto_detect_heads(model):
    """自动探测模型中的 head 模块。

    探测规则:
    1. 属性名包含 'head'（如 perception_head, det_head）
    2. 属性名包含 'model' 且是子模型（如 pnp_model）
    3. 常见的 backbone/neck 模块

    Returns:
        dict: {name: attr_path}
    """
    head_configs = {}

    # 常见的 head 命名模式
    head_keywords = ['head', 'model', 'backbone', 'neck', 'roi']

    for name, module in model.named_modules():
        if not name:
            continue

        # 只检查顶层模块（避免重复）
        if '.' in name:
            continue

        # 检查是否匹配 head 关键词
        if any(kw in name.lower() for kw in head_keywords):
            head_configs[name] = name

    # 如果没有找到任何 head，尝试探测常见的属性名
    if not head_configs:
        common_attrs = [
            'backbone', 'neck', 'head', 'roi_head', 'bbox_head',
            'mask_head', 'semantic_head', 'perception_head',
            'pnp_model', 'task_head',
        ]
        for attr in common_attrs:
            if hasattr(model, attr):
                head_configs[attr] = attr

    return head_configs


def _resolve_attr(model, attr_path):
    """解析属性路径，获取模块。

    支持点分隔路径，如 'perception_head.mapformer_head'

    Args:
        model: nn.Module
        attr_path: str, 属性路径

    Returns:
        nn.Module or None
    """
    parts = attr_path.split('.')
    current = model
    for part in parts:
        if hasattr(current, part):
            current = getattr(current, part)
        else:
            return None
    return current


def _register_timing_printer(model, timings, hooks):
    """注册定时打印 hook，在 train_step 结束后输出日志。

    使用 register_forward_hook 在模型的 forward 结束后触发打印。
    """
    # 获取主模型（如果是 DDP，取 .module）
    main_model = getattr(model, 'module', model)

    def _print_timing_hook(module, input, output):
        """在 forward 结束后打印 head 计时"""
        import time as _t
        import torch.distributed as dist

        if not timings:
            return

        # 过滤掉 _start 键
        active_timings = {k: v for k, v in timings.items()
                         if not k.endswith('_start') and v > 0.01}
        if not active_timings:
            return

        # 采样控制: 每 10 步或慢步
        step = getattr(module, '_head_timing_step', 0)
        module._head_timing_step = step + 1

        total_time = sum(active_timings.values())
        should_print = (step % 10 == 0) or (total_time > 3.0)

        if should_print:
            rank = 0
            if dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()

            parts = [f"{k}={v:.3f}s" for k, v in active_timings.items()]
            print(f"[HEAD HOOK] rank={rank} step={step} "
                  f"{' '.join(parts)} total={total_time:.3f}s",
                  flush=True)

    # 在主模型上注册打印 hook
    h = main_model.register_forward_hook(_print_timing_hook)
    hooks.append(h)


# ============================================================================
# 多级 Head 计时（子模块级别）
# ============================================================================

def patch_sub_head_timing(model, parent_head_name, sub_head_configs=None):
    """为指定 head 内部的子模块注册 timing hooks。

    用于细粒度的 head 内部耗时分解。

    Args:
        model: nn.Module, 训练模型
        parent_head_name: str, 父 head 名称（如 'perception_head'）
        sub_head_configs: dict, {sub_name: attr_path} 或 None（自动探测）

    Returns:
        (timings, hooks)

    使用示例:
        # 为 perception_head 内部的子模块计时
        sub_configs = {
            'mapformer_head': 'perception_head.mapformer_head',
            'centerline_topo_head': 'perception_head.centerline_topo_head',
        }
        timings, hooks = patch_sub_head_timing(model, 'perception_head', sub_configs)
    """
    parent_module = _resolve_attr(model, parent_head_name)
    if parent_module is None:
        print(f"[HEAD_TIMING] WARNING: Parent head '{parent_head_name}' "
              f"not found.", flush=True)
        return {}, []

    if sub_head_configs is None:
        # 自动探测子模块
        sub_head_configs = {}
        for name, module in parent_module.named_children():
            if any(kw in name.lower() for kw in ['head', 'model', 'module']):
                sub_head_configs[f"{parent_head_name}.{name}"] = (
                    f"{parent_head_name}.{name}"
                )

    if not sub_head_configs:
        return {}, []

    timings = {}
    hooks = []

    for full_name, attr_path in sub_head_configs.items():
        module = _resolve_attr(model, attr_path)
        if module is None:
            continue

        def make_pre_hook(_name):
            def pre_hook(m, i):
                timings[f'{_name}_start'] = _tmod.time()
            return pre_hook

        def make_post_hook(_name):
            def post_hook(m, i, o):
                start = timings.pop(f'{_name}_start', None)
                if start is not None:
                    timings[_name] = _tmod.time() - start
            return post_hook

        h1 = module.register_forward_pre_hook(make_pre_hook(full_name))
        h2 = module.register_forward_hook(make_post_hook(full_name))
        hooks.extend([h1, h2])

    return timings, hooks


# ============================================================================
# Head 配置示例
# ============================================================================

# PNP 模型示例配置
HEAD_CONFIGS = {
    'perception_head': 'perception_head',
    'pnp_model': 'pnp_model',
}

SUB_HEAD_CONFIGS = {
    'perception_head': {
        'mapformer_head': 'perception_head.mapformer_head',
        'centerline_topo_head': 'perception_head.centerline_topo_head',
        'ego_trajectory_head': 'perception_head.ego_trajectory_head',
        'drive_boundary_head': 'perception_head.drive_boundary_head',
    },
    'pnp_model': {
        'pnp_pre_selector_head': 'pnp_model.pnp_pre_selector_head',
        'pnp_ego_trajectory_head': 'pnp_model.pnp_ego_trajectory_head',
        'pnp_ego_trajectory_rl_head': 'pnp_model.pnp_ego_trajectory_rl_head',
    },
}


# ============================================================================
# 日志格式示例
# ============================================================================
"""
# 主 head 级别 (每 10 步或慢步)
[HEAD HOOK] rank=0 step=100 perception_head=1.234s pnp_model=0.567s total=1.801s

# 子模块级别（如启用）
[HEAD HOOK] rank=0 step=100 perception_head.mapformer_head=0.456s perception_head.centerline_topo_head=0.234s ...

# 组合输出
[HEAD HOOK] rank=0 step=100 perception_head=1.234s pnp_model=0.567s total=1.801s
[HEAD HOOK] rank=0 step=100 perception.mapformer=0.456s perception.centerline=0.234s ...
"""


# ============================================================================
# 回滚函数
# ============================================================================

def rollback_head_hooks(hooks):
    """移除所有注册的 head hooks。

    Args:
        hooks: list, hook handles（从 patch_head_timing 返回）
    """
    for h in hooks:
        try:
            h.remove()
        except Exception:
            pass

    print(f"[HEAD_TIMING] Removed {len(hooks)} hooks", flush=True)
