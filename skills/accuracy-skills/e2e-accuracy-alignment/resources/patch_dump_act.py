"""DUMP_ACT — 逐层前向激活 dump

patch torch.nn.Module._call_impl: 注册 forward hook 到全部 named_modules，
hook 按名字 regex 过滤，匹配才 .detach().float().cpu().clone()。
env DUMP_ACT=1 开启，默认关。

环境变量:
  DUMP_ACT=1              — 开关
  DUMP_ACT_DIR=<path>     — dump 输出目录
  ACT_TAG=<tag>           — 输出文件标签（如 step1）
  DUMP_ACT_FILTER=<regex> — 模块名过滤正则（可选，默认 dump 全部）
  DUMP_ACT_CAP=150000000  — 单层元素上限（防止 OOM）
"""

import os
import re
import pickle
import torch

_ORIG_CALL_IMPL = torch.nn.Module._call_impl
_hooks = []
_dumped = False

def _make_hook(name, filt, cap):
    def hook(module, input, output):
        if filt and not re.search(filt, name):
            return
        if isinstance(output, (list, tuple)):
            for i, o in enumerate(output):
                if isinstance(o, torch.Tensor):
                    _save(o, f"{name}.{i}")
        elif isinstance(output, torch.Tensor):
            _save(output, name)
        # dict output
        elif isinstance(output, dict):
            for k, v in output.items():
                if isinstance(v, torch.Tensor):
                    _save(v, f"{name}.{k}")

    def _save(tensor, tag):
        n = tensor.numel()
        if n > cap:
            tensor = tensor.flatten()[:cap]
        t = tensor.detach().float().cpu().clone()
        dump_dir = os.environ.get("DUMP_ACT_DIR", "/tmp/acts")
        os.makedirs(dump_dir, exist_ok=True)
        out = os.path.join(dump_dir, f"{tag}.pkl")
        with open(out, "wb") as f:
            pickle.dump(t, f)
    return hook

def install():
    global _hooks, _dumped
    if os.environ.get("DUMP_ACT") != "1":
        return
    if _dumped:
        return
    _dumped = True

    dump_dir = os.environ.get("DUMP_ACT_DIR", "/tmp/acts")
    tag = os.environ.get("ACT_TAG", "step1")
    filt = os.environ.get("DUMP_ACT_FILTER", "")
    cap = int(os.environ.get("DUMP_ACT_CAP", "150000000"))

    # 注册 hook 到所有顶级模型的 named_modules
    def _patched_call_impl(self, *args, **kwargs):
        if not _hooks:
            for name, mod in self.named_modules():
                h = mod.register_forward_hook(_make_hook(name, filt, cap))
                _hooks.append(h)
        with torch.no_grad():
            return _ORIG_CALL_IMPL(self, *args, **kwargs)

    torch.nn.Module._call_impl = _patched_call_impl
    print(f"[DUMP_ACT] installed (dir={dump_dir}, tag={tag}, filter={filt or 'all'}, cap={cap})")

def uninstall():
    global _hooks, _dumped
    for h in _hooks:
        h.remove()
    _hooks = []
    _dumped = False
    torch.nn.Module._call_impl = _ORIG_CALL_IMPL
    print("[DUMP_ACT] uninstalled")

if __name__ == "__main__":
    os.environ["DUMP_ACT"] = "1"
    os.environ["DUMP_ACT_DIR"] = "/tmp/acts_test"
    os.environ["ACT_TAG"] = "test"
    install()
    m = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.ReLU(), torch.nn.Linear(3, 1))
    x = torch.randn(2, 3)
    out = m(x)
    print(f"output: {out.shape}, ok")
