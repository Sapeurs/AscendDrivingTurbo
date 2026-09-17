"""DUMP_GRAD — dump pre-clip raw fp32 反向梯度

patch torch.nn.utils.clip_grad_norm_: 首次调用时，遍历 params 取
p.grad.detach().float().cpu().clone() → pickle.dump 到 GRAD_DUMP_DIR/grads_step1_{GRAD_TAG}.pkl。
env DUMP_GRAD=1 开启，默认关。
"""

import os
import pickle
import torch

_ORIG_CLIP = torch.nn.utils.clip_grad_norm_
_dumped = False

def _patched_clip_grad_norm_(parameters, *args, **kwargs):
    global _dumped
    if not _dumped:
        _dumped = True
        dump_dir = os.environ.get("GRAD_DUMP_DIR") or os.environ.get("DUMP_DIR")
        tag = os.environ.get("GRAD_TAG", "step1")
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
            grads = []
            for p in parameters:
                if p.grad is not None:
                    grads.append(p.grad.detach().float().cpu().clone())
                else:
                    grads.append(None)
            out = os.path.join(dump_dir, f"grads_{tag}.pkl")
            with open(out, "wb") as f:
                pickle.dump(grads, f)
            print(f"[DUMP_GRAD] saved {len(grads)} grads to {out}")
    return _ORIG_CLIP(parameters, *args, **kwargs)

def install():
    if os.environ.get("DUMP_GRAD") == "1":
        torch.nn.utils.clip_grad_norm_ = _patched_clip_grad_norm_
        print("[DUMP_GRAD] installed (will dump on first clip_grad_norm_ call)")

def uninstall():
    global _dumped
    torch.nn.utils.clip_grad_norm_ = _ORIG_CLIP
    _dumped = False
    print("[DUMP_GRAD] uninstalled")

if __name__ == "__main__":
    install()
    # 自测
    m = torch.nn.Linear(3, 3)
    x = torch.randn(1, 3)
    loss = m(x).sum()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    print("done")
