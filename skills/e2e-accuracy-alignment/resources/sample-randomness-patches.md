# 随机性固定修改点样例（before/after）

> 本文件是 [[e2e-accuracy-alignment]] §2 的可执行样例。两端各应用一次。
> 描述的是**修改点模式**，而非具体文件路径——适配任意模型项目。
> 定位方法：用 §V 的 grep 命令在项目仓库中搜索对应模式。

## §1 训练入口 — seed + deterministic 块

**定位**：训练入口脚本（包含 `train`/`loop`/`runner` 的文件，通常在 `engine/`、`loops/` 或项目根目录）

**grep 定位**：`grep -rn "def train_step\|def run_epoch\|class.*Loop\|class.*Runner" --include="*.py" <项目根>`

```python
# === AFTER (insert after imports) ===
import os, random
import numpy as np
import torch
random.seed(1234)
np.random.seed(1234)
torch.manual_seed(1234)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(1234)
try:
    from msprobe.pytorch import seed_all
    seed_all(seed=1234, mode=True, rm_dropout=True)
except Exception:
    pass
try:
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
except Exception:
    pass
# drop_path: 全仓 grep -rn drop_path 复核无使用（空操作）
```
BEFORE: 无此块。

## §2 rand_like cpu 化 — 模型前向中的随机数生成

**定位**：所有在模型 forward / target 计算 / 标签生成中使用 `torch.rand_like` 的位置

**grep 定位**：`grep -rn "torch.rand_like(" --include="*.py" <项目根> | grep -v test | grep -v __pycache__`

```python
# === AFTER ===
torch.rand_like(x.cpu()).to(x.device)    # 通用模式
```
BEFORE: `torch.rand_like(x)`

> **原理**：`torch.rand_like` 在 NPU 上使用 NPU RNG，与 GPU 生成不同的随机序列。转到 CPU 上执行 `torch.rand_like(x.cpu())`，利用 CPU RNG 的跨平台确定性，再 `.to(device)` 搬回原设备。
>
> **常见出现位置**：
> - 正样本/负样本噪声生成（检测任务 target 计算）
> - Dropout 自定义实现中的 mask 生成
> - 随机 mask / 随机选择逻辑

## §3 randint cpu 化 — 随机整数生成

**定位**：所有使用 `torch.randint(..., device=device)` 或 `torch.randint(..., device=npu)` 的位置

**grep 定位**：`grep -rn "torch.randint(" --include="*.py" <项目根> | grep "device="`

```python
# === AFTER ===
torch.randint(low, high, size, device="cpu").to(device)    # 通用模式
```
BEFORE: `torch.randint(low, high, size, device=device)`

> **常见出现位置**：
> - 标签随机选择 / 负样本类型采样
> - 符号随机（如 `torch.randint(0, 2, ..., device=device) * 2 - 1`）
> - DN（Denoising）机制中的噪声标签生成
> - 参考点噪声生成（如 `torch.rand_like(ref)` + `torch.randint` 组合）

## §4 Dropout 关闭

**定位**：模型配置文件和模型定义代码中的 `drop_out` / `dropout` / `attn_drop` 参数

**grep 定位**：
```bash
grep -rn "drop_out\|dropout\|attn_drop\|drop_path" --include="*.py" --include="*.yaml" --include="*.yml" <项目根> | grep -v test
```

| 参数 | BEFORE | AFTER |
|---|---|---|
| drop_out | 0.1 | 0.0 |
| dropout | 0.1 | 0.0 |
| attn_drop | 0.15 | 0.0 |
| drop_path | (任意非零值) | 0.0 |

> **原理**：`nn.Dropout` 训练时使用当前设备的 RNG 生成 mask，NPU 与 GPU 的 mask 不同 → 前向输出不一致。配置直接置 0 最简单；也可用自定义 `CPUDropout` 将 mask 生成转 CPU（见 `resources/dropout_fix.py`）。

## §5 use_grid_mask 关闭

**定位**：配置文件中 `use_grid_mask` 参数

**grep 定位**：`grep -rn "use_grid_mask\|grid_mask\|GridMask" --include="*.py" --include="*.yaml" --include="*.yml" <项目根>`

| 项 | BEFORE | AFTER |
|---|---|---|
| use_grid_mask | True | False |

> **原理**：GridMask 是数据增强方法，在输入图像上叠加网格遮罩。内部使用随机偏移和角度，NPU 与 GPU 的随机参数不一致 → 输入数据不一致。关闭后消除该随机性；也可用 `GridMaskCPU` 将随机参数生成转 CPU（见 `resources/grid_mask_fix.py`）。

## §V grep 复核（两端跑完各执行）
```bash
# 1. seed 块已插入
grep -rn "manual_seed(1234)\|np.random.seed(1234)\|random.seed(1234)" <训练入口文件>
grep -rn "seed_all" <训练入口文件>

# 2. rand_like / randint 已 cpu 化
grep -rn "rand_like(.*cpu" <项目根> --include="*.py" | grep -v test
grep -rn "randint(.*device.*cpu\|randint(.*cpu" <项目根> --include="*.py" | grep -v test
# 确认无残留的 device=npu/device=cuda 直产生
grep -rn "rand_like(" <项目根> --include="*.py" | grep "device=" | grep -v cpu
grep -rn "torch.randint(" <项目根> --include="*.py" | grep "device=" | grep -v cpu

# 3. Dropout 已关闭
grep -rn "drop_out=0.0\|dropout=0.0\|attn_drop=0.0\|drop_path=0" <项目根> --include="*.py" --include="*.yaml"

# 4. grid_mask 已关闭
grep -rn "use_grid_mask=False\|use_grid_mask.*False" <项目根> --include="*.py" --include="*.yaml"

# 两端文件 md5 抽检一致（改过的文件）
# md5sum <训练入口> <含rand_like的文件>
```
