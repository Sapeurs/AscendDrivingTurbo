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

## §6 torch.floor 转CPU — 浮点除法设备差异

**定位**：所有使用 `torch.floor(a / b)` 的位置（坐标计算 / 体素化 / 量化映射）

**grep 定位**：`grep -rn "torch.floor(" --include="*.py" <项目根> | grep -v test`

```python
# === AFTER ===
torch.floor(a.cpu() / b.cpu()).to(device)
```
BEFORE: `torch.floor(a / b)`

> **原理**：浮点除法在 NPU 和 GPU 上的运算结果可能有微小差异（浮点精度差异），转 CPU 执行再 `.to(device)` 搬回原设备，消除设备依赖。常见于点云体素化坐标计算、BEV 坐标映射、量化/离散化操作。

## §7 new_tensor 广播缺失 — 设备依赖差异

**定位**：所有使用 `.new_tensor(...)` 但未带 `.expand_as(...)` 的位置

**grep 定位**：`grep -rn "\.new_tensor(" --include="*.py" <项目根> | grep -v test | grep -v expand_as`

```python
# === AFTER ===
x.new_tensor([-1.5, -1.5]).expand_as(x)
```
BEFORE: `x.new_tensor([-1.5, -1.5])`

> **原理**：`new_tensor` 创建的新 tensor 维度低于目标 tensor 时，不带 `expand_as` 的广播行为可能设备依赖。补充显式 `expand_as` 消除差异。

## §8 rand_mask 关闭

**定位**：数据管线配置中的 `rand_mask` 参数

**grep 定位**：`grep -rn "rand_mask" --include="*.py" --include="*.yaml" --include="*.yml" <项目根>`

| 项 | BEFORE | AFTER |
|---|---|---|
| rand_mask | True | False |

> **原理**：rand_mask 控制数据增强中的随机 mask 生成。开启时依赖设备 RNG 生成随机 mask，NPU 与 GPU 不一致 → 增强后的数据不一致。关闭后消除该随机性。

## §9 samples_per_gpu 设为1

**定位**：数据管线配置中的 `samples_per_gpu` 参数

**grep 定位**：`grep -rn "samples_per_gpu" --include="*.py" --include="*.yaml" --include="*.yml" <项目根>`

| 项 | BEFORE | AFTER |
|---|---|---|
| samples_per_gpu | 4 (或其他值) | 1 |

> **原理**：batch=1 消除 batch 内样本间随机性交互。注意可能有多处配置（如 base 分支 + NPU 分支），需全部修改。samples_per_gpu=1 可在占用卡上挤入（显存占用小），便于在非空闲卡上跑对齐。

## §10 workers_per_gpu 设为0

**定位**：数据管线配置中的 `workers_per_gpu` 参数

**grep 定位**：`grep -rn "workers_per_gpu" --include="*.py" --include="*.yaml" --include="*.yml" <项目根>`

| 项 | BEFORE | AFTER |
|---|---|---|
| workers_per_gpu | 4 (或其他值) | 0 |

> **原理**：workers=0 关闭多进程异步预取，保证数据加载顺序确定。多 worker 异步加载会导致两端 step-i 数据可能错位 → 逐 step 不可比。可能有多处配置（如 base + NPU 分支），需全部修改。

## §11 train sampler shuffle 关闭

**定位**：数据采样器配置中的 `shuffle` 参数

**grep 定位**：`grep -rn "shuffle" --include="*.py" --include="*.yaml" --include="*.yml" <项目根>`

| 项 | BEFORE | AFTER |
|---|---|---|
| train sampler shuffle | True | False |

> **原理**：shuffle=False 保证两端按相同顺序加载样本。即使种子相同，数据管线实现差异也可能导致 shuffle 顺序不一致。仅关闭 train 的 shuffle，val/test 保留。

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

# 5. torch.floor 已 cpu 化
grep -rn "torch.floor(.*cpu" <项目根> --include="*.py" | grep -v test
# 确认无残留的未 cpu 化的 floor
grep -rn "torch.floor(" <项目根> --include="*.py" | grep -v cpu | grep -v test

# 6. new_tensor 已 expand_as
grep -rn "new_tensor(.*expand_as" <项目根> --include="*.py" | grep -v test

# 7. rand_mask 已关闭
grep -rn "rand_mask=False\|rand_mask.*False" <项目根> --include="*.py" --include="*.yaml"

# 8. samples_per_gpu 已设为1
grep -rn "samples_per_gpu=1\|samples_per_gpu.*1" <项目根> --include="*.py" --include="*.yaml"

# 9. workers_per_gpu 已设为0
grep -rn "workers_per_gpu=0\|workers_per_gpu.*0" <项目根> --include="*.py" --include="*.yaml"

# 10. shuffle 已关闭（仅 train）
grep -rn "shuffle=False\|shuffle.*False" <项目根> --include="*.py" --include="*.yaml"

# 11. FocalLoss gamma 已设为0
grep -rn "gamma=0.0\|gamma=0," <项目根> --include="*.py" --include="*.yaml"
# 确认无残留的 gamma=2.0
grep -rn "gamma=2" <项目根> --include="*.py" --include="*.yaml"

# 12. SmoothL1Loss beta 已设为10000
grep -rn "beta=10000" <项目根> --include="*.py" --include="*.yaml"
# 确认无残留的 beta=1.0
grep -rn "beta=1.0\|beta=1," <项目根> --include="*.py" --include="*.yaml" | grep -i smooth

# 两端文件 md5 抽检一致（改过的文件）
# md5sum <训练入口> <含rand_like的文件>
```

## §12 FocalLoss gamma → 0.0

**定位**：所有 FocalLoss / sigmoid_focal_loss / VarifocalLoss / QualityFocalLoss 配置中的 `gamma` 参数

**grep 定位**：`grep -rn "gamma" --include="*.py" --include="*.yaml" --include="*.yml" <项目根> | grep -v test`

| 项 | BEFORE | AFTER |
|---|---|---|
| gamma（所有FocalLoss系列） | 2.0 (默认值) | 0.0 |

> **原理**：FocalLoss 公式 `alpha * (1-pt)^gamma * bce`。gamma>0 时 `(1-pt)^gamma` 引入非线性调制，跨平台浮点差异在指数运算中被放大。gamma=0 时 `(1-pt)^0 = 1`，退化为标准 BCE，消除非线性放大。
>
> **自驾领域常见出现位置**：
> - 3D检测分类 loss（如 sparse4d head 的 mod_loss_cls）
> - 占用预测分类 loss（如 occ head 的 focal_gamma）
> - BEV分割分类 loss
> - 交叉口/交通灯检测分类 loss

## §13 SmoothL1Loss beta → 10000.0

**定位**：所有 SmoothL1Loss / smooth_l1_loss 配置中的 `beta` 参数

**grep 定位**：`grep -rn "beta" --include="*.py" --include="*.yaml" --include="*.yml" <项目根> | grep -iv test | grep -i smooth`

| 项 | BEFORE | AFTER |
|---|---|---|
| beta（所有SmoothL1Loss） | 1.0 (默认值) | 10000.0 |

> **原理**：SmoothL1Loss 是分段函数：`|x| < beta` 时用 `0.5*x^2/beta`，否则用 `|x|-0.5*beta`。beta 小时在切换点（`|x|≈beta`）附近，NPU 和 GPU 的浮点精度差异会导致一个用 L1、另一个用 L2 → loss 不一致。beta=10000 时等效于始终用 L2（平方误差），消除分段函数切换点差异。
>
> **自驾领域常见出现位置**：
> - 3D检测回归 loss（如 box 回归、iou 回归）
> - DN（Denoising）box/iou 回归 loss
> - 轨迹回归 loss

## §14 VarifocalLoss / QualityFocalLoss gamma → 0.0

**定位**：VarifocalLoss / QualityFocalLoss 配置中的 `gamma`/`alpha` 参数

**grep 定位**：`grep -rn "Varifocal\|QualityFocal\|varifocal\|quality_focal" --include="*.py" --include="*.yaml" <项目根>`

| 项 | BEFORE | AFTER |
|---|---|---|
| gamma（Varifocal/QualityFocal） | 2.0 (默认值) | 0.0 |

> **原理**：VarifocalLoss 和 QualityFocalLoss 都基于 FocalLoss 的非线性调制机制，gamma>0 会引入跨平台浮点差异放大。gamma=0 消除非线性项。处理方式与 FocalLoss 完全一致。
