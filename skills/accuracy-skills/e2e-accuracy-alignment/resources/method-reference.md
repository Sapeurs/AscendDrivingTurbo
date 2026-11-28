# NPU 精度对齐 — 方法参考 (L3)

> 本文件为 Skill 的资源层，按需加载。包含修改清单、钩子注入、实测数据、工具索引。
>
> ⚠️ **以下环境/路径/命令/checkpoint 均为历史会话的参考记录，非默认值。实际代码路径、训练启动命令、
> load_from checkpoint 须由用户在 SKILL §4 确认后使用，不得直接取本文件值。**

## 1. 环境与连接

> 以下为历史参考记录。实际环境（主机 IP/端口/用户/凭据/项目路径）须由用户在 SKILL §4 提供。

### GPU 侧
- ssh 登录到 GPU 训练机，选空闲卡（`CUDA_VISIBLE_DEVICES=<id>`），`nvidia-smi` 确认 >~12GB 空闲。
- torch + CUDA + cuDNN 版本由用户环境决定。
- samples_per_gpu=1 可在占用卡上挤入。

### NPU 侧 (Ascend)
- ssh 登录到 NPU 训练机，选空闲卡（`ASCEND_VISIBLE_DEVICES=<id>`），`npu-smi info` 确认。
- torch + torch_npu，Python 版本由用户环境决定。
- 注意：NPU 首步会异步预取下一批 → dump 须含 `data_0.pkl` 和 `data_1.pkl`，否则回退读原始数据路径（NPU 未必挂载）。

### 共享存储
- 若两端有 cross-mount 共享存储，dump 数据可直接共享。
- 若无共享存储，dump 数据须手动 scp 拷贝。
- 对比工具建议跑在读速快的一端。

## 2. 训练/对齐命令（参考模板，实际由用户提供 §4）

两端通用（加 env）:
```
cd <用户提供的项目工作子目录>
export PYTHONPATH=$PYTHONPATH:./
python3 <用户提供的启动入口> --config <用户提供的 config> \
  --work_dir <用户提供的 work_dir> <用户提供的其余参数>
```
- 取首步: 首条 `log_interval=1` 的 `Epoch(train)[1][1]` loss 行。

## 3. 对齐修改清单（两端各应用一次，文件 md5 已一致 → 同一脚本幂等）

> 以下为**修改点模式**（非具体文件路径），适配任意模型项目。用 grep 在项目仓库中定位对应代码。

### 结构性改动
1. **训练入口脚本**（含 `train`/`loop`/`runner` 的文件，import 后）插入 seed 块: `random.seed(1234); numpy.random.seed(1234); torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)`；`torch.use_deterministic_algorithms(True, warn_only=True)`(try/except)+`cudnn.deterministic=True; cudnn.benchmark=False`+`os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')`。drop_path 全仓 grep 复核（空操作）。
2. **数据集 `getitem` 方法**：`import pickle`；`USE_DUMP_DATA=='1' and DUMP_DIR` 且 `data_{idx%len}.pkl` 存在 → `pickle.load` 返回；末尾正常返回前 `DUMP_WRITE=='1' and DUMP_DIR` → `pickle.dump`。
3. **所有 `torch.rand_like(x)` 调用点**（模型 forward / target 计算 / 标签生成）：→ `torch.rand_like(x.cpu()).to(x.device)`。
4. **所有 `torch.randint(..., device=device)` 调用点**（标签随机选择 / DN噪声 / 负样本采样）：→ cpu 生成再 `.to(device)`。
5. **`new_tensor` 广播缺失处**（设备依赖差异）：`x.new_tensor([...])` → `x.new_tensor([...]).expand_as(x)`。
6. **`torch.floor` 除法操作处**（浮点设备差异）：`torch.floor(a / b)` → `torch.floor(a.cpu() / b.cpu()).to(device)`。

### 配置 find/replace
7. **训练配置**：`max_epochs→1`（首步对齐时）；`log_interval→1`；`load_from 两端设为同一 checkpoint（路径由用户提供）`。
8. **模型配置 `load_from`**：两端设为同一 checkpoint（用户提供）。
9. **数据管线配置**：`rand_mask True→False`；`samples_per_gpu→1`；`workers_per_gpu→0`；train sampler `shuffle True→False`。**⚠ `shuffle=False` 只控 DataLoader 采样器，不覆盖数据集类 `__init__`/`*DatasetHook` 内部对 clip group 顺序的 `np.random.shuffle` 与每 clip 起始帧 `relative_offset=random.randint(...)`**——必须单独分析 dataloader 代码流程并用隔离 seeded RNG（`np.random.RandomState(1234)`/`random.Random(1234)`）固定，否则两端首步 clip/起始帧不同 → 梯度近正交发散（实测 126%）。详见 SKILL §1.8 / §2.9b 与 `sample-randomness-patches.md` §11b。无把握时用 dump 首步数据法绕过。
10. **Loss 参数**：所有 `gamma→0.0`（关闭 FocalLoss 随机性）；`SmoothL1Loss beta→10000.0`；`drop_out→0.0`；`dropout→0.0`。
11. **Dropout 参数**（所有模型配置）：`drop_out→0.0`；`attn_drop→0.0`。
12. **GridMask**：`use_grid_mask True→False`。

## 4. Dump / 对齐钩子代码注入点（训练入口脚本，均 env gate 默认关）

> 以下钩子代码已内置在本 Skill 的 `resources/` 目录中，通过 env 变量开关控制，默认关闭。

### 4a. DET_GRID_SAMPLE（消除 GPU grid_sampler 非确定反向）
`torch.nn.functional.grid_sample` 包一层: CUDA 输入时 input/grid `.cpu()` 调原函数再 `.to(dev)`。env `DET_GRID_SAMPLE=1`。前向对随机 grid bit-identical；对结构化 BEV grid 在抖动带内（合法样本）。

### 4b. DUMP_GRAD（dump pre-clip raw fp32 反向梯度）
patch `torch.nn.utils.clip_grad_norm_`: 首次调用时，遍历 params 取 `p.grad.detach().float().cpu().clone()` → pickle.dump 到 `GRAD_DUMP_DIR/grads_step1_{GRAD_TAG}.pkl`，再调原 clip。env `DUMP_GRAD=1`。

### 4c. DUMP_ACT（逐层前向激活 dump）
patch `torch.nn.Module._call_impl`: 注册 forward hook 到全部 named_modules；hook 按名字 regex 过滤；匹配才 `.detach().float().cpu().clone()`。容器 list/tuple 输出按元素存 `{name}.{i}`。cap `DUMP_ACT_CAP=150000000`。注册分支前向包 `with torch.no_grad():` 绕 OOM。env `DUMP_ACT=1`, `DUMP_ACT_DIR`, `ACT_TAG`。

## 5. 实测数据（首步，dump 数据逐字节一致，seed=1234，step1 lr=2e-8 warmup 起点）

### 前向 loss (fp32)
- GPU 77984.3 vs NPU 78308.0 = **0.41%**（marking_hm 占 99%: 77562 vs 77835）

### 反向梯度 rel L2（3371 匹配张量，pre-clip raw fp32）
- GPU native run1 vs run2（自身抖动）: **2.30%**（warn_only 下 grid_sampler/index_add 非确定）
- GPU native vs NPU: **7.22%**（raw_norm 3.048e7 vs 2.982e7）
- GPU CPU-offload(DET_GRID_SAMPLE) vs NPU: **7.16%**（消除 GPU 2.3% 抖动后的跨平台系统性）
- → 跨平台系统性 ≈ **7%** = fp32 地板；0.2% bar 不可达。

### 逐层激活（149 层，两端 no_grad 前向）
- 直方图: <0.1% 55 层 / 0.1-0.5% 80 层 / 0.5-1% 13 层 / >1% **0** 层。max 0.957%。
- 结论: 无可修系统性源；前向 0.63% × 反向 ~11x ≈ 7%。

## 6. 工具索引（本 Skill `resources/` 目录）

| 文件 | 用途 |
|---|---|
| `compare_grads.py` | 反向梯度 per-tensor rel L2 对比（argv 两 pkl） |
| `compare_acts.py` | 逐层激活 per-tensor rel L2 对比（argv 两 pkl） |
| `kilo-step-capture.py` | 千步 loss 捕获/对比器（解析两端日志，算 rel err + 平均 + 曲线） |
| `sample-randomness-patches.md` | 随机性固定 before/after 样例 + grep 定位方法 |
| `patch_det_gs.py` | 装 DET_GRID_SAMPLE CPU-offload 钩子 |
| `patch_dump_grad.py` | 装 DUMP_GRAD 钩子 |
| `patch_dump_act.py` | 装 DUMP_ACT 逐层激活 dump 钩子 |

### 远程跑 .py 的可靠模式
```
# 本地 → base64 → 远端解码执行
$B64 = [Convert]::ToBase64String([Text.Encoding]::UTF8.GetBytes([IO.File]::ReadAllText("local.py")))
$cmd = 'cd <远程项目目录> && echo $B64 | base64 -d > /tmp/x.py && python3 /tmp/x.py'
# 通过 ssh 助手执行
```
