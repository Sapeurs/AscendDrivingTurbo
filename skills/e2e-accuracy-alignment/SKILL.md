---
name: e2e-accuracy-alignment
description: |
  对齐 GPU(H800) 与 NPU(Ascend910) 的训练精度。涵盖模型前向随机算子固定、数据管线随机性固定、
  和Loss函数随机性固定——随机数转换到CPU（rand_like、randint）、Dropout随机性固定、use_grid_mask关闭、
  数据增强随机性固定（rand_mask、samples_per_gpu、workers_per_gpu、shuffle、torch.floor转CPU）、
  Loss函数随机性固定（FocalLoss gamma→0、SmoothL1Loss beta→10000、VarifocalLoss gamma→0）。
  适用于跨平台精度验收/回归排查。
keywords:
  - NPU
  - Ascend
  - H800
  - E2E精度对齐
  - rand_like转CPU
  - randint转CPU
  - Dropout随机性
  - use_grid_mask
  - grid_mask
  - rand_mask
  - samples_per_gpu
  - workers_per_gpu
  - shuffle
  - torch.floor转CPU
  - FocalLoss gamma
  - SmoothL1Loss beta
  - VarifocalLoss
  - Loss随机性固定
  - seed
  - 固定随机性
  - 数据管线确定性
  - 跨平台
activation_conditions:
  - 用户要求对齐 GPU vs NPU 训练精度
  - 用户要求固定 rand_like / randint 随机数
  - 用户要求固定 Dropout 随机性
  - 用户要求关闭 use_grid_mask
  - 用户要求固定 rand_mask 随机性
  - 用户要求固定数据采样随机性（samples_per_gpu/workers_per_gpu/shuffle）
  - 用户要求 torch.floor 转CPU
  - 用户要求固定 Loss 函数随机性（FocalLoss gamma/SmoothL1Loss beta）
  - 跨平台(GPU vs NPU)训练精度验收/回归排查
supported_agents:
  claude_code: "skills/e2e-accuracy-alignment/SKILL.md"
  opencode: "skills/e2e-accuracy-alignment/SKILL.md"
  cursor: ".cursor/rules/e2e-accuracy-alignment.mdc"
  codex: "AGENTS.md"
  cline: ".clinerules/e2e-accuracy-alignment.md"
---

# E2E 精度对齐 Skill — 随机数/Dropout/GridMask + 数据增强/数据管线 + Loss函数随机性固定

## §0 触发条件
当任务满足：① 跨平台 GPU vs NPU；② 要求固定**模型前向传播中的随机算子**（rand_like/randint/Dropout/use_grid_mask）、**数据管线随机性**（rand_mask/samples_per_gpu/workers_per_gpu/shuffle/torch.floor）或**Loss函数随机性**（FocalLoss gamma/SmoothL1Loss beta/VarifocalLoss）—— 用本 Skill。

## §1 核心判断逻辑（来自实测，必须内化）
1. **NPU的RNG与GPU完全不同**：即使设置相同种子，`torch.rand_like` / `torch.randint` 在 NPU 上生成的随机序列与 GPU 不一致。这是跨平台精度偏差的主要来源之一。
2. **Dropout mask由设备RNG生成**：`nn.Dropout` 训练时使用当前设备的 RNG 生成 mask，NPU 与 GPU 的 mask 不同 → 前向输出不一致。
3. **GridMask内部使用随机参数**：`use_grid_mask=True` 时，GridMask 模块内部使用随机偏移和角度，NPU 与 GPU 的随机参数不一致 → 输入数据不一致。
4. **"转CPU"= 在CPU上生成随机数，再搬到目标设备**：`torch.rand_like(x.cpu()).to(x.device)`，利用 CPU RNG 的跨平台确定性。
5. **训练本身是 fp32**：训练 `train_step` 用 `optim_wrapper.optim_context(self)`；非-Amp 的 `OptimWrapper.optim_context` = 默认 fp32，无 autocast。配置中 `fp16=True` 仅作用于验证/测试 loop。**无 fp16 杠杆可拉**。
6. **首步前向 loss 跨平台底噪 ≈ 0.41%**（marking_hm 占 99% 权重）。子 loss <1% 是可达目标（前向未放大）。
7. **反向梯度跨平台地板 ≈ 7%**（前向 0.41% × ~17x 链式放大）。若用户要"首步反向梯度<1%" → 不可达。

## §2 随机性固定修改清单（全部，两端各一次）

> 以下为**修改点模式**（非具体文件路径），适配任意模型项目。用 grep 在项目仓库中定位对应代码。

**结构性改动**：
1. **训练入口脚本**（含 `train`/`loop`/`runner` 的文件，import 后）：插入 seed + deterministic 块——`random.seed(1234); numpy.random.seed(1234); torch.manual_seed(1234); torch.cuda.manual_seed_all(1234)`；`try: from msprobe.pytorch import seed_all; seed_all(seed=1234, mode=True, rm_dropout=True) except: pass`；`torch.use_deterministic_algorithms(True, warn_only=True)` try/except + `cudnn.deterministic=True; cudnn.benchmark=False` + `os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')`。drop_path 全仓 grep 复核无使用（空操作）。
2. **所有 `torch.rand_like(x)` 调用点**（模型 forward / target 计算 / 标签生成）：→ `torch.rand_like(x.cpu()).to(x.device)`。
3. **所有 `torch.randint(..., device=device)` 调用点**（标签随机选择 / DN噪声 / 负样本采样）：→ cpu 生成再 `.to(device)`。

**find/replace**：
4. **模型配置中的 Dropout 参数**（`drop_out`/`dropout`/`attn_drop`/`drop_path`）：全部置 `0.0`。
5. **模型配置中的 `use_grid_mask`**：`True → False`。

**数据管线随机性（find/replace）**：
6. **`rand_mask`**：`True → False`。关闭数据增强中的随机 mask 生成。
7. **`samples_per_gpu`**：`默认值 → 1`。batch=1 消除 batch 内样本间随机性交互。注意可能有多处配置（如 base + NPU 分支）。
8. **`workers_per_gpu`**：`默认值 → 0`。关闭多进程异步预取，保证数据加载顺序确定。注意可能有多处。
9. **train sampler `shuffle`**：`True → False`。保证两端按相同顺序加载样本。仅关闭 train，val/test 保留。
10. **所有 `torch.floor(a / b)` 调用点**（坐标计算 / 体素化 / 量化映射）：→ `torch.floor(a.cpu() / b.cpu()).to(device)`。消除浮点除法设备差异。
11. **所有 `.new_tensor(...)` 未带 `.expand_as(...)` 的位置**：→ `.new_tensor(...).expand_as(x)`。消除广播行为设备依赖。

完整 before/after 样例及 grep 定位方法 → 见 `resources/sample-randomness-patches.md`。
完整环境/凭据/训练命令/修改清单/钩子/实测数据 → 见 `resources/method-reference.md`。

**Loss函数随机性固定（find/replace）**：
12. **所有 FocalLoss / sigmoid_focal_loss 的 `gamma`**：`默认值(通常2.0) → 0.0`。gamma>0时 `(1-pt)^gamma` 引入非线性调制，跨平台浮点差异在指数运算中被放大。gamma=0退化为标准BCE，消除非线性放大。
13. **所有 SmoothL1Loss 的 `beta`**：`默认值(通常1.0) → 10000.0`。beta控制L1/L2切换点，beta小时在切换点附近浮点精度差异被放大。beta=10000等效于始终用L2（平方误差），消除分段函数切换点差异。
14. **VarifocalLoss / QualityFocalLoss 的 `alpha`/`gamma`**：同FocalLoss处理，`gamma→0.0`。

完整 Loss 随机性固定的 before/after 样例 → 见 `resources/sample-randomness-patches.md` §12-§14。

## §3 标准对齐流程
1. **改源码两端同态**：按 §2 清单在 GPU、NPU 两端各应用一次（文件 md5 已一致 → 同一脚本可复用）。每改完 grep 复核关键标记落盘。
2. **两端跑首步对齐训练**：用用户在 §4 提供的启动脚本（含 config/work_dir/env）。
   - GPU：`CUDA_VISIBLE_DEVICES=<空闲卡>`
   - NPU：`ASCEND_VISIBLE_DEVICES=<空闲卡>`（空闲卡）
   - **启动命令、config 路径、work_dir 均由用户提供，本 Skill 不预设。**
3. **捕获首步 loss**：tail 各 work_dir 日志，取第一条 `log_interval=1` 的 loss 行。
4. **对比出报告**：每个子 loss 算相对误差 `|gpu-npu|/|gpu|`，按 §5 格式输出表 + verdict。

### 判定与倒查
- **全部子 loss ≤1%** → 对齐成功，报告并结束。
- **某子 loss >1%** → 按倒查映射定位未固定随机性：
  - 分类 loss 偏大 → FocalLoss gamma 是否=0、DN cls 噪声 cpu rand 是否生效
  - box/iou dn 偏大 → target 计算中的 `rand_like(.*cpu)`、DN 插件中的 cpu rand 是否落盘、seed_all 是否真正调用
  - 还偏大 → 查 dropout/drop_path 残留、grid_mask=False、torch.floor cpu 化、samples_per_gpu=1、workers_per_gpu=0、shuffle=False、rand_mask=False
  - 逐项 grep 验证改动落盘 + 必要时加打印对比中间 tensor → 修正 → 复跑

## §4 加载后必先向用户确认（无默认值，未确认前不启动）
1. **NPU 登录环境 与 GPU 登录环境**：各自主机 IP/端口/用户（用于远程执行）。
2. **项目代码路径**：两端代码根目录；**路径是否在共享盘**（影响 dump 数据共享方式与 md5 抽检跨端可达性）。
3. **训练启动脚本**：实际用的启动命令/脚本（含 config 路径、work_dir、env、是否 `--omn_load_cfg` 等）。**由用户提供，本 Skill 不预设。**
4. **首步输入对齐方式**——二选一：
   - (a) **dump 首步数据**：`DUMP_WRITE` 产 `data_0.pkl`(+`data_1.pkl`)，`USE_DUMP_DATA` 两端加载，输入逐字节一致（最严格）。
   - (b) **只固定 shuffle**：不 dump，靠 `samples_per_gpu=1 + workers_per_gpu=0 + shuffle=False + rand_mask=False` 确定性数据管线保证两端首步数据一致（轻量，依赖数据管线无隐藏随机性）。

## §5 输出格式
首步 loss 对比报告（相对误差 `|gpu-npu|/|gpu|`）：

```
=== 首步 loss 对齐报告 ===
随机性: 全部固定 (seed=1234 + cudnn/deterministic + CUBLAS + drop_out=0/gamma=0/grid_mask=False/rand_mask=False + samples_per_gpu=1/workers=0/shuffle=False + rand_like cpu + dump 数据逐字节一致)

子loss名                 GPU             NPU            相对误差%   判定
loss_box_mod            1.234e+04       1.236e+04      0.16       PASS
mod_loss_cls            ...
...
---DN---
mod_loss_cls_dn         ...
loss_box_mod_dn         ...
================================================================
verdict: PASS / FAIL (列出 >1% 子 loss + 倒查定位)
```

## §6 资源指针
- `resources/sample-randomness-patches.md` — 阶段一随机性固定的 before/after 样例（可执行）
- `resources/method-reference.md` — 完整环境/凭据/训练命令/修改清单/钩子/实测数据/工具索引
- `resources/compare_grads.py` — 反向梯度对比器（深度排查用，首步 loss 对齐不必须）
- `resources/compare_acts.py` — 逐层激活对比器（深度排查用）
- `resources/kilo-step-capture.py` — 千步 loss 捕获/对比器
