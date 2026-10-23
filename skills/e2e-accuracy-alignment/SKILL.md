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
7. **反向梯度跨平台地板 ≈ 7%**（前向 0.41% × ~17x 链式放大）。若用户要"首步反向梯度<1%" → 不可达。注意：7% 地板是在 **`marking_hm` 占 99% 权重（平滑、不放大）**的样本上测的；若首步样本 `marking_hm=0`/`loss_box=0`（空场景），loss/梯度全由 cls 头+时序主导，地板会**远高于 7%**（实测 126%），属正常放大底噪非未固定随机性。
8. **`train_dataloader shuffle=False` 只固定 DataLoader 采样器，不固定数据集内部顺序**：很多数据集在 `__init__` / `*DatasetHook` 里用**全局 `np.random`/`random`** 对 clip group 顺序、每 clip 起始帧（`relative_offset`/`random.randint`）做 shuffle——这**独立于** DataLoader 的 `shuffle` 参数。即便两端 seed 相同，seed 后到数据集构造之间模型构建/msprobe/NPU patch 消耗 RNG 不一致 → 两端 RNG 状态不同 → 首步 clip 或起始帧不同 → 前向 loss 偏大、反向梯度**近正交**（各张量范数相近但 rel≈100%，方向不相关，远超 fp 噪声的保方向 ~7%）。**判定信号**：若 geo/depth 子 loss 对齐 ≤1% 但 cls 子 loss 偏大且梯度近正交 → 高度怀疑首步输入不同。**必须分析 dataloader 代码流程**，见 §2.9b。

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
9. **train sampler `shuffle`**：`True → False`。保证两端按相同顺序加载样本。仅关闭 train，val/test 保留。**⚠ 注意：`shuffle=False` 只控 DataLoader 采样器，不碰数据集内部 group 顺序 / 起始帧**——见 §1.8 与 §2.9b，必须单独分析 dataloader 代码流程。
9b. **数据集内部 shuffle / 起始帧随机性（`shuffle=False` 不覆盖，Phase 1 必查）**：`shuffle=False` 不会覆盖数据集类自己在 `__init__` / hook 里对 clip group 顺序与每 clip 起始帧的随机化。**分析 dataloader 代码流程**：
    - grep 数据集类定义 `class .*Dataset`（训练用的那个，非基类），读其 `__init__`：找 `np.random.shuffle(` / `random.shuffle(` 打乱 group/snippet/clip 顺序；找 `relative_offset`、`random.randint(`、`np.random.choice` 设置每 clip 随机起始帧/采样。
    - grep `custom_hooks` 配置中 `*DatasetHook`（如 `ShufflePerceptionOneModelDatasetHook`、`*Shuffle*Hook`），读其 `_after_epoch`/`_before_epoch` 是否调 `dataset.shuffle_groups()` / 再 shuffle——epoch0 首步不受 hook 影响，但构造期 shuffle 影响首步。
    - 确认这些调用用的是**全局** `np.random`/`random`（受 seed 控制，但 seed 后到构造点的 RNG 消耗跨平台不等价）还是**隔离** RNG。
    - **修法**：把构造期 + `shuffle_groups()` 里的全局 RNG 换成**隔离 seeded RNG**——循环前建 `_nprng=np.random.RandomState(1234); _rng=random.Random(1234)`，`np.random.shuffle(x)`→`_nprng.shuffle(x)`，`random.randint(a,b)`→`_rng.randint(a,b)`（**每个 `shuffle_groups` 调用点新建一份**，保证跨平台确定且每 epoch 确定序列）。或直接用 §4(a) dump 首步数据法绕过全部 dataset 内部随机。
    - **验证**：注入 env-gated 打印（`__getitem__` 首次调用打印 `clip_id`+`relative_offset`），两端首步值一致才算固定成功。
10. **所有 `torch.floor(a / b)` 调用点**（坐标计算 / **点云体素化** `torch.floor(points_for_coor / voxel_size[:2])` / BEV 坐标映射 / 量化映射）：→ `torch.floor(a.cpu() / b.cpu()).to(device)`。⚠ **发散源是 floor 里的除法**——浮点除法 NPU≠GPU 差异可达 1e-3（远超 conv2d 的 ~2e-5 地板），经 `floor` 离散化变整数量化错位 → 体素/索引错位 → 下游放大。**比 conv2d 地板更硬的发散源**，漏掉会让"随机性全固定了还对不齐"。只改含除法的 `floor(a/b)`；纯 `floor(x)` 无需改。详见 `resources/sample-randomness-patches.md` §6。
11. **所有 `.new_tensor(...)` 未带 `.expand_as(...)` 的位置**：→ `.new_tensor(...).expand_as(x)`。消除广播行为设备依赖。

完整 before/after 样例及 grep 定位方法 → 见 `resources/sample-randomness-patches.md`。
完整环境/凭据/训练命令/修改清单/钩子/实测数据 → 见 `resources/method-reference.md`。

**Loss函数随机性固定（find/replace）**：
12. **所有 FocalLoss / sigmoid_focal_loss 的 `gamma`**：`默认值(通常2.0) → 0.0`。gamma>0时 `(1-pt)^gamma` 引入非线性调制，跨平台浮点差异在指数运算中被放大。gamma=0退化为标准BCE，消除非线性放大。
13. **所有 SmoothL1Loss 的 `beta`**：`默认值(通常1.0) → 10000.0`。beta控制L1/L2切换点，beta小时在切换点附近浮点精度差异被放大。beta=10000等效于始终用L2（平方误差），消除分段函数切换点差异。
14. **VarifocalLoss / QualityFocalLoss 的 `alpha`/`gamma`**：同FocalLoss处理，`gamma→0.0`。

完整 Loss 随机性固定的 before/after 样例 → 见 `resources/sample-randomness-patches.md` §12-§14。

## §3 标准对齐流程（两阶段，Phase 1 完成后必须停下等用户确认）

本流程分两阶段：**Phase 1 固定随机性**（代码改动，单端即可完成，产出《代码修改点报告》后**停**）→ 用户确认 → **Phase 2 精度对齐**（前向/反向，需两端环境）。**Phase 1 完成后必须停下向用户确认是否进入 Phase 2，不得自动继续做两端对比。**

### Phase 1 — 固定随机性（单端，独立完成）
1. **收集 Phase 1 必需信息**（通常用户调用本 Skill 时已在参数中给出，缺则先问）：① 源码根目录；② 训练启动命令（config 路径 / work_dir / env / `--omn_load_cfg` 等）；③ 当前可登录端（NPU 或 GPU，用于跑冒烟）。**Phase 1 不需要 GPU+NPU 双端环境信息**——另一端在 Phase 2 才需要。
2. **按 §2 清单改源码**：在当前可登录端改；另一端代码同态，复用同一脚本即可（文件 md5 一致）。每改完一项 grep 复核关键标记落盘。
3. **py_compile**：全部改动文件 `python3 -m py_compile` 过语法关。
4. **冒烟验证**（必做，防改坏）：用用户提供的启动命令实跑，timeout ~5-10 分钟，**只看到首条 loss 行（`log_interval=1` 或日志出现 `loss`）即判通过、可中断**，不必等满一个 epoch。
   - 若在首个 forward/backward 崩溃（报 `device mismatch`/`shape`/`RuntimeError` 等）→ 多为 rand_like→`x.cpu()` / randint_like 多行块 `.to(device)` 改写错位或括号错配 → 回到对应文件按 §2 模式修正后复跑，直到首步 loss 干净打印。
   - **已知坑：`npu_unique_dim` aicpu 硬崩（与随机性无关）**。开启 `torch.use_deterministic_algorithms` / 跑 lidar 体素化等路径时，`mx_driving` 的 NPU 专用 op `npu_unique_dim` 可能抛 `RuntimeError: ACL stream synchronize failed, error code:507018`（`Kernel task happen error, retCode=0x2a, [aicpu exception]`），崩点常出现在 `torch.ones(...).to(device)` sync 处而非真正失败算子。**这不是随机性改动所致**（已坐实：崩在未改动文件/前向早期，shuffle=True 也崩，注释 seed 块仍崩）。**修法**：把 `npu_unique_dim(x, dim=..., return_inverse=True)` 回退为原生 `torch.unique(x, dim=..., return_inverse=True)`（连同 `if npu_unique_dim is not None:` 守卫条件一起去掉，直接调 `torch.unique`）。回退后冒烟即可通过。此属 codebase aicpu 算子回归 bug，非本 Skill 随机性范畴，但会在首步冒烟阻断，故记此。
   - **首步 loss 不出来，禁止产出报告 / 禁止进入 Phase 2**（否则是在坏代码上对比，结论无效）。
5. **产出《代码修改点报告》**：按 §5.1 格式，逐文件列出修改点、before→after、count、grep/py_compile/冒烟 复核结果。这是 Phase 1 的交付物。
6. **向用户确认是否进入 Phase 2**（用 AskUserQuestion，不默认继续）：让用户选——
   - **前向精度对齐**（两端首步前向 loss 对比，目标子 loss ≤1%）；
   - **反向精度对齐**（两端首步反向梯度对比，注意 §1.7 地板≈7%，<1% 不可达）；
   - **两者皆做**；
   - **暂不对齐**（Phase 1 即终点，代码改动已够用）。

### Phase 2 — 精度对齐（用户确认后才启动）
1. **确认 Phase 2 必需信息**（见 §4，此时才问）：另一端登录环境、两端代码路径是否共享盘、首步输入对齐方式（dump vs shuffle-only）。启动命令沿用 Phase 1。
2. **前向精度对齐**（若用户选）：两端同态代码已就绪 → 各端跑首步（GPU `CUDA_VISIBLE_DEVICES=<空闲卡>`；NPU `ASCEND_VISIBLE_DEVICES=<空闲卡>`）→ tail 各 work_dir 日志取首条 `log_interval=1` loss 行 → 按 §5.2 输出对比表 → 全部子 loss ≤1% 判 PASS。
3. **反向精度对齐**（若用户选）：两端跑首步 → 用 `resources/compare_grads.py` 捕获首步反向梯度 → 逐参数算相对误差 → 按 §5.3 输出对比表。**注意 §1.7：反向梯度跨平台地板 ≈7%（前向 0.41% × ~17x 链式放大），"首步反向梯度<1%" 不可达**；目标设为 ≤7% 或确认落在地板附近即算对齐成功，超出 7% 才倒查。

### 判定与倒查（Phase 2）
- **前向全部子 loss ≤1%** → 前向对齐成功。
- **反向梯度 ≤7%**（或在地板附近）→ 反向对齐成功；<1% 不可达，勿作目标。
- **某子 loss / 梯度偏大** → 按倒查映射定位未固定随机性：
  - 分类 loss 偏大 → FocalLoss gamma 是否=0、DN cls 噪声 cpu rand 是否生效
  - box/iou dn 偏大 → target 计算中的 `rand_like(.*cpu)`、DN 插件中的 cpu rand 是否落盘、seed_all 是否真正调用
  - **梯度近正交（各张量范数相近但 rel≈100%，远超 fp 噪声的保方向 ~7%）→ 高度怀疑首步输入两端不同**：geo/depth 子 loss 对齐 ≤1% 但 cls 偏大即信号。按 §1.8 / §2.9b 分析 dataloader 代码流程，定位数据集 `__init__`/`*DatasetHook` 内部 shuffle 与 `relative_offset` 随机源，用隔离 seeded RNG 固定，或改用 §4(a) dump 首步数据法。**这是 `shuffle=False` 覆盖不到的盲区，最易漏。**
  - 还偏大 → 查 dropout/drop_path 残留、grid_mask=False、torch.floor cpu 化、samples_per_gpu=1、workers_per_gpu=0、shuffle=False、rand_mask=False
  - 排除以上后仍偏大、且前向 geo/depth 已对齐 → 多为 fp 地板经 cls 头/topk/MHA/时序递归放大（非随机性），见 §1.7：`marking_hm=0` 样本地板本就 >7%。属结构性底噪，非未固定随机性，勿再当随机性追。
  - 逐项 grep 验证改动落盘 + 必要时加打印对比中间 tensor → 修正 → 复跑

## §4 Phase 2 启动前必向用户确认（无默认值，未确认前不启动 Phase 2）
> Phase 1 只需源码根目录 + 启动命令 + 当前可登录端（通常调用时已给）。以下四项在用户**确认要进入 Phase 2 后**才问：
1. **另一端登录环境**：Phase 1 已登录端的对端主机 IP/端口/用户/密钥（用于 Phase 2 两端对比远程执行）。
2. **项目代码路径**：两端代码根目录；**路径是否在共享盘**（影响 dump 数据共享方式与 md5 抽检跨端可达性）。
3. **训练启动脚本**：沿用 Phase 1 的启动命令；确认两端 config 路径 / work_dir / env / `--omn_load_cfg` 一致。由用户提供，本 Skill 不预设。
4. **首步输入对齐方式**——二选一：
   - (a) **dump 首步数据**：`DUMP_WRITE` 产 `data_0.pkl`(+`data_1.pkl`)，`USE_DUMP_DATA` 两端加载，输入逐字节一致（最严格）。
   - (b) **只固定 shuffle**：不 dump，靠 `samples_per_gpu=1 + workers_per_gpu=0 + shuffle=False + rand_mask=False` 确定性数据管线保证两端首步数据一致（轻量，依赖数据管线无隐藏随机性）。**⚠ 前提**：必须先按 §2.9b 排查并固定数据集 `__init__`/`*DatasetHook` 内部 shuffle 与 `relative_offset`——`shuffle=False` 只控 DataLoader 采样器，**覆盖不到** dataset 内部 group 顺序/起始帧。若未排查，shuffle-only 极可能两端首步输入不同 → 前向 cls loss 偏大、反向梯度近正交（实测 126%）。无把握时优先用 (a) dump 法。

## §5 报告格式

### §5.1 代码修改点报告（Phase 1 交付物）
```
=== 随机性固定: 代码修改点报告 ===
seed: 1234  |  改动端: <NPU/GPU @host>  |  源码根: <path>

[文件] tools/train.py
  ① 训练入口 seed 块 (插入, ×1)
     before: <无>
     after : random.seed(1234)+np.random.seed(1234)+torch.manual_seed(1234)+cuda/npu manual_seed_all
             +msprobe seed_all(mode=True,rm_dropout=True)+use_deterministic_algorithms(warn_only=True)
             +cudnn.deterministic+CUBLAS_WORKSPACE_CONFIG
     复核: grep manual_seed(1234) ✓ | py_compile ✓

[文件] configs_v2/.../onemodel_dataset.py
  ① rand_mask: True→False (×1)   grep rand_mask=False ✓
  ② samples_per_gpu: 5/3→1 (×2 base+NPU)   grep samples_per_gpu.*1 ✓
  ③ workers_per_gpu: 5/3→0 (×2)   grep ✓
  ④ train shuffle: True→False (×1)   grep shuffle=False ✓

[文件] ... (逐文件同上)
  ① ... (×N)   grep ✓

=== 汇总 ===
改动文件: 12  |  edit 处: 63  |  py_compile: 全通过  |  冒烟: PASS (首步 loss=616.5039 已打印)
已知坑处理: npu_unique_dim→torch.unique (pixor_pre_process.py, 与随机性无关, 用户指示回退)
================================================================
Phase 1 完成。是否进入 Phase 2? (前向精度对齐 / 反向精度对齐 / 两者皆做 / 暂不对齐)
```

### §5.2 前向精度对齐报告（Phase 2，相对误差 `|gpu-npu|/|gpu|`）
```
=== 首步前向 loss 对齐报告 ===
随机性: 全部固定 (seed=1234 + cudnn/deterministic + CUBLAS + drop_out=0/gamma=0/grid_mask=False/rand_mask=False + samples_per_gpu=1/workers=0/shuffle=False + rand_like cpu + 首步输入对齐方式=<dump逐字节一致|shuffle确定性管线>)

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

### §5.3 反向精度对齐报告（Phase 2，逐参数相对误差）
```
=== 首步反向梯度对齐报告 ===
工具: resources/compare_grads.py  |  地板: ~7% (前向0.41%×~17x链式放大, <1% 不可达)

参数/层名               GPU(grad_norm)  NPU(grad_norm)  相对误差%   判定
backbone.layer1.conv    ...             ...             3.2        PASS(≤7%)
...
================================================================
verdict: PASS(全≤7%或落地板附近) / FAIL(超7%, 列出 + 倒查定位)
注: 反向梯度跨平台地板≈7%，若全部落在 5-9% 区间属正常底噪，非未固定随机性。
```

## §6 资源指针
- `resources/sample-randomness-patches.md` — Phase 1 随机性固定的 before/after 样例（可执行）+ §V grep 复核命令
- `resources/method-reference.md` — 完整环境/凭据/训练命令/修改清单/钩子/实测数据/工具索引
- `resources/compare_grads.py` — 反向梯度对比器（Phase 2 反向精度对齐用）
- `resources/compare_acts.py` — 逐层激活对比器（深度排查用）
- `resources/kilo-step-capture.py` — 千步 loss 捕获/对比器
