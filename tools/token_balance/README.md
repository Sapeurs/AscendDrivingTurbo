# token_balance —— 离线多模态 token 预估与均衡工具

`token_balance` 在 `balance_sample_source` 数据管线下，为每个样本估计 token 成本，并按成本把样本
分配到 `(dp_rank, accum_step)` 微批槽位，使每个 DP rank 跨 `accum_steps` 的 token 总和尽量相等。
工具与具体训练工程解耦：数据、媒体、模型族、真值、校准模型、均衡器均通过配置与
`custom:<module>:<func>` 钩子替换。

- 纯 CPU 估算，不加载任何模型权重，不依赖训练框架；
- 离线全量 LPT 与流式在线 LPT 两种模式；
- 单机 / 多机仅由 `world_size` 区分；
- 结果可复现：相同输入与配置得到完全一致的离线计划。

## 适用场景

- **多模态数据准备**：样本 token 成本差异大，需要按 DP rank 均匀切分，避免 rank 间等待与显存浪费；
- **离线规划**（`balance.mode: offline`）：数据集固定，生成一次计划后由训练侧按 `balance_sample_source` 复用；
- **流式打包**（`balance.mode: streaming`）：数据边到边分，按到达顺序在线贪心分配；
- **接入现有工程**：不改训练代码，通过 YAML 与 `custom:<module>:<func>` 替换数据读取、媒体加载、预估器、校准器和均衡器；
- **数据体检**：先用 `diagnose` 定位缺字段、缺分辨率/帧数、重复 ID 等问题。

不适用场景与精度边界见「11. 已知偏差与边界」。

## 1. 架构

```
CLI  diagnose | estimate | calibrate | plan | verify | all
 │
 ├─ config      YAML 默认值 / 校验 / 退出码
 ├─ data        reader(jsonl|parquet|custom) -> schema -> Sample
 ├─ media       loader(local|custom) + PIL 图片 / av·decord 视频
 ├─ estimate    ProxyEstimator 注册表(qwen) + TruthExtractor 注册表
 ├─ calibrate   strata 分箱 -> 分层抽样 -> 校准器(multiplicative|linear|custom)
 ├─ balance     LPT 离线/流式 + 随机基线（均衡器可插拔）
 ├─ verify      计划完整性 + CoV/max-mean + Spearman/Kendall/MAPE -> markdown
 └─ io          parquet / json 原子写
```

目录：

```
tools/token_balance/
├── pyproject.toml / requirements.txt
├── token_balance/
│   ├── cli.py  config.py  models.py  registry.py  errors.py  io_utils.py  synthetic.py
│   ├── data/{schema,reader,diagnose}.py
│   ├── media/{loader,image_backend,video_backend}.py
│   ├── estimate/{proxy,truth}.py
│   ├── calibrate/{strata,sampler,calibration,metrics}.py
│   ├── balance/{lpt,stats,baseline}.py
│   ├── verify/{verification,report}.py
│   └── examples/{config.yaml,run_all.sh,grid_eval.py}
└── tests/
```

## 2. 安装与依赖

```bash
cd tools/token_balance
pip install -r requirements.txt
# 可选：真值（只需 processor/tokenizer 小文件，不加载权重）
pip install "transformers==4.57.6"
# 可选：视频元数据解码
pip install "av==13.1.0"        # 或 decord
```

核心依赖全部 pin（numpy / pandas / pyarrow / PyYAML / scipy / pillow / pytest），
不依赖 Megatron、transformer-engine、apex、torch_npu 等训练栈。
`numpy` 仅用于合成数据与统计，视频后端缺失时，无分辨率/帧数元数据的视频会走
`default_*` 兜底并标记 `is_bad=True`。

## 3. 快速开始

```bash
cd tools/token_balance
bash token_balance/examples/run_all.sh
# 产物在 token_balance/examples/_work/，含 report.md
```

`run_all.sh` 依次执行：离线合成 5000 条多模态数据 -> diagnose -> estimate -> calibrate ->
plan -> verify。整个流程约 4 秒（CPU）。

手动分步：

```bash
export PYTHONPATH=$PWD
python -m token_balance --config token_balance/examples/config.yaml --mode diagnose  --out _work
python -m token_balance --config token_balance/examples/config.yaml --mode estimate  --out _work
python -m token_balance --config token_balance/examples/config.yaml --mode calibrate --out _work
python -m token_balance --config token_balance/examples/config.yaml --mode plan      --out _work
python -m token_balance --config token_balance/examples/config.yaml --mode verify    --out _work
```

`--mode all` 可一次跑完；没有真值时会自动跳过 calibrate。

### 退出码

| code | 含义 |
| --- | --- |
| 0 | 全部正常 |
| 1 | 配置 / schema 校验失败 |
| 2 | 媒体读取致命错误（`--strict-media` 时触发） |
| 3 | 均衡分配逻辑异常 / 中断 |
| 4 | 校验不通过（计划不完整或均衡劣于随机基线） |

告警只写日志，不改变退出码。

### 产物

| 文件 | 内容 |
| --- | --- |
| `diagnose_report.json` | 缺字段、缺分辨率、缺帧数、格式错误、重复 ID 统计 |
| `per_sample.parquet` | `sample_id, modality, tokens_proxy, tokens_real?, tokens_calibrated?, stratum, is_bad` |
| `calibration.json` | 全局/分箱校准参数 + 校准前后 Spearman/Kendall/MAPE |
| `balance_plan.parquet` | `sample_id, dp_rank, accum_step, slot, tokens` |
| `balance_stats.json` | per-rank / per-slot 统计、随机基线、CoV 对比 |
| `report.md` | 均衡前后指标、计划完整性、坏样本分组、排序质量 |

## 4. 配置

见 `token_balance/examples/config.yaml`，所有字段均有默认值：

```yaml
data:
  path: data/samples.jsonl          # 必填；相对路径相对 YAML 所在目录
  format: jsonl                     # jsonl | parquet | custom:mod:fn
  schema:
    text_field: text
    image_field: images
    video_field: videos
    id_field: id
    token_count_field: token_count
    real_tokens_field: tokens_real
    resolution_key: resolution
    frames_key: frames
    timestamps_key: timestamps
    dataset_field: dataset
  media:
    root: .
    loader: local                   # local | custom:mod:fn
proxy:
  patch_size: 16
  merge_size: 2
  temporal_patch_size: 2
  min_pixels: 3136
  max_pixels: 12845056
  image_resolution_cap: null
  min_side: 32
  default_image_tokens: 256
  default_video_frames: 8
  min_media_tokens: 1
  estimator: qwen                   # qwen | custom:mod:fn
  device: cpu                       # 仅记录；纯 CPU 计算，不会加载 torch 模型
processor:                          # 仅真值模式需要
  hf_path: null
  trust_remote_code: true
  revision: null
sampling:
  per_stratum: 500
  strata: [dataset, modality, res_bucket, frame_bucket]
  min_samples_per_stratum: 8
  seed: 0
  builder: default                  # default | custom:mod:fn
calibration:
  model: multiplicative             # multiplicative | linear | custom:mod:fn
  output: calibration.json
  fallback_global: true
balance:
  world_size: 8                     # = num_nodes * gpus_per_node
  accum_steps: 2
  seed: 0
  mode: offline                     # offline | streaming
  algorithm: lpt                    # lpt | custom:mod:fn
  baseline_random_plans: 3
report:
  output: report.md
```

媒体字段支持 `str` 路径，或 `{"path": ..., "resolution": [w,h], "frames": 8}`；
分辨率也接受 `{"width","height"}` / `{"w","h"}` / `"1920x1080"`。
元数据齐全时不打开媒体文件，离线验收不依赖图片/视频实体。

## 5. 算法与指标口径

### token 预估

- `factor = patch_size * merge_size`；
- `pre_resize`：先按 `image_resolution_cap` 缩长边，再按 `min_side` 放短边；
- `smart_resize`：取整到 factor 倍数；超过 `max_pixels` 按 `sqrt(HW/max_pixels)` 缩小并向下取整，
  低于 `min_pixels` 按比例放大并向上取整；约束 `H,W >= factor`、长宽比 <= 200；
- `image_tokens = (W'/factor) * (H'/factor)`；
- `video_tokens = image_tokens(单帧) * ceil(frames / temporal_patch_size)`；
- 文本：优先使用正整数 `token_count`，否则 `ceil(cjk + non_cjk/4)`，CJK 仅统计
  U+4E00–U+9FFF（不含全角标点）；
- 无分辨率 -> `default_image_tokens`；帧数未知 -> `default_video_frames`；
- 每个媒体项下限 `min_media_tokens`；几何异常回退默认值并标记 `is_bad=True`。

### 均衡

- 样本不可拆分；`slot = dp_rank * accum_steps + accum_step`；
- 唯一主指标：每个 rank 的所有槽位 token 之和 `rank_total`；
- 离线 LPT：按 cost 稳定降序，放入当前 `rank_total` 最小的 rank；平票取更小 `dp_rank`；
  同一 rank 内放入 `slot_total` 最小的槽，平票取更小 `accum_step`；
- 流式 LPT：按输入顺序在线贪心，同样的平票规则，不做全局重排；
- `CoV = std(rank_total)/mean(rank_total)`，`max/mean = max(rank_total)/mean(rank_total)`；
- 验收以「同一数据集下显著优于随机分配基线」为准，`CoV < 0.05` 只作参考。

## 6. 单机与多机

两者逻辑完全一致，只是 `world_size` 不同：

- 单机：`world_size = 本机 GPU 数`；
- 多机：`world_size = num_nodes * gpus_per_node`（全局 DP），计划离线生成一次后下发。

`verify` 会校验计划无重复、无丢失、槽位合法；`world_size=1` 时 CoV 恒为 0。

## 7. 诚实校准

- 分层键：`dataset / modality / res_bucket / frame_bucket`；
- 分层抽样：每层最多 `per_stratum` 条，seed 可复现；
- `multiplicative`：`real ≈ k * proxy`，最小二乘过原点；
- `linear`：`real ≈ a * proxy + b`；
- 层样本数不足时回退全局参数；
- 校准文件含校准前后 Spearman / Kendall / MAPE，`plan` 阶段自动套用。
- 真值来源：数据集 `tokens_real` 字段（metadata extractor），或 HuggingFace processor
  （`processor` extractor，仅需 processor 小文件），或 `custom:mod:fn`。

## 8. 四步适配法

### 换模型

```yaml
proxy:
  estimator: custom:my_pkgs.my_estimator:MyEstimator
```

```python
# my_estimator.py
class MyEstimator:
    def __init__(self, proxy_cfg): ...
    def estimate(self, sample):
        return {"text_tokens": 0, "image_tokens": 0, "video_tokens": 0,
                "tokens_proxy": 0, "is_bad": False, "error": ""}
```

真值侧同理：传入或注册 `custom:mod:fn`，返回 `float | None`。

### 换数据

```yaml
data:
  path: /data/my.jsonl          # 或 parquet / custom:mod:fn
  schema:
    text_field: caption
    image_field: image_list
    resolution_key: wh
```

自定义 reader 函数签名：`fn(data_config) -> Iterable[dict | Sample]`。

### 换媒体源

```yaml
data:
  media:
    loader: custom:my_pkgs.my_loader:load_meta
```

签名：`fn(media_item, media_config) -> dict{"width","height","frames","path"} | MediaItem`。
适合对象存储、数据库、带 sidecar 元数据的场景；返回完整元数据时不会触盘。

### 换均衡器

```yaml
balance:
  algorithm: custom:my_pkgs.my_balancer:factory
```

`factory(balance_config)` 返回对象，提供
`allocate(records, world_size, accum_steps) -> BalancePlan | Iterable[PlanRow]`。
默认 `lpt`；`mode: streaming` 选择在线贪心实现。

## 9. 实测结果

纯 CPU 运行，不依赖 GPU；合成数据 N=5000，真值经分层校准。
命令：

```bash
python token_balance/examples/grid_eval.py \
  --dataset token_balance/examples/_work/data/samples.jsonl \
  --calibration token_balance/examples/_work/calibration.json \
  --out token_balance/examples/_work
```

| world_size | accum_steps | 模式 | CoV | max/mean | 随机基线 CoV | CoV 降幅 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | offline | 0.0000 | 1.0000 | 0.0000 | - |
| 1 | 2 | offline | 0.0000 | 1.0000 | 0.0000 | - |
| 2 | 1 | offline | 0.0000 | 1.0000 | 0.0135 | 100.00% |
| 2 | 2 | offline | 0.0000 | 1.0000 | 0.0135 | 100.00% |
| 8 | 1 | offline | 0.0000 | 1.0000 | 0.1083 | 100.00% |
| 8 | 2 | offline | 0.0000 | 1.0000 | 0.1083 | 100.00% |
| 64 | 1 | offline | 0.0000 | 1.0000 | 0.4333 | 100.00% |
| 64 | 2 | offline | 0.0000 | 1.0000 | 0.4333 | 100.00% |
| 2 | 2 | streaming | 0.0033 | 1.0033 | 0.0135 | 75.45% |
| 8 | 2 | streaming | 0.0133 | 1.0206 | 0.1083 | 87.75% |
| 64 | 2 | streaming | 0.0897 | 1.2931 | 0.4333 | 79.29% |

端到端（`run_all.sh`，world_size=8、accum_steps=2）：

- 计划完整性：5000/5000，无重复、无丢失、无越界槽位；
- 均衡：CoV 0.0000，max/mean 1.0000，随机基线 CoV 0.1159；
- 排序质量：Spearman 0.9853 -> 0.9897，Kendall 0.9178 -> 0.9283，
  MAPE 0.5122 -> 0.2379；
- 坏样本（媒体元数据缺失、无解码后端）：252 条，占 token 5.1%，仍在计划内并单独统计；
- 全程约 4 秒。

## 10. 验证

```bash
cd tools/token_balance
PYTHONPATH=. python3 -m pytest -q      # 184 passed
bash token_balance/examples/run_all.sh # 端到端
python token_balance/examples/grid_eval.py ...  # W×A 网格
```

测试覆盖：

- `pre_resize` / `smart_resize` 边界（整除、max、min、长宽比、cap 为空/生效）；
- 文本 CJK/非 CJK/`token_count`；视频 `temporal_patch_size=1 vs 2` 的倍率差异；
- LPT 平票规则、确定性、完整性；N=5000、`world_size∈{1,2,8,64}`、`accum_steps∈{1,2}`
  下 CoV/max-mean 显著优于随机基线；流式可复现且优于随机基线；
- 校准恢复 `k`/`(a,b)`、分层回退、Spearman 不退化、mock processor 真值；
- 所有插件钩子（reader / loader / estimator / truth / strata / calibrator / balancer）；
- CLI 五种模式、`all` 聚合、退出码 0/1/2/4、计划确定性。

## 11. 已知偏差与边界

- `image_resolution_cap` 过小会低估大图；`temporal_patch_size` 与运行时不一致会造成视频成倍偏差；
- 文本字符代理相对真 tokenizer 有 ±20~30% 偏差，需用 `calibrate` 校正；
- 样本不可拆分：当单个样本成本超过 `总 token / world_size` 时，任何分配器都无法消除不均衡；
- 流式模式结果依赖到达顺序，不要求与离线 LPT 一致；
- 无视频解码后端时，缺帧数的视频按 `default_video_frames` 处理并标记坏样本；
- 估算不加载权重、不做前向，GPU 字段仅为兼容配置保留。