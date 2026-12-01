# 05 · 验收：artifacts、阈值与报告

验收的原则：**每一项结论都有可复现的命令和原始数据**，不靠"我看了一眼日志"。
驱动脚本产出 `artifacts.json`，`verify_edge_fetch.py` 打分并生成 markdown，二者都进仓库/报告。

## 1. 一次完整验收要跑什么

| # | 实验 | 证明什么 | 参考命令 |
| --- | --- | --- | --- |
| 1 | 单元测试 | Pack 读写/列裁剪/重试/熔断/索引 | `python -m unittest discover -s tests -v` |
| 2 | 本地数据准备 | "先落盘"的 raw 帧 → 列式 Pack | `python <skill>/templates/data_engineering/build_packs.py --raw data/local --out data/packs` |
| 3 | 基线训练 | 本地 JPEG 精度/耗时基准 | `python <skill>/templates/adapters/train_edge.py --dataset legacy` |
| 4 | 改造后训练 | 收敛一致、磁盘/启动 | `python <skill>/templates/adapters/train_edge.py --dataset edge` |
| 5 | 热索引 | 第二次启动不重建 | `--epochs 0` 连跑两次 |
| 6 | 样本一致性 | 两条路径逐元素相等 | `python <skill>/templates/verification/compare_samples.py` |
| 7 | CPU 确定性 | 同输入同顺序 loss 完全一致 | `python <skill>/templates/verification/convergence_check.py` |
| 8 | 列裁剪 | 标签/训练列字节比例 | `python <skill>/templates/verification/bench_columns.py` |
| 9 | 5% 缺失 | 重采样不中断 | `python <skill>/templates/verification/fault_test.py --mode resample --fail-rate 0.05` |
| 10 | 12% 缺失 | 错误率熔断 | `python <skill>/templates/verification/fault_test.py --mode fuse` |
| 11 | 预取 | 顺序访问 P50 下降 | `python <skill>/templates/verification/bench_prefetch.py` |
| 12 | 磁盘扫描 | 无数据本体 | `find cache -name '*.jpg' ...` |
| 13 | 2 卡（可选） | 索引只建一次、样本不重叠 | `torchrun --nproc_per_node=2 <skill>/templates/adapters/train_edge.py ...` |

一键：

```bash
python <skill>/templates/verification/acceptance.py \
  --verify-script <skill>/scripts/verify_edge_fetch.py
```

## 2. artifacts.json 结构

```json
{
  "meta": {"repo": "...", "host": "...", "time": "...", "source": "obs", "python": "3.11.10"},
  "steps": [{"name": "train_edge", "ok": true, "exit_code": 0, "seconds": 37.1}],
  "failures": [],
  "prepare":   {"seconds": 8.7, "files": 1702, "disk_bytes": 10222592},
  "baseline":  {"startup_seconds": 0.002, "disk_bytes": 10284288, "final_loss": 0.3726, "final_acc": 0.7737},
  "edge":      {"startup_seconds": 0.8,  "disk_bytes": 52224,   "final_loss": 0.3943, "final_acc": 0.7590,
                "worker_stats": {"fetch_total": 720, "error_ratio": 0.0, "slow_ratio": 0.0,
                                 "bytes_read": 13346624, "source_ratios": {"cam_front": {"image_bucket": 1.0}}}},
  "warm_startup": {"startup_seconds": 0.04},
  "compare":   {"samples": 30, "images_equal": true, "labels_equal": true, "max_abs_diff": 0.0, "passed": true},
  "deterministic": {"baseline_loss": 0.777648, "edge_loss": 0.777648, "abs_delta": 0.0, "passed": true},
  "columns":   {"avg_full_frame_bytes": 42480,
                "label_only": {"bytes_per_sample": 51.0, "ratio": 0.0012},
                "train_columns": {"bytes_per_sample": 18440.6, "ratio": 0.4341}},
  "fault_resample": {"skip_ratio": 0.05, "crashed": false, "passed": true},
  "fault_fuse":     {"fused": true, "message": "error rate ... exceeds threshold ...", "passed": true},
  "prefetch":  {"without_prefetch": {"p95": 54.6}, "with_prefetch": {"p95": 36.1},
                "p95_improvement": 0.34, "passed": true},
  "disk": {"edge_cache_bytes": 52224, "edge_cache_suffixes": {".jpg": 0, ".pkl": 0, ".fpk": 0}, "raw_cache_bytes": 10222592},
  "index_build_count": 1
}
```

## 3. 阈值（可在 verify 命令行覆盖）

| 检查 | 默认阈值 | 说明 |
| --- | --- | --- |
| 步骤全部成功 | 无失败 | 任一实验失败即不通过 |
| 样本逐元素一致 | `max_abs_diff <= 1e-6`，≥20 样本 | 两条路径必须可互换 |
| CPU 确定性 loss | 绝对差 ≤ 1e-4 | 排除 NPU 原子操作噪声 |
| loss 一致（NPU） | 相对差 ≤ 20% | 小数据集 + 硬件非确定性（同配置重复跑可达 ±10%） |
| acc 一致 | 绝对差 ≤ 0.05 | 小数据集噪声 |
| 本地盘 | ≤ 5 MiB，且 0 个 `.jpg/.pkl/.fpk` | 仅索引 |
| 标签列 | ≤ 10% 全帧 | 列裁剪 |
| 训练列 | ≤ 60% 全帧 | 列裁剪 |
| 重采样 | 1%–30% skip，且不崩 | 注入 1%-5% |
| 熔断 | `RuntimeError` 且消息含 error rate | 注入 12% |
| 预取 P50 | 下降 ≥ 10%（P95 仅记录） | 顺序访问场景；P95 受网络抖动影响大 |
| 热启动 | ≤ 1.0 s | 索引命中 |
| 每帧字节 | ≤ 全帧 × 训练列比例 × 1.3 | 防重复拉取 |
| 错误率 | ≤ 1% | 正常网络 |
| 原始工程落盘 | 基线数据 ≥ 50% 数据集且 ≥ 10× 索引 | 证明基线确实是本地全量 |
| 索引构建次数 | ≤ 1 | 多 rank 只建一次 |

## 4. 故障注入怎么做才可信

- **确定性**：按 `crc32(seed:key)` 选失败对象，所有进程看到同一批坏 key；
- **分层注入**：`FaultyStore` 只包 store 层，不改 Fetcher/Dataset，证明被测代码本身有容错；
- **两个方向**：低比例验证"不中断"，高比例验证"熔断"；只测一个方向不算通过；
- **校验 skip 真的生效**：断点/日志确认 `skip=True` 的样本没有进 loss（参考 demo 的 mask）。

## 5. 报告模板

```markdown
# 边拉边取改造测试报告

## 结论
- 通过：N/M
- 本地盘：X MiB -> Y KiB
- 启动：本地数据准备 A s -> 热索引 B s
- 字节：标签列 C%、训练列 D%
- 收敛：loss 基线 E / 改造 F；acc 基线 G / 改造 H

## 环境
镜像、NPU、OS、Python、torch/torch_npu、OBS endpoint/bucket/prefix（不含 AK/SK）

## 命令与原始数据
（附 artifacts.json、日志、commit hash）

## 失败项与遗留风险
（没有就写"无"；有则写影响面与下一步）
```

## 6. 常见失败排查

| 现象 | 可能原因 | 处理 |
| --- | --- | --- |
| `compare` 不一致 | 两边解码/缩放参数不同；索引顺序不同 | 统一 `model_size`、按 `idx` 对齐 |
| 字节核算偏高 | 请求了多余列；预取重复；每次重建 reader | 查 `lance_infos`、`prefetch_issued`、reader 缓存 |
| 热启动仍慢 | 指纹变化导致重建；缓存目录被清 | 打印 `ann` 指纹与索引目录 |
| 熔断没触发 | `fetch_total < FUSE_MIN_SAMPLES` | 测试里调小该值或跑够样本 |
| 2 卡重复建索引 | rank 判断错；barrier 在 build 前 | 按 `02` 第 3 步顺序执行 |
| 预取无收益 | 随机访问；预取目标不可知 | 只在顺序场景启用，或改用 batch 级预取 |
