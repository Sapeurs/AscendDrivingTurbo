# 验收工具链

这些脚本把"边拉边取验收"变成可复现实验，输出 `artifacts.json` 后交给
`scripts/verify_edge_fetch.py` 打分。脚本仅依赖 `templates/data_fetcher`
（拷到工程根目录、可 `import data_fetcher`）与同目录/`../adapters` 随附文件
（`edge_dataset.py`、`index_store.py`、`train_edge.py`，已做同目录兄弟导入），
可整体拷入你的工程，不需要任何额外包名；保持配置 section 名称（`LOCAL`/`EDGE`）即可。

| 脚本 | 产出 | 证明 |
| --- | --- | --- |
| `compare_samples.py` | `compare.json` | legacy / edge 样本逐元素一致 |
| `convergence_check.py` | `deterministic.json` | CPU 单线程下 loss 完全一致 |
| `bench_columns.py` | `columns.json` | 标签列/训练列字节比例 |
| `bench_prefetch.py` | `prefetch.json` | 顺序访问预取 P95 收益 |
| `fault_test.py` | `fault_resample.json` / `fault_fuse.json` | 重采样不中断、错误率熔断 |
| `acceptance.py` | `artifacts.json` + 调用 verify | 一键跑完并出报告 |

数据工程可先用 `templates/data_engineering/` 或 `run_data_engineering.sh` 完成（与验收解耦）。

## 运行

在目标工程根目录（存在 `configs/`、`data/`，且 `data_fetcher` 可导入）执行：

```bash
python acceptance.py --verify-script <skill>/scripts/verify_edge_fetch.py
```

离线（无凭据，`EDGE_SECTION` 指向本地 section）：

```bash
EDGE_SECTION=EDGE_LOCAL python acceptance.py --edge-section EDGE_LOCAL \
  --verify-script <skill>/scripts/verify_edge_fetch.py
```

也可直接运行本目录的 `acceptance.sh`（默认使用 skill 自带
`scripts/verify_edge_fetch.py`，可用环境变量 `EDGE_VERIFY` 覆盖）。

## 约定

- 所有实验写 JSON 到 `reports/`，日志到 `reports/logs/`；
- 失败注入必须确定性（见 `data_fetcher/stores.py` 的 `FaultyStore`）；
- 每个实验独立进程运行，避免 NPU/缓存状态互相污染。
