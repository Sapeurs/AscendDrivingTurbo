# 验收工具链（按项目改模块名）

这些脚本把"边拉边取验收"变成可复现实验，输出 `artifacts.json` 后交给
`scripts/verify_edge_fetch.py` 打分。它们假设工程是 demo 的 `drive_demo` 结构；
移植时把 `drive_demo.*` 换成你的包名，并保持配置 section 名称。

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

```bash
python -m drive_demo.tools.acceptance --source obs \
  --verify-script <skill>/scripts/verify_edge_fetch.py
```

离线（无凭据）：

```bash
EDGE_SECTION=EDGE_LOCAL python -m drive_demo.tools.acceptance \
  --source local --edge-section EDGE_LOCAL \
  --verify-script <skill>/scripts/verify_edge_fetch.py
```

## 约定

- 所有实验写 JSON 到 `reports/`，日志到 `reports/logs/`；
- 失败注入必须确定性（见 `data_fetcher/stores.py` 的 `FaultyStore`）；
- 每个实验独立进程运行，避免 NPU/缓存状态互相污染。
