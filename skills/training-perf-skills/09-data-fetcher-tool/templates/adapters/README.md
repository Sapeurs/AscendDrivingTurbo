# 参考适配层（按项目改）

这三个文件是"边拉边取"的落地实现，作为改造参考，不是可直接安装的库。
它们只依赖 `templates/data_fetcher`（拷到工程根目录）与同目录兄弟文件
（`edge_dataset.py` 导入 `index_store.py`，`train_edge.py` 导入 `edge_dataset.py`），
三个文件保持同一目录即可直接运行；移植时保留结构，替换列名、统计目录与解码逻辑。

| 文件 | 作用 | 必改点 |
| --- | --- | --- |
| `index_store.py` | SQLite 索引缓存：内容指纹、rank0 构建、临时目录原子 rename、只读打开 | 表结构里的 `dat_name/ts/pack_key` 换成你的索引字段 |
| `edge_dataset.py` | `EdgeDataset`：懒加载 Fetcher、按列拉取、失败重采样 + skip、每样本落盘 worker 统计、可选预取 | 继承你的 `Dataset` 基类；`camera_columns`、`label_column`、解码函数 |
| `train_edge.py` | 训练入口：legacy/edge 双模式、NPU 设备、DataLoader、指标落盘 | 模型/优化器/日志；`--edge-section` 与配置 section |

一次性数据工程见 `templates/data_engineering/`（raw → 列式 Pack → 对象存储），不要把转换逻辑塞进训练循环。

## 接入顺序

1. 先把 `data_fetcher/`（`templates/data_fetcher`）放进工程，配置好 `data_fetcher.yaml`；
2. 用 `index_store.py` 替换"启动即下载/解压"的逻辑，确认索引目录里没有数据本体；
3. 按 `edge_dataset.py` 改 `__getitem__`，`columns` 只保留模型真实输入；
4. 用 `train_edge.py` 的 `--dataset edge` 分支接入训练，保留 legacy 分支做对照；
5. 跑 `templates/verification/` 的对比、故障注入、预取实验，再用
   `scripts/verify_edge_fetch.py` 打分。

## 验收口径

上述三个文件 + 配置 + 验证工具的组合即为一次完整落地，
`references/05-test-and-acceptance.md` 记录了验收口径，可作为落地样例。
