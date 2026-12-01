# 01 · 架构：四层分工与数据流

本文把"边拉边取"架构落成可操作的层次，并标注每一层在目标工程与本 skill 中的对应文件。
改造时只需要动"训练框架层"和"数据集逻辑层"的少量代码，拉取层与存储层通过配置切换。

## 1. 分层与职责

```
┌────────────────────────────────────────────────────────────────────┐
│ 训练框架层  PyTorch DataLoader / MMEngine BaseDataset               │
│  - 负责采样、批处理、多进程 worker                                   │
│  - 只认识一个 Dataset 接口：__getitem__ / prepare_data               │
└───────────────────────────────┬────────────────────────────────────┘
                                │ 索引条目 (dat, frame_id, columns)
┌───────────────────────────────▼────────────────────────────────────┐
│ 数据集逻辑层  dataset.py / 你的工程包/data/*.py                    │
│  - 启动时构建/打开轻量索引缓存（LMDB/SQLite）                         │
│  - __getitem__ 构造 lance_infos，调用 Fetcher，反序列化，业务增强     │
│  - 失败重采样 + skip；把监控指标落盘                                  │
└───────────────────────────────┬────────────────────────────────────┘
                                │ fetch_frame_data(dat, frame, infos)
┌───────────────────────────────▼────────────────────────────────────┐
│ 拉取工具层  data_fetcher/                                            │
│  - BaseDataFetcher：配置、重试、错误率熔断、线程池、统计             │
│  - PackDataFetcher / LanceDataFetcher / LmdbDataFetcher / Video      │
│  - 工厂 data_fetcher_creator(config, cloud_identifier, data_source)  │
└───────────────────────────────┬────────────────────────────────────┘
                                │ head / range read / take / get_frame
┌───────────────────────────────▼────────────────────────────────────┐
│ 存储后端层  OBS / S3 / NAS / 本地目录 / Lance 文件                 │
└────────────────────────────────────────────────────────────────────┘
```

真实项目的对应关系：

| 层 | 目标工程现有代码 | 本 skill 对应文件 |
| --- | --- | --- |
| 训练框架 | `FrameTemporalDatasetLmdb(BaseDataset)`，`dataset.py` | `templates/adapters/edge_dataset.py` 的 `EdgeDataset` |
| 索引 | `load_data_list` 的 LMDB 缓存，`dataset.py` | `templates/adapters/index_store.py` |
| 拉取入口 | `prepare_data` 调 `self.data_fetcher.fetch_frame_data`，`dataset.py` | `EdgeDataset.__getitem__` |
| Fetcher 基类 | `base_data_fetcher.py` `BaseDataFetcher` | `data_fetcher/base.py` |
| 策略实现 | `lance_data_fetcher.py` `LanceDataFetcher` | `data_fetcher/fetcher.py` |
| 工厂 | `_utils/misc.py` `data_fetcher_creator` | `data_fetcher/factory.py` |
| 配置 | `data_fetcher_config.py` `DefaultDataFetcherConfig` | `data_fetcher/config.py` |
| 后端 | `remote_lance.dataset` / `lmdb_client.Client` | `data_fetcher/stores.py`（OBS Range / Local） |

## 2. 索引与数据本体分离

这是整个方案成立的基石。

- **索引**：`dat_name`、`frames`（timestamp → row_id）、`version`、`tag`、`sensor_cfg`。
  单个 DAT 几 KB；百万帧量级也只有 GB 级。访问频繁、随机，适合本地 LMDB/SQLite。
- **本体**：图像 JPEG、点云、标签 pickle、OCC 字节。单帧数 MB，只在 `__getitem__` 时拉取。

索引构建的三条硬规则（照抄生产实现即可）：

1. **指纹缓存**：`md5(ann_file 列表或内容)` 作为目录名，数据版本切换自动失效；
2. **rank0 写、其他 rank 读**：`get_rank()==0` 构建，`dist.barrier()` 同步；
3. **原子替换**：先写 `/tmp` 临时目录，`fsync` 后 `os.rename` 到正式目录，避免半成品被读到。

`dataset.py` 是完整示例；`templates/adapters/index_store.py` 是 SQLite 版最小实现。

## 3. 一次 `__getitem__` 的完整时序

```
DataLoader worker
  └─ EdgeDataset.__getitem__(idx)
       ├─ 从索引取 (dat_name, ts, pack_key)
       ├─ 可选：prefetch 下一帧（顺序访问才有意义）
       ├─ fetcher.fetch_frame_data(dat, ts, [(pack_key, columns)])
       │    ├─ _build_frame_index → DataFrameIndex(strategy=getframe/rowid)
       │    ├─ dynamic_expand_threads_pool(n_columns)
       │    ├─ 每个 column 并发：store.head + 合并 Range read
       │    ├─ 失败：error_count++ → 超过阈值 RuntimeError（熔断）
       │    └─ 统计：source_counter[column][source]++、慢拉取、bytes
       ├─ pickle.loads → 图像解码 / 标签
       ├─ 业务后处理（坐标转换、地图过滤、增强）
       └─ 失败重采样：random.randrange → 重试，返回时 skip=True
```

目标工程中的对应位置：`dataset.py prepare_data`、`lance_data_fetcher.py _fetch`、
`lance_data_fetcher.py _fetch_frame_data_impl`、`dataset.py randomly_resample`。

## 4. 为什么只拉"列"就够

Lance 列式 + 一次只取需要的列。三个典型场景：

| 场景 | 需要的列 | 相对全帧 |
| --- | --- | --- |
| 训练（3 路相机 + 标签） | `cam_front, cam_front_left, cam_front_right, label` | ~40-60% |
| 验证/统计 | `label` | < 1% |
| OCC 辅助任务 | `occ` | 视数据而定 |

本 skill 的 `data_fetcher/pack.py` 把每帧的列按顺序存放，并记录每列的 `(offset, length)`；读取时把
相邻列合并成少量 Range 请求。`templates/verification/bench_columns.py` 直接量出这三个比例。

## 5. 多环境、多后端的边界

- **环境差异**（AK/SK、endpoint、NAS 挂载）只存在于 `config.py` 的 section 覆盖，不进业务代码；
- **后端差异**（Lance / LMDB / Pack / OBS / 本地）只存在于 `stores.py` + `_fetch`，不进 Dataset；
- **训练代码对二者零感知**：`data_fetcher_creator(config, cloud_identifier, data_source)` 一行切换。

这也是本架构的扩展性目标：新增后端 = 继承 `BaseDataFetcher` + 实现 `_fetch` + 工厂加分支；
新增云环境 = 配置加 section。
