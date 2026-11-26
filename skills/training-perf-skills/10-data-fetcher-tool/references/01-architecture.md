# 01 · 架构：四层分工与数据流

本文把《边拉边取.md》第三章的架构落成可操作的层次，并标注每一层在真实代码与本 skill
参考实现中的对应物。改造时只需要动"训练框架层"和"数据集逻辑层"的少量代码，拉取层与存储层
通过配置切换。

## 1. 分层与职责

```
┌────────────────────────────────────────────────────────────────────┐
│ 训练框架层  PyTorch DataLoader / MMEngine BaseDataset               │
│  - 负责采样、批处理、多进程 worker                                   │
│  - 只认识一个 Dataset 接口：__getitem__ / prepare_data               │
└───────────────────────────────┬────────────────────────────────────┘
                                │ 索引条目 (dat, frame_id, columns)
┌───────────────────────────────▼────────────────────────────────────┐
│ 数据集逻辑层  dataset.py / drive_demo/data/*.py                     │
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
│ 存储后端层  OBS / S3 / CAFS / PFS / 本地目录 / Lance 文件            │
└────────────────────────────────────────────────────────────────────┘
```

真实项目的对应关系：

| 层 | 真实代码 | 本 skill 参考实现 |
| --- | --- | --- |
| 训练框架 | `DATFrameTemporalDatasetLmdb2(BaseDataset)`，`dataset.py:229` | `drive_demo.data.EdgeDataset` |
| 索引 | `load_data_list` 的 LMDB 缓存，`dataset.py:1013-1288` | `drive_demo/data/index_store.py` |
| 拉取入口 | `prepare_data` 调 `self.data_fetcher.fetch_frame_data`，`dataset.py:5186+` | `EdgeDataset.__getitem__` |
| Fetcher 基类 | `base_data_fetcher.py:37` `BaseDataFetcher` | `data_fetcher/base.py` |
| 策略实现 | `lance_data_fetcher.py:135` `LanceDataFetcher` | `data_fetcher/fetcher.py` |
| 工厂 | `_utils/misc.py:6` `data_fetcher_creator` | `data_fetcher/factory.py` |
| 配置 | `data_fetcher_config.py:3` `DefaultDataFetcherConfig` | `data_fetcher/config.py` |
| 后端 | `cafs_lance.dataset` / `lmdb_sdk.Client` | `data_fetcher/stores.py`（OBS Range / Local） |

## 2. 索引与数据本体分离

这是整个方案成立的基石（文档 §3.3、§4.1）。

- **索引**：`dat_name`、`frames`（timestamp → row_id）、`version`、`tag`、`sensor_cfg`。
  单个 DAT 几 KB；百万帧量级也只有 GB 级。访问频繁、随机，适合本地 LMDB/SQLite。
- **本体**：图像 JPEG、点云、标签 pickle、OCC 字节。单帧数 MB，只在 `__getitem__` 时拉取。

索引构建的三条硬规则（照抄生产实现即可）：

1. **指纹缓存**：`md5(ann_file 列表或内容)` 作为目录名，数据版本切换自动失效；
2. **rank0 写、其他 rank 读**：`get_rank()==0` 构建，`dist.barrier()` 同步；
3. **原子替换**：先写 `/tmp` 临时目录，`fsync` 后 `os.rename` 到正式目录，避免半成品被读到。

`dataset.py:1057-1231` 是完整示例；`drive_demo/data/index_store.py` 是 SQLite 版最小实现。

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

对应生产代码：`dataset.py:5186 prepare_data`、`lance_data_fetcher.py:257 _fetch`、
`lance_data_fetcher.py:383 _fetch_frame_data_impl`、`dataset.py:6851 randomly_resample`。

## 4. 为什么只拉"列"就够

Lance 列式 + 一次只取需要的列（文档 §4.2）。三个典型场景：

| 场景 | 需要的列 | 相对全帧 |
| --- | --- | --- |
| 训练（3 路相机 + 标签） | `cam_front, cam_front_left, cam_front_right, label` | ~40-60% |
| 验证/统计 | `label` | < 1% |
| OCC 辅助任务 | `occ` | 视数据而定 |

参考实现里 `FramePack` 把每帧的列按顺序存放，并记录每列的 `(offset, length)`；读取时把
相邻列合并成少量 Range 请求。`00` 里的 `drive_demo/tools/bench_columns.py` 直接量出这三个比例。

## 5. 多环境、多后端的边界

- **环境差异**（AK/SK、endpoint、PFS 挂载）只存在于 `config.py` 的 section 覆盖，不进业务代码；
- **后端差异**（Lance / LMDB / Pack / OBS / 本地）只存在于 `stores.py` + `_fetch`，不进 Dataset；
- **训练代码对二者零感知**：`data_fetcher_creator(config, cloud_identifier, data_source)` 一行切换。

这也是文档 §5.1/§5.3 的扩展性结论：新增后端 = 继承 `BaseDataFetcher` + 实现 `_fetch` + 工厂加分支；
新增云环境 = 配置加 section。

## 6. 与文档章节的索引

| 文档 | 主题 | 本 skill |
| --- | --- | --- |
| §3.1-3.2 | 四层架构、模块职责 | 本文 §1 |
| §3.3 | 索引/本体分离、原子缓存 | 本文 §2，`02` 第 3 步 |
| §3.4 | prepare_data 入口 | 本文 §3，`02` 第 4 步 |
| §3.5-3.7 | 工厂、基类、三种策略 | `03-fetcher-api.md` |
| §3.8-3.9 | 监控、预取 | `03` §5-6，`05` 验收 |
| §3.11 | 多环境配置 | `04-config-and-secrets.md` |
| §4.5-4.7 | 容错、skip、监控 | `02` 第 4/6 步，`05` |
| §4.12 | 多进程建索引 | `02` 第 3 步 |
