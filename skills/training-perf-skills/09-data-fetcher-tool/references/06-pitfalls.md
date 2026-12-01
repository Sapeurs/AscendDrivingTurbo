# 06 · 工程实践中的坑与规避写法

以下问题归纳自类似 `data_fetcher/`、`dataset.py` 结构的训练工程（文件名为示意），
改造时要么修掉，要么在移植时绕开。

## 1. 包不可独立导入

`data_fetcher/__init__.py` 导入 `.utils.misc`，但目录名是 `_utils/`；
`base_data_fetcher.py` 又用绝对路径 `from 你的包名.data_fetcher...` 导入配置。
后果：把包拷到别的工程直接 `import data_fetcher` 会失败。

**修法**：统一相对导入（`.config`、`._utils.misc`），或保留包名并安装为可导入模块。
本 skill 的 `data_fetcher/` 全部使用相对导入。

## 2. 凭据硬编码

`data_fetcher_config.py` 多处直接写死各环境 AK/SK；`dataset.py` 还有第二套。
后果：仓库即泄露，无法按环境轮换，无法做最小权限。

**修法**：见 `04-config-and-secrets.md`；代码里只留私有字段，日志/`repr` 永不输出。

## 3. 错误率语义与重试不对称

`base_data_fetcher.py`：

- `error_count / fetch_frame_data_total_count` 的分母是"帧数"，但 `error_count` 在通用异常分支
  里按 **attempt** 累加，重试多时比例可 > 1；
- `OSError/ValueError/IndexError/EOFError` 分支计数后**立即 raise**，`GET_FRAME_MAX_RETRIES` 对
  数据错误不生效；
- 熔断条件 `fetch_frame_data_total_count > 1000` 写死，小数据集/测试永远不触发。

**修法**：分母用 `max(total,1)`；数据错误与系统错误分开计数；`FUSE_MIN_SAMPLES` 可配置。
本 skill 已按此修正（`data_fetcher/base.py`）。

## 4. LMDB 后端的两处致命错误

- `lmdb_data_fetcher.py`：`raise self.logger.error(...)` 抛的是 `None`，真实异常被吞，
  调用方拿到 `TypeError`；
- `lmdb_data_fetcher.py`：`self.nas_name = self.nas_list[0]`，而基类在 `NO_NAS=True` 时不创建
  `self.nas_list`，无 NAS 环境直接 `AttributeError`。

**修法**：`raise RuntimeError(...) from e`；NAS 相关字段做可选处理，无 NAS 时用 `None`。

## 5. `_build_frame_index` 靠类型猜模式

`lance_data_fetcher.py` 用 `(list/str, ...)` 的模式表判断 single/multi。
`(str, str, list)` 既可能是单帧（dat, frame, infos），也可能是 multi（dat, frame_id, infos）；
`(list, str)` 被解释为 multi（infos, dat_name），语义反直觉。新增参数或传 numpy 字符串会直接
`TypeError`。

**修法**：拆成 `fetch_frame_data` / `fetch_multi_frame_data` 两个明确接口，或加显式 `mode=`
关键字；不要靠类型推断。

## 6. 线程池只扩不缩

`base_data_fetcher.py`：`dynamic_expand_threads_pool` 在需要更多列时 `shutdown(wait=True)`
再新建，之后永不回收。worker 进程长跑时线程数只增不减；`shutdown` 还会阻塞当前拉取。

**修法**：固定上限、按需扩容但不重建；或使用共享池 + 信号量；进程退出时 `shutdown`。

## 7. 重采样无上限、随机源未按 worker 隔离

`dataset.py`：`prepare_data` 失败后 `return self.prepare_data(self.randomly_resample(idx))`，
没有次数上限；连续坏帧会栈溢出。`np.random` 未按 DataLoader worker 设种子，多 worker 可能重复采样。

**修法**：重采样次数上限 + 超过抛错；`worker_init_fn` 里 `np.random.seed(seed+worker_id)`；
`skip` 标记必须传到下游。

## 8. `fetch_multi_frame_data` 与实现签名不匹配

`base_data_fetcher.py` 让 `fetch_multi_frame_data` 调用 `_fetch_frame_data_impl`，
但 Lance 的多帧实现需要 `(lance_infos, dat_name, frame_id_list)`，与单帧签名不同；
且它和 `fetch_frame_data` 各自 `total_count += 1`，批量调用会重复计数。

**修法**：多帧单独实现 `_fetch_multi_frame_data_impl`，计数在统一入口做一次。

## 9. `cloud_identifier` 被写死

`dataset.py`：`if self.use_remote_s3_platform: cloud_identifier='REMOTE_S3' else: raise`。
换云、换测试环境必须改代码。

**修法**：把 `cloud_identifier` 作为 Dataset 参数（默认从环境变量读），配置 section 决定差异。

## 10. 硬编码路径

`dataset.py` 中 `cache_dir='/mnt/nas_a/...'`、`sensor_cfg_lmdb='/mnt/nas_b/...'`、
`cur_cache_dir=Path('/tmp/cache/lmdb/demo_cache')`。
后果：换机器/容器必挂；`/tmp` 容量小且重启丢失。

**修法**：全部走配置；索引缓存放持久盘；提供 env 覆盖。

## 11. 索引读取的 O(n) 属性

`dataset.py` 的 `num_all_imgs` 对每个样本调用 `get_data_info`，百万帧时是 O(n²) 级
索引访问；`get_data_info` 每次都从 LMDB 取 `dat_dict`，没有进程内缓存。

**修法**：启动时一次性统计并缓存；`dat_dict` 做 LRU 缓存（按 dat_id）。

## 12. 预取的进程池风险

`lance_data_fetcher.py`：`SingletonProcessPool` 用 `multiprocessing.Pool`
绕 Lance fork 死锁。它在 fork 后继承父进程的锁/句柄；在 NPU + 多线程 + HCCL 环境下，
fork 可能复制已初始化的 device context，导致卡死或重复初始化。

**修法**：训练主进程不 fork；预取用线程池 + 在飞 future 等待（`edge_dataset.py`）；
必须用进程池时，在 `fork` 前确保没有初始化 NPU/CUDA 上下文，或用 `spawn`。

## 13. `VideoDataFetcher` 的状态复用

`video_data_fetcher.py`：`_init_containers` 只要 `self.containers` 非空就直接返回；
`current_data_stats` 在循环里被最后一个 future 覆盖，多路相机时来源统计只保留一路。
解码失败只 `force_seek`，不重试。

**修法**：按 `(lance_path, columns)` 维度管理容器；source 按相机聚合；失败走重试/重采样。

## 移植检查表

- [ ] 相对导入，包可独立 `import`
- [ ] 凭据不在代码/日志/git
- [ ] 错误率分母安全、阈值可配
- [ ] LMDB 无 NAS 路径可运行
- [ ] 单帧/多帧接口分离，不靠类型猜
- [ ] 线程池有上限、退出可回收
- [ ] 重采样有上限、worker 随机种子隔离
- [ ] `cloud_identifier`、缓存路径、sensor_cfg 全部配置化
- [ ] 索引读取有缓存，避免 O(n²)
- [ ] 预取不 fork 已初始化 device 的进程
