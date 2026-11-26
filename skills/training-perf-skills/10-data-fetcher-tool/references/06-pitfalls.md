# 06 · 真实代码里的坑（含行号）与规避写法

以下问题来自 `data_fetcher/` 与 `dataset.py` 的实际代码，改造时要么修掉，要么在移植时绕开。
行号以本仓库随附的副本为准。

## 1. 包不可独立导入

`data_fetcher/__init__.py:1` 导入 `.utils.misc`，但目录名是 `_utils/`；
`base_data_fetcher.py:8` 又用绝对路径 `from ai_infra_tools.data_fetcher...` 导入配置。
后果：把包拷到别的工程直接 `import data_fetcher` 会失败。

**修法**：统一相对导入（`.config`、`._utils.misc`），或保留包名并安装为可导入模块。
本 skill 的参考实现全部使用相对导入。

## 2. 凭据硬编码

`data_fetcher_config.py:47-49` 与 `:71-89` 直接写死 CAFS AK/SK；`dataset.py:140-155` 还有第二套。
后果：仓库即泄露，无法按环境轮换，无法做最小权限。

**修法**：见 `04-config-and-secrets.md`；代码里只留私有字段，日志/`repr` 永不输出。

## 3. 错误率语义与重试不对称

`base_data_fetcher.py:206-237`：

- `error_count / fetch_frame_data_total_count` 的分母是"帧数"，但 `error_count` 在通用异常分支
  里按 **attempt** 累加，重试多时比例可 > 1；
- `OSError/ValueError/IndexError/EOFError` 分支计数后**立即 raise**，`GET_FRAME_MAX_RETRIES` 对
  数据错误不生效；
- 熔断条件 `fetch_frame_data_total_count > 1000` 写死，小数据集/测试永远不触发。

**修法**：分母用 `max(total,1)`；数据错误与系统错误分开计数；`FUSE_MIN_SAMPLES` 可配置。
参考实现已按此修正（`data_fetcher/base.py`）。

## 4. LMDB 后端的两处致命错误

- `lmdb_data_fetcher.py:44`：`raise self.logger.error(...)` 抛的是 `None`，真实异常被吞，
  调用方拿到 `TypeError`；
- `lmdb_data_fetcher.py:11`：`self.pfs_name = self.pfs[0]`，而基类在 `NO_PFS=True` 时不创建
  `self.pfs`，无 PFS 环境直接 `AttributeError`。

**修法**：`raise RuntimeError(...) from e`；PFS 相关字段做可选处理，无 PFS 时用 `None`。

## 5. `_build_frame_index` 靠类型猜模式

`lance_data_fetcher.py:326-381` 用 `(list/str, ...)` 的模式表判断 single/multi。
`(str, str, list)` 既可能是单帧（dat, frame, infos），也可能是 multi（dat, frame_id, infos）；
`(list, str)` 被解释为 multi（infos, dat_name），语义反直觉。新增参数或传 numpy 字符串会直接
`TypeError`。

**修法**：拆成 `fetch_frame_data` / `fetch_multi_frame_data` 两个明确接口，或加显式 `mode=`
关键字；不要靠类型推断。

## 6. 线程池只扩不缩

`base_data_fetcher.py:101-107`：`dynamic_expand_threads_pool` 在需要更多列时 `shutdown(wait=True)`
再新建，之后永不回收。worker 进程长跑时线程数只增不减；`shutdown` 还会阻塞当前拉取。

**修法**：固定上限、按需扩容但不重建；或使用共享池 + 信号量；进程退出时 `shutdown`。

## 7. 重采样无上限、随机源未按 worker 隔离

`dataset.py:6851-6887`：`prepare_data` 失败后 `return self.prepare_data(self.randomly_resample(idx))`，
没有次数上限；连续坏帧会栈溢出。`np.random` 未按 DataLoader worker 设种子，多 worker 可能重复采样。

**修法**：重采样次数上限 + 超过抛错；`worker_init_fn` 里 `np.random.seed(seed+worker_id)`；
`skip` 标记必须传到下游。

## 8. `fetch_multi_frame_data` 与实现签名不匹配

`base_data_fetcher.py:246-248` 让 `fetch_multi_frame_data` 调用 `_fetch_frame_data_impl`，
但 Lance 的多帧实现需要 `(lance_infos, dat_name, frame_id_list)`，与单帧签名不同；
且它和 `fetch_frame_data` 各自 `total_count += 1`，批量调用会重复计数。

**修法**：多帧单独实现 `_fetch_multi_frame_data_impl`，计数在统一入口做一次。

## 9. `cloud_identifier` 被写死

`dataset.py:599-603`：`if self.use_zhisuan_platform: cloud_identifier='ZHISUAN' else: raise`。
换云、换测试环境必须改代码。

**修法**：把 `cloud_identifier` 作为 Dataset 参数（默认从环境变量读），配置 section 决定差异。

## 10. 硬编码路径

`dataset.py:276` `cache_dir='/mnt/vepfs/...'`、`:399` `sensor_cfg_lmdb='/mnt/pfs/...'`、
`:1065` `cur_cache_dir=Path('/tmp/cache/lmdb/test4')`。
后果：换机器/容器必挂；`/tmp` 容量小且重启丢失。

**修法**：全部走配置；索引缓存放持久盘；提供 env 覆盖。

## 11. 索引读取的 O(n) 属性

`dataset.py:6902-6905` 的 `num_all_imgs` 对每个样本调用 `get_data_info`，百万帧时是 O(n²) 级
索引访问；`get_data_info` 每次都从 LMDB 取 `dat_dict`，没有进程内缓存。

**修法**：启动时一次性统计并缓存；`dat_dict` 做 LRU 缓存（按 dat_id）。

## 12. 预取的进程池风险

`lance_data_fetcher.py:19-32, 437-442`：`SingletonProcessPool` 用 `multiprocessing.Pool`
绕 Lance fork 死锁。它在 fork 后继承父进程的锁/句柄；在 NPU + 多线程 + HCCL 环境下，
fork 可能复制已初始化的 device context，导致卡死或重复初始化。

**修法**：训练主进程不 fork；预取用线程池 + 在飞 future 等待（参考实现）；
必须用进程池时，在 `fork` 前确保没有初始化 NPU/CUDA 上下文，或用 `spawn`。

## 13. `VideodataFetch` 的状态复用

`video_data_fetcher.py:93-115`：`_init_containers` 只要 `self.containers` 非空就直接返回；
`current_data_stats` 在循环里被最后一个 future 覆盖，多路相机时来源统计只保留一路。
解码失败只 `force_seek`，不重试。

**修法**：按 `(lance_path, columns)` 维度管理容器；source 按相机聚合；失败走重试/重采样。

## 14. 文档与代码不一致处（改造时以代码为准）

- 文档 §3.13 的 `randomly_resample` 用 `np.random.randint`，代码实际 `dataset.py:6864` 同；
- 文档称错误阈值默认 5%，代码 `data_fetcher_config.py:32` 同，但熔断需要 >1000 次；
- 文档 §3.11 配置示例的 AK/SK 是占位符，真实文件里是明文——不要照抄。

## 移植检查表

- [ ] 相对导入，包可独立 `import`
- [ ] 凭据不在代码/日志/git
- [ ] 错误率分母安全、阈值可配
- [ ] LMDB 无 PFS 路径可运行
- [ ] 单帧/多帧接口分离，不靠类型猜
- [ ] 线程池有上限、退出可回收
- [ ] 重采样有上限、worker 随机种子隔离
- [ ] `cloud_identifier`、缓存路径、sensor_cfg 全部配置化
- [ ] 索引读取有缓存，避免 O(n²)
- [ ] 预取不 fork 已初始化 device 的进程
