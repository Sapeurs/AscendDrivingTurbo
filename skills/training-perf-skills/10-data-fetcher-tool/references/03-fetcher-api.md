# 03 · Fetcher API 与运行契约

## 1. 公开接口（训练侧只允许用这些）

```python
from data_fetcher import data_fetcher_creator

fetcher = data_fetcher_creator(
    data_fetcher_config,      # configs/data_fetcher.yaml
    cloud_identifier,         # "OBS" / "LOCAL" / "ZHISUAN" ...
    data_source="pack",       # pack / s3_lance / lmdb / s3_video_lance
    logger=None,
)

payloads = fetcher.fetch_frame_data(
    dat_name,                 # "SYN_DAT_000"
    frame_id,                 # "1700000000"
    [(object_path, columns)], # [("pack/x.fpk", ["cam_front", "label"])]
    row_id=None,              # 已知行号时传 int，走 rowid 策略
)
# -> list[dict[str, bytes]]，与 lance_infos 一一对应

fetcher.prefetch_frames([
    {"dat_name": ..., "time_stamp": ..., "lance_infos": [(path, columns)]},
])
fetcher.stats()               # dict，见 §4
fetcher.close()
```

生产签名完全一致（`base_data_fetcher.py:242`），所以本地参考实现与线上 Lance 后端可以互换，
Dataset 代码不用改。

## 2. 三种拉取策略

| strategy | 定位符 | 底层（Lance） | 适用 |
| --- | --- | --- | --- |
| `getframe` | `DataFrameIndex(dat, frame_id, path, columns)` | `dataset.get_frame(index_str=...)` | 默认，按 dat+时间戳 |
| `rowid` | 同上 + `row_id=int` | `take_with_data_source(indices=[row])` | 已知行号，最快 |
| `multi_get` | `MultiFrameIndex(dat, [frame_ids], path, columns)` | `get_data_by_key_filter` | 一次取同一 DAT 多帧 |

`fetch_strategy` 由 `row_id is None` 自动判定（`lance_data_fetcher.py:120`）。参考实现
`data_fetcher/indices.py` 保持同样语义。

## 3. 重试与熔断（软失败 + 硬熔断）

```
单帧异常 → 重试 get_frame_max_retries 次
  └─ 仍失败 → raise 给 Dataset
       └─ Dataset randomly_resample + skip=True（训练继续）
系统性异常 → error_ratio = error_count / fetch_total
  └─ fetch_total >= FUSE_MIN_SAMPLES 且 ratio > DATA_TAKE_ERROR_THRESHOLD
       └─ RuntimeError（停止训练，暴露数据问题）
```

注意：

- `OSError/ValueError/IndexError/EOFError` 视为"数据问题"，**立即上抛**，不做无意义重试；
- 其它异常（SDK/网络 bug）才走 `GET_FRAME_MAX_RETRIES`；
- 熔断阈值默认 5%，最小样本数生产是 1000；测试里可调小（`FUSE_MIN_SAMPLES`）；
- 生产代码 `_get_frame_attempts` 的除零缺陷与分母语义问题见 `06-pitfalls.md` 第 3 条。

## 4. 统计契约

`stats()` 至少包含：

```json
{
  "fetch_total": 720,
  "error_count": 0,
  "error_ratio": 0.0,
  "slow_count": 0,
  "slow_ratio": 0.0,
  "bytes_read": 15166617,
  "requests": 1632,
  "source_counter": {"cam_front": {"pfs": 547, "prefetch": 173}},
  "source_ratios": {"cam_front": {"pfs": 0.76, "prefetch": 0.24}},
  "cache_hits": 692,
  "prefetch_issued": 714
}
```

来源映射（文档 §3.8）：`-1 prefetch`、`0 pfs`、`1 image_bucket`、`2 master_bucket`。
`bytes_read` 必须来自真实 IO，不能用 payload 长度估算——否则无法证明列裁剪。

慢拉取：单次 `fetch_frame_data` 耗时 > `FETCH_DATA_TIME_THRESHOLD_MS` 记 `slow_count`，
日志里带 frame、latency、source 与累计比例。

## 5. 并发模型

- 一次 `fetch_frame_data` 内部按列并发；`dynamic_expand_threads_pool(n)` 只扩容不缩容，
  上限 `GET_FRAME_MAX_THREADS`（原实现如此，长期运行可加空闲回收）；
- 每个 DataLoader worker 进程持有自己的 Fetcher 实例，**不要跨进程共享**；
- fork 之后必须检查 pid：`if os.getpid() != self._pid: 重建 client/pool`（`edge_dataset.py`）；
- 预取建议用线程池；生产 Lance 用 `SingletonProcessPool` 绕 Lance fork 死锁（文档 §3.9），
  但 NPU + 多线程场景要谨慎，优先线程池。

## 6. 预取语义

```python
fetcher.prefetch_frames(reqs)   # 立即返回，后台填充 worker 本地缓存
```

实现要点（参考 `data_fetcher/fetcher.py`）：

- 去重：同一 `(path, row)` 在飞行中只发一次；
- 消费时等待在飞的 future，避免"预取 + 消费"重复下载同一帧；
- 缓存按字节 LRU（`PREFETCH_CACHE_MB`），key=`(path, row, column)`；
- 预取只在**顺序/时序访问**有意义；随机 shuffle 下下一帧不可知，默认关闭；
- 指标：`prefetch_issued`、`cache_hits`、`source_ratios` 里的 `prefetch` 占比。

## 7. 后端接口（新增存储只需实现这四个方法）

```python
class ObjectStore:
    def head(self, key) -> int            # 对象大小
    def read(self, key, start, length)    # 字节区间
    def read_all(self, key) -> bytes
    def put(self, key, data) -> None      # 写入（数据工程用）
```

参考实现：

- `LocalStore`：目录 + seek/read；
- `ObsStore`：`esdk-obs-python`，`getObject(headers={"Range": "bytes=s-e"})`；
- `FaultyStore`：包装器，按 key 的 CRC32 确定性失败/延迟，用于验收。

接 Lance 时不需要自己实现 range read：`cafs_lance.dataset(path, storage_options=..., pfs_list=..., no_pfs=...)`
已经把 PFS 命中、回源、超时、重试封装好；只需把 `_fetch` 映射到
`get_frame` / `take_with_data_source` / `get_data_by_key_filter`（见文档 §3.7）。

## 8. 字节核算

验收要求"只取需要的列"可量化：

```
per_frame_bytes = sum(len(payload[col]) for col in requested_columns)
column_ratio   = per_frame_bytes / full_frame_bytes
```

- 标签-only：目标 < 1-10%；
- 训练列：目标 < 60%（取决于相机/传感器数量）；
- 如果 `bytes_read / fetch_total` 明显大于 payload 之和，检查：
  1) 是否请求了多余列；2) 是否重复预取；3) 是否每次重新打开 dataset（索引重复读）。

## 9. 与生产实现的差异

| 项 | 生产 `data_fetcher` | 本参考实现 |
| --- | --- | --- |
| 后端 | cafs_lance / lmdb_sdk | OBS Range + Local |
| 索引 | LMDB | SQLite（接口等价） |
| 预取 | 进程池绕 Lance 死锁 | 线程池 + 在飞等待 |
| 统计 | 来源/慢拉取 | 同 + 字节/请求/缓存 |
| 配置 | `DefaultDataFetcherConfig` | 同结构，凭据外置 |

差异只在实现，不影响 Dataset 契约。
