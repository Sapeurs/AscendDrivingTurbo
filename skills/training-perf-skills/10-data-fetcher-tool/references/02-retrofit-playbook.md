# 02 · 改造手册：从"先落盘"到"边拉边取"

本手册假设目标工程已经能训练，只是数据走本地盘。每一步都给出**判定标准**与**回滚点**，
按顺序做，单步可验证。

## 第 0 步：准备与边界

先确认三件事，缺一不可：

1. 数据在对象存储里**已经是按帧可寻址的格式**（Lance/LMDB/Pack，或至少每帧一个对象）；
2. 训练侧能拿到 `ann_file`（标注索引）以及每帧的"对象路径 + 列名"；
3. 训练节点能访问对象存储（endpoint、AK/SK、带宽）。

如果只有"整包 tar/zip"或原始 JPEG 目录，先做一步数据工程：转成列式/按帧格式并上传，再改造训练。
参考 `templates/data_engineering/`（`build_packs.py` + `upload_packs.py`）：每 DAT 一个对象、按列存、带尾部索引；
转换脚本属于一次性数据工程，训练代码不引用它。

## 第 1 步：审计现状

```bash
python <skill>/scripts/audit_project.py /path/to/project --out audit.md --json audit.json
```

工具会扫描：

- `Dataset` 子类与 `__getitem__`/`prepare_data`；
- 本地直读：`open(`、`cv2.imread`、`Image.open`、`np.load`、`pickle.load`、`lmdb.open`；
- 预下载：`obsutil cp`、`shutil.copytree`、`requests.get`、`download`；
- 硬编码凭据与 `/mnt/...` 绝对路径；
- 多进程/多卡配置。

**门禁**：审计报告里每个 `__getitem__` 数据入口都能指出"它读的是哪一列、应该由哪个 Fetcher 方法替代"。
做不到就说明索引信息不足，回到第 0 步。

## 第 2 步：引入 Fetcher

```bash
python <skill>/scripts/scaffold_fetcher.py /path/to/project --backend obs \
  --endpoint https://obs.cn-southwest-2.myhuaweicloud.com \
  --bucket my-bucket --prefix train/v1 \
  --secrets /secure/obs.yaml
```

它会把 `templates/data_fetcher/` 复制到工程根目录并渲染 `configs/data_fetcher.yaml`。
已有生产 `data_fetcher` 的工程跳过复制，只补配置。

Fetcher 的公开契约（不要改）：

```python
fetcher = data_fetcher_creator(config_path, cloud_identifier, data_source="pack")
payloads = fetcher.fetch_frame_data(dat_name, frame_id, [(object_path, [col, ...]), ...])
fetcher.prefetch_frames([{"dat_name": ..., "time_stamp": ..., "lance_infos": [...]}])
fetcher.stats()   # source_ratios / slow_ratio / error_ratio / bytes_read
```

**回滚点**：此时训练代码尚未改动，可以随时删除新增配置。

## 第 3 步：索引与本体分离

### 3.1 选存储

| 规模 | 建议 | 说明 |
| --- | --- | --- |
| < 100 万帧 | SQLite（stdlib） | 零依赖，只读并发足够 |
| 100 万 - 1 亿帧 | LMDB | 生产方案；`max_readers=1000`、`lock=False` 只读打开 |
| 需要跨机共享 | 对象存储上的 LMDB + 本地缓存 | 首次拉取后本地只读 |

### 3.2 构建流程（照抄这段结构）

```python
fp = md5(ann_content)                       # 内容指纹，换版本自动失效
if rank == 0 and (force or not (cache/fp).exists()):
    staging = cache / f".build-{pid}-{ts}"  # 临时目录
    write_sqlite_or_lmdb(staging)
    fsync(staging/db)
    os.replace(staging, cache/fp)           # 原子发布
elif rank != 0:
    wait_until((cache/fp).exists())
dist.barrier() if dist.is_initialized()
conn = open_readonly(cache/fp)              # 所有 rank 只读
```

**门禁**：

- 首次构建后目录里只有 `index.sqlite`/`data.mdb` 等索引文件，没有图像/点云；
- 改 `ann_file` 后指纹变化、自动重建；
- 2 rank 启动日志里 `INDEX_BUILD` 只出现一次（rank0）。

参考实现：`drive_demo/data/index_store.py`（SQLite，含 `build_index/open_index/records`）。

## 第 4 步：改 `__getitem__`

### Before（先落盘）

```python
def __getitem__(self, idx):
    rec = self.records[idx]
    with open(os.path.join(self.local_root, rec["path"]), "rb") as fh:
        frame = pickle.load(fh)
    img = cv2.imread(frame["image_path"])
    return self.transform(img, frame["label"])
```

### After（边拉边取）

```python
def __getitem__(self, idx):
    rec = self.records[idx]                    # 来自第 3 步的索引
    payload = self.fetcher.fetch_frame_data(
        rec["dat_name"], rec["ts"],
        [(rec["pack_key"], self.columns)],     # 只请求需要的列
    )[0]
    try:
        sample = self.decode(payload)
    except Exception:
        idx = random.randrange(len(self))      # 坏帧重采样
        sample = self[idx]
        sample["skip"] = True                  # 告知下游忽略
    return sample
```

要点：

- `columns` 来自模型真实输入，不要图省事请求全列；
- 解码/反序列化放在 try 里，损坏的字节也要走重采样；
- `skip` 必须传到 batch 和 loss（文档 §4.6）；只重采样不标记 = 坏样本污染训练；
- 重采样要有上限（建议 3-6 次），超过就抛错，避免无限递归。

**门禁**：`grep -n "open(\|cv2.imread\|np.load" dataset 文件` 只应命中标注 JSON/pickle 索引，不再命中数据本体。

## 第 5 步：配置与凭据

- 一个 `BASE` + 每个环境一个 section（`LOCAL`/`OBS`/`CAFS`），`cloud_identifier` 选择；
- 凭据只从 secrets 文件读，路径由配置或 `EDGE_FETCH_OBS_SECRETS` 指定；
- 本地后端要保留（离线回归、CI、故障注入都靠它）；
- 禁止：硬编码 AK/SK、把 endpoint 写进训练代码、把 secrets 文件提交到 git。

详见 `04-config-and-secrets.md`。

## 第 6 步：可观测与验收

Fetcher 必须暴露并定期落盘四项指标：

```python
stats = fetcher.stats()
# {"fetch_total": ..., "error_ratio": ..., "slow_ratio": ...,
#  "bytes_read": ..., "source_ratios": {"cam_front": {"pfs": 0.8, "image_bucket": 0.2}}}
```

Dataset 侧按 worker 落盘（`worker_<pid>.json`，每帧刷新，避免 worker 被 kill 丢尾巴），
训练结束聚合。验收用 `scripts/verify_edge_fetch.py`，artifacts 格式见 `05-test-and-acceptance.md`。

## 决策表

| 问题 | 建议 |
| --- | --- |
| 热 DAT 要不要本地缓存？ | 有 PFS/本地 NVMe 且命中率 > 50% 时值得；用 source_ratios 验证 |
| 预取开不开？ | 只在顺序/时序访问（同 DAT 连续帧）开；随机 shuffle 下收益低且浪费带宽 |
| 线程池多大？ | `min(列数, 8-16)`；每帧一次 `fetch_frame_data`，不要按列反复建池 |
| 一次取一帧还是多帧？ | 时序模型/连续帧用 `multi_get`；random access 用 `getframe`/`rowid` |
| 失败阈值多少？ | 默认 5%；数据质量差先修数据，不要靠调高阈值"跑通" |
| 多卡怎么建索引？ | rank0 建、barrier、其余只读；不要每个 rank 都写 |

## 合入前检查清单

- [ ] 本地盘不再出现数据本体（`find cache -name '*.jpg' -o -name '*.pkl'` 为空）
- [ ] `fetch_frame_data` 的 columns 与模型输入逐项对应
- [ ] 单帧失败 → skip=True，且 skip 在 loss 中生效
- [ ] 错误率 > 阈值 → RuntimeError（有测试）
- [ ] `stats()` 四项指标落盘，能按 worker 聚合
- [ ] secrets 文件 600、.gitignore、日志无凭据
- [ ] 热索引启动时间、下载时间、磁盘占用三项对比写进测试报告
- [ ] 2 rank 只建一次索引（或明确单卡场景）
