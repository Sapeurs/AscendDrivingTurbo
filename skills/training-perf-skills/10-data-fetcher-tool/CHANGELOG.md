# Changelog

## 1.1.0 — 2026-11-24

- **原始 demo 与边拉边取彻底解耦**：基线工程改为纯本地数据（JPEG + label.pkl），
  不再 vendor `data_fetcher`、不再包含 FramePack / 对象存储客户端 / 下载脚本。
  改造步骤从"列式数据工程"开始（`templates/data_engineering/`）。
- 新增 `templates/data_engineering/`：`build_packs.py`（raw → 列式 Pack + ann + manifest）、
  `upload_packs.py`（上传并校验对象大小）。
- 验收口径调整：基线指标改为"本地数据准备 + 本地训练"，不再依赖"全量下载"；
  热启动门禁固定 ≤1 s；NPU 多 epoch loss 容忍度 20%（同配置重复跑差异可达 ±10%，
  正确性由 CPU 单线程确定性对比 + 全量样本逐元素一致保证）。
- 所有自建路径统一到 `/mnt/sfs_turbo/edge_fetch`，不再使用旧项目名。

## 1.0.0 — 2026-11-24

首个可用版本：六步改造法 + 可移植 Fetcher + 参考适配层 + 验收工具链。
在真实 Ascend 910 容器 + 华为云 OBS 上完成 demo 改造与验收。

### 在 demo 落地时发现并修复的问题

1. **FramePack trailer 长度错误**：`TRAILER_MAGIC=b"FPKEND1"` 只有 7 字节，
   读取端按 8 字节解析，导致 `bad trailer magic`。改为 8 字节 `FPKEND01`。
2. **FramePack header 偏移错误**：读取端用 `prefix[4:8]` 当 header_len，
   实际布局是 magic(4)+version(4)+header_len(4)，改为 `prefix[8:12]`。
3. **OBS SDK 构造参数**：`ObsClient(ak, sk, endpoint)` 会把 URL 当成 `is_secure`，
   报 `server is not set correctly`；改为 `server=host, is_secure=...`。
4. **OBS Range 请求**：`getObject(headers={"Range": ...})` 在 SDK 内部按对象属性访问，
   报 `'dict' object has no attribute 'range'`；改为 `model.GetObjectHeader(range=...)`。
5. **OBS head 响应头**：`resp.header` 是 list，不是 dict；统一归一化后取 `content-length`。
6. **worker 统计丢尾**：DataLoader worker 被回收时不一定执行 `atexit`，原先每 32 样本
   落盘会丢最后一段；改为每样本落盘（cumulative snapshot），聚合后 `fetch_total` 与
   样本数严格一致。
7. **预取重复下载**：预取与消费并发时会重复读同一帧；增加"在飞 future 等待"，
   并在预取前检查缓存，避免重复字节。
8. **预取在随机访问下无意义**：默认关闭；提供 `--prefetch` 仅用于顺序/时序访问，
   验收用顺序 bench 量化收益。
9. **NPU 训练非确定性**：同一输入多次运行 loss 可差 6%+，不能作为"数据路径一致"的证据；
   增加 CPU 单线程确定性对比（delta=0），NPU 侧放宽到 20% 并只作参考。
10. **热启动指标口径**：`--epochs 0` 仍会加载 torch/NPU（约 8-10s），报告中区分
    `startup_seconds`（数据集构造）与进程墙钟时间。

### 设计取舍

- 索引缓存用 SQLite（stdlib）而非 LMDB：接口等价、零依赖；生产大索引可换 LMDB。
- 参考 Fetcher 用线程池预取，避免生产代码中 fork 进程池在 NPU 场景的风险。
- 错误率熔断的 `FUSE_MIN_SAMPLES` 可配置（生产默认 1000），便于小数据集测试。
