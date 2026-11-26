---
name: edge-fetch
description: 把一个"先把数据下载到本地盘再训练"的 PyTorch/MMEngine 训练工程改造为"边拉边取"：索引与数据本体分离、按帧/按列从对象存储（OBS/S3/CAFS/Lance）实时拉取、失败重采样与错误率熔断、慢拉取与来源监控、可选预取，并产出可复现的验收报告。当用户提到"边拉边取/边拉取边训练/DataFetcher 改造/训练数据不上本地盘/按需拉取/索引与本体分离/训练 IO 与算力解耦"时使用；也用于评审或排查已有的按需拉取实现。
---

# edge-fetch：训练工程"边拉边取"改造

本 skill 把《边拉边取.md》的方案与 `data_fetcher` 的工程实现，落成一套可执行的改造流程：
**训练节点只保留轻量索引，帧级数据在 `__getitem__` 时按需拉取**。改造后 GPU/NPU 不再等待
"全量数据落盘"，数据版本切换只需换 `ann_file`。

## 先判断是否适用

适用：数据规模 ≥ 单机本地盘、数据已在对象存储/Lance/LMDB、训练是随机按帧采样、多机多卡共享同一份数据。
不适用：单次训练数据 < 几十 GB 且已全量在本地 NVMe；或训练强依赖完整顺序扫描且网络带宽远低于本地盘。

## 改造六步（按顺序执行，每步有门禁）

1. **审计现状**：运行 `scripts/audit_project.py <repo>`，找出"预下载脚本 + `__getitem__` 里的本地直读"耦合点，
   输出改造清单。门禁：清单里每个数据入口都能对应到一个 Fetcher 调用点。
2. **抽象数据访问**：引入 `data_fetcher` 包（本 skill `templates/data_fetcher`），训练侧只依赖
   `data_fetcher_creator` / `fetch_frame_data` / `prefetch_frames` / `stats`。门禁：`Dataset` 中不再出现
   `open/cv2.imread/np.load/pickle.load(本地路径)`（索引与标注 JSON 除外）。
3. **索引与本体分离**：新增 `IndexStore`（LMDB 或 SQLite），rank0 构建 + 指纹 + 临时目录原子 rename +
   `dist.barrier()`。门禁：缓存 key 随 `ann_file` 内容变化；并发多 rank 只构建一次；目录里没有图像/点云本体。
4. **改 `prepare_data`/`__getitem__`**：构造 `lance_infos=[(对象路径, [列...])]`，只请求模型需要的列；
   失败 `randomly_resample` 并打 `skip=True`；重试与错误率阈值在 Fetcher 内。门禁：单帧失败训练不中断，
   5% 缺失下 skip 比例与注入比例同量级。
5. **配置与凭据外置**：`cloud_identifier` 选环境；AK/SK 从仓库外 secrets 文件注入，禁止进代码/日志/git；
   提供 local 后端用于离线回归。门禁：`git grep -i "ak\|sk\|secret"` 无命中；日志中无凭据。
6. **可观测与验收**：慢拉取比例、来源占比、错误率、字节核算、预取收益、热索引启动；用
   `scripts/verify_edge_fetch.py` 对 artifacts 打分。门禁：验收报告全 PASS，测试报告归档。

## 关键设计规则（改错这四条就白改）

- **索引只读、本体按需**：索引可以放本地盘甚至内存；图像/点云/标签字节永远不预落盘。
- **只取需要的列**：`lance_infos` 的 columns 必须来自模型真实输入；验证/统计链路只取标签。
- **失败是常态**：单帧失败 → 重采样 + `skip`；系统性失败（>5%）→ 熔断 `RuntimeError`，不许静默劣化。
- **可观测优先**：没有 source/slow/error/bytes 四项指标，就无法证明"边拉边取"在生产可用。

## 按需读取

| 需要 | 文件 |
| --- | --- |
| 架构、四层职责、端到端时序、与文档/代码的对应 | `references/01-architecture.md` |
| 逐步改造手册、前后代码对照、决策表、检查清单 | `references/02-retrofit-playbook.md` |
| Fetcher API、三种策略、重试/熔断/预取/统计契约 | `references/03-fetcher-api.md` |
| 多环境配置、凭据外置、OBS/S3/CAFS 适配 | `references/04-config-and-secrets.md` |
| 验收 artifacts 格式、阈值、故障注入、报告模板 | `references/05-test-and-acceptance.md` |
| 真实代码里的 12 个坑与规避写法 | `references/06-pitfalls.md` |
| 扫描现有工程 | `scripts/audit_project.py` |
| 复制可移植 Fetcher + 配置到目标工程 | `scripts/scaffold_fetcher.py` |
| 检查凭据是否填写（只打印是否/长度，不打印值） | `scripts/check_creds.py` |
| 验收打分 | `scripts/verify_edge_fetch.py` |
| 参考实现 | `templates/data_fetcher/`、`templates/configs/` |
| 参考适配层（SQLite 索引 / EdgeDataset / 训练入口） | `templates/adapters/` |
| 一次性数据工程（raw → 列式 Pack → 对象存储） | `templates/data_engineering/` |
| 验收工具链（对比 / 列裁剪 / 故障注入 / 预取 / 驱动） | `templates/verification/` |
| 版本、已知问题与修复记录 | `CHANGELOG.md` |

## 安全红线

- 不读取、不打印、不提交 AK/SK；只校验文件存在与字段非空（`check_creds.py` 只输出 `set/len`）。
- 凭据文件权限 `600`、目录 `700`，加入 `.gitignore`；日志里只允许出现 `backend/endpoint/bucket/prefix`。
- 生产环境使用只读、最小权限的 AK/SK；轮换后只改 secrets 文件，不改代码。

## 什么算改造完成

一次改造只有在满足以下全部条件时才可合入：

1. 本地盘只剩索引（典型 < 5 MB/百万帧量级），无 `*.jpg/*.pkl/*.fpk` 数据本体；
2. 改造前后同样本逐元素一致；
3. 标签-only 链路字节 ≤ 全帧 10%，训练列 ≤ 60%（按列裁剪目标调整）；
4. 5% 对象缺失不中断，12% 缺失按阈值熔断；
5. 慢拉取、来源占比、错误率、字节数四项指标可在日志/报告中查到；
6. 热索引启动时间远小于全量下载时间，多 rank 只构建一次索引。

详细验收口径与 artifacts schema 见 `references/05-test-and-acceptance.md`。
