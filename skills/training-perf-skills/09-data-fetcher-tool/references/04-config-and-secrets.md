# 04 · 配置与凭据：多环境、可审计、可轮换

## 1. 配置分层

```yaml
BASE:                      # 所有环境共享
  GET_FRAME_MAX_RETRIES: 2
  GET_FRAME_MAX_THREADS: 8
  DATA_TAKE_ERROR_THRESHOLD: 0.05
  FUSE_MIN_SAMPLES: 1000
  FETCH_DATA_TIME_THRESHOLD_MS: 800
  PREFETCH_THREADS: 4
  PREFETCH_CACHE_MB: 64
  OBJECT_READ_TIMEOUT_S: 30
  OBJECT_MAX_RETRIES: 2

LOCAL:                     # 离线回归 / CI / 故障注入
  BACKEND: local
  ROOT: /data/packs

OBS:                       # 生产对象存储
  BACKEND: obs
  ENDPOINT: https://obs.<region>.myhuaweicloud.com
  BUCKET: my-bucket
  PREFIX: train/v1
  SECRETS_FILE: /secure/obs.yaml     # 仓库外，600
```

选择逻辑与生产一致：`DefaultDataFetcherConfig(config_path, cloud_identifier)`，
`BASE` 被 section 覆盖，解析优先级：默认值 < BASE < section < 环境变量。

支持的环境变量（便于容器/CI 不改文件）：

```
EDGE_FETCH_BACKEND / EDGE_FETCH_ROOT / EDGE_FETCH_ENDPOINT
EDGE_FETCH_BUCKET / EDGE_FETCH_PREFIX / EDGE_FETCH_SECRETS
```

## 2. 凭据文件（唯一存放位置）

```yaml
# /secure/obs.yaml   chmod 600, 目录 700
endpoint: https://obs.<region>.myhuaweicloud.com
bucket: my-bucket
prefix: train/v1
ak: "<填写>"
sk: "<填写>"
```

规则：

1. **不读**：代理/工具链不得 `cat`、`grep`、`git diff` 该文件；只允许 `stat` 检查权限。
2. **不打印**：任何 `print/repr/log` 不得包含 ak/sk；配置对象另存私有字段，`describe()` 输出 `***`。
3. **不提交**：`.gitignore` 至少包含 `*.secrets.yaml`、`**/.secrets/`、`obs.yaml`；
   仓库历史里出现过的凭据视为已泄露，必须轮换。
4. **最小权限**：训练用 AK/SK 只授予目标 bucket/prefix 的 `obs:object:GetObject`；
   数据工程另用一套可写凭据。
5. **轮换**：改 secrets 文件即可，不重启代码；轮换后跑一次 `scripts/check_creds.py` 验证。

容器内推荐只读挂载：

```bash
docker run ... -v /host/secure:/secure:ro -e EDGE_FETCH_OBS_SECRETS=/secure/obs.yaml ...
```

K8s 用 `Secret` 挂载到 `/secure/obs.yaml`，不要用 ConfigMap/环境变量明文（环境变量会进
`ps`/崩溃报告/子进程）。

## 3. 多环境映射

| 环境 | cloud_identifier | BACKEND | 说明 |
| --- | --- | --- | --- |
| 本地/CI | LOCAL | local | 目录即对象存储，确定性、无网络 |
| 华为云 OBS | OBS | obs | esdk-obs-python + Range |
| S3 兼容云 A | REMOTE_S3 | s3_lance | 经 Lance 封装（`remote_lance`）访问，`NAS_NAME` + `NO_NAS` |
| S3 兼容云 B | S3_ALT | s3_lance | 同上，换 endpoint/AK |
| 无 NAS/直连环境 | DIRECT | s3_lance | `NO_NAS: true`，直连对象存储 |

目标工程 `data_fetcher_config.py` 的 BASE+覆盖写法可直接复用；注意它的 AK/SK 是硬编码的，
改造时必须迁出（`06-pitfalls.md` 第 2 条）。

## 4. endpoint / region 探测

OBS 桶在错误 region 的 endpoint 上会返回 `307` 并带 `x-amz-bucket-region`：

```bash
curl -sI https://<bucket>.obs.<region>.myhuaweicloud.com/ | grep -i 'x-amz-bucket-region\|location'
```

或用 SDK `headBucket` 捕获 `PermanentRedirect` 的 location。把结果写进配置，不要让每个
worker 启动时探测。

## 5. 路径与挂载

- 索引缓存：本地 NVMe/NAS，容量按"帧数 × 每帧索引字节"估算（百万帧约 GB 级）；
- 不要放 `/tmp`（容器重启丢失、容量小）；目标工程里 `/tmp/cache/lmdb/demo_cache` 是硬编码反例；
- 多机共享缓存时用 NAS，并保留指纹目录，避免互相覆盖；
- 本地盘只保留索引后，训练节点磁盘规格可以按"索引 + 系统 + checkpoint"重新选型。

## 6. 可审计性

- 日志启动行打印 `backend/section/threads/retries/threshold`（不含凭据）；
- 每次运行记录 `ann_file` 指纹、索引目录、对象前缀；
- 验收报告记录 endpoint/bucket/prefix（**不记录 AK/SK**）；
- 凭据文件被改动时，训练启动应输出 `secrets mtime changed` 之类的审计行（可选）。

## 7. 常见错误

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `403 Forbidden` | AK/SK 错、桶策略、region 错 | 用正确 region endpoint；核对桶策略 |
| `404` | key/prefix 拼接错（多/少 `/`） | 打印最终 key（不含签名）核对 |
| 首次请求 301/307 | endpoint 与桶 region 不一致 | 按 §4 探测后写配置 |
| 偶发 `RequestTimeTooSkewed` | 容器时钟漂移 | 同步 NTP；SDK 重试 |
| 训练节点无外网 | 需要 VPC endpoint/代理 | 配 `HTTP_PROXY` 或走 NAS 缓存 |
