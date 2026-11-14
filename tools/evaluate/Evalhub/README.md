# EvalHub 模型评测平台

**一站式大语言模型（LLM）/ 视觉语言模型（VLM）/ 语音模型（ASR）自动化评测 Web 平台**

添加模型 → 选择数据集 → 启动评测，全程 Web 操作，无需手写配置文件

---

## 为什么选择 EvalHub？

EvalScope 等评测框架提供了强大的评测能力，但日常使用中需要反复编辑配置文件、手动下载数据集、逐条命令提交任务。EvalHub 在其之上提供统一的 Web 操作界面：

- **Web 即评测** — 浏览器完成评测全流程，无需编写配置文件或命令行操作
- **引擎微服务隔离** — 主控后端不 import 评测框架代码，通过 HTTP 与引擎微服务通信，升级互不影响
- **任务自动路由** — 评测集来自哪个引擎，任务自动派发到哪，无需手动指定
- **结果闭环** — 评测 → 多模型对比 → 明细查看 → 报告导出，无需切换工具

## ✨ 功能特性

### 评测引擎

| 引擎 | 说明 | 接入方式 |
| --- | --- | --- |
| **EvalScope** | ModelScope 评测框架，30+ 评测集已启用 | 微服务 (port 8002) |

> 引擎通过 `evalscope.run_task` 执行真实评测，数据集从 ModelScope 自动下载。evalscope 不可用时任务会直接失败，引擎不提供模拟模式。

### 评测全流程

数据集管理 → 模型配置 → 创建任务 → 实时监控 → 结果查看 → 多维对比 → 明细审查

- **数据集管理** — 从引擎同步评测集目录、按需预下载、内置 30+ 规则评分数据集
- **模型管理** — 填写 API 地址即可添加、连通性验证、支持 LLM / VLM / ASR 三种模态
- **任务管理** — 创建、启动、暂停、恢复、取消；支持并发任务排队（默认上限 4）
- **实时监控** — 轮询进度推送 + 日志流，任务状态自动恢复
- **结果对比** — 多模型 × 多数据集横向对比
- **评测明细** — 逐题查看模型输入输出与评分
- **报告导出** — Excel / Markdown / JSON / CSV

### 辅助能力

- **Mock LLM 服务** — 内置 OpenAI 兼容的模拟模型服务，无 GPU 即可验证完整评测链路
- **用户与权限** — JWT 认证 + 管理员/普通用户角色控制
- **嵌入模式** — 任务详情和结果对比页支持 `/embed/` 路径嵌入外部容器

## 🏗️ 架构

```
Vue 3 前端 (Vite :5173)  →  FastAPI 主控后端 :8001  →  SQLite 元数据库
                                    │ HTTP 代理 (engine_proxy)
                                    ▼
                            引擎微服务 (EvalScope adapter :8002)
                                    │ evalscope.run_task
                                    ▼
                            ModelScope 数据集自动下载

可选：Mock LLM 服务 :8003（OpenAI 兼容，无 GPU 验证链路）
```

**关键设计**：

| 机制 | 解决的问题 |
| --- | --- |
| **引擎零导入** | 主平台不 import EvalScope 代码，通过 HTTP 与引擎微服务通信 |
| **任务自动路由** | TaskRouter 按评测集 `source_type` 自动选择引擎 Proxy |
| **结果统一聚合** | 引擎输出归一化写入 `eval_results` 表，对比报表直接查询 |
| **并发排队** | TaskManager 管理线程池，超过 `max_concurrent_tasks` 自动排队 |
| **任务恢复** | 服务重启时自动恢复 `running` 状态的任务 |

## 📊 评测数据集

### EvalScope 评测集（LLM）

| 类型 | 评测集 | 说明 | 样本数 |
| --- | --- | --- | --- |
| **数学** | GSM8K | 小学数学推理 | 1,319 |
|  | MATH-500 | 数学推理 | 500 |
|  | AIME24 / AIME25 / AIME26 | 美国数学邀请赛 | 30 各 |
|  | AMC | 美国数学竞赛 | — |
|  | HMMT25 | 哈佛麻省理工数学竞赛 | — |
|  | MGSM | 多语言小学数学 | 250 |
|  | Competition Math / Minerva Math / CMath | 竞赛数学 | — |
| **知识** | MMLU | 多学科评测，57 子集 | 14,042 |
|  | MMLU-Pro | 增强多学科评测，14 子集 | 12,032 |
|  | CMMLU | 中文多学科评测，67 子集 | 11,582 |
|  | C-Eval | 中文综合评测，52 子集 | 13,948 |
|  | GPQA-Diamond | 研究生级科学问答 | 198 |
|  | Super GPQA / AGIEval / IQuiz / Chinese SimpleQA | 知识问答 | — |
| **推理** | BBH | Big-Bench-Hard，27 子集 | 6,511 |
|  | HellaSwag | 常识推理 | 10,042 |
|  | ARC / WinoGrande | 推理评测 | — |
| **代码** | HumanEval | 代码生成评测 | 164 |
|  | MBPP | 基础编程评测 | 427 |
|  | LiveCodeBench | 实时代码评测 | — |
| **指令遵循** | IFEval | 指令遵循能力评测 | 541 |
|  | IFBench | 指令遵循增强评测 | — |
| **幻觉** | HaluEval | 幻觉评测 | — |
|  | SimpleQA | 事实问答 | — |

> 一期收录规则评分数据集（数学类走 math-verify 判分，无需 LLM 裁判）。裁判类数据集留待二期接入。

## 🖼️ 界面展示

- **概览仪表盘** — 任务统计、模型概览
- **任务管理** — 创建 / 详情 / 明细，支持 LLM / VLM / ASR / Agent / 仿真 / 人工评测六种任务类型
- **结果分析** — 多模型横向对比
- **模型管理** — API 配置、连通性验证
- **评测集管理** — 同步引擎目录、预下载
- **系统设置** — 裁判模型等全局配置

## 🚀 快速开始

> **环境要求**：Python 3.10+ · Node.js 18+

### 一键启动（Windows）

```powershell
.\start_all.bat
```

启动全部 4 个服务（引擎 8002 → Mock LLM 8003 → 后端 8001 → 前端 5173），自动安装前端依赖。

### 分步启动

#### 1. 引擎微服务（端口 8002）

```powershell
cd Evalhub\engine
pip install -r requirements.txt
pip install evalscope
python run.py
```

> EvalScope 需 Python 3.10+，无 torch/mmengine 重依赖；企业网络下 pip 走代理。

#### 2. 主控后端（端口 8001）

```powershell
cd Evalhub\backend
pip install -r requirements.txt
python run.py
```

#### 3. 前端（端口 5173）

```powershell
cd Evalhub\frontend
npm install
npm run dev
```

访问 http://localhost:5173 · 默认账号 `admin / admin123`

#### 4. Mock LLM（可选，端口 8003）

```powershell
cd Evalhub\mock_llm
python -m uvicorn main:app --host 0.0.0.0 --port 8003
```

提供 OpenAI 兼容的 `/v1/chat/completions`、`/v1/audio/transcriptions` 端点，无 GPU 时充当待测模型验证完整链路。

### 第一次评测

1. **添加模型** — 「模型管理」→ 填写 API 地址 → 点击「验证」
2. **同步评测集** — 「评测集管理」→ 从引擎同步 → 预下载
3. **启动评测** — 「任务管理」→ 创建任务 → 选择模型和评测集 → 启动

完成后查看分数和领域细分，支持导出报告。

## 📁 目录结构

```
Evalhub/
├── backend/              # 主控后端 FastAPI (port 8001)
│   ├── run.py            # 启动入口
│   ├── requirements.txt
│   └── app/
│       ├── main.py              # 应用入口 + SQLite 迁移
│       ├── config.py            # Pydantic Settings 配置
│       ├── models.py            # 10 张核心表 ORM
│       ├── schemas.py           # Pydantic v2 请求/响应模型
│       ├── seed.py              # 默认管理员 + 12 个内置分类
│       ├── database.py          # SQLAlchemy 引擎 + Session
│       ├── api/                 # 八大模块路由
│       │   ├── auth.py             # 登录 / 用户信息
│       │   ├── dashboard.py        # 概览统计
│       │   ├── tasks.py            # 任务 CRUD + 生命周期
│       │   ├── evals.py            # 评测集管理 + 引擎同步
│       │   ├── models_api.py       # 模型管理 + 连通性验证
│       │   ├── results.py          # 结果查询 + 对比 + 导出
│       │   ├── settings_api.py     # 系统设置
│       │   └── deps.py             # 依赖注入
│       └── core/
│           ├── security.py         # JWT + bcrypt
│           ├── task_router.py      # 引擎自动路由
│           ├── task_manager.py     # 任务编排 + 并发排队
│           ├── response.py         # 统一响应格式
│           └── engine_proxy/       # 引擎代理（EvalScope）
├── engine/               # EvalScope adapter 微服务 (port 8002)
│   ├── run.py
│   ├── requirements.txt
│   └── app/
│       ├── main.py              # FastAPI 服务入口
│       ├── config.py            # 端口 / 工作目录 / 看门狗
│       ├── catalog.py           # 30+ 数据集静态清单
│       ├── catalog_meta.py      # 数据集元信息
│       ├── registry.py          # 数据集注册
│       ├── evalscope_runner.py  # evalscope.run_task 封装
│       ├── task_entry.py        # 子进程引导（预下载 / 执行）
│       ├── detail_reader.py     # 评测明细读取
│       └── schemas.py           # 引擎接口模型
├── frontend/             # Vue 3 + Element Plus + ECharts
│   ├── package.json
│   ├── vite.config.js           # dev proxy → :8001，build base /evaluate/
│   └── src/
│       ├── views/               # 概览 / 任务 / 模型 / 评测集 / 对比 / 设置
│       ├── stores/              # Pinia: user / task / model / eval / app / theme
│       ├── api/                 # Axios 封装
│       ├── router/              # 路由 + 权限守卫 + 嵌入模式
│       └── layout/              # 主布局
├── mock_llm/             # Mock LLM 服务 (port 8003)
│   └── main.py                  # OpenAI 兼容端点
├── nginx.conf            # 生产部署（前端 /evaluate/ + API 反代）
├── start_all.bat         # 一键启动全部服务
└── start_mock_llm.bat    # 单独启动 Mock LLM
```

## ⚙️ 环境变量

### 后端（backend）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `EVALHUB_DATABASE_URL` | `sqlite:///./evalhub.db` | 数据库连接串 |
| `EVALHUB_SECRET_KEY` | `change-me-in-production...` | JWT 密钥（生产必须改） |
| `EVALHUB_ENGINE_BASE_URL` | `http://127.0.0.1:8002` | 引擎微服务地址 |
| `EVALHUB_MAX_CONCURRENT_TASKS` | `4` | 并发任务上限 |
| `EVALHUB_POLL_INTERVAL_SECONDS` | `3.0` | 任务进度轮询间隔（秒） |

### 引擎（engine）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `EVALSCOPE_PORT` | `8002` | 引擎服务端口 |
| `EVALSCOPE_WORK_DIR` | `./outputs` | 任务运行产物目录 |
| `ENGINE_STALL_TIMEOUT` | `300` | 子进程无进度超时（秒） |

## 🔧 生产部署

使用 Nginx 统一前置：

```nginx
# 前端静态资源（vite build 产物）
location /evaluate/ {
    alias /path/to/Evalhub/frontend/dist/;
    try_files $uri $uri/ /evaluate/index.html;
}

# API 反代到后端
location /evaluate/api/ {
    rewrite ^/evaluate/api/(.*)$ /api/$1 break;
    proxy_pass http://127.0.0.1:8001;
}
```

前端构建：

```powershell
cd Evalhub\frontend
npm run build    # 产物输出到 dist/，base 为 /evaluate/
```

## 🔌 引擎微服务统一接口约定

新增任意评测引擎（OpenCompass / VLMEvalKit / 自研），只要提供一个暴露以下 REST 接口的微服务，并在 `backend/app/core/engine_proxy/` 下加一个 Proxy 类并注册到 `ENGINE_REGISTRY`，即可接入：

```
GET  /health
GET  /datasets                 → {"datasets": [...]}
POST /tasks                    → {"service_task_id": "..."}
GET  /tasks/{id}/progress
POST /tasks/{id}/pause|cancel|resume
GET  /tasks/{id}/results       → {"results": [...]}
```

## ❓ 常见问题

**任务启动后一直 pending？**

1. 检查后端服务是否正常：访问 `http://127.0.0.1:8001/api/v1/health`
2. 检查模型连通性是否验证通过
3. 检查引擎微服务是否启动：访问 `http://127.0.0.1:8002/health`

**引擎微服务连不上？**

1. 确认引擎已启动（端口 8002）
2. 确认 `evalscope` 已安装
3. 检查环境变量 `EVALHUB_ENGINE_BASE_URL`

**评测结果分数为 0？**

1. 模型返回格式与预期不符
2. 评测数据集未正确下载
3. 查看任务日志排查错误信息

**端口被占用？**

```powershell
netstat -ano | findstr :8001
taskkill /PID <进程ID> /F
```

## 📄 License

Apache License 2.0
