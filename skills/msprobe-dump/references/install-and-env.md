# msProbe 安装与环境准备

> 来源：`docs/zh/install_guide/msprobe_install_guide.md`、`docs/zh/quick_start/pytorch_quick_start.md`

## 1. 命名对照（易混，务必记牢）

| 层面 | 名称 |
|---|---|
| pip 包名 | `mindstudio-probe`（whl：`mindstudio_probe-{version}-py3-none-any.whl`） |
| Python import | `msprobe`（如 `from msprobe.pytorch import PrecisionDebugger`） |
| CLI 命令 | `msprobe <子命令>` |
| 版本方案 | `26.x.x`；不支持原地升级，先 `pip uninstall mindstudio-probe` 再装 |

⚠️ 不存在 `msit`、`msprobe-data-dump` 这类命令；**dump 本身没有 CLI**，只能通过 Python 接口 PrecisionDebugger 触发。

## 2. 前置条件

> ⚠️ **CANN/NPU 不是 dump 的前置条件**：下面是"被测任务跑在 NPU 上"的姿势。纯采集(statistics/tensor,含无 NPU 的 CPU/GPU 机器、Windows 采 golden)只需要 Python+torch,见 [no-npu-golden-dump.md](no-npu-golden-dump.md)。

- **先装 CANN**（驱动 + Toolkit + 算子包），并按 CANN 指南配置环境变量：https://www.hiascend.com/cann/download
- NPU 侧操作**强烈建议在标准 CANN 容器内执行**（裸机/自造容器不保证）。快速入门官方姿势：宿主机按 NPU PCI ID 自动匹配 `swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:9.0.0-{chip}-openeuler24.03-py3.11-devel` 镜像，再用官方 `ctr_in.py` 脚本进容器。
- torch/torch_npu 按环境另装（NPU 版 PyTorch：https://gitcode.com/Ascend/pytorch ）。**无 torch_npu 时 msprobe 自动按 CPU/GPU 路径运行**(源码 `pytorch/common/utils.py` try/except 回退),不影响 L0/L1/mix 采集。
- pip 依赖自动带入：einops, matplotlib, numpy, openpyxl, pandas, psutil, pytz, pyyaml, skl2onnx, tensorboard, tqdm, wheel。国内网络/代理故障时加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`(实测可用)。

## 3. 三种安装方式

### 3.1 PyPI（推荐起步）

```bash
pip install mindstudio-probe
# 输出 Successfully installed mindstudio-probe-{version} 即成功
```

### 3.2 离线 whl

从 msProbe Release 页（https://gitcode.com/Ascend/msprobe/releases ）下载 whl + `.sha256`：

```bash
sha256sum mindstudio_probe-{version}-py3-none-any.whl   # 校验
pip install ./mindstudio_probe-{version}-py3-none-any.whl
# 覆盖安装追加 --force-reinstall
```

### 3.3 源码编译（需要特殊组件时）

编译环境：MindStudio 标准容器，且**必须通过 `ctr_in.py` 交互式进入**（`docker run ... bash -c` 会跳过环境初始化导致失败）。

```bash
git clone https://gitcode.com/Ascend/msprobe.git -b master
cd msprobe
python3 build.py [local] [-v <version>] [-e include-mod=<mods>] [-e no-check=true|false]
pip install artifacts/mindstudio_probe*.whl     # 产物在 artifacts/
# 可选单测：python3 build.py test
```

`include-mod` 可选模块（逗号分隔；`all` 为全部）：

| 模块 | 用途 | 额外依赖 |
|---|---|---|
| `tb_graph_ascend` | 分级可视化构图比对（Ascend 插件） | Node.js v20.19.3 + npm v10.8.2 |
| `trend_analyzer` | 趋势可视化 | Node.js v20.19.3 + npm v10.8.2 |
| `atb_probe` | ATB（MindIE）Layer/OP 级采集 | git, curl, GCC≥7.5, CMake≥3.19.3 |
| `aclgraph_dump` | 图模式（Aclgraph）dump | torch + torch_npu |
| `nan_check` | NaN/Inf 寄存器检测任务（task=nan_check） | torch + torch_npu |
| `xor_checksum` | XOR 校验值加速算子（summary_mode=xor 提速数倍） | torch + torch_npu |

例：`python3 build.py -e include-mod=aclgraph_dump -e no-check=true`（证书校验失败时可 no-check）。
pip/whl 包**均不含** aclgraph_dump、nan_check、xor_checksum —— 用到这三个 task/功能只能源码编译。产物 whl 绑定编译时的 Python 版本与 CPU 架构。

### 3.4 本地源码 pip 直装（无 CANN 编译链,含 Windows —— 采 golden 推荐）

`hatch_build.py` 仅在 `MSPROBE_CPP_BUILD=1` 时才走 C++ 编译/改 wheel tag,**默认纯 Python**,所以任何平台都能:

```bash
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple hatchling   # 构建后端(若构建隔离下载失败)
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --no-build-isolation <msprobe源码仓库路径>
# 验证(注意先排查假包,见下)
python -c "from msprobe.pytorch import PrecisionDebugger; print('ok')"
```

**假包遮蔽排查**(PyPI/历史遗留存在无关的同名 `msprobe` 包):`import msprobe` 成功但
`msprobe.__file__` 为 None(`__path__` 是 `_NamespacePath`)/ `No module named 'msprobe.pytorch'`
= 被遮蔽;`pip show mindstudio-probe` 无此包即坐实。处置:`site-packages/msprobe` 目录重命名挪开(可逆),再装真包。

## 4. 验证与卸载

```bash
pip show mindstudio-probe          # 安装路径；默认 config 模板位于 <Location>/msprobe/config.json
msprobe --help
msprobe -V                         # 版本
# NPU 场景验证；无 NPU 采集跳过此句（torch_npu 非必需）
python3 -c 'import torch, torch_npu; assert torch.npu.is_available()'
python3 -c 'from msprobe.pytorch import PrecisionDebugger; print("ok")'   # 通用验证（含假包遮蔽检查）
pip uninstall mindstudio-probe
```

## 5. `msprobe` CLI 子命令全表（源码 python/msprobe/msprobe.py 实测）

| 子命令 | 用途（与 dump 的关系） |
|---|---|
| `compare` | 精度比对（dump 产物最主要下游）：`-tp <target> -gp <golden> [-o out]`；ATB：`-m atb`；离线模型：`-m offline_model`；训推一致性：`--consistent_check --backend fsdp` |
| `graph_visualize` | 分级可视化构图比对，产 `*.vis.db`，用 tensorboard 打开 |
| `parse` | ATB `.bin`/adump 数据转 `.pt`/`.npy`：`-d <path> [-t pt|npy] [-o out]` |
| `acc_check` / `multi_acc_check` | 精度预检（对 API 输入输出做数值规则检查） |
| `api_precision_compare` | GPU/NPU API 统计量 CSV 比对 |
| `overflow_check` | 整网首个溢出节点分析 |
| `config_check` | 训练前配置/脚本/权重打包比对：`msprobe config_check --compare <zip1> <zip2>` |
| `merge_result` / `data2db` | 比对结果合并 / 入库 |
| `offline_dump` | 离线模型（.om）数据采集 |
| `install_deps` | 离线模型比对前置依赖安装 |

## 6. 工具级安全约束（会被硬性检查）

- 路径字符白名单(源码 `const.py FILE_VALID_PATTERN`):`[a-zA-Z0-9_.:/-]` —— 官方文档表述不含冒号,**实际代码含**,所以 Windows 盘符路径 `E:/...` 合法。违规报 `The file path ... contains special characters`。
- 注意 `FileChecker.common_check`/`FileOpen.check_file_path` 会先 `os.path.realpath` **再**校验:Windows 下 realpath 产出反斜杠 `\`,而反斜杠不在白名单 → 一切路径必挂,需 [../assets/msprobe_win_compat.py](../assets/msprobe_win_compat.py) 垫片放开(详见 [no-npu-golden-dump.md](no-npu-golden-dump.md) §3)。config_path 另有一段进工具前的原始字符串校验(`pytorch/common/utils.py FILE_PATTERN`,不含冒号)→ 配置里一律写正斜杠。
- 不建议 root 运行；umask ≥ 0027；输入文件应设置为其他用户不可写。

## 7. 版本适配要点

- SGLang **≥0.5.11** 原生支持 `--msprobe-dump-config`；旧版需侵入式改源码。
- verl：≥v0.7.0 用 async 预处理文档；0.9.0.dev 用 V1 trainer；<v0.7.0 用 FSDP/Megatron 预处理。
- MindSpore **≥2.7.0** 才支持静态图 L0 及 graph/pynative 目录拆分。
- nan_check：需 CANN ≥ 8.5.0 + 带 `--include-mod=nan_check` 编译的包 + `INF_NAN_MODE_FORCE_DISABLE=1`。
- HCCL error EI0006 → CANN 过旧，升级 CANN。
