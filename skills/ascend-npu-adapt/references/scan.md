# 阶段 2 · 扫描 Scan

产出：工作目录下机读 `manifest.yaml`（模板 `templates/manifest.yaml`）——**全流程唯一阶段间契约**，
下游 Judge/Generate 只读它。本阶段结束前自查：每个下游字段都有来源依据吗？

## 执行手段

以 **LLM 现场读码**为主：训练入口识别 → 依赖栈画像 → 算子/特性提取。不要求辅助脚本；
`rg`/`grep` 是主要取证工具（搜 import、`load_ext`、`torch.cuda`、`.cu`/`setup.py` 扩展声明）。

## 字段与取证方法

| 字段 | 怎么扫 |
|---|---|
| `entries` | 找 `train.py`/`tools/`/launcher 脚本；mm 系看 `--launcher`，通用系看 `if __name__ == "__main__"` + trainer 调用 |
| `dependency_stack` | requirements*.txt、setup.py、pyproject、docs/install.md、import 现场实读，**逐条带版本**；无版本号的写 `unpinned` |
| `operator_call_sites` | GPU 自定义算子调用点：`load_ext`/`ext_loader`、`torch.utils.cpp_extension`、`from mmcv.ops`/`detectron2.layers`、`torch_scatter`、`spconv`、`torchvision.ops`、`F.grid_sample`；**设备敏感惯用法**：`torch.tensor(`/`torch.zeros(` 带 `device=`（per-iter 构建）、`.cuda()`、`torch.cuda.`、`pin_memory`、`type='AdamW'`、`GradScaler`/`autocast`、`backend='nccl'`；每个算子记 `file:line` 列表 + `shape_profile`（能从 config/默认参数读出就记，读不出标 unknown）——这是喂 Judge 的主清单 |
| `precision` | amp/fp16/bf16、GradScaler 用法、fp16 专用 Function、config 里的 `fp16=dict(...)` |
| `distributed` | launcher 形态、`backend='nccl'` 字面量、SyncBN 开关、DDP 包装类 |
| `env_injection` | 对照 playbook（mm.md 有环境段）判断 04 通用 env vars 哪些适用（多卡 → HCCL 三件套必选） |
| `eco` | `mm`（mmcv/mmengine/mmdet* 栈）/ `ultralytics` / `detectron2` / `unknown`——只凭 import 栈判，不凭模型名 |

## 非算子阻断项也进清单

import 即崩的坏依赖（如无 tkinter 容器里的 `from tkinter...`）、死亡 `load_ext`（所在文件已无人 import 仍会 import 时崩）——
按 `op: "n/a-blocker"` 记进 `operator_call_sites`，Judge 照常给判定。

## 边界

manifest 的 `model_root` 之外的仓（mmcv/mmdet 等依赖）**不作为扫描对象**，其改动需求记在调用点
note 里，Generate 后落报告 ⑤ 依赖侧清单（skill 不代打外部仓）。

## 完成判据

manifest 每字段非空或显式标 unknown；`operator_call_sites` 覆盖全仓自定义算子 import/调用点
（用 `rg -l "load_ext|cpp_extension|from mmcv.ops|torch_scatter|spconv"` 加
`rg "torch\.(tensor|zeros)\(.*device="` 之类的宽网各自查一遍——10 干跑教训：设备惯用法漏网多在
head/dense_heads 目录；每个命中文件要么在清单里、要么确认是死代码）；`eco` 标签已定。
