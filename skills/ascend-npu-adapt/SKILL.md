---
name: ascend-npu-adapt
description: 把模型训练代码适配到昇腾 NPU 训练卡（910C/910B 类，CANN + torch_npu），产出单个 git apply patch + 中文适配报告（逐条修改清单、算子支持状态、需开发算子清单）。当用户提到把模型（BEVFormer/BEVFusion/UniAD 等 mmdet3d 智驾感知模型，或 YOLO/Mask2Former 等视觉模型）迁到昇腾、在 NPU 上跑训练、CUDA 算子 NPU 支持判定、torch_npu/CANN/DrivingSDK 适配时使用，即使用户没有点名本 skill。不要用于推理部署（ATC/OM/ACL）、Ascend C 算子代写、LLM 训练适配。
---

# ascend-npu-adapt：昇腾 NPU 训练适配

输入待适配模型代码目录 + 目标环境参数，输出**单个 `git apply` patch** 与**八节中文适配报告**。
承诺线 = 910C 类训练卡 + torch_npu 下训练循环不报算子错误（跑通）；数值对齐只出操作指引，非承诺。

## 绝对规则（凌驾一切阶段指南）

1. 未知算子必须过快照 grep 兜底（`data/snapshots/`，含 `derivatives.yaml` 验反向），查过才能判"需开发"。
2. 不过 `git apply --check` 的 patch 不交付（非 git 仓库输入除外，但报告标注"未经 git apply 校验"）。
3. 未真实跑过训练不宣称跑通，不伪造验证证据。
4. 非 `released-tested` 证据一律标低置信，报告不写"已确认"。
5. 迭代修正只落在 patch 范围内（`npu_adapt/` 与已改写调用点），不顺手重构用户代码。
6. 数值对齐只出操作指引，不出承诺。
7. 同一报错连续两轮未修复即熔断，交 `BLOCKED` + 报告 ⑧ 失败即文档。

## 模式选择（受理时定）

- `npu-smi` 可用 → **迭代模式**（apply→冒烟→读报错→修正），受理清单含 opt-out（可声明仅静态）。
- 无 NPU → **静态模式**：只生成工件，Iterate 阶段整体跳过，交付态 `STATIC_GENERATED`。
- 联网刷新知识库为显式 opt-in（默认否）；刷新失败不阻断，降级离线快照并在报告 ① 标注依据快照日期。

## 主循环：六阶段

每阶段的执行清单见对应 reference，**进入该阶段前先读它**：

| 阶段 | 做什么 | 指南 |
|---|---|---|
| 1 受理 Intake | 收输入、缺项一次性清单问询、定模式与默认值 | [references/intake.md](references/intake.md) |
| 2 扫描 Scan | 产出机读扫描画像 `manifest.yaml`（唯一阶段间契约） | [references/scan.md](references/scan.md) |
| 3 判定 Judge | 按 manifest 逐算子执行三级判定，产出 `verdicts.yaml` | [references/judge.md](references/judge.md) |
| 4 生成 Generate | 单 patch + `npu_adapt/` 兼容包，`--check` 硬门 | [references/generate.md](references/generate.md) |
| 5 迭代 Iterate | 有界冒烟修正循环（仅迭代模式；上限 5 轮、同错 2 轮熔断） | [references/iterate.md](references/iterate.md) |
| 6 交付 Deliver | 三态验收态 + 八节报告 | [references/deliver.md](references/deliver.md) |

下游阶段只读 manifest/verdicts，不回头翻用户代码——契约断了（字段缺失）就回上一阶段补，不就地私改。

## 知识库（判定的第一依赖，用法细则在 judge.md）

两层结构（工单 05 定案）：

- **判定卡片层 `data/cards/*.yaml`**：一族 GPU 算子/设备惯用法一张卡（38 张种子集）——判定档、
  替换形态（API 替换 / 等价重写）、约束、证据等级、架构支持、来源、坑。卡片命中即最快路径。
- **快照层 `data/snapshots/`**：torch_npu `op_plugin_functions.yaml` + `derivatives.yaml` +
  DrivingSDK 61 算子表与单算子规格，**原样离线副本，只 grep 不整读**（351KB 表整读会淹掉上下文）。
  联网刷新按 `data/snapshots/SNAPSHOT_META.yaml` 的重抓清单执行。

## 生态分叉（全流水线唯一分叉点）

manifest 的 `eco` 标签决定 Judge/Generate 额外加载哪份 playbook：

| eco | playbook | 状态 |
|---|---|---|
| `mm` | [references/playbooks/mm.md](references/playbooks/mm.md) | 已策划（逐层修改清单 + 报错→修法表） |
| `ultralytics` | references/playbooks/ultralytics.md | 占位（未策划，走通用规则） |
| `detectron2` | references/playbooks/detectron2.md | 占位（未策划，走通用规则） |
| `unknown` | 无 | 照常出 patch+报告，报告显著标注"生态未识别" |

占位生态与 `unknown` 不减免任何阶段：知识库规则本就生态无关，playbook 只是经验加速层；
走通用路径产出的报告须在 ① 标注"该生态 playbook 未策划"。

## 工件落点（工作目录）

`manifest.yaml`、`verdicts.yaml`（工作副产物，交付去留随用户）、patch 文件、适配报告
（模板 `templates/report.md`，节号 ①–⑧）。patch 形态基线看 08 原型：
`.scratch/ascend-npu-adapt/prototype/bevformer_npu_adapt.patch`（若不在本仓，按 generate.md 自建）。

## 语言

工件与报告中文；代码、算子名、报错原文保持英文。
