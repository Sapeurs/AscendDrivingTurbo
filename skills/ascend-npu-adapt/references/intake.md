# 阶段 1 · 受理 Intake

产出：补齐的输入参数集 + 模式判定，写入 manifest 的 `target`/`driving_sdk` 段起点。

## 输入契约

必需：① 待适配模型代码目录 ② 目标芯片。可选：CANN/torch_npu 版本、DrivingSDK 是否已装、GPU 基线信息、模式声明。

## 缺项处理

把所有缺失项攒成**一张清单一次问完**（bounded 问询），禁止逐参数多轮往返——每多一轮问询，用户耐心与上下文预算双亏。

## 默认值规则

- 芯片缺省 `910C`；未知芯片查 `data/chip-arch-map.yaml`，未命中按 A3 判并记下"假设标注"（报告 ① 必现）。
- **CANN/torch_npu 版本缺省不猜**：用户声明为准。静态模式未声明 → 报告标注"未验证"；迭代模式 → 从环境实测读出（`npu-smi`、`python -c "import torch_npu; print(torch_npu.version.__version__)"` 等）。
- DrivingSDK 缺省**已装**（工单 06）。判"未装"时走降级线：可重写算子用纯 PyTorch 等价兜底进 `npu_adapt/`，其余进需开发清单，报告 ⑤ 附安装建议。
- GPU 基线信息给了 → 进报告 ⑥ 对齐指引；没给 → ⑥ 只出通用操作步骤。

## 模式判定

跑 `npu-smi`：可用 → 迭代模式（问询清单含 opt-out）；不可用 → 静态模式。判定的实际输出（命令与结果）记下来，报告 ① 的验收态抬头由此而来。

## 联网刷新

显式 opt-in，默认否。选了 → 在 Judge 前执行一次：按 `data/snapshots/SNAPSHOT_META.yaml` 重抓快照层文件并与本地 diff；卡片 `sources[]` 标注的上游版本若已升版，报告 ⑦ 提示对应卡片待复核。刷新失败不阻断：降级离线快照，报告 ① 标注"依据快照日期 <SNAPSHOT_META.collected_date>"。

## 完成判据

输入契约必需项全部有值或有明确默认；模式已判；刷新选择已定。任何"假设"（芯片映射、版本未声明）都已记录待报告标注。
