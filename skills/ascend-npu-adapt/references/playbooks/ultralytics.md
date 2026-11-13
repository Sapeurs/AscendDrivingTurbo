# Playbook · ultralytics 生态 —— **未策划**

## 未策划声明

本生态 playbook 未策划（工单 11 裁决：v1 不填实）。走通用路径（知识库卡片 + 快照 grep + LLM 现场读码）
照常产出 patch 与报告；适配报告 ① 须标注"该生态 playbook 未策划"。不因此减免六阶段任何一步。

## 通用流程指引（占位生态的行为约定）

1. **扫描照常**：按 references/scan.md 全字段出 manifest；ultralytics 系注意
   `ultralytics.nn.tasks`、`torchvision.ops.nms`/`batched_nms`、AMP（`torch.cuda.amp` 用法重）、
   DDP（`torch.distributed` 直用）、自定义模块里的 `F.grid_sample`/DCNv2（部分变体）。
2. **判定走知识库通用规则**（references/judge.md 三级规则）：近纯 torch 模型大概率大量落
   "原生支持"档（functions.yaml grep），自定义扩展少——**别因"没 playbook"保守乱判需开发**，
   规则 2 grep 证据说话。
3. **生成**：兼容包 + 入口注入模式通用（env.py 的 transfer_to_npu 对所有生态成立）；
   AMP/DDP 修正项照 mm 生态同类卡（amp-fp16-v1、hccl-launch-v1）套用，落点自己扫。
4. **报告 ⑤/⑦ 加量**：无经验层意味着更多"现场推理"产物——把每条非常规判定写细，风险清单从严。
5. v2 填实计划见地图 Out of scope；有 NPU 环境踩坑案例后回补本文件。
