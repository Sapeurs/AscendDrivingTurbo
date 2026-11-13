# Playbook · detectron2 生态 —— **未策划**

## 未策划声明

本生态 playbook 未策划（工单 11 裁决：v1 不填实，与 ultralytics 同裁）。走通用路径（知识库卡片 +
快照 grep + LLM 现场读码）照常产出 patch 与报告；适配报告 ① 须标注"该生态 playbook 未策划"。
不因此减免六阶段任何一步。

## 通用流程指引（占位生态的行为约定）

1. **扫描照常**：按 references/scan.md 全字段出 manifest；detectron2 系注意其**自带 CUDA 扩展仓**
   `detectron2/layers/csrc`（nms、batched_nms、ROIAlign、deform_conv）——调用点常经
   `detectron2._C`/`_detectron2` 加载，卡 detectron2-layers-v1 / roi-align-v1 / dcn-v1 先查；
   Mask2Former 的 `MultiScaleDeformableAttnFunction_fp32` 走卡 detectron2-msda-v1。
2. **判定走知识库通用规则**（references/judge.md 三级规则），未知算子规则 2 grep 兜底后才判需开发。
3. **生成**：兼容包 + 入口注入模式通用；依赖侧（重编 detectron2 带 NPU 支持，参考 DrivingSDK
   Mask2Former 示例 `MMCV_WITH_OPS=1 FORCE_NPU=1` 路线）进报告 ⑤ D 清单，skill 不代打。
4. **报告 ⑤/⑦ 加量**：无经验层，非常规判定写细、风险清单从严。
5. v2 填实计划见地图 Out of scope；有 NPU 环境踩坑案例后回补本文件。
