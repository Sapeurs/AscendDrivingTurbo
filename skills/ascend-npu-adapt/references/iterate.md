# 阶段 5 · 迭代 Iterate（仅迭代模式；静态模式整体跳过）

前置：patch 已生成且 `--check` 过。目标：在真实 NPU 上把训练循环跑到不出算子错误。

## 冒烟：复用用户训练入口 + 注入步数上限

**不造独立 smoke 脚本**——独立脚本测不到用户真实配置管线。做法：

- mm 生态：`cfg.options.runner.max_iters=10` 式命令行覆盖（`--cfg-options`），或临时改 runner 段；
- 陌生入口：LLM 读入口参数构造最小启动命令（能少数据少 epoch 就少）；
- 各生态的具体参数注入法属 playbook 内容；占位生态走通用推理。
- 判据：**默认 10 step 出 loss、无算子错误 = 跑通**。随机初始化权重可（无精度承诺）。

## 有界循环

```
apply patch → 冒烟 → 读报错 → 归因 → 修正（仅 patch 范围，绝对规则 5）→ 重跑
```

- 循环上限 **5 轮**；**同一报错连续两轮未修复即熔断**（绝对规则 7），交 `BLOCKED`，
  报告 ⑧ 交代卡在哪、已试什么（失败即文档）。
- 每轮记录：报错原文（verbatim 要点）→ 归因 → 修法是否出 patch 范围 → 结果 → 渲染进报告 ⑧。

## 回验顺序

报错算子在 `verdicts.yaml` 里是低置信 → 按卡片 `known_pitfalls` 与报告 ⑦ 的回验动作处理
（例：NpuFusedAdamW 报错回退 AdamW、pin_memory 报错回退 False——回退也是 patch 范围内的修正）。
playbook 的"报错→修法表"先查，**表外报错走现场推理并把修法建议回写报告 ⑧**（供维护者增补表）。

## 调试开关（报错栈看不清时）

`ASCEND_LAUNCH_BLOCKING=1`（同步执行拿真实故障点栈）+ `TASK_QUEUE_ENABLE=0`（关流水取准确 async-error）——
仅诊断期使用，交付的运行指引恢复生产值。

## 完成判据

冒烟 10 step 出 loss 无算子错误 → 交付态 `SMOKE_PASSED`；或熔断 → `BLOCKED`。两态都要在报告 ⑧ 有逐轮记录。
