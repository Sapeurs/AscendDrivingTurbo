# 阶段 4 · 生成 Generate

输入：manifest + verdicts（+ 生态 playbook，若已策划）。
输出：**一个** `git apply` patch（对既有文件的改写 + 通过 patch 新增文件）——一次审计一次打，不出多包。

## 组织：兼容包 `npu_adapt/`

新增文件集中进模型根目录顶层 `npu_adapt/`：

- `env.py` —— 入口注入：`import torch_npu` + `from torch_npu.contrib import transfer_to_npu`
  + `torch.npu.set_compile_mode(jit_compile=False)`。训练/测试入口第一行 `from npu_adapt import env  # noqa: F401`
  （必须在业务 import 之前，否则 `.cuda()` 字面量已执行、桥接晚了一拍）。
- `<op>.py` —— 各算子的等价重写实现（msda、tensors 缓存工具等按 verdicts 落）。
- `runtime.py` —— 运行时辅助（`pin_memory_device` 参数注入、版本探测降级等）。
- `smoke.py` —— 迭代冒烟支撑（步数上限注入等，见 iterate.md）。

**最小侵入通则（工单 08 定案）**：等价形态优先进 `npu_adapt/`，而不是改用户代码的构造签名、
连改 config——能在兼容包里解决的不伸进原文件；对原文件只改 import 与调用点。
改后无人 import 的原文件**保留不删**（死代码），报告 ② 标注遗留。

## API 替换的签名纪律

改写为 `mx_driving.*` 显式调用时，**以卡片 `replacement.api_replacement` 的签名为准**，容纳接口差异
（例：`bev_pool_v3` 多两个 None 占位、geom_feats 须 `.to(torch.int32)`、shape 用展开 list——见 bev-pool-v1 卡）。
调用点前注入卡片 `constraints` 的自检断言（如 heads≤8、embed_dims≤256），越界 fail-fast 报清晰错误，
好过 kernel 里莫名崩。未装 DrivingSDK 路线：同落点自动降级 `torch_rewrite` 实现（import 探测），
性能代价写报告 ⑤。

## 依赖侧改动

外部仓（mmcv/mmdet/mmdet3d/detectron2）的改动**不进本 patch**（skill 不代打，工单 08 边界裁决），
汇总成"照做可执行"清单进报告 ⑤（D 编号：对象、动作、patch 来源）。

## 质量硬门（绝对规则 2）

两类 10 干跑踩过的形态陷阱，改写时自查：
- **shell 脚本**：续行反斜杠 `\` 后不可跟注释（变转义空格、续行断裂）——注释放独立行。
- **Python 调用点**：显式关键字与 `**kwargs` 展开不可同名键（构造期即 TypeError）——单源给参。

```bash
git apply --check <patch>        # 不过不交付；非 git 仓库输入照常出 unified diff 并在报告标注"未经 git apply 校验"
python -m py_compile $(新增/改动的 .py 文件)   # 语法级验证
```

形态基线参照 08 原型工件（`bevformer_npu_adapt.patch`：21 文件 +199/−82，21 个 diff 头、6 个
`npu_adapt/` 新增文件）——若该路径不可达，按本节规则自建。

## 完成判据

verdicts 里每个 `patch_sites` 都在 patch 中有对应 diff（反之亦然，无来路文件）；
`git apply --check` 通过实录；报告 ② 的 M 编号与 patch 内容一一对得上。
