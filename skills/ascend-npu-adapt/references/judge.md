# 阶段 3 · 判定 Judge

输入：manifest 的 `operator_call_sites` + `eco`（决定加载哪份 playbook）。
输出：`verdicts.yaml`（模板 `templates/verdicts.yaml`）——逐算子判定 → 置信档 → patch 落点 → 依据卡；
属工作副产物不进交付三件套；Iterate 回验时查它（**优先回验低置信项**）。

## 三级判定档位

`原生支持` / `Patch 替换（API 替换）` / `Patch 替换（等价重写）` / `需开发`。
后两形态是替换档的两个子形态（工单 06）：API 替换 = 静态改写调用点为显式 `mx_driving.*` 调用（须环境装有）；
等价重写 = 纯 PyTorch 兜底实现进 `npu_adapt/`（零额外依赖，注明性能/精度代价）。**不调用运行时 Patcher**——
其补丁表只作为卡片素材吸收。

## 有序规则（对 manifest 每个算子调用点执行）

### 规则 1 · 卡片优先

在 `data/cards/` 找该算子族（按 `gpu_op`/`call_sites` 画像匹配，`rg -l <算子名> data/cards/` 起步）：

- 命中 → 按 `verdict` + `replacement` 出，同时**核对约束包络**：把模型实际用法（dtype、shape、
  heads/embed_dims 等，取 manifest 的 `shape_profile`）对卡片 `constraints` 逐条过。
  过 → 按证据定档：`evidence=released-tested` → **标准档**；
  `supported-unreleased`/`doc-only`/`community` → **Patch 替换（低置信）**——patch 照出，
  报告显著标注"未经厂商版本测试，异常优先回验此算子"（绝对规则 4 的执行位）。
  证据定级约定：**厂商官方模型示例（model_examples）patch 在用 → 计 released-tested**（08 裁决，
  优先于 API 表 Released 空列）；仅表列 ✓ 而无示例背书 → supported-unreleased。
- 约束**不满足** → 卡片替换档不可用：有 `torch_rewrite` 备选走重写，否则降到需开发，报告 ⑦ 记原因。
- 核对 `arch` 列：目标架构不支持（取 `data/chip-arch-map.yaml`）→ 该卡按不可用处理，同样降级并说明。

### 规则 2 · 未知算子强制快照 grep 兜底（绝对规则 1）

卡片未命中时**禁止直接判"需开发"**，先 grep `data/snapshots/`：

```bash
grep -n "<算子名或候选名>" data/snapshots/op_plugin_functions.yaml   # 前向
grep -n "<...>_backward\|<...>bk" data/snapshots/derivatives.yaml    # 反向声明
grep -n "<算子名>" data/snapshots/driving-sdk-api-README.md          # DrivingSDK 61 表
grep -n "<算子名>" data/snapshots/driving-sdk-context/*.md 2>/dev/null
```

命中 functions.yaml → 判**原生支持**（transfer_to_npu 桥接 aten；记录依据行号）。
带 `backward:` 条目或 `*bk` 才算有反向——只有前向的算子用于训练要标注反向缺口。
全部未命中 → **需开发**：进报告 ④（算子名 + 调用点 `file:line`，**不含开发方案**，Q10），
报告标注"依据离线快照（版本/日期），联网可刷新复核"。

### 规则 3 · 多来源冲突仲裁序

卡片与快照都命中、或多卡命中时，定序：

1. **约束匹配优先**——模型实际用法落在谁的能力包络内谁赢；
2. 都可行 → **DrivingSDK 融合算子优先**（团队在意训练吞吐；注意这扩大 mx_driving 依赖面，
   "未装 DrivingSDK"按受理的降级线回 native/重写）；
3. 同级 → 比 `evidence` 等级。

性能不作为独立判据（融合优先已体现性能取向）。冲突裁决过程记进 verdicts 的 `note`，报告 ③ 可追溯。

## 低置信回验清单

所有非 `released-tested` 判定 + 所有降级项汇总成清单，交付时渲染进报告 ⑦。

## 完成判据

manifest `operator_call_sites` 里**每一条**都有 verdict（含 `n/a-blocker` 类非算子项的处置结论）；
每个"需开发"判定都附规则 2 的 grep 证据（查过什么、未命中）；无一处引用不存在的卡片。
