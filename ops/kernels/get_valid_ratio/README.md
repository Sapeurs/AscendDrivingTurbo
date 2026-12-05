# AdDrivingGetValidRatio（BEVFusion padding-mask 有效比例算子）

## 来源

mmdet3d `BEVFusionHead._get_valid_ratio`：由 `(B, H, W)` padding mask 计算每个 batch
的有效高度/宽度比例 `(B, 2) = [valid_ratio_w, valid_ratio_h]`，供后续 BEV 特征
采样网格归一化使用。原链路为两个 `torch.sum` + 除法 + `stack` 的 eager 小算子组合。

## 接口

```python
from ad_driving import get_valid_ratio

ratio = get_valid_ratio(mask)   # (B, H, W) bool|float32 -> (B, 2) float32
```

| 方向 | 名称 | 形状 / 类型 | 说明 |
|---|---|---|---|
| 输入 | `mask` | `(B, H, W)` bool / float32 | `True`/`1.0` 表示 padded(invalid) |
| 输出 | `valid_ratio` | `(B, 2)` float32 | `[valid_ratio_w, valid_ratio_h]` |

语义（与 mmdet3d 参考实现完全一致）：

```python
valid_H = torch.sum(~mask[:, :, 0], 1)
valid_W = torch.sum(~mask[:, 0, :], 1)
valid_ratio = torch.stack([valid_W.float() / W, valid_H.float() / H], -1)
```

## 说明

- 多核按 batch 切分（`usedCoreNum = min(coreNum, B)`），各核写 `(B, 2)` 中互不相交
  的连续段，标量写无竞争、确定性；首行归约向量化（DataCopyPad + ReduceSum），
  首列归约保留标量（跨行 stride=W 无稳定 MTE2 跨步装载先例）。
- mask 为 0/1 float，`(1-mask)` 求和为精确整数浮点（W/H << 2^24 无舍入），
  向量树归约与标量顺序求和结果一致，输出与 PyTorch 参考逐位一致。
- 支持架构：ascend910b / ascend910_93 / ascend950。
