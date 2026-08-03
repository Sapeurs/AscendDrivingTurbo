# NPU资源占用测试工具

两个轻量级脚本，用于在NPU（华为昇腾）环境下进行计算和显存资源压力测试。

## 文件说明

```
smodel/
├── model_a_compute.py      # 模型A：NPU计算资源占用测试
├── model_b_memory.py       # 模型B：NPU显存资源占用测试
└── README.md               # 使用说明
```

## 安装步骤

```bash
# 1. 安装PyTorch
pip3 install torch

# 2. 安装torch-npu（华为昇腾NPU支持）
pip3 install torch-npu
```

## 参数说明

两个脚本参数格式完全一致：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--ratio` | 目标占用比例 (0.0-1.0)。模型A为算力占用比例，模型B为空闲显存占用比例 | 1.0（即100%） |
| `--duration` | 运行时长（秒），不指定则持续运行 | 无限 |

## 基本使用示例

```bash
# 模型A：计算资源压力测试（默认100%算力占用）
python3 model_a_compute.py

# 模型B：显存资源压力测试（默认占用全部空闲显存）
python3 model_b_memory.py
```

## 预期效果

在典型NPU配置下：
- **计算利用率**：接近100%（`--ratio 1.0`）
- **显存占用率**：占满全部空闲显存（`--ratio 1.0`）
