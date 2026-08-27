# Traffic Light Detection Model

基于 Sparse4D KeyPoints 范式的红绿灯检测模型，支持 3D 定位、灯型分类、颜色识别、闪烁检测和倒计时识别。

## 架构

```
 imgs [B,3,3,512,1024] → HENet → FPN_LSS → DimReduce → Sparse4DKeyPointsHead → SparseTLHead
```

详见 [OPENSPEC.md](OPENSPEC.md) 和 [模型结构报告](tstl_model_structure_report.md)。

## 快速开始

### 安装依赖

```bash
pip install -r requirements.txt
```

### 训练 (Mock 数据)

```bash
# 默认配置: 5 epochs, batch_size=1, lr=5e-5
python train.py

# 自定义参数
python train.py --epochs 10 --batch_size 1 --lr 1e-4 --num_samples 200
```

### 推理

```bash
# Demo 模式 (随机权重)
python inference.py

# 加载训练好的模型
python inference.py --checkpoint checkpoints/final.pt --num_frames 5
```

## 项目结构

```
models/traffic-lignt/
├── OPENSPEC.md               # 模型规范文档
├── README.md                 # 本文件
├── requirements.txt          # 依赖
├── configs/
│   └── default.py            # 超参数配置
├── models/
│   ├── backbone.py           # HENet 骨干网络
│   ├── neck.py               # FPN_LSS 特征融合
│   ├── dim_reduce.py         # 维度压缩
│   ├── anchor_encoder.py     # 3D 位置编码
│   ├── instance_bank.py      # 查询初始化
│   ├── deformable.py         # 可变形特征聚合
│   ├── refine.py             # 精炼模块
│   ├── decoder.py            # 4 层稀疏解码器
│   ├── qim.py                # 时序跟踪模块
│   ├── sparse_tl_head.py     # 灯板级属性子头
│   ├── loss.py               # 损失函数
│   └── traffic_light_model.py # 主模型
├── data/
│   └── mock_dataset.py       # Mock 数据加载
├── train.py                  # 训练脚本
└── inference.py              # 推理脚本
```

## 模型能力

| 能力 | 类别数 | 说明 |
|------|--------|------|
| 3D 定位 | - | (x, y, z) 自车坐标 |
| 灯型分类 | 17 | 圆形、箭头、自行车等 |
| 颜色识别 | 5 | 红、黄、绿、黑、未知 |
| 闪烁状态 | 2 | 闪烁/不闪烁 |
| 倒计时 | 100 | 十位×个位 (00-99) |

## 关键参数

- **embed_dims**: 128
- **num_anchor**: 32 (最多同时检测 32 个红绿灯)
- **num_decoder**: 4 层
- **num_cams**: 3 (H110°/H60°/H30°)
- **参数量**: ~17M
