# 1 模型介绍
DINOv3 是 Meta 于 2025 年发布的第三代自监督视觉基础模型，依托 17 亿张无标注图像完成训练，参数规模最大达 70 亿，核心创新在于 Gram 锚定技术，有效解决了大模型长期训练中密集特征退化的难题，无需人工标注即可生成高分辨率密集特征。该模型构建了涵盖 ViT、ConvNeXt 架构的多尺度模型家族，从轻量级到旗舰版全覆盖，无需下游微调就能在分割、检测、深度估计等 30 + 视觉任务中刷新公开纪录，同时支持高分辨率适配和文本对齐，兼顾性能与部署灵活性，成为计算机视觉领域自监督学习的里程碑式模型。

本案例记录了使用dinov3基于 ImageNet-100 数据集完成昇腾 NPU 平台推理验证的过程。
# 2 环境配置
## 2.1 基础环境配置
- python 3.11
- torch 2.5.1
- torch_npu 2.5.1
- cann_8.2.rc2
- OS：hce_2.0.2503
- 硬件：910B-A2
- 镜像地址: registry-cbu.huawei.com/atelier/pytorch_ascend:pytorch_2.5.1-cann_8.2.rc1-py_3.11-hce_2.0.2503-aarch64-snt9b-20250729103313-3a25129
## 2.2 构建镜像
在根目录下执行dockerfile

```
docker build -t dinov3-npu:v1.0 -f ./scripts/dinov3/dockerfile .
```
## 2.3 启动容器

docker容器启动脚本 run_docker.sh

```
bash run_docker.sh dinov3-npu # 可换成自定义的容器名
```
进入容器

```
docker exec -it dinov3-npu bash  # 对应自定义的容器名
```
# 3 运行指导
## 3.1 拉取基线代码

从官方git仓拉取代码 

```
git clone https://github.com/facebookresearch/dinov3.git
cd dinov3
pip install .
```
所需依赖会同步安装，执行

```
pip show
```
可以看到安装后的dinov3包的基本信息
![](1.png)
## 3.2 下载测试数据集
选用imageNet作为测试数据集
原imageNet数据集比较大，测试使用imageNet-100，从modelscope下载对应数据集即可
image-net-100数据集路径：https://www.modelscope.cn/datasets/Georgehhhh/ImageNet100
也可使用命令下载：git clone https://www.modelscope.cn/datasets/Georgehhhh/ImageNet100.git
解压得到对应数据集

```
mini_imagenet/               # 数据集根目录
├── train/                   # 训练集
│   ├── n01440764/           # 类别文件夹（synset ID，如“n01440764”代表“tench”）
│   │   ├── n01440764_10026.JPEG
│   │   ├── n01440764_10027.JPEG
│   │   └── ...              # 该类别的所有图片
│   ├── n01443537/           # 另一个类别（如“goldfish”）
│   │   └── ...
│   └── ...                  # 共100个类别文件夹
└── val/                     # 验证集
    ├── n01440764/           # 同样按类别组织的文件夹
    │   ├── ILSVRC2012_val_00000293.JPEG
    │   └── ...
    ├── n01443537/
    │   └── ...
    └── ...

```
使用其他图像数据集时，需要修改代码中features_batch中的split参数，即对应的图像子路径，此处使用测试数据，所以split='val'
## 3.3 下载模型权重
官方提供的权重下载路径需要在META官方注册申请下载
项目官网：https://ai.meta.com/blog/dinov3-self-supervised-vision-model/
自验证使用dinov3_vits16plus模型
可选的预训练模型

```
# DINOv3 ViT models pretrained on web images
dinov3_vits16
dinov3_vits16plus
dinov3_vitb16
dinov3_vitl16
dinov3_vith16plus
dinov3_vit7b16

# DINOv3 ConvNeXt models pretrained on web images
dinov3_convnext_tiny
dinov3_convnext_small
dinov3_convnext_base
dinov3_convnext_large

# DINOv3 ViT models pretrained on satellite imagery
dinov3_vitl16
dinov3_vit7b16
```
## 3.4 运行脚本
在代码开始配置对应的四个下载配置路径，默认为根目录路径：
imagenet100_root = "./mini_imagenet" # 数据集路径
model_name = "dinov3_vits16plus" # 模型选择
weight_path = "./dinov3_vits16plus_pretrain_lvd1689m.pth" # 模型对应的权重文件
dinov3_path = "./dinov3" # dinov3源码路径

执行推理脚本：
```
python3 dinov3_inference.py
```
生成对应的特征向量文件：imagenet100_val_features_batch.pkl
# 4 验证评估
## 4.1 测试环境

| **产品与解决方案**         | **对象**                                                                                                                                           | **版本号**    |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ | ---------- |
| **硬件配套**            | GPU Driver  Version                                                                                                                              | 535.183.01 |
| NPU Driver  Version | 24.1.0.3                                                                                                                                         |            |
| GPU                 | L2  22.5G                                                                                                                                        |            |
| NPU                 | Snt9b3  64G单卡                                                                                                                                    |            |
| **软件配套**            | Python                                                                                                                                           | 3.11.10    |
| Torch               | 2.5.1                                                                                                                                            |            |
| Torch_npu           | 2.5.1                                                                                                                                            |            |
| 镜像                  | swr.cn-southwest-2.myhuaweicloud.com/atelier/pytorch_ascend:pytorch_2.5.1-cann_8.1.rc1-py_3.10-hce_2.0.2503-aarch64-snt9b-20250514161205-a9c5055 |            |
## 4.2 性能精度测试
使用逻辑回归（Logistic Regression）评估结果
评估脚本

```
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def quick_evaluate(features_path):
    """
    快速评估特征准确率
    """
    # 加载特征
    with open(features_path, 'rb') as f:
        data = pickle.load(f)
    
    X = data['features_matrix']
    y = data['labels']
    
    print(f"特征矩阵: {X.shape}")
    print(f"标签: {y.shape}")
    
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # 训练逻辑回归
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)
    
    # 评估
    y_pred = clf.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n逻辑回归准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    return accuracy

# 使用
accuracy = quick_evaluate('imagenet100_val_features_batch.pkl')
```
GPU执行结果和耗时
![](2.png)
NPU执行结果和耗时
![](3.png)
最后的对比结果
| **资源类型** | **测试数据集**          | **图片数** | **参数配置**   | **推理耗时** | **精度结果**                        |
| -------- | ------------------ | ------- | ---------- | -------- | ------------------------------- |
| L2       | image-net-100 | 1000      | batch_size=32 | 5.25s       | 79.77% |
| Snt9b    | image-net-100 | 1000      | batch_size=32 | 11.01s      | 79.77% |

经过对比，在验证环境下，GPU L2与NPU Snt9b的精度相同，NPU Snt9b性能为GPU L2的47.7%