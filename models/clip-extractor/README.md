## 1 模型概述
CLIP 通过大规模的 (图像, 文本) 对进行训练，目标是让匹配的图文对在嵌入空间中距离更近，不匹配的更远。
### 1.1 核心机制
1. 双塔结构（Dual Encoder）
CLIP 使用两个独立的神经网络：
   1) 图像编码器（Image Encoder）：如 ViT（Vision Transformer）、ResNet
   2) 文本编码器（Text Encoder）：如 Transformer（基于 BERT 结构）

    它们分别将图像和文本映射到同一个 高维向量空间（Embedding Space）。

2. 对比学习（Contrastive Learning）
训练目标是：
    1) 让匹配的图文对的向量尽可能接近（相似度高）
    2) 让不匹配的图文对的向量尽可能远离（相似度低）
### 1.2 模型信息
模型地址
```text
https://github.com/openai/CLIP
```
数据集 CIFAR-100 获取地址
```text
https://www.cs.toronto.edu/~kriz/cifar.html
```
下载解压之后的结构为
```python
cifar-100-python/
├── train    # 训练数据
├── meta     # 标签数据
└── test     # 测试数据
```
## 2 环境配置
### 2.1 环境信息
```text
python版本： 3.10.6
torch： 2.5.1
torch_npu：2.5.1
cann版本：8.1.RC1
OS版本：HCE 2.0
npu信息：910B3
```
### 2.2 模型构建
#### 2.2.1 构建镜像
在根目录下执行dockerfile
```shell
docker build -t clip-npu:v1.0 -f ./scripts/clip-extractor/dockerfile .
```
#### 2.2.2 启动容器
```shell
docker run -itd --privileged=true -u root --device=/dev/davinci6 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi -v /usr/local/dcmi:/usr/local/dcmi -v /etc/ascend_install.info:/etc/ascend_install.info -v /sys/fs/cgroup:/sys/fs/cgroup:ro -v /usr/local/Ascend/driver:/usr/local/Ascend/driver -v /usr/bin/hccn_tool:/usr/bin/hccn_tool -v /etc/hccn.conf:/etc/hccn.conf --shm-size 1024g --net=host --name clip-extractor clip-extractor-npu:v1.0 /bin/bash
```
#### 2.2.3 进入容器
```shell
docker exec -it clip-extractor bash
```
在容器里面执行
```shell
git config --global http.sslVerify false
pip install git+https://github.com/openai/CLIP.git
```
如果无法安装需要配置代理参照：
```text
https://3ms.huawei.com/next/groups/index.html#/wiki/detail?groupId=3942456&wikiId=6984538&
```
## 3 运行预测
```
python clip_inference.py
```
## 4 验证评估
### 4.1 测试数据集
数据集选取CIFAR-100 test中的10000条数据
### 4.2 性能数据
1，提取的图片特征保存在文件image_features.pkl中，使用余弦相识度计算NPU与GPU的图片特征相识度；

2，单张图片预测时间打印在控制台；

3，精度是以GPU L2的卡为基准；

| 资源类型      | 数据集 |  图片数  | 单张图片推理时间(ms) | 推理精度  |
|:----------|:---:|:-----:|-------------:|:-----:|
| GPU L2    | CIFAR-100  | 10000 |            2 | GPU基准 |
| NPU Snt9b | CIFAR-100 |  10000 |25   | 99.9% |

