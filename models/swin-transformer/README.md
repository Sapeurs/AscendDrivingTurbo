# 1 模型概述及场景

Swin Transformer（Shifted Window Transformer） 是微软在2021年提出的专为视觉任务设计，在保持 Transformer
强大表达能力的同时，显著降低计算开销的模型。被业界认为是是首个真正将 Transformer 高效应用于通用视觉任务并全面超越 CNN
的模型之一。

Swin Transformer 作为当今工业界目标检测、语义分割、医学影像等任务的默认 backbone
之一，由于其在精度、通用性、多任务适配性上极佳的平衡性，被广泛应用于各个需要高准确率的工业场景，例如自动驾驶的行人预警、医疗影像的肿瘤分割和良恶性分级、制造业的质检等。

本案例记录了使用 timm 版 Swin Transformer 基于 ImageNet-1K 数据集完成昇腾 NPU 平台推理验证的过程。

# 2 环境配置

## 2.1 基础环境配置

- python 3.10 （容器内）
- torch 2.5.1 （容器内）
- torch_npu 2.5.1 （容器内）
- cann_8.0.1 （容器内）
- OS：hce_2.0 （容器内）
- 硬件：910B3
- 基础镜像地址: registry-cbu.huawei.com/atelier/pytorch_ascend:
  pytorch_2.5.1-cann_8.1.rc1-py_3.10-hce_2.0.2503-aarch64-snt9b-20250514161205-a9c5055

## 2.2 构建镜像

在根目录下执行如下命令构建用于推理验证的镜像，镜像名称（命令中的 swin-npu）和 tag（命令中的 v1.0） 可根据需要自定义

```shell
docker build -t swin-npu:v1.0 -f ./scripts/swin-transformer/Dockerfile .
```

## 2.3 启动容器

基于上述构建镜像启动 docker 容器，--name 参数可以根据需要进行自定义，镜像名称和 tag 根据上一步构建参数决定。

```shell
docker run -itd \
    --privileged=true \
    -u root \
    --device=/dev/davinci_manager \
    --device=/dev/devmm_svm \
    --device=/dev/hisi_hdc \
    -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /sys/fs/cgroup:/sys/fs/cgroup:ro \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /usr/bin/hccn_tool:/usr/bin/hccn_tool \
    -v /etc/hccn.conf:/etc/hccn.conf \
    -v /usr/local/Ascend:/usr/local/Ascend \
    --shm-size 1024g \
    --net=host \
    --name swin_npu \
    swin-npu:v1.0 \
    /bin/bash
```

（可选但推荐）额外的，如需将主机上的路径挂载到容器内，以让容器内能直接读取到主机上的文件（例如权重、验证数据集等），可在上述启动参数中额外增加一行：

```shell
    -v ${主机路径}:${容器路径}
```

## 2.4 进入容器

进入容器，容器名称同上一步中的 --name 参数

```shell
docker exec -it swin_npu bash
```

# 3 运行指导

## 3.1 操作前说明

如在后续步骤中因诸如网络问题、容器空间大小问题等，无法直接在容器内下载数据集或权重，可以在主机上准备一个工作目录，先在主机上完成下载并放置到工作目录，或是通过别的方式下载后上传到主机上的工作目录，之后采用以下两种方式之一进行操作：

### 3.1.1 将主机工作目录挂载到容器内（推荐）

在第2.3步中参照可选步骤，添加一行挂载参数，使容器能够直接读取主机上的文件，例如：

```shell
    -v /home/xxx/workspace:/root/workspace
```

### 3.1.2 将主机动作目录拷贝到容器内

使用如下命令从主机将文件拷贝到容器中：

```shell
docker cp <主机路径> <容器名或ID>:<容器内路径>
```

其中，主机路径可以是文件或者目录（建议勿以 / 结尾），容器内路径建议确保该目录已经存在（建议以 / 结尾），例如：


```shell
docker cp /home/xxx/workspace swin_npu:/root/
```

## 3.2 下载测试数据集

由于 Swin Transformer 标准版是为 ImageNet 设计的，这里选用经典的 ImageNet-1K 作为测试数据集。
完整 ImageNet-1K 数据集比较大，而测试仅涉及 ImageNet-1K 的验证集，因此直接从 modelscope 下载 ImageNet-1K 的验证集即可。
ImageNet1K 验证集路径：https://www.modelscope.cn/datasets/tany0699/imagenet_val/files 。
也可使用Git命令下载：git clone https://www.modelscope.cn/datasets/tany0699/imagenet_val.git
（注：若 Git 版本较老，不支持 lfs，可能只能拉取到元数据文件，请升级 Git 或手动下载数据集）。

通过如下命令解压：

```shell
unzip imagenet_val.zip
```

得到对应数据集，结构如下：

```text
imagenet_val/                # 数据集根目录
├── n01440764/               # 类别文件夹（synset ID，如 n01440764 代表 tench）
│   ├── ILSVRC2012_val_00000293.JPEG
│   ├── ILSVRC2012_val_00002138.JPEG
│   └── ...                  # 该类别的所有图片
├── n01443537/               # 另一个类别（如“goldfish”）
│   └── ...
└── ...                      # 共1000个类别文件夹
```

通过如下操作整理为标准格式：

```shell
mkdir val
mv n* val/  # 将类别文件夹下移到 val 目录，其它元数据文件留在原地
```

整理后的结构如下：

```text
imagenet_val/                # 数据集根目录
└── val/                     # 验证集
    ├── n01440764/           # 类别文件夹（synset ID，如 n01440764 代表 tench）
    │   ├── ILSVRC2012_val_00000293.JPEG
    │   ├── ILSVRC2012_val_00002138.JPEG
    │   └── ...              # 该类别的所有图片
    ├── n01443537/
    │   └── ...
    └── ...                  # 共1000个类别文件夹
```

如果使用其它数据集可能需要修改分类头（head）、resize 数据集图片，以及做微调才能得到相对较好的效果。

## 3.3 模型型号选择与权重下载

本案例使用 timm 版 Swin Transformer，timm 支持的 Swin Transformer 版本较多，根据 Swin Transformer 本身的结构，主流的有如下几种：

- swin_tiny_patch4_window7_224
- swin_small_patch4_window7_224
- swin_base_patch4_window7_224
- swin_base_patch4_window12_384
- swin_large_patch4_window7_224
- swin_large_patch4_window12_384

这里我们选用经典的 swin_base_patch4_window7_224 型号为例。

而 timm 版预训练权重开源在 Hugging Face，地址为：https://huggingface.co/timm/models 。
根据我们选择的型号 swin_base_patch4_window7_224，可以通过该地址进行检索过滤：
https://huggingface.co/timm/models?search=swin_base_patch4_window7_224 。
可以看到如下几种权重：

- swin_base_patch4_window7_224.ms_in22k_ft_in1k # 基于 ImageNet-22K 预训练，再基于 ImageNet-1K 微调
- swin_base_patch4_window7_224.ms_in22k # 基于 ImageNet-22K 预训练
- swin_base_patch4_window7_224.ms_in1k # 基于 ImageNet-1K 预训练

基于我们使用的数据集，我们选用第一种和第三种都可以，本案例以第一种基于 ImageNet-22K 训练，微调到 ImageNet-1K 的权重为例（相比于直接基于
ImageNet-1K 预训练有更高的精度，因此实际使用也是该种更通用）。

该权重的仓库主页地址为：https://huggingface.co/timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k/tree/main 。
可使用Git命令下载：git clone https://huggingface.co/timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k
（注：若 Git 版本较老，不支持 lfs，可能无法拉取到权重文件，请升级 Git 或手动下载权重文件）

## 3.4 运行脚本

总共有两个脚本：

- swin_inference.py
- swin_inference.sh

其中 swin_inference.sh 为入口脚本，执行如下命令可查看使用帮助：

```shell
sh swin_inference.sh -h
```

返回为：

```text
用法: sh swin_inference.sh [options]
Options:
  -h, --help      展示这条帮助消息
  --device-id     指定的加速卡ID，默认值：0
  --data-path     数据集路径，默认值：./imagenet_val
  --model-name    timm模型名称，默认值：swin_base_patch4_window7_224
  --weights-path  模型权重路径，精确到具体权重文件，默认值：./timm/swin_base_patch4_window7_224.ms_in22k_ft_in1k/model.safetensors
  --batch-size    批处理规模，根据显存情况填写，默认值：512
  --num-workers   数据加载时使用的子进程（worker）数量，根据CPU情况填写，默认值：32
```

记录下验证数据集路径和权重路径，按如下参数执行推理脚本：

```shell
sh swin_inference.sh \
  --device-id 0 \
  --data-path ${验证数据集路径} \
  --model-name swin_base_patch4_window7_224 \
  --weights-path ${权重文件路径} \
  --batch-size 512 \
  --num-workers 32
```

模型执行结果见执行目录下生成的日志文件 swin_inference.log。

## 4 验证评估

由以下对比可知，同参数下，Swin Transformer 基于 ImageNet-1K 数据集运行于 GPU 和转换到 NPU 相比有如下结论：

- Top-1 准确率接近，NPU 精度丢失小于 0.01%
- Top-5 准确率完全相同，NPU 无精度丢失，且不随 batch size 波动
- 执行时间随 batch size 波动较大，小 batch 下 NPU 利用率相对较低，大 batch 下 NPU 吞吐优势显现

| Batch Size | NPU Top-1            | GPU Top-1            | NPU Top-5            | GPU Top-5            | NPU 执行时间 | GPU 执行时间 |
|------------|----------------------|----------------------|----------------------|----------------------|----------|----------|
| 32         | 0.8473 (42367/50000) | 0.8474 (42371/50000) | 0.9746 (48729/50000) | 0.9746 (48731/50000) | 03:00    | 01:20    |
| 64         | 0.8474 (42368/50000) | 0.8474 (42372/50000) | 0.9746 (48729/50000) | 0.9746 (48731/50000) | 02:03    | 01:14    |
| 128        | 0.8474 (42368/50000) | 0.8475 (42373/50000) | 0.9746 (48729/50000) | 0.9746 (48730/50000) | 01:36    | 01:15    |
| 256        | 0.8473 (42367/50000) | 0.8474 (42370/50000) | 0.9746 (48729/50000) | 0.9746 (48731/50000) | 01:24    | 01:18    |
| 512        | 0.8473 (42366/50000) | 0.8474 (42370/50000) | 0.9746 (48729/50000) | 0.9746 (48731/50000) | 01:23    | 01:26    |
| 1024       | 0.8474 (42368/50000) | 0.8474 (42370/50000) | 0.9746 (48729/50000) | 0.9746 (48731/50000) | 01:25    | 01:43    |
| 2048       | 0.8474 (42370/50000) | ——                   | 0.9746 (48729/50000) | ——                   | 01:42    | ——       |

以下为 batch-size=512 时的执行结果返回供参考

GPU执行结果和耗时：

```text
推理中: 100%|██████████| 98/98 [01:26<00:00,  1.13it/s]

============================================================
评估完成 | 设备: CUDA | 模型: swin_base_patch4_window7_224
Top-1 准确率: 0.8474 (42370/50000)
Top-5 准确率: 0.9746 (48731/50000)
============================================================
```

NPU执行结果和耗时

```text
推理中: 100%|██████████| 98/98 [01:23<00:00,  1.17it/s]

============================================================
评估完成 | 设备: NPU | 模型: swin_base_patch4_window7_224
Top-1 准确率: 0.8473 (42366/50000)
Top-5 准确率: 0.9746 (48729/50000)
============================================================
```