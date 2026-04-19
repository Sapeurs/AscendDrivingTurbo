## MaskDINO 入门指南

本文档简要介绍了 **MaskDINO** 的使用方法。

### 1. 模型介绍
Mask DINO 是一个统一的目标检测与图像分割框架，由 IDEA 研究院等机构提出。它的核心思想是在强大的检测模型 DINO（DETR with Improved Denoising Anchor Boxes）基础上，加入一个分割分支，从而用一套架构处理目标检测、实例分割、全景分割和语义分割等多种任务。
Mask DINO 的流程可以理解为：
1. 特征提取：模型首先通过一个骨干网络（如 ResNet-50 或 SwinL）提取图像的多尺度特征。
2. Transformer 处理：这些特征被送入一个基于 Transformer 的 DINO 模块进行处理。DINO 模块通过迭代优化，逐步精炼对物体位置（边界框）的预测。
3. 统一预测：DINO 模块生成的“查询（Query）嵌入”会被同时用于两个任务：
   ● 目标检测：预测物体的类别和边界框。
   ● 图像分割：与高分辨率的像素嵌入图进行点积运算，生成每个物体的像素级二进制掩码（mask），实现分割。

### 2. 环境配置
#### 基础环境信息
● python 3.11
● torch 2.5.1
● torch_npu 2.5.1
● cann_8.2.rc2
● OS：hce_2.0.2503
● 硬件：910B-A2

#### 容器环境配置
1. 通过`docker build`命令，将DockerFile打成镜像文件
2. 通过镜像文件，创建并启动容器
3. 进入容器以后，首先在根目录下通过git下载detectron2源码并安装
```shell
		# 进到根目录下
		cd /
		# 检查容器根目录下是否已存在detectron2文件夹，如果没有，通过git下载detectron2源码到本地
		git clone https://github.com/facebookresearch/detectron2.git
		# 进入文件夹
		cd /detectron2
		# 安装detectron2
		pip install -e .
```
4. 接着在根目录下下载MaskDino模型源码，下载完成以后，模型代码位于根目录下的MaskDINO-main文件夹内
```shell
		# 进到根目录下
		cd /
		# 通过git下载MaskDino源码到本地
		git clone https://github.com/IDEA-Research/MaskDINO.git
```
5. 对MaskDino模型代码中的源码做一下改动
```shell
		# 进入MaskDINO文件夹
		cd /MaskDINO-main
		# 打开算子文件ms_deform_attn_cpu.cpp
		vim maskdino/modeling/pixel_decoder/ops/src/cpu/ms_deform_attn_cpu.cpp
		# 将下面的头文件声明注释掉
		// #include <ATen/cuda/CUDAContext.h>
		# 进入对应的算子编译文件夹下
		cd maskdino/modeling/pixel_decoder/ops
		# 启动编译脚本
		sh make.sh
```
至此，环境配置完成。

### 3. 运行指导
1. 选择一个模型及其配置文件
   - 例如：
     - 配置文件路径为 `/configs/coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml`。
     - Model file [MaskDINO (hid 1024) ](https://github.com/IDEA-Research/detrex-storage/releases/download/maskdino-v0.1.0/maskdino_r50_50ep_300q_hid1024_3sd1_instance_maskenhanced_mask46.1ap_box51.5ap.pth)
2. 我们提供了一个 `demo.py` 脚本，能够演示内置的配置。
3. 运行该脚本(具体用法在run.sh脚本中已有详细举例)：
```shell
	cd demo/
	sh run.sh
```

run.sh中，有关命令行参数的详细信息，请参阅 `demo.py -h` 或查看其源代码，

以了解其行为。一些常用的参数包括：
* 若要在 **webcam** 上运行，将 `--input files` 替换为 `--webcam`。
* 若要在 **video** 上运行，将 `--input files` 替换为 `--video-input video.mp4`。
* 若要在 **CPU** 上运行，在 `--opts` 后添加 `MODEL.DEVICE cpu`。
* 若要将输出保存到目录（用于图像）或文件（用于摄像头或视频），请使用 `--output` 选项。

### 4. 验证评估
1. 通过MaskDino模型对图片集进行检测，程序运行性能信息会直接显示在控制台上

2. 处理后的预测图片和保存结果数据pkl文件会存在/MaskDINO-main/datasets/results文件夹中

3. 使用CoCo-val2017数据集进行性能测试，性能数据如下
| 资源类型 | 测试数据集      | 图片数 | 推理速度    | 推理耗时   | 性能结果                |
|:--------:|:---------------:|:------:|:------------:|:----------:|:------------------------:|
| L2      | CoCo-val2017   | 5000  | 1.1456 it/s | 1h35m28s  | NPU的推理性能           |
| Snt9b   | CoCo-val2017   | 5000  | 0.29 it/s   | 4h46m7s   | 是GPU的25.4%            |

4. 图片对比效果如下图所示：
  ![000000000001](1.jpg)

  ![000000000001_predict](2.jpg) 

  
