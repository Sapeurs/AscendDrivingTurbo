
# 1 模型介绍

**Faster R-CNN（Faster Region-based Convolutional Neural Network）是计算机视觉领域中一个里程碑式的目标检测模型，由Shaoqing Ren等人在2015年提出** 。它在继承了Fast R-CNN高精度的同时，通过引入一个创新的“区域建议网络”（RPN），极大地提升了检测速度，成为两阶段（Two-Stage）目标检测算法的经典代表。本案例记录了使用vgg16的Faster R-CNN基于pascal_voc数据集完成昇腾 NPU 平台推理验证的过程。


# 2 环境配置

## 2.1 基础环境配置

- python 3.10.6
- torch 2.5.1
- torch_npu 2.5.1
- cann_8.1.RC1
- OS：hce_2.0.2503
- 硬件：910B-A2
- 内网镜像地址: registry-registry-cbu.huawei.com/atelier/pytorch_ascend:pytorch_2.5.1-cann_8.1.rc1-py_3.10-hce_2.0.2503-aarch64-snt9b-20250514161205-a9c5055
- 外网镜像地址（乌兰一、华东二、贵阳一）
  swr.cn-southwest-2.myhuaweicloud.com/atelier/pytorch_ascend:pytorch_2.5.1-cann_8.1.rc1-py_3.10-hce_2.0.2503-aarch64-snt9b-20250514161205-a9c5055

## 2.2 构建镜像

在根目录下执行如下命令构建用于推理验证的镜像，镜像名称（命令中的faster-rcnn）和 tag（命令中的 v1.0） 可根据需要自定义
```
docker build -t faster-rcnn-npu:v1.0 -f ./scripts/faster-rcnn/Dockerfile .
```

## 2.3 启动容器

基于上述构建镜像启动 docker 容器，--name 参数可以根据需要进行自定义，镜像名称和 tag 根据上一步构建参数决定。
```
docker run -itd \
   --privileged=true \
   -u root \
   --device=/dev/davinci5 \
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
   --shm-size 1024g \
   --net=host \
   --name faster-rcnn-npu \
   faster-rcnn-npu:v1.0 \
   /bin/bash
```

## 2.4 进入容器

进入容器，容器名称同上一步中的 --name 参数
```
docker exec -it faster-rcnn-npu bash
```


# 3 运行指导


在根目录下载faster-rcnn.pytorch开源仓pytorch-1.0分支代码
```
git clone -b pytorch-1.0 https://github.com/jwyang/faster-rcnn.pytorch
```
生成faster-rcnn.pytorch目录代码，拷贝镜像中root目录下文件到faster-rcnn.pytorch中
```
cp /root/demo.py /faster-rcnn.pytorch/
cp /root/cpu_nms.py /faster-rcnn.pytorch/lib/model/cpu_nms.py 
cp /root/roi_align.py /faster-rcnn.pytorch/lib/model/roi_layers/roi_align.py 
cp /root/nms.py /faster-rcnn.pytorch/lib/model/roi_layers/nms.py

```

安装依赖，并本地编译
```
cd faster-rcnn.pytorch
pip install -r requirements.txt
cd lib 
python setup.py build develop

```
网上下载https://www.dropbox.com/s/6ief4w7qzka6083/faster_rcnn_1_6_10021.pth?dl=0或者自己训练模型权重文件faster_rcnn_1_6_10021.pth，放到目录faster-rcnn.pytorch/models/vgg16/pascal_voc/faster_rcnn_1_6_10021.pth下。

下载cocoapi源码重新编译
```
git clone https://github.com/cocodataset/cocoapi.git

cd cocoapi/PythonAPI
```

`setup.py`文件修改：  
extra_compile_args=['-Wno-cpp', '-Wno-unused-function', '-std=c99'],  
修改为extra_compile_args=['-std=c99'],

```
python setup.py build_ext --inplace  
python setup.py build_ext install
```

cocoapi/PythonAPI/pycocotools/ 目录下生成`_mask.cpython-310-x86_64-linux-gnu.so` `mask.py`, `coco.py` **等所有** `.py` **文件**，将其拷贝到/faster-rcnn.pytorch/lib/pycocotools/`目录下。

修改`/faster-rcnn.pytorch/lib/model/utils/config.py`
yaml_cfg = edict(yaml.load(f)) 修改为yaml_cfg = edict(yaml.safe_load(f))

/faster-rcnn.pytorch/lib/roi_data_layer/minibath.py文件将15行进行修改，修改成from imageio.v2 import imread

导入环境变量
```
export PYTHONPATH=/:/faster-rcnn.pytorch/lib:$PYTHONPATH
```

开始推理，运行推理脚本
```
python demo.py --net vgg16 \
  --checksession 1 --checkepoch 6 --checkpoint 10021 \
  --cuda --load_dir models
```

# 4 验证评估

推理时模型会处理images文件夹下的照片，推理成功后给每张照片在images生成带有目标框的照片，照片名后缀添加_det.jpg.另外目标框的信息会生成放到results目录下，每张照片对应一个.npy文件，后缀为_dets.npy。

## 4.1 测试数据集

| **项目**    | **值**           | **说明**            |
| --------- | --------------- | ----------------- |
| **数据集来源** | PASCAL VOC 2007 | 标准目标检测数据集         |
| **测试集规模** | 1000张图片         | 从VOC2007 test集中选取 |
| **图片格式**  | JPEG            | RGB彩色图像           |

## 4.2 测试数据性能

推理1000张图片，NPU推理时间855秒，GPU推理时间49.9秒，NPU推理时间比GPU慢17倍

| 指标      | GPU基线结果 | NPU     | 说明          |
| ------- | ------- | ------- | ----------- |
| 总检测目标数量 | 3403    | 3371    |             |
| 性能      | 49.9秒   | 855.76秒 | 检测1000张图片耗时 |
| 卡类型     | V100单卡  | 910B单卡  |             |
|         |         |         |             |
GPU结果：
![image.png](1.png)

NPU结果：
![image.png](2.png)



## 4.3 测试数据相对精度

1、以GPU检测结果为基准，对比GPU和NPU的结果。

- NPU漏检率 9.0%，误检率 7.1%

- 置信度相关性 0.9373，只有53.4%置信度差异 < 0.01

- 平均IoU 0.9073，只有67.7%检测框IoU > 0.9

| **指标**      | **结果**      | **说明**          |
| ----------- | ----------- | --------------- |
| **总检测目标数量** | 3403        | 以GPU检测出的目标数量为基准 |
| **匹配成功**    | 3097对       | GPU和NPU都检测到的目标  |
| **NPU**漏检   | 306个 (9.0%) | GPU检测到但NPU未检测到  |
| **NPU**误检   | 235个 (7.1%) | NPU检测到但GPU未检测到  |
| **平均IoU**   | 0.9073      | 检测框位置一致性        |
| **置信度相关性**  | 0.9373      | 置信度相关性          |

2、Iou分布统计

|**IoU****范围**|**数量**|**占比**|**累计占比**|
|---|---|---|---|
|**0.9-1.0**|2096|67.7%|67.7%|
|**0.8-0.9**|542|17.5%|85.2%|
|**0.7-0.8**|248|8.0%|93.2%|
|**0.6-0.7**|131|4.2%|97.4%|
|**0.5-0.6**|80|2.6%|100.0%|

3、置信度差异分布

| **差异范围**      | **数量** | **占比** | **累计占比** | **评价**  |
| ------------- | ------ | ------ | -------- | ------- |
| **0.00-0.01** | 1654   | 53.4%  | 53.4%    | ✅ 几乎相同  |
| **0.01-0.02** | 406    | 13.1%  | 66.5%    | ✅ 差异极小  |
| **0.02-0.05** | 530    | 17.1%  | 83.6%    | ✅ 差异小   |
| **0.05-0.10** | 327    | 10.6%  | 94.2%    | ⚠️ 差异中等 |
| **0.10-0.20** | 139    | 4.5%   | 98.7%    | ⚠️ 差异较大 |
| **0.20-0.50** | 41     | 1.3%   | 100.0%   | ⚠️ 差异很大 |

4、大置信度差异案例（Top 10）

| **排名** | **图片ID** | **类别**    | **GPU**置信度 | **NPU**置信度 | **差异** | **IoU** |
| ------ | -------- | --------- | ---------- | ---------- | ------ | ------- |
| 1      | 002888   | person    | 0.5259     | 0.9213     | 0.3954 | 0.5715  |
| 2      | 001118   | person    | 0.9128     | 0.5417     | 0.3711 | 0.9233  |
| 3      | 003160   | aeroplane | 0.6620     | 0.9887     | 0.3268 | 0.6172  |
| 4      | 002365   | person    | 0.5508     | 0.8280     | 0.2772 | 0.9629  |
| 5      | 002250   | person    | 0.5091     | 0.7726     | 0.2636 | 0.9010  |
| 6      | 002185   | motorbike | 0.7194     | 0.9711     | 0.2517 | 0.5759  |
| 7      | 003769   | car       | 0.7788     | 0.5278     | 0.2510 | 0.8481  |
| 8      | 003220   | person    | 0.8304     | 0.5806     | 0.2498 | 0.9677  |
| 9      | 000385   | chair     | 0.8015     | 0.5536     | 0.2478 | 0.6338  |
| 10     | 003720   | person    | 0.8466     | 0.6169     | 0.2296 | 0.7590  |