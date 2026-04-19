
# 1 模型介绍
【模型背景】

传统3D检测依赖锚框或复杂体素编码，计算冗余且调参困难。为提升点云场景中物体的表征效率，CenterPoint提出基于中心点的检测范式，将目标简化为关键点，避免锚框设计，成为自动驾驶领域新一代主流方法。

【作用】

该算法通过检测点云中每个物体的中心点，同时回归其尺寸、朝向和速度等属性。它简化了检测流程，直接输出3D边界框，并可无缝扩展为多目标跟踪器，实现对车辆、行人等目标的实时精准定位与追踪。

【模型优势】

无需锚框与非极大抑制，后处理极简；中心点表征更鲁棒，能处理稀疏点云与重叠物体；检测与跟踪统一，减少级联误差；在Waymo等榜单上精度与速度均领先，易于工程部署。

#  2 github开源代码与NPU环境准备
## 2.1 环境准备
1、确定昇腾基础推理镜像
镜像地址（内网）：registry-cbu.huawei.com/atelier/pytorch_ascend:pytorch_2.5.1-cann_8.1.rc1-py_3.10-hce_2.0.2503-aarch64-snt9b-20250514161205-a9c5055

镜像地址（外网）：swr.cn-southwest-2.myhuaweicloud.com/atelier/pytorch_ascend:pytorch_2.5.1-cann_8.1.rc1-py_3.10-hce_2.0.2503-aarch64-snt9b-20250514161205-a9c5055

基础推理镜像环境信息：
```bash
CANN: 8.1.rc1
PyTorch: 2.5.1
Python: 3.10
```

2、拉取昇腾推理基础镜像
```bash
# 内网地址
docker pull registry-cbu.huawei.com/atelier/pytorch_ascend:pytorch_2.5.1-cann_8.1.rc1-py_3.10-hce_2.0.2503-aarch64-snt9b-20250514161205-a9c5055
# 外网地址：
docker pull swr.cn-southwest-2.myhuaweicloud.com/atelier/pytorch_ascend:pytorch_2.5.1-cann_8.1.rc1-py_3.10-hce_2.0.2503-aarch64-snt9b-20250514161205-a9c5055
```

3、启动容器：
```bash
IMAGE_NAME="registry-cbu.huawei.com/atelier/pytorch_ascend:pytorch_2.5.1-cann_8.1.rc1-py_3.10-hce_2.0.2503-aarch64-snt9b-20250514161205-a9c5055"          # general-det基础环境镜像
CONTAINER_NAME="center-point3d-npu-tmp-test"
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
   --name ${CONTAINER_NAME} \
   ${IMAGE_NAME} \
   /bin/bash
```

4、进入容器：
```bash
# 其中 containerID 为步骤2中启动的容器的ID
docker exec -it -u root ${containerID} bash
```

5、设置Proxy，如果在外网该步骤可以跳过
```bash
export http_proxy=http://10.170.22.41:8082
export https_proxy=http://10.170.22.41:8082
export proxy=http://10.170.22.41:8082
```

## 2.2开源代码准备
1、进入容器后，下载github开源代码
```bash
# 在根目录下下载github源码
cd /

# 下载github开源代码
git clone https://github.com/tianweiy/CenterPoint.git
cd ./CenterPoint
git reset --hard 3cf7d870537e287c99b43b68636ea392a5e6f519

# 下载后代码存储在路径
# ${CodePath} ： /CenterPoint/
```


2、下载昇腾适配patch
```bash
cd /CenterPoint/

# 将 0001-centerpoint-npu.patch 拷贝到容器内 /CenterPoint 目录下
# apply 代码patch补丁
git apply --reject 0001-centerpoint-npu.patch
```

3、安装环境依赖
```bash
# 1 安装基础环境依赖，所有依赖安装完成，预计需要10+分钟
cd /CenterPoint/
pip install -r requirements.txt

# 2 下载安装NuScene数据集SDK
git clone https://github.com/tianweiy/nuscenes-devkit
export PYTHONPATH="${PYTHONPATH}:/CenterPoint"
export PYTHONPATH="${PYTHONPATH}:/CenterPoint/nuscenes-devkit/python-sdk"
```

4、安装spconv依赖包
```bash
# 1 安装pccm和ccimport
pip install pccm==0.3.4
pip install ccimport==0.3.7

# 2 编译安装 cumm
git clone https://github.com/FindDefinition/cumm.git -b v0.2.9 
export CUMM_CUDA_VERSION="" 
export CUMM_DISABLE_JIT="1" 
cd ./cumm/ 
python setup.py bdist_wheel 
cd ../ && pip install cumm/dist/cumm-*.whl

```

5、编译安装spconv
（1）执行以下命令，拉取spconv源码用于本地编译
```bash
git clone https://github.com/traveller59/spconv.git -b v2.1.25
```

（2）将spconv/spconv/pytorch/ops.py文件第32行代码进行调整
```python
# 将代码 if hasattr(_ext, "cumm"):
# 调整为 if 0:
```
    
（3）注释spconv/spconv/utils/__init__.py文件第26-30行代码
```python
    if not CPU_ONLY_BUILD:
        from spconv.core_cc.csrc.sparse.all.ops1d import Point2Voxel as Point2VoxelGPU1d
        from spconv.core_cc.csrc.sparse.all.ops2d import Point2Voxel as Point2VoxelGPU2d
        from spconv.core_cc.csrc.sparse.all.ops3d import Point2Voxel as Point2VoxelGPU3d
        from spconv.core_cc.csrc.sparse.all.ops4d import Point2Voxel as Point2VoxelGPU4d
```
    
（4）执行以下命令编译安装spconv
```bash
export SPCONV_DISABLE_JIT="1"
cd ./spconv/
python setup.py bdist_wheel
cd ../ && pip install spconv/dist/spconv-*.whl
```
    
【注意】安装完毕后建议运行以下命令，如无报错，证明安装无误，可继续安装流程
```bash
python -c "import spconv"
```

6、编译det3d的自定义算子包
```bash
cd /CenterPoint/det3d/ops/iou3d_nms
python setup.py build_ext --inplace
```

# 3 运行CenterPoint3D NPU运行
## 3.1 数据准备
1、下载NuScene数据集
```bash
# 下载数据集
cd /CenterPoint/
wget https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/v1.0-mini.tgz

# 解压数据集
mkdir -p /CenterPoint/data/nuscenes
tar -xvf /CenterPoint/v1.0-mini.tgz -C /CenterPoint/data/nuscenes
```

解压后的数据集目录如下：
![image.png](imgs/5bdc2ed4e07481a9326646f1bd029cbf_531x357.png)

2、预处理NuScene数据集
```bash
cd /CenterPoint/
# 此处转换数据集需要时间
python tools/create_data.py nuscenes_data_prep --root_path=/CenterPoint/data/nuscenes --version="v1.0-mini" --nsweeps=10
```

## 3.2 下载模型权重
1、进入如下网站下载模型权重
```bash
# 网址： https://github.com/tianweiy/CenterPoint/blob/master/configs/nusc/README.md
# 下载地址： [https://mitprod-my.sharepoint.com/personal/tianweiy_mit_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Ftianweiy%5Fmit%5Fedu%2FDocuments%2FCenterPoint%2FNUSC%5FMODELS%2Fnusc%5Fcenterpoint%5Fvoxelnet%5F0075voxel%5Ffix%5Fbn%5Fz&ga=1](https://mitprod-my.sharepoint.com/personal/tianweiy_mit_edu/_layouts/15/onedrive.aspx?id=%2Fpersonal%2Ftianweiy%5Fmit%5Fedu%2FDocuments%2FCenterPoint%2FNUSC%5FMODELS%2Fnusc%5F02%5Fpp)


# 存放权重
mkdir -p /CenterPoint/pths
# 权重存放地址
"/CenterPoint/pths/latest.pth"
```

```bash
/home/yuxipeng/code/ModelLightMap/models/centerpoint3d/npu_code/pths/latest.pth
```

## 3.3 运行推理
1、执行模型demo推理
```bash
cd /CenterPoint
export CONFIG_PATH="/CenterPoint/configs/nusc/pp/nusc_centerpoint_pp_02voxel_two_pfn_10sweep_demo.py"
export PTH="/CenterPoint/pths/latest.pth"
mkdir -p ./nusc_centerpoint_pp_02voxel_two_pfn_10sweep
export CONFIG_NAME="./nusc_centerpoint_pp_02voxel_two_pfn_10sweep"
export ASCEND_RT_VISIBLE_DEVICES="6"
python ./tools/dist_test.py ${CONFIG_PATH} \
--work_dir ${CONFIG_NAME} \
--checkpoint ${PTH} \
--speed_test
```

如下证明推理成功：
运行过程：
![image.png](imgs/e152a353d0b672724a87fc07ffcf2645_1004x302.png)
运行结果：
![image.png](imgs/6b0fbc213f1179252332683f0e26398a_985x428.png)

2、查看结果文件：
结果文件存储路径：
```bash
# 预测结果存储路径：
/CenterPoint/nusc_centerpoint_pp_02voxel_two_pfn_10sweep/prediction.pkl
```
pkl文件可视化如下：
![image.png](imgs/dde1e4b363b06c10f6d82ecd2c6cd654_1180x464.png)

与GPU运行结果对比可视化：
![image.png](imgs/c107b2d4a3b8b9f23d2cdabc95dfac32_3167x923.png)

# 4 精度与性能测试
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

## 4.2 数据集与模型

|  模型      |  CenterPoint3D                                                               |
| ------------ | ------------------------------------------------------------------------------ |
|  数据集    |  https://d36yt3mvayqw5m.cloudfront.net/public/v1.0/v1.0-mini.tgz             |
|  权重文件  |  https://github.com/tianweiy/CenterPoint/blob/master/configs/nusc/README.md  |
|  模型代码  |  https://github.com/tianweiy/CenterPoint.git                                 |

## 4.3 性能测试

使用nuscenes v1.0-mini数据集进行性能测试

| **资源类型** | **测试数据集**          | **任务数** | **参数配置**   | **推理耗时** | **性能结果**                        |
| -------- | ------------------ | ------- | ---------- | -------- | ------------------------------- |
| L2       | nuscenes v1.0-mini | 81      | Nsweeps=10 | 7s       | 缺少DCN编译，导致处理速度慢。NPU性能为GPU性能的41% |
| Snt9b    | nuscenes v1.0-mini | 81      | Nsweeps=10 | 17s      |                                 |

## 4.4 精度测试
### 4.4.1 相对精度
针对NPU和GPU的推理结果进行可视化分析，然后比对NPU和GPU的结果如下，平均匹配比例=97.8%，类别匹配比例=99.2%，整体NPU和GPU精度基本一致。
![image.png](imgs/99b0985565f0c1342b1a0219e3a42837_1004x394.png)

### 4.4.2 绝对精度
使用nuscenes v1.0-mini数据集进行评测，比对NPU推理结果和nuscenes v1.0-mini的GroundTrue，精度评测结果如下

|  指标  |  mAP     |  mATE    |  mASE    |  mAOE    |  mAVE    |  mAAE    |  NDS     |
| -------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- | ---------- |
|  NPU   |  0.4125  |  0.4399  |  0.4531  |  0.5706  |  0.4378  |  0.3635  |  0.4798  |
|  GPU   |  0.4146  |  0.4408  |  0.4543  |  0.5706  |  0.4452  |  0.3669  |  0.4795  |
NPU详细结果
![image.png](imgs/cd3bc71f4fe23174f9c94fe043ff8c78_646x235.png) 
GPU详细结果
![image.png](imgs/50b7a2a1438f8c98d0c93e566cbce5f4_649x237.png)

说明：nuScenes 评测使用 center distance（中心距离）作为匹配标准。
dist_ths = [0.5, 1.0, 2.0, 4.0]  # 米
- AP@0.5: 中心距离 ≤ 0.5m 视为匹配
- AP@1.0: 中心距离 ≤ 1.0m 视为匹配
- AP@2.0: 中心距离 ≤ 2.0m 视为匹配
- AP@4.0: 中心距离 ≤ 4.0m 视为匹配