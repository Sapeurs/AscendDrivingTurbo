本文档目的是在昇腾NPU设备上部署wan模型，实现序列并行功能

前言：

现在wan模型的序列并行功能依赖于xfuser和yunchang两个包，然而yunchang0.6.4没有在NPU上实现序列并行的反向传播过程，会导致报错，The shapes of the input dy should be 3 or 4 dimensional, but got 1-dimensional，定位到是这个算子npu_fusion_attention_grad_v2的问题，所以提供另外一种方法。

一．	环境准备

①拉取镜像
docker pull swr.cn-east-4.myhuaweicloud.com/atelier/pytorch_ascend:pytorch_2.9.0-cann_8.5.1-py_3.11-hce_2.0.2512-aarch64-snt9b23-20260302092215-5f49a33

或者

docker pull swr.ap-southeast-1.myhuaweicloud.com/atelier/pytorch_ascend:pytorch_2.9.0-cann_8.5.1-py_3.11-hce_2.0.2512-aarch64-snt9b23-20260302092215-5f49a33


②构建容器

docker run -itd \
-u root \
--privileged=true \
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
-v /workspace:/workspace \ #挂载工作目录
--shm-size 1024g \
--network=host \
--name {docker_name} \
{image_id} \
/bin/bash


二．	拉取代码

这是需要的包的配置


![image.png](https://raw.gitcode.com/user-images/assets/9547884/de7370cb-bea6-41b4-8d99-db1fb7b06c0e/image.png 'image.png')
（需要git clone下载这些包并且切换到指定log提交记录，使用源码安装）

① MindSpeed

git clone https://gitcode.com/Ascend/MindSpeed.git

cd MindSpeed 

git checkout c357f9d2fd6f35365c9dc86f4792b8779420b667

pip install -e .

cd ..

② long-context-attention

git clone https://github.com/feifeibear/long-context-attention.git

cd long-context-attention

git checkout 7a52abd669efb35e550680a239e1745b620b2bae

git apply yunchang.patch #使用patch包

pip install -e .

cd ..

③ DiffSynth-Studio

git clone https://github.com/modelscope/DiffSynth-Studio.git

cd DiffSynth-Studio

git checkout 3e4b47e4243034abd776a318ccbfbea5dc1b5848

git apply wan22_usp.patch

pip install -e .

三．	安装ascend_xvideo

安装插件代码包。将获取到的插件代码包AscendCloud-AIGC-6.5.912-xxx.zip文件上传到容器的/home/ma-user目录下，并解压。

cd /home/ma-user

unzip AscendCloud-AIGC-*.zip -d ./AscendCloud

安装依赖ascendx_video依赖

cp -r /home/ma-user/AscendCloud/aigc_inference/torch_npu/ascendx_video ./

cd /home/ma-user/ascendx_video

pip install seal-*-linux_aarch64.whl

pip install check_device-*-linux_aarch64.whl

pip install ascendx_video-*-none-any.whl


