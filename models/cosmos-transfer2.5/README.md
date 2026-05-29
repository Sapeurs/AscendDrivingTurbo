### 1. 摘要

[Cosmos-Transfer2.5](https://github.com/nvidia-cosmos/cosmos-transfer2.5)是 NVIDIA 推出的 面向物理 AI 的多 ControlNet 可控视频生成扩散模型 ，核心能力是将结构化控制信号（深度图、边缘图、分割图、模糊图）与文本提示词结合，生成高质量、可控的视频内容。


#### 1.1 核心用途与场景
1. **Sim2Real（仿真到真实）增强**：将低保真 3D 仿真视频通过控制信号（深度/边缘/分割等）转化为高保真真实感视频，降低对仿真精度的依赖。典型场景为机器人操作。

2. **Real2Real（真实到真实）增强**：利用传感器捕获的 RGB 视频作为输入，通过控制信号生成风格/环境变化的视频。典型场景为自动驾驶——将晴天行车视频转为暴风雪场景。

3. **世界状态多样性扩展**：通过矩阵式组合不同控制模态与提示词，批量生成多样化的训练数据，适用于机器人导航和自动驾驶。


#### 1.2 算法与架构特性

从代码库和模型结构来看，`cosmos-transfer2.5` 具备以下显著的技术特征：

- **多模态空间控制（Multi-Modal Conditioning）：** 模型支持接收多种结构化的视频模态输入，包括 RGB、深度图（Depth）、语义分割图（Segmentation）、边缘图（Edge）甚至雷达点云特征。
- **灵活的控制网络（ControlNet Specs）：** 框架采用了基于 JSON 格式的 `controlnet_specs` 配置机制。用户可以在不同的空间位置和时间帧上，对不同的控制模态分配不同的权重（Weighting），实现高度定制化的世界生成。
- **底层基座（Diffusion Transformer）：** 作为底层计算引擎，它依赖庞大的 Transformer 架构（如 2B/14B 参数量级）结合扩散模型原理进行高维特征的去噪生成。

#### 1.3 模型家族
| 模型 | 说明 | 文档 |
|------|------|------|
| **Cosmos-Transfer2.5-2B** | 通用检查点，支持 depth/edge/seg/blur 四种控制模态 | [inference.md](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/inference.md) |
| **Cosmos-Transfer2.5-2B/auto** | 自动驾驶专用多视角检查点，后训练于 AV 数据 | [inference_auto_multiview.md](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/inference_auto_multiview.md) |
| **Cosmos-Transfer2.5-2B/robot-multiview-control** | 机器人多视角控制条件检查点（Agibot），支持 4 种控制类型 | [inference_robot_multiview_control.md](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/inference_robot_multiview_control.md) |
| **Distilled Edge** | 蒸馏版 Edge 模型，用于低延迟/边缘部署推理，4 步采样 | [inference.md](https://github.com/nvidia-cosmos/cosmos-transfer2.5/blob/main/docs/inference.md) |

---

### 2. 适配流程
#### 2.1 代码实现
- 参考实现：

  ```shell
  url=https://github.com/nvidia-cosmos/cosmos-transfer2.5
  commit_id=eb1999f09e46bbf47cf01e3b9e44cf23287f3042
  ```

- 适配昇腾 AI 处理器的实现：

    ```shell
    url=https://gitcode.com/Ascend-SACT/AscendDrivingTurbo
    code_path=models/cosmos-transfer2.5/
    ```

#### 2.2 环境准备
请参考昇腾社区中《[Pytorch框架训练环境准备](https://www.hiascend.com/document/detail/zh/Pytorch/720/configandinstg/instg/insg_0001.html)》文档搭建昇腾环境，本仓已支持表1中软件版本。

**表 1**  基础软件版本

|     软件类型      | 首次支持版本 |
| :---------------: | :------: |
| Python | 3.11  |
|       CANN        | 8.5.1  |
|    PyTorch     |  2.7.1   |


1. 源码安装decord

    ```shell
    # 源码编译ffmpeg
    wget https://ffmpeg.org/releases/ffmpeg-4.4.2.tar.bz2
    tar -xvf ffmpeg-4.4.2.tar.bz2
    cd ffmpeg-4.4.2
    ./configure --enable-shared  --prefix=/usr/local/ffmpeg    # --enable-shared is needed for sharing libavcodec with decord
    make -j 64
    make install
    cd ..

    # 源码编译decord
    git clone  --recursive https://github.com/dmlc/decord --depth 1
    cd decord
    mkdir build && cd build
    cmake ..  -DCMAKE_BUILD_TYPE=Release -DFFMPEG_DIR:PATH="/usr/local/ffmpeg/"
    make

    # 编译whl包并安装
    cd ../python
    python setup.py sdist bdist_wheel
    cd ../..
    pip install decord/python/dist/decord-0.6.0-cp311-cp311-linux_aarch64.whl
    ```

2. 安装apex

    ```shell
    # 下载适配源码
    git clone https://gitcode.com/Ascend/apex.git
    cd apex/

    # 编译apex的二进制包
    pip install pyyaml
    bash scripts/build.sh --python=3.11

    # 安装apex
    pip install apex/dist/apex-0.1+ascend-cp311-cp311-linux_aarch64.whl
    cd ..
    ```

3. 准备模型源码
    在 cosmos-transfer2.5 根目录下，克隆原始仓，使用patch文件替换其中部分代码并安装
    ```shell
    git clone https://github.com/nvidia-cosmos/cosmos-transfer2.5
    cd cosmos-transfer2.5
    git checkout eb1999f09e46bbf47cf01e3b9e44cf23287f3042
    cp -f ../cosmos-transfer2.5.patch .
    git apply --reject --whitespace=fix cosmos-transfer2.5.patch
    ```

4. 安装其他依赖项
    ```shell
    uv pip install -e .
    # 在安装之后，需检查torch及torchvision版本，若版本被覆盖，需再次安装torch及torchvision==0.22.1
    ```

5. 数据集下载准备
    在huggingface上生成一个token，然后在机器上执行`hf auth login`再输入token即可

6. 安装git-lfs
    安装之后执行：`git lfs pull`


### 3. 开始推理训练

#### 3.1 单视角训练：
准备数据集：

```sh
python scripts/prepare_videoufo_dataset.py \
    --storage_dir assets/videoufo \
    --num_videos 128
```

训练脚本：

```sh
torchrun --nproc_per_node=8 --master_port=12345 -m scripts.train \
  --config=cosmos_transfer2/singleview_config.py \
  -- experiment=transfer2_singleview_posttrain_edge_example \
  dataloader_train.dataset.dataset_dir=assets/videoufo \
  'dataloader_train.sampler.dataset=${dataloader_train.dataset}' \
  job.wandb_mode=disabled
```

#### 3.2 多视角训练：
训练脚本：参考打完patch的后的start_train.sh脚本

#### 3.3 推理：
推理脚本：
```sh
torchrun --nproc_per_node=8 --master_port=12341 examples/inference.py -i assets/robot_example/depth/robot_depth_spec.json -o outputs/depth
```

其他场景参考：https://github.com/nvidia-cosmos/cosmos-transfer2.5/tree/main/docs
