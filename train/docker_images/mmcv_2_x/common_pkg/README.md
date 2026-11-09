## 1. 前置准备

构建镜像前，需在宿主机完成以下准备：

### 1.1 common_pkg 准备

在创建的 Dockerfile 同级目录新建 common_pkg/ 文件夹，准备训练环境镜像所需的依赖包和文件：

**common_pkg 目录结构：**
```
common_pkg/
├── mmcv/                        # MMCV 源码
├── DrivingSDK/                  # DrivingSDK 源码
├── mx-driving-cloud/*.whl       # mx-driving-cloud 算子包
├── cloud_turbo_ops              # cloud_turbo_ops 算子包
│   ├── *.run
│   └── *.whl
├── npu_env_init.sh              # NPU 环境初始化脚本
└── install_dependency.sh        # 主安装脚本
```

#### MMCV 准备

```bash
git clone --branch v2.2.0 https://github.com/open-mmlab/mmcv.git
```

#### DrivingSDK 准备

```bash
git clone --branch v7.3.0 https://gitcode.com/Ascend/DrivingSDK.git
```

#### mx-driving-cloud 准备

whl包 version+MD5：26.0.5+f1c48ff30ce7266ffd4dc0ae61eeb7d2

#### cloud_turbo_ops 准备

run包 version+MD5：1.0.0+5edf9c815527c5034c1f60cf93af3939

whl包 version+MD5：1.0.0+ce28a06df974d90a578348b9810959ca

### 1.2 驱动准备

构建过程中有些编译依赖昇腾驱动，正常需要把宿主机的目录挂载进去，但是构建的时候是在沙箱环境，没有挂载功能，需要把宿主机昇腾驱动拷贝到 Dockerfile 同级目录，构建时再将驱动拷贝到构建环境中：

```bash
cp -r /usr/local/Ascend/driver/ ./driver/
```

## 2. 目录结构

```
.
├── Dockerfile
├── common_pkg/
│   ├── install_dependency.sh      # 主安装脚本
│   ├── mmcv/                      # MMCV 源码
│   ├── DrivingSDK/                # DrivingSDK
│   ├── mx-driving-cloud/*.whl     # mx-driving-cloud 算子包
│   ├── cloud_turbo_ops/           # cloud_turbo_ops 算子包
│   │   ├── *.run
│   │   └── *.whl
│   ├── npu_env_init.sh            # NPU 环境初始化脚本
└── driver/                        # NPU 驱动目录
    └── ...
```

## 3. 构建与部署

### 3.1 构建镜像

配置 Dockerfile 里的 PIP 源，然后在 Dockerfile 同级目录下通过以下命令构建镜像：

```bash
docker build -t <image_name>:<tag> .
```

### 3.2 运行容器

替换 `/path/to/workspace` 为实际工作路径，通过以下命令创建并运行容器：

```bash
export IMAGE="<image_name>:<tag>"

docker run -it \
    --name <docker_name> \
    --privileged \
    --shm-size=64g \
    --cap-add=SYS_PTRACE \
    --device /dev/davinci0 \
    --device /dev/davinci1 \
    --device /dev/davinci2 \
    --device /dev/davinci3 \
    --device /dev/davinci4 \
    --device /dev/davinci5 \
    --device /dev/davinci6 \
    --device /dev/davinci7 \
    --device /dev/davinci_manager \
    --device /dev/devmm_svm \
    --device /dev/hisi_hdc \
    -v /usr/local/dcmi:/usr/local/dcmi \
    -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
    -v /etc/ascend_install.info:/etc/ascend_install.info \
    -v /sys/fs/cgroup:/sys/fs/cgroup:ro \
    -v /usr/local/Ascend/driver:/usr/local/Ascend/driver \
    -v /path/to/workspace:/path/to/workspace \
    $IMAGE bash
```