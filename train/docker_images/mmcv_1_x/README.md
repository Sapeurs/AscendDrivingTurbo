# MMCV 1.x 训练镜像

与 `../mmcv_2_x` 平行的一套镜像，基础环境、驱动要求、构建方式完全一致，**唯一差别是 MMCV 版本**。

| 项 | mmcv_2_x | mmcv_1_x（本目录） |
|---|---|---|
| MMCV 版本 | 2.2.0（tag `v2.2.0`） | 1.x（分支 `1.x`） |
| 安装方式 | `pip install -e . --no-build-isolation` | `python setup.py build_ext` + `develop` |
| 适用业务 | 依赖 mmcv 2.x 的模型 | 依赖 mmcv 1.x 的模型（如 mmdet 2.x 系列） |

> 两套镜像互斥：同一环境内只能装一个版本的 mmcv，按业务仓的 `requirements` 选择。

## 1. 前置准备

### 1.1 common_pkg 准备

在 Dockerfile 同级目录新建 `common_pkg/` 文件夹：

```
common_pkg/
├── mmcv/                        # MMCV 1.x 源码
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
git clone --branch 1.x --depth 1 https://github.com/open-mmlab/mmcv.git
```

#### DrivingSDK 准备

```bash
git clone --branch v7.3.0 https://gitcode.com/Ascend/DrivingSDK.git
```

#### mx-driving-cloud / cloud_turbo_ops 准备

与 `../mmcv_2_x/README.md` 中的版本保持一致：

- mx-driving-cloud whl：26.0.5+f1c48ff30ce7266ffd4dc0ae61eeb7d2
- cloud_turbo_ops run：1.0.0+5edf9c815527c5034c1f60cf93af3939
- cloud_turbo_ops whl：1.0.0+ce28a06df974d90a578348b9810959ca

### 1.2 驱动准备

构建过程中部分编译依赖昇腾驱动，需要把宿主机驱动拷贝到 Dockerfile 同级目录：

```bash
cp -r /usr/local/Ascend/driver/ ./driver/
```

## 2. 目录结构

```
.
├── Dockerfile
├── common_pkg/
│   ├── install_dependency.sh      # 主安装脚本
│   ├── mmcv/                      # MMCV 1.x 源码
│   ├── DrivingSDK/                # DrivingSDK
│   ├── mx-driving-cloud/*.whl     # mx-driving-cloud 算子包
│   ├── cloud_turbo_ops/           # cloud_turbo_ops 算子包
│   │   ├── *.run
│   │   └── *.whl
│   └── npu_env_init.sh            # NPU 环境初始化脚本
└── driver/                        # NPU 驱动目录
    └── ...
```

## 3. 构建与部署

### 3.1 构建镜像

在 Dockerfile 同级目录下执行：

```bash
docker build -t <image_name>:<tag> .
```

### 3.2 运行容器

与 `../mmcv_2_x/README.md` 的运行命令一致，替换 `/path/to/workspace` 后执行：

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

## 4. 注意事项

- **numpy 必须 < 2**：mmcv 1.x 的 C 扩展按 numpy 1.x 的 ABI 编译，安装脚本已在编译前执行 `pip install "numpy<2"`；`npu_env_init.sh` 末尾也会固定到 `numpy==1.26.3`。
- **编译方式**：1.x 分支不支持 `pip install -e .` 的 `--no-build-isolation` 流程，必须按 `setup.py build_ext` + `setup.py develop` 两步执行。
- **`MAX_JOBS`**：默认 8，构建机内存不足时降到 4，避免编译 OOM。
- **`develop` 是软链安装**：`mmcv.__file__` 指向 `common_pkg/mmcv`，镜像内不能删除该目录。
