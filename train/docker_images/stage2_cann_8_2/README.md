## 1. 前置准备

构建镜像前，需在宿主机完成以下准备：

### 1.1 common_pkg 准备

在宿主机 Dockerfile 同级目录新建 common_pkg/ 文件夹，准备训练环境镜像所需的依赖包和文件：

**common_pkg 目录结构：**
```
common_pkg/
├── mmcv/                        # MMCV 源码
├── DrivingSDK/                  # DrivingSDK 源码
├── mx-driving-cloud/*.whl       # mx-driving-cloud 算子包
├── cloud_turbo_ops              # cloud_turbo_ops 算子包
│   ├── *.run
│   └── *.whl
├── mmengine/runner.py           # mmengine 修改文件
├── npu_env_init.sh              # NPU 环境初始化脚本
├── ascend_adapter_twostage/     # 昇腾适配器 twostage 版本
├── cpu_pinning/                 # 绑核脚本修改文件
│   ├── local_elastic_agent.py
│   └── worker.py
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

whl包 version+MD5：26.0.2+56f9d37976d3705d16fcf60cf0c8e877

#### cloud_turbo_ops 准备

run包 version+MD5：26.0.2+bda43de79eebe7f8e58733ad82832f86

whl包 version+MD5：26.0.2+13606703dd38e9a4ea26784cfdbf6aca

#### mmengine 修改文件准备

安装 MMCV v2.2.0 时会自动安装最新版的release mmengine v0.10.7，基于此版本修改 mmengine 文件。
修改 `mmengine/runner/runner.py`，添加断点续训功能：

```diff
@@ -1473,7 +1473,10 @@ class Runner:
             raise TypeError(
                 'collate_fn should be a dict or callable object, but got '
                 f'{collate_fn_cfg}')
-        data_loader = DataLoader(
+        from torchdata.stateful_dataloader import StatefulDataLoader
+
+        #data_loader = DataLoader(
+        data_loader = StatefulDataLoader(
             dataset=dataset,
             sampler=sampler if batch_sampler is None else None,
             batch_sampler=batch_sampler,
@@ -2073,6 +2076,11 @@ class Runner:
                 'dataset.')
 
         self.message_hub.load_state_dict(checkpoint['message_hub'])
+        # resume dataloader
+        if 'train_dataloader' in checkpoint:
+            self.train_dataloader.load_state_dict(checkpoint["train_dataloader"])
+            start_iter = checkpoint['train_dataloader']['_snapshot']['_main_snapshot']['_sampler_iter_yielded']
+            self.train_dataloader.batch_sampler.resume(start_iter)
 
         # resume optimizer
         if 'optimizer' in checkpoint and resume_optimizer:
@@ -2234,7 +2242,10 @@ class Runner:
             'message_hub':
             apply_to(self.message_hub.state_dict(),
                      lambda x: hasattr(x, 'cpu'), lambda x: x.cpu()),
         }
+        if hasattr(self.train_dataloader, "state_dict"):
+            checkpoint.update({'train_dataloader': self.train_dataloader.state_dict()})
         # save optimizer state dict to checkpoint
         if save_optimizer:
             if isinstance(self.optim_wrapper, OptimWrapper):
```


#### ascend_adapter_twostage 准备

commit id：3562589613dd9757b12edddafffb571d903394f7

下载好后修改 `project/ascend_adapter_twostage/utils.py`，注释掉所有 `.add` 添加的优化

#### 绑核脚本准备

基于 torch2.5.1，拷贝 `torch/distributed/elastic/agent/server/local_elastic_agent.py` 修改 `_start_workers()` 函数内的部分，处理 python 绑核：

```python
# 处理 python 绑核: torch/distributed/elastic/agent/server/local_elastic_agent.py
# 类 class LocalElasticAgent(SimpleElasticAgent) 下修改 _start_workers() 函数内的部分：
            worker_args = macros.substitute(worker_args, str(local_rank))

            # for CPU_AFFINITY
            worker_args.insert(0, spec.entrypoint)
            npu_visible_devices = os.getenv('ASCEND_RT_VISIBLE_DEVICES')
            if npu_visible_devices is None:
                real_npu_rank = local_rank
            else:
                real_npu_rank = self._get_npu_id_from_local_rank(local_rank, npu_visible_devices)

            CPU_AFFINITY_MAP = [f"{4 + i * 20}-{8 + i * 20}" for i in range(16)]
            cpu_list = CPU_AFFINITY_MAP[int(real_npu_rank)]
            worker_args.insert(0, "--physcpubind=" + cpu_list) 

            args[local_rank] = tuple(worker_args)

        self._setup_local_watchdog(envs=envs)
        self._setup_healthcheck()

        assert spec.entrypoint is not None
        assert self._logs_specs is not None
        self._pcontext = start_processes(
            name=spec.role,
            entrypoint="numactl",    # spec.entrypoint
            args=args,
            envs=envs,
            logs_specs=self._logs_specs,
            log_line_prefixes=log_line_prefixes,
            start_method=self._start_method,
        )

# 类 class LocalElasticAgent(SimpleElasticAgent) 下新增 _get_npu_id_from_local_rank() 函数：
    def _get_npu_id_from_local_rank(self, local_rank, npu_visible_devices):
        npu_ids = [int(x.strip()) for x in npu_visible_devices.split(',')]
        npu_id = npu_ids[int(local_rank)]
        return npu_id
```

基于 torch2.5.1，拷贝 `torchdata/stateful_dataloader/worker.py` 修改 `_worker_loop()` 函数内的部分，处理 dataloader 绑核：

```python
# 处理 dataloader 绑核: 引入 torchdata 三方库来拉取数据，修改 torchdata/stateful_dataloader/worker.py 来实现 dataloader 的绑核
# 修改 _worker_loop() 函数内的部分:
        torch.multiprocessing._set_thread_name("pt_data_worker")

        # for CPU_AFFINITY
        import os
        local_rank = os.getenv("LOCAL_RANK")
        npu_visible_devices = os.getenv('ASCEND_RT_VISIBLE_DEVICES')
        if npu_visible_devices is None:
            real_npu_rank = local_rank
        else:
            real_npu_rank = _get_npu_id_from_local_rank(local_rank, npu_visible_devices)

        CPU_AFFINITY_MAP = [list(range(9 + i * 20, 16 + i * 20)) for i in range(16)]
        cpus = CPU_AFFINITY_MAP[int(real_npu_rank)]
        os.sched_setaffinity(0,cpus)

        torch.set_num_threads(1)

# 新增 _get_npu_id_from_local_rank() 函数：
def _get_npu_id_from_local_rank(local_rank, npu_visible_devices):
    npu_ids = [int(x.strip()) for x in npu_visible_devices.split(',')]
    npu_id = npu_ids[int(local_rank)]
    return npu_id
```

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
│   ├── mmengine/runner.py         # 修改后的 mmengine 文件
│   ├── npu_env_init.sh            # NPU 环境初始化脚本
│   ├── ascend_adapter_twostage/   # 昇腾适配器包
│   └── cpu_pinning/               # CPU 绑核脚本修改
│       ├── local_elastic_agent.py
│       └── worker.py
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
    -v /mnt/sfs_turbo_twostage:/mnt/sfs_turbo_twostage \
    $IMAGE bash
```