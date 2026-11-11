# Playbook · mm 生态（mmdet3d/mmcv/mmengine 智驾感知栈）

来源：工单 04 一手调研（DrivingSDK model_examples 的 BEVFormer/BEVFusion/UniAD/DETR3D patch 逐字核对 +
mmcv/mmdet3d issues）。本文件是 Judge/Generate 加载的经验层；知识库卡片是判定真相源，冲突以卡片为准。

## 1. 逐层修改清单（BEVFormer 类，14 项模式库）

按扫描画像逐条对照"本模型有没有、在哪"：

1. **入口注入**：训练/测试/eval 入口顶部 `import torch_npu` + `from torch_npu.contrib import transfer_to_npu`；
   `.cuda()`/`torch.cuda.*` 字面量不再逐处改（桥接重定向）；配 `torch.npu.set_compile_mode(jit_compile=False)`。
2. **并行包装器**：`mmcv.parallel.MMDataParallel/MMDistributedDataParallel` → `mmcv.device.npu.NPU*`（HCCL 语义）。
3. **启动器**：`python -m torch.distributed.launch` → `torchrun`；config `dist_params.backend='nccl'` →
   `hccl`（transfer_to_npu 接管 init_process_group，env_cfg 显式声明更稳）。
4. **环境变量**：见 §4。
5. **ms_deform_attn**：`MultiScaleDeformableAttnFunction.apply(..., im2col_step)` 整段 →
   `mx_driving.multi_scale_deformable_attn(value, spatial_shapes, level_start_index, sampling_locations, attention_weights)`
   （卡 msda-v1；UniAD mmcv.patch 同款，官方标准路径）；删死亡 `load_ext('_ext', ['ms_deform_attn_*'])`
   与 fp16 专用 Function 分支。
6. **modulated_deform_conv（R101-DCN backbone）**：kernel 在 mmcv 仓 → 依赖侧：mmcv `FORCE_NPU=1 MMCV_WITH_OPS=1`
   源码编译 + DrivingSDK `mmcv_config.patch`（卡 mdc-v1，底层 `torch_npu.npu_deformable_conv2d`）。
7. **算子融合（性能项）**：mmdet resnet `out+=identity; self.relu(out)` → `npu_add_relu`；stem maxpool →
   `npu_max_pool2d`（卡 resnet-fused-v1；依赖侧 mmdet_config.patch）。
8. **amp/fp16**：mmcv 1.x 栈 `Fp16OptimizerHook` + 静态 `fp16=dict(loss_scale=512.)`；mmengine 栈
   `AmpOptimWrapper(loss_scale='dynamic')`。`torch.cuda.amp.GradScaler` 在 NPU 不可直用（卡 amp-fp16-v1）。
   mmdet3d PR #2379：device=='npu' 时自动开动态 loss_scale——遇"NPU 只支持混精"类静默错优先查这条。
9. **优化器**：fp32 路 `type='AdamW'` → `'NpuFusedAdamW'`，梯度裁剪走 `clip_grad_norm_fused_`（卡 npu-fused-optim-v1）。
10. **DataLoader**：`pin_memory=True` + torch≥2.0 注 `pin_memory_device="npu"`（卡 npu-dataloader-v1）。
11. **per-iter 常量张量**：forward 里 `torch.tensor(..., device=x.device)`（spatial_shapes/level_start_index/bev_mask）
    → 预建或缓存 `.npu()` 常量（卡 npu-const-tensor-v1）。
12. **高维广播 matmul**：`torch.matmul(lidar2img, reference_points)` 类 → 等价 `mul+transpose+sum`（卡 npu-matmul-stab-v1，低置信）。
13. **依赖侧版本断言**：mmdet3d/mmdet `mmcv_maximum_version` 放宽（1.7.2）；`output_to_nusc_box` 签名兼容修正。
14. **坏 import**：原版遗留未使用 import（如 fp16 detector 的 tkinter）删除——写进 patch，别学官方脚本 sed。

## 2. 报错 → 修法表

| 报错要点 | 根因 | 修法 |
|---|---|---|
| `aten::ms_deform_attn_forward not supported on NPU` / CPU fallback 警告 | 自定义 CUDA op 无 NPU dispatch | §1.5（mx_driving 替换） |
| `modulated_deformable_im2col_impl: device xla:0 not found` | 旧 torch_npu 把 NPU 注册成 xla / mmcv `_ext` 无 NPU impl | 升级 torch_npu + mmcv FORCE_NPU 源码编译 |
| `device xla:1` 出现在任意 mmcv 自定义 op | 同上（mmcv #2834） | 同上；或该 op 挪 CPU |
| HCCL `init_process_group` 卡死 / `connect() timed out` | HCCL 建链超时（默认 120s 太小） | `HCCL_CONNECT_TIMEOUT=1200` + §4 三件套 |
| `Environment variable [HCCL_IF_IP] is invalid. it should be "ip[%ifname]"` | 裸 IP 不被接受 | 改 `ip[网卡名]` 格式或注释该行 |
| `Remote Rank did not send the data in time`（AllGather 超时） | 另一 rank 先崩，幸存者背锅 | `ASCEND_LAUNCH_BLOCKING=1` 找真崩 rank；`npu-smi info` 查卡健康；容器 `--shm-size=64g` |
| DDP 报 replicated tensor 不支持 | mmcv DDP `_use_replicated_tensor_module` | mmcv_config.patch 置 False（依赖侧） |
| `Aicpu kernel execute failed / 100000` 于权重初始化（normal_） | 旧 CANN AICPU RNG kernel 故障 | CPU 初始化再 `.to('npu')`；升级 CANN/torch_npu |
| `torch.matmul` 高维广播 shape 崩/精度飘 | NPU 算子选择不稳 | §1.12 等价改写（低置信项） |
| `aten::isin ... fall back to CPU` | torch_npu 未实现该 aten | 等价算子重写；快照 grep 确认后按规则 2 处置 |
| `UnsupportedOperatorException: npu.get_npu_format.default`（torch.compile/torchair） | 自定义 op 缺 Meta Kernel | `set_compile_mode(jit_compile=False)` 关图编译 |
| SyncBN NaN/挂起 | dist backend 仍是 nccl | `env_cfg.dist_cfg=dict(backend='hccl')`；SyncBN group 对齐 |
| `pin_memory` worker 线程 RuntimeError | torch_npu override `_pin_memory`，worker 起不了 ACL context | 官方路线 `pin_memory_device="npu"`；torch<2.0 退 `pin_memory=False`（卡 npu-dataloader-v1 双路线） |
| `c10_npu::acl::AclrtSynchronizeStreamWithTimeout ... error code 507035` + aivec exception | 向量核 kernel 崩（MTE 越界），sync 处才报 | `ASCEND_LAUNCH_BLOCKING=1` 定位真实 kernel；降 batch；查输入 shape |
| bf16 + GradScaler 报 not implemented | bf16 同指数位宽不需缩放 | bf16 autocast **不带** GradScaler；fp16 才配 |
| `MMCV==1.7.x is used but incompatible` | 依赖仓版本断言 | mmcv_maximum_version→1.7.2（§1.13） |
| `torch.load` weights_only 报错（torch 2.7+ 载旧 ckpt） | 默认 weights_only=True | `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` |
| 29500 端口占用 | 默认 DDP 端口撞车 | 启动脚本 PORT 改值 |
| `cannot import name 'Literal' from 'typing'` | docker 默认 Python 3.7 + termcolor≥2.0 | pin `termcolor<2.0` 或换 3.8+ 镜像 |
| `'MultiPolygon' object is not iterable` | Shapely 2.0 破坏 nuScenes 工具链 | `shapely==1.8.x` |
| mmcv 编译 `torch_npu/csrc/aten/CustomFunctions.h: No such file` | mmcv↔torch_npu header 布局不匹配 | 用配套版本；mmcv PR #3236/#3237 的 include 修正 |
| bev_pool CUDA 编译失败（BEVDet/LSS 系） | 自定义 CUDA op 无 NPU 移植 | 卡 bev-pool-v1：`mx_driving.bev_pool_v3`（int32 cast + shape list）或 scatter_add 重写 |
| fp16 loss NaN | deformable attn fp16 sum 溢出旧 workaround 被删 | 静态 scale 512；mx_driving 原生 f16（卡 msda-v1） |
| `assert device in ['cuda','mlu']`（mmcv build_dp） | 旧 mmcv 不认 npu | 升级到含 npu 分支的 mmcv 1.x（依赖侧） |
| 训练每步 sync/显存抖动（无报错但慢） | per-iter 小张量分配 | §1.11 缓存化 |
| CenterPoint heatmap 慢/voxelization 报错 | hard/dynamic 切换与 dtype | 卡 voxelization-v1：points 仅 float32、max_points≤1000 |

## 3. 冒烟参数注入（Iterate 用）

`python tools/train.py <cfg> --cfg-options runner.max_iters=10`（mmcv 1.x EpochBasedRunner 认 `runner.max_iters`；
mmengine 栈 `--options`）。`--deterministic` 保留以复现。随机权重可。

## 4. 通用 env vars（多卡必设；单卡冒烟可省 HCCL_*）

```bash
export ASCEND_SLOG_PRINT_TO_STDOUT=0 ASCEND_GLOBAL_LOG_LEVEL=3 ASCEND_GLOBAL_EVENT_ENABLE=0
export TASK_QUEUE_ENABLE=2 COMBINED_ENABLE=1 CPU_AFFINITY_CONF=1 ACL_OP_INIT_MODE=0
export HCCL_WHITELIST_DISABLE=1 HCCL_CONNECT_TIMEOUT=1200
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')   # 报 invalid 时 ip[网卡名] 或注释
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1              # torch≥2.7
```

## 5. 依赖侧变更范式（D1–D4 形态，报告 ⑤ 引用）

DrivingSDK `model_examples/<Model>/` 现成 patch：mmcv_config.patch / mmdet_config.patch /
mmdet3d_config.patch + `MMCV_WITH_OPS=1 FORCE_NPU=1 python setup.py develop`。skill 只列清单不代打。

## 6. 版本配套速查（详表查 DrivingSDK docs/zh/version/versions.md）

- 新接 910C（A3）：DrivingSDK v26.0.0（CANN 9.0.0）+ torch_npu 2.7.1/2.8.0；Docker `9.0.0-a3-*`。
- BEVFormer 示例旧线：CANN 8.1.RC1 + PTA 7.0.0 + torch 2.1.0 + torch_npu v2.1.0-7.0.0。
- 固件→驱动→CANN→torch_npu→PyTorch **依序配套**，跳级装必踩 import/算子错。
- 依赖栈画像基线（BEVFormer 官方@66b65f3）：torch 1.9.1+cu111 / mmcv-full 1.4.0 / mmdet 2.14.0 /
  mmdet3d v0.17.1 / detectron2 master / numpy 1.19.5——昇腾适配后整体后移（torch 2.1+、mmdet 2.24、
  mmdet3d 1.0.0rc4、numpy 1.23），依赖侧清单按此差量给。

## 7. 已知模型族要点

- **BEVFormer**：不用 bev_pool（视角变换走 MSDA）；NMSFreeCoder 不触发 nms；纯相机无体素化。
  验收基线 commit `66b65f3`。
- **BEVFusion/BEVDet/LSS 系**：bev_pool_v2 → `mx_driving.bev_pool_v3`（卡 bev-pool-v1 签名差异）；
  Voxelization → `mx_driving.point.Voxelization` + 返回值 `[1:]` 切片适配。
- **CenterPoint/VoxelNet**：voxelization + dynamic_scatter + (scatter_points 需开发，卡 scatter-points-v1)。
- **UniAD/DETR3D/Sparse4D 系**：MSDA/MDC 同款替换；deformable_aggregation（Sparse4D）走
  `mx_driving.npu_deformable_aggregation`（快照 grep 定档）。
