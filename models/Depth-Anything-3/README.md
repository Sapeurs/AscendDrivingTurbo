### 1. 摘要

[Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3) 是 ByteDance 推出的深度估计和3D重建模型，支持单目/多目深度估计、相机位姿恢复、3D重建和3D Gaussian Splatting渲染。

#### 1.1 核心用途与场景

1. **深度估计**：单目/多目图像的高精度深度预测
2. **相机位姿估计**：多视图场景的相机位姿恢复（AUC metrics）
3. **3D重建**：TSDF融合生成点云和mesh（F-score评估）
4. **3DGS渲染**：3D Gaussian Splatting新视角合成与视频生成

#### 1.2 算法与架构特性

- **Nested架构**：支持多模型nested推理，提供多尺度深度估计
- **Metric深度**：提供物理尺度的metric depth估计
- **Gaussian Splatting**：集成3DGS渲染能力，支持新视角合成
- **多数据集评测**：支持ETH3D, 7Scenes, ScanNet++, HiRoom, DTU等主流benchmark

#### 1.3 模型家族

| 模型                        | 说明             |
| ------------------------- | -------------- |
| DA3-SMALL                 | 小型模型           |
| DA3-LARGE                 | 大型模型           |
| DA3-GIANT                 | 巨型模型           |
| **DA3NESTED-GIANT-LARGE** | Nested巨型模型（推荐） |

***

### 2. 适配流程

#### 2.1 代码实现

- **参考实现**：
  ```shell
  url=https://github.com/ByteDance-Seed/Depth-Anything-3.git
  commit_id=41736238f5bced4debf3f2a12375d2466874866d
  ```
- **适配昇腾 AI 处理器的实现**：
  ```shell
  url=https://gitcode.com/Ascend-SACT/AscendDrivingTurbo
  code_path=models/Depth-Anything-3/
  ```

#### 2.2 环境准备

**表 1**  基础软件版本

|    软件类型    |  首次支持版本 |
| :--------: | :-----: |
|   Python   |   3.11  |
|    CANN    | 8.2.RC2 |
|   PyTorch  |  2.5.1  |
| torch\_npu |  2.5.1  |

1. **准备DA3模型源码**

   在Depth-Anything-3根目录下，克隆原始仓，使用patch文件替换其中部分代码并安装
   ```shell
   git clone https://github.com/ByteDance-Seed/Depth-Anything-3.git
   cd Depth-Anything-3
   git checkout 41736238f5bced4debf3f2a12375d2466874866d
   cp -f ../depth-anything-3.patch .
   git apply --reject --whitespace=fix depth-anything-3.patch
   pip install -e .
   ```
2. **准备Gaussian算子源码并集成**
   ```shell
   git clone https://gitcode.com/cann/cann-recipes-spatial-intelligence.git
   cd cann-recipes-spatial-intelligence
   git checkout 92747ee512faebff6068704f893d19d622f7282a
   cp -f ../cann-recipes-gs.patch .
   git apply --reject --whitespace=fix cann-recipes-gs.patch

   # 集成rasterization模块
   export PYTHONPATH=cann-recipes-spatial-intelligence/algorithms/gaussian_splatting:$PYTHONPATH
   ```

***

### 3. NPU适配修改说明

#### 3.1 Depth-Anything-3 修改要点

**evaluator.py**：

```python
from torch_npu.contrib import transfer_to_npu
```

- 引入NPU适配工具，支持自动设备转换

**vision\_transformer.py**：

```python
self.gradient_checkpointing = True
x = torch.utils.checkpoint.checkpoint(...)
```

- 启用gradient checkpointing，优化内存使用
- 减少大模型的显存占用

**gs\_renderer.py**：

```python
from rasterization.config import Config
from rasterization.rasterizer import Rasterizer

cfg = Config()
rasterizer = Rasterizer(cfg)
render_colors, render_depth, info = rasterizer.ascend_rasterize_splats(...)
```

- 替换gsplat.rasterization为自定义Rasterizer
- 调用NPU优化的Gaussian渲染算子

**geometry.py**：

```python
import mx_driving

def batch_matmul(A, b, equation):
    # 根据矩阵大小选择最优算子

intrinscs_inv = mx_driving.matrix_inverse(intrinsics.float())
```

- 使用mx\_driving自定义算子优化矩阵运算
- 提升几何计算性能

**其他文件**：

- ray\_utils.py, transform.py, swiglu\_ffn.py: 其他适配调整

#### 3.2 cann-recipes-spatial-intelligence 修改要点

**rasterizer.py**：

```python
import torch_npu

# 移除sigmoid/exp预处理
scales = splats["scales"]  # 直接使用，不exp
opacities = splats["opacities"]  # 直接使用，不sigmoid

# 调整输入格式
viewmats, Ks, render_mode = cam  # 不再计算inverse

# 添加NPU设备设置
torch_npu.npu.set_device(rays_d.device)
```

- 移除冗余预处理，简化数据流
- 添加NPU设备设置，确保算子在正确设备上执行

**projection\_three\_dims\_gaussian\_fused.py**：

```python
nan_vars = {'v_pw': v_pw, 'v_quats': v_quats, ...}
for name, tensor in nan_vars.items():
    if tensor is not None and torch.isnan(tensor).sum().item() > 0:
        nan_vars[name] = torch.nan_to_num(tensor, nan=0.0)
```

- 添加NaN值检查和处理机制
- 防止NaN值传播导致渲染失败

***

### 4. 开始推理评测

#### 4.1 数据集准备

- **ETH3D**: 高精度激光扫描数据集（courtyard场景）

#### 4.2 单场景推理示例

**3DGS渲染推理**：

```python
import glob, os
from depth_anything_3.api import DepthAnything3
from torch_npu.contrib import transfer_to_npu

model = DepthAnything3.from_pretrained("./weights/DA3NESTED-GIANT-LARGE-1.1").to("npu")

image_dir = "workspace/benchmark_dataset/eth3d/courtyard/images/dslr_images"
images = sorted(glob.glob(os.path.join(image_dir, "*.JPG")) + 
                glob.glob(os.path.join(image_dir, "*.png")))

print(f"Found {len(images)} images")

prediction = model.inference(
    image=images,
    export_dir="./output/eth3d_gs/courtyard",
    export_format="mini_npz-glb-gs_ply",
    infer_gs=True,
    use_ray_pose=True,
    ref_view_strategy="saddle_balanced",
)
```

#### 4.3 ETH3D评测命令

**批量评测命令**：

```bash
python -m depth_anything_3.bench.evaluator \
  model.path=./weights/DA3NESTED-GIANT-LARGE-1.1 \
  eval.datasets=[eth3d] \
  eval.modes=[pose,recon_unposed,recon_posed] \
  eval.scenes=[courtyard]
```

***

### 5. 验证评估

#### 5.1 测试环境

**表 2**  测试环境配置

| 产品与解决方案  | 对象              | 版本/配置           |
| -------- | --------------- | --------------- |
| **硬件配套** | NPU             | 910B3 64GB单卡    |
| **软件配套** | Python          | 3.11            |
| <br />   | PyTorch         | 2.5.1           |
| <br />   | torch\_npu      | 2.5.1           |
| <br />   | CANN            | 8.2.RC2         |
| **测试数据** | ETH3D courtyard | 38张图像 (336×504) |

#### 5.2 性能精度测试

**表 3**  ETH3D评测结果

| 评测模式               | Metric  | DA3-NPU结果（courtyard场景） | 说明                  |
| ------------------ | ------- | ---------------------- | ------------------- |
| **Pose**           | AUC3    | **0.5619**             | 位姿估计质量（3°阈值）        |
| <br />             | AUC30   | **0.9481**             | 位姿估计质量（30°阈值，接近95%） |
| **Recon\_unposed** | F-score | **0.8124**             | 无位姿重建质量（81.24%）     |
| <br />             | Overall | **0.1581**             | 平均误差（合理范围）          |
| **Recon\_posed**   | F-score | **0.9890**             | 有位姿重建质量（接近99%，优秀）   |
| <br />             | Overall | **0.0802**             | 平均误差（0.08，优异）       |

**结果分析**：

- 位姿估计AUC30达到94.81%，接近95%，位姿质量优秀
- 有位姿重建F-score接近99%，重建质量优异

***

### 6. 已知问题和解决方案

#### 6.1 OOM问题

**问题描述**：

- 在3DGS渲染时，`flash_gaussian_build_mask` 报错 "NPU out of memory"
- 发生在Gaussian点构建tile mask阶段

**触发条件**：

- 38张图像 × 每张生成大量Gaussian点
- 渲染分辨率较高（336×504）
- tile构建需要大量临时内存

**解决方案**：

**降低渲染分辨率**（推荐）：

```python
prediction = model.inference(
    image=images,
    export_dir="./output/eth3d_gs/courtyard",
    export_format="mini_npz-glb-gs_ply",
    infer_gs=True,
    use_ray_pose=True,
    ref_view_strategy="saddle_balanced",
    export_kwargs={
        "gs_video": {
            "out_image_hw": (168, 252),  # 从336×504降到168×252
            "chunk_size": 2,
        }
    }
)
```

#### 6.2 NaN值处理

**问题描述**：

- projection operator在某些情况下会产生NaN值
- 可能导致渲染失败或结果异常

**解决方案**：

- 已在 `projection_three_dims_gaussian_fused.py` 中添加NaN检查和处理机制
- 自动将NaN值替换为0.0，并打印警告信息

<br />

