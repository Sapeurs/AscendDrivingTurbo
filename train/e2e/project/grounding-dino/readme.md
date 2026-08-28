# mmdetect-groundingdino适配和优化
本适配指南，应用于基于openmmlab平台下，mmdetect包下的grounding-dino模型
详细参考：https://gitcode.com/Ascend/ModelZoo-PyTorch/blob/master/PyTorch/built-in/cv/detection/GroundingDINO_for_Pytorch/README.md
本指南补充最新适配遇到的问题和优化适配

## 适配
- 1. mmengine升级,解决配置文件类型问题bug
```
pip install mmengine==0.11.0rc2
```

- 2. 本次适配客户使用mmdet版本为3.3.0，与mmcv 2.2.1版本不适配，需做如下修改
mmdetection/mmdet/__init__.py

```py
# 修改前
mmcv_maximum_version = '2.2.0'

# 修改后
mmcv_maximum_version = '2.2.1'
```

- 3. 通用适配及性能优化引入
```py
import torch
# 自动加载昇腾 patch
IS_NPU_AVAILABLE = hasattr(torch, 'npu') and torch.npu.is_available()
if IS_NPU_AVAILABLE:
    from patch import *
```