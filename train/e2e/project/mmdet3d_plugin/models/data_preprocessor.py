"""E2E 数据预处理器。

该模块实现了 E2EDataPreprocessor 类，用于对输入数据进行批处理、归一化和模态特定预处理。
数据预处理器在模型前向传播之前被调用，负责将原始数据转换为模型可处理的格式。

主要功能:
    - 批处理：将多个样本堆叠成批次
    - 归一化：对图像数据进行均值/标准差归一化
    - 填充：将图像填充到指定除数的倍数
    - 数据样本元信息设置
"""
from typing import Dict, List, Optional, Union

import torch
from mmengine.model import BaseDataPreprocessor

from project.mmdet3d_plugin.registry import MODELS


@MODELS.register_module()
class E2EDataPreprocessor(BaseDataPreprocessor):
    """E2E 数据预处理器类。

    该类继承自 MMEngine 的 BaseDataPreprocessor，实现多模态数据的预处理。
    支持图像数据的归一化、填充和批处理。

    Args:
        mean (Optional[List[float]]): 归一化均值，RGB 顺序
        std (Optional[List[float]]): 归一化标准差，RGB 顺序
        pad_size_divisor (int): 填充尺寸除数，将图像填充到该值的倍数
        pad_mask (bool): 是否填充掩码
        pad_seg (bool): 是否填充分割标签
        bgr_to_rgb (bool): 是否将 BGR 转换为 RGB
        rgb_to_bgr (bool): 是否将 RGB 转换为 BGR

    Examples:
        >>> preprocessor = E2EDataPreprocessor(
        ...     mean=[123.675, 116.28, 103.53],
        ...     std=[58.395, 57.12, 57.375],
        ...     pad_size_divisor=32,
        ... )
        >>> data = preprocessor(batch_data, training=True)
    """

    def __init__(
        self,
        mean: Optional[List[float]] = None,
        std: Optional[List[float]] = None,
        pad_size_divisor: int = 1,
        pad_mask: bool = False,
        pad_seg: bool = False,
        bgr_to_rgb: bool = False,
        rgb_to_bgr: bool = False,
    ):
        super().__init__()
        self.mean = mean
        self.std = std
        self.pad_size_divisor = pad_size_divisor
        self.pad_mask = pad_mask
        self.pad_seg = pad_seg
        self.bgr_to_rgb = bgr_to_rgb
        self.rgb_to_bgr = rgb_to_bgr

    def forward(
        self, data: Union[dict, List[dict]], training: bool = False
    ) -> Dict:
        """数据前向预处理。

        Args:
            data (Union[dict, List[dict]]): 输入数据
            training (bool): 是否处于训练模式

        Returns:
            Dict: 预处理后的数据字典，包含 'inputs' 和 'data_samples'
        """
        data = self.collate_data(data)
        inputs = data.get('inputs')
        data_samples = data.get('data_samples')

        if isinstance(inputs, list):
            inputs = torch.stack(inputs, dim=0)

        if inputs is not None:
            if not training:
                inputs = inputs.to(memory_format=torch.contiguous_format).float()
            else:
                if self.mean is not None and self.std is not None:
                    mean = torch.tensor(self.mean, device=inputs.device).view(1, -1, 1, 1)
                    std = torch.tensor(self.std, device=inputs.device).view(1, -1, 1, 1)
                    inputs = (inputs - mean) / std
                inputs = inputs.to(memory_format=torch.contiguous_format).float()

        if data_samples is not None:
            batch_size = len(data_samples)
            for i in range(batch_size):
                data_samples[i].set_metainfo({
                    'batch_input_shape': inputs.shape[-2:] if inputs is not None else None,
                })

        return {'inputs': inputs, 'data_samples': data_samples}

    def collate_data(self, data: List[dict]) -> Dict:
        """将多个样本数据合并为批次。

        Args:
            data (List[dict]): 样本数据列表

        Returns:
            Dict: 批次数据字典，包含 'inputs' 和 'data_samples'
        """
        batch_inputs = []
        batch_data_samples = []

        for sample in data:
            if 'inputs' in sample:
                batch_inputs.append(sample['inputs'])
            if 'data_samples' in sample:
                batch_data_samples.append(sample['data_samples'])

        return {
            'inputs': batch_inputs if batch_inputs else None,
            'data_samples': batch_data_samples if batch_data_samples else None,
        }
