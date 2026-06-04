from typing import List, Union

import numpy as np
import torch
from mmcv import BaseTransform
from mmengine.structures import InstanceData

from project.mmdet3d_plugin.dataset import E2EDataSample
from project.mmdet3d_plugin.registry import TRANSFORMS


@TRANSFORMS.register_module()
class PackE2EInputs(BaseTransform):
    """E2E 模型输入打包变换。

    该变换将预处理后的数据打包为 E2E 模型可接受的格式，
    包括将图像转换为张量、创建数据样本对象、打包元信息等。

    Args:
        meta_keys (tuple): 需要打包到数据样本元信息中的键

    Examples:
        >>> transform = PackE2EInputs(meta_keys=('img_path', 'ori_shape', 'img_shape'))
        >>> results = transform({'img': image_tensor, 'gt_bboxes': bboxes, ...})
    """

    def __init__(
        self,
        meta_keys: tuple = (
            'img_path',
            'pts_path',
            'ori_shape',
            'img_shape',
            'pad_shape',
            'scale_factor',
            'flip',
            'flip_direction',
        ),
    ):
        self.meta_keys = meta_keys

    def transform(self, results: dict) -> dict:
        """执行数据打包变换。

        将图像转换为张量，创建 E2EDataSample 对象，打包标注信息。

        Args:
            results (dict): 包含预处理后数据的结果字典

        Returns:
            dict: 打包后的结果字典，包含 'inputs' 和 'data_samples'
        """
        packed_results = {}

        if 'img' in results:
            img = results['img']
            if isinstance(img, np.ndarray):
                if len(img.shape) == 3:
                    img = np.transpose(img, (2, 0, 1))
                img = torch.from_numpy(img).float()
            packed_results['inputs'] = img

        data_sample = E2EDataSample()
        img_meta = {k: results.get(k) for k in self.meta_keys if k in results}
        data_sample.set_metainfo(img_meta)

        if 'gt_bboxes' in results:
            gt_instances = InstanceData()
            gt_instances.bboxes = torch.tensor(results['gt_bboxes'], dtype=torch.float32)
            if 'gt_labels' in results:
                gt_instances.labels = torch.tensor(results['gt_labels'], dtype=torch.int64)
            data_sample.gt_instances = gt_instances

        if 'points' in results:
            points = results['points']
            if isinstance(points, np.ndarray):
                points = torch.from_numpy(points).float()
            data_sample.gt_pts_seg = InstanceData(points=points)

        packed_results['data_samples'] = data_sample
        return packed_results

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(meta_keys={self.meta_keys})'
