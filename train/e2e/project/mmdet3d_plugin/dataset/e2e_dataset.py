"""E2E 数据集实现。

该模块实现了 E2EDataset 类，用于加载和处理端到端训练所需的数据。
E2EDataset 继承自 MMEngine 的 BaseDataset，支持多模态数据（图像、点云）的加载和处理。

主要功能:
    - 加载多模态数据（图像、点云）
    - 解析标注信息
    - 数据过滤
    - 应用数据变换流水线
"""
import copy
from typing import Callable, List, Optional, Union

import numpy as np
from mmengine.dataset import BaseDataset
from mmengine.fileio import load

from project.mmdet3d_plugin.registry import DATASETS


@DATASETS.register_module()
class E2EDataset(BaseDataset):
    """E2E 数据集类。

    该类继承自 MMEngine 的 BaseDataset，实现端到端训练所需的数据加载。
    支持多模态数据（图像、点云）的加载和处理。

    Args:
        data_root (Optional[str]): 数据根目录
        ann_file (str): 标注文件路径
        metainfo (Optional[dict]): 元信息字典
        data_prefix (dict): 数据前缀字典，包含 img_path 和 pts_path
        pipeline (List[Union[dict, Callable]]): 数据变换流水线
        test_mode (bool): 是否为测试模式
        filter_cfg (Optional[dict]): 数据过滤配置
        lazy_init (bool): 是否延迟初始化
        max_refetch (int): 最大重新获取次数

    Examples:
        >>> dataset = E2EDataset(
        ...     data_root='data/nuscenes/',
        ...     ann_file='nuscenes_infos_train.pkl',
        ...     data_prefix=dict(img_path='samples', pts_path='samples'),
        ...     pipeline=train_pipeline,
        ...     test_mode=False,
        ... )
        >>> data = dataset[0]
    """
    METAINFO = {
        'classes': ('car', 'truck', 'bus', 'pedestrian', 'bicycle'),
        'palette': [(0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)],
    }

    def __init__(
        self,
        data_root: Optional[str] = None,
        ann_file: str = '',
        metainfo: Optional[dict] = None,
        data_prefix: dict = dict(img_path='', pts_path=''),
        pipeline: List[Union[dict, Callable]] = [],
        test_mode: bool = False,
        filter_cfg: Optional[dict] = None,
        lazy_init: bool = False,
        max_refetch: int = 1000,
    ):
        self.data_root = data_root
        self.data_prefix = copy.copy(data_prefix)

        super().__init__(
            ann_file=ann_file,
            metainfo=metainfo,
            data_root=data_root,
            data_prefix=data_prefix,
            pipeline=pipeline,
            test_mode=test_mode,
            filter_cfg=filter_cfg,
            lazy_init=lazy_init,
            max_refetch=max_refetch,
        )

    def load_data_list(self) -> List[dict]:
        """加载数据列表。

        从标注文件中加载所有数据信息，并解析为标准格式。

        Returns:
            List[dict]: 数据信息列表
        """
        annotations = load(self.ann_file)
        if not isinstance(annotations, dict):
            raise TypeError(f'Annotations must be a dict, got {type(annotations)}')

        data_list = []
        raw_data_list = annotations.get('data_list', [])

        for raw_data_info in raw_data_list:
            data_info = self.parse_data_info(raw_data_info)
            if isinstance(data_info, dict):
                data_list.append(data_info)
            elif isinstance(data_info, list):
                data_list.extend(data_info)

        return data_list

    def parse_data_info(self, raw_data_info: dict) -> Union[dict, List[dict]]:
        """解析原始数据信息。

        将原始标注信息解析为标准格式，添加完整路径前缀。

        Args:
            raw_data_info (dict): 原始数据信息

        Returns:
            Union[dict, List[dict]]: 解析后的数据信息
        """
        data_info = {}

        for prefix_key, prefix in self.data_prefix.items():
            if prefix_key in raw_data_info:
                if isinstance(prefix, str):
                    data_info[prefix_key] = f'{prefix}/{raw_data_info[prefix_key]}'
                elif isinstance(prefix, dict):
                    for sub_key, sub_prefix in prefix.items():
                        full_key = f'{prefix_key}_{sub_key}'
                        if full_key in raw_data_info:
                            data_info[full_key] = f'{sub_prefix}/{raw_data_info[full_key]}'
                        else:
                            data_info[full_key] = raw_data_info.get(full_key)
            else:
                data_info[prefix_key] = raw_data_info.get(prefix_key)

        if 'instances' in raw_data_info:
            data_info['instances'] = raw_data_info['instances']

        if 'img_path' not in data_info:
            data_info['img_path'] = raw_data_info.get('img_path', '')
        if 'pts_path' not in data_info:
            data_info['pts_path'] = raw_data_info.get('pts_path', '')

        data_info['sample_idx'] = raw_data_info.get('sample_idx', '')
        data_info['timestamp'] = raw_data_info.get('timestamp', 0)

        return data_info

    def filter_data(self) -> List[dict]:
        """过滤数据。

        根据配置过滤无效数据样本。

        Returns:
            List[dict]: 过滤后的数据列表
        """
        if self.test_mode:
            return self.data_list

        filtered_data_list = []
        for data_info in self.data_list:
            if self.filter_cfg is not None:
                if 'min_num_instances' in self.filter_cfg:
                    instances = data_info.get('instances', [])
                    if len(instances) < self.filter_cfg['min_num_instances']:
                        continue
            filtered_data_list.append(data_info)

        return filtered_data_list

    def prepare_data(self, index: int) -> dict:
        """准备数据。

        获取指定索引的数据信息，并应用数据变换流水线。

        Args:
            index (int): 数据索引

        Returns:
            dict: 变换后的数据
        """
        data_info = self.get_data_info(index)
        return self.pipeline(data_info)
