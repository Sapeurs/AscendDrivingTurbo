"""数据加载变换模块。

该模块实现了各种数据加载和预处理变换，用于从磁盘加载原始数据并进行初步处理。

包含的变换:
    - LoadImageFromFile: 从文件加载图像
    - LoadPointsFromFile: 从文件加载点云数据
    - NormalizeImage: 图像归一化
    - PadImage: 图像填充
"""
from typing import List, Union

import numpy as np
from mmcv import BaseTransform

from project.mmdet3d_plugin.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadImageFromFile(BaseTransform):
    """从文件加载图像变换。

    该变换从指定路径加载图像文件，并进行颜色空间转换。

    Args:
        to_float32 (bool): 是否将图像转换为 float32 类型
        color_type (str): 颜色类型，可选 'color'（RGB）或 'grayscale'（灰度）

    Examples:
        >>> transform = LoadImageFromFile(to_float32=False, color_type='color')
        >>> results = transform({'img_path': 'path/to/image.jpg'})
    """

    def __init__(self, to_float32: bool = False, color_type: str = 'color'):
        self.to_float32 = to_float32
        self.color_type = color_type

    def transform(self, results: dict) -> dict:
        """执行图像加载变换。

        Args:
            results (dict): 包含 img_path 的结果字典

        Returns:
            dict: 更新后的结果字典，包含 img、img_shape、ori_shape
        """
        import cv2

        img_path = results['img_path']
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f'Image not found: {img_path}')

        if self.color_type == 'grayscale':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        elif self.color_type == 'color':
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.to_float32:
            img = img.astype(np.float32)

        results['img'] = img
        results['img_shape'] = img.shape[:2]
        results['ori_shape'] = img.shape[:2]
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(to_float32={self.to_float32}, color_type={self.color_type})'
        return repr_str


@TRANSFORMS.register_module()
class LoadPointsFromFile(BaseTransform):
    """从文件加载点云数据变换。

    该变换从指定路径加载 LiDAR 点云文件，并选择需要的维度。

    Args:
        coord_type (str): 坐标类型，如 'LIDAR'
        load_dim (int): 加载的维度数
        use_dim (Union[int, List[int]]): 使用的维度
        shift_height (bool): 是否添加高度偏移
        use_color (bool): 是否使用颜色信息

    Examples:
        >>> transform = LoadPointsFromFile(load_dim=5, use_dim=4)
        >>> results = transform({'pts_path': 'path/to/points.bin'})
    """

    def __init__(
        self,
        coord_type: str = 'LIDAR',
        load_dim: int = 4,
        use_dim: Union[int, List[int]] = 4,
        shift_height: bool = False,
        use_color: bool = False,
    ):
        self.coord_type = coord_type
        self.load_dim = load_dim
        if isinstance(use_dim, int):
            self.use_dim = list(range(use_dim))
        else:
            self.use_dim = use_dim
        self.shift_height = shift_height
        self.use_color = use_color

    def transform(self, results: dict) -> dict:
        """执行点云加载变换。

        Args:
            results (dict): 包含 pts_path 的结果字典

        Returns:
            dict: 更新后的结果字典，包含 points
        """
        pts_path = results['pts_path']
        points = np.fromfile(pts_path, dtype=np.float32).reshape(-1, self.load_dim)

        points = points[:, self.use_dim]

        if self.shift_height:
            height = points[:, 2:3]
            points = np.concatenate([points, height], axis=1)

        results['points'] = points
        return results

    def __repr__(self) -> str:
        repr_str = self.__class__.__name__
        repr_str += f'(coord_type={self.coord_type}, load_dim={self.load_dim}, '
        repr_str += f'use_dim={self.use_dim}, shift_height={self.shift_height})'
        return repr_str


@TRANSFORMS.register_module()
class NormalizeImage(BaseTransform):
    """图像归一化变换。

    该变换对图像进行归一化处理，将像素值缩放到 [0, 1] 范围，
    然后减去均值并除以标准差。

    Args:
        mean (List[float]): 归一化均值，RGB 顺序
        std (List[float]): 归一化标准差，RGB 顺序
        to_rgb (bool): 是否转换为 RGB 格式

    Examples:
        >>> transform = NormalizeImage(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])
        >>> results = transform({'img': image_array})
    """

    def __init__(self, mean: List[float], std: List[float], to_rgb: bool = True):
        self.mean = np.array(mean, dtype=np.float32)
        self.std = np.array(std, dtype=np.float32)
        self.to_rgb = to_rgb

    def transform(self, results: dict) -> dict:
        """执行图像归一化变换。

        Args:
            results (dict): 包含 img 的结果字典

        Returns:
            dict: 更新后的结果字典，包含归一化后的 img
        """
        img = results['img']
        img = img.astype(np.float32)
        img = img / 255.0
        img = (img - self.mean) / self.std
        results['img'] = img
        return results

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(mean={self.mean}, std={self.std})'


@TRANSFORMS.register_module()
class PadImage(BaseTransform):
    """图像填充变换。

    该变换将图像填充到指定除数的倍数，以便后续网络处理。

    Args:
        size_divisor (int): 尺寸除数，将图像填充到该值的倍数
        pad_val (float): 填充值

    Examples:
        >>> transform = PadImage(size_divisor=32, pad_val=0.0)
        >>> results = transform({'img': image_array})
    """

    def __init__(self, size_divisor: int = 32, pad_val: float = 0.0):
        self.size_divisor = size_divisor
        self.pad_val = pad_val

    def transform(self, results: dict) -> dict:
        """执行图像填充变换。

        Args:
            results (dict): 包含 img 的结果字典

        Returns:
            dict: 更新后的结果字典，包含填充后的 img 和 pad_shape
        """
        img = results['img']
        h, w = img.shape[:2]
        pad_h = int(np.ceil(h / self.size_divisor)) * self.size_divisor
        pad_w = int(np.ceil(w / self.size_divisor)) * self.size_divisor

        if len(img.shape) == 3:
            padded_img = np.full((pad_h, pad_w, img.shape[2]), self.pad_val, dtype=img.dtype)
        else:
            padded_img = np.full((pad_h, pad_w), self.pad_val, dtype=img.dtype)

        padded_img[:h, :w] = img
        results['img'] = padded_img
        results['pad_shape'] = padded_img.shape[:2]
        return results

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(size_divisor={self.size_divisor})'
