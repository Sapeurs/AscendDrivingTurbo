"""Neck 网络模块。

该模块实现了特征融合 Neck 网络，用于连接 Backbone 和任务头之间的特征处理。

包含的 Neck:
    - FPN: 特征金字塔网络（Feature Pyramid Network），用于多尺度特征融合
        论文: "Feature Pyramid Networks for Object Detection" (CVPR 2017)
        https://arxiv.org/abs/1612.03144
    - BiFPN: 双向特征金字塔网络（Bidirectional Feature Pyramid Network）
        论文: "EfficientDet: Scalable and Efficient Object Detection" (CVPR 2020)
        https://arxiv.org/abs/1911.09070
"""
from .fpn import FPN
from .bifpn import BiFPN

__all__ = ['FPN', 'BiFPN']
