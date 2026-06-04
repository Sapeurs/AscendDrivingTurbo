"""E2E 数据结构模块。

该模块定义了 E2E 训练框架使用的数据结构，继承自 MMEngine 的 BaseDataElement。
数据结构用于在数据加载、模型前向传播和评估之间传递数据。

包含的数据结构:
    - E2EDataSample: E2E 数据样本，包含实例标注、预测结果和点云分割信息
"""
from mmengine.structures import BaseDataElement, InstanceData, PointData


class E2EDataSample(BaseDataElement):
    """E2E 数据样本类。

    该类继承自 MMEngine 的 BaseDataElement，用于封装单个数据样本的所有信息。
    包含实例标注（2D/3D）、预测结果和点云分割信息。

    Attributes:
        gt_instances (InstanceData): 2D 实例标注
        pred_instances (InstanceData): 2D 实例预测结果
        gt_pts_seg (PointData): 点云分割标注
        gt_instances_3d (InstanceData): 3D 实例标注
        pred_instances_3d (InstanceData): 3D 实例预测结果

    Examples:
        >>> data_sample = E2EDataSample()
        >>> data_sample.set_metainfo({'img_path': 'path/to/image.jpg'})
        >>> data_sample.gt_instances = InstanceData(bboxes=..., labels=...)
    """
    _gt_instances: InstanceData
    _pred_instances: InstanceData
    _gt_pts_seg: PointData

    @property
    def gt_instances(self) -> InstanceData:
        """获取 2D 实例标注。

        Returns:
            InstanceData: 2D 实例标注
        """
        return self._gt_instances

    @gt_instances.setter
    def gt_instances(self, value: InstanceData) -> None:
        """设置 2D 实例标注。

        Args:
            value (InstanceData): 2D 实例标注
        """
        self.set_field(value, '_gt_instances', dtype=InstanceData)

    @property
    def pred_instances(self) -> InstanceData:
        """获取 2D 实例预测结果。

        Returns:
            InstanceData: 2D 实例预测结果
        """
        return self._pred_instances

    @pred_instances.setter
    def pred_instances(self, value: InstanceData) -> None:
        """设置 2D 实例预测结果。

        Args:
            value (InstanceData): 2D 实例预测结果
        """
        self.set_field(value, '_pred_instances', dtype=InstanceData)

    @property
    def gt_pts_seg(self) -> PointData:
        """获取点云分割标注。

        Returns:
            PointData: 点云分割标注
        """
        return self._gt_pts_seg

    @gt_pts_seg.setter
    def gt_pts_seg(self, value: PointData) -> None:
        """设置点云分割标注。

        Args:
            value (PointData): 点云分割标注
        """
        self.set_field(value, '_gt_pts_seg', dtype=PointData)

    @property
    def gt_instances_3d(self) -> InstanceData:
        """获取 3D 实例标注。

        Returns:
            InstanceData: 3D 实例标注
        """
        return self._gt_instances_3d

    @gt_instances_3d.setter
    def gt_instances_3d(self, value: InstanceData) -> None:
        """设置 3D 实例标注。

        Args:
            value (InstanceData): 3D 实例标注
        """
        self.set_field(value, '_gt_instances_3d', dtype=InstanceData)

    @property
    def pred_instances_3d(self) -> InstanceData:
        """获取 3D 实例预测结果。

        Returns:
            InstanceData: 3D 实例预测结果
        """
        return self._pred_instances_3d

    @pred_instances_3d.setter
    def pred_instances_3d(self, value: InstanceData) -> None:
        """设置 3D 实例预测结果。

        Args:
            value (InstanceData): 3D 实例预测结果
        """
        self.set_field(value, '_pred_instances_3d', dtype=InstanceData)
