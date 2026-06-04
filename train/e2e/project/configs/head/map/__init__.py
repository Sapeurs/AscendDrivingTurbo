"""地图头配置。

该目录包含地图相关任务头的配置文件。
地图头用于预测地图元素（如车道线、道路边界、交通标志等）。

配置示例:
    map_head = dict(
        type='MapHead',
        in_channels=256,
        num_classes=3,
        task_loss_weight=1.0,
    )
"""
