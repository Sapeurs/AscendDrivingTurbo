"""规控头配置。

该目录包含规控（Planning and Control）相关任务头的配置文件。
规控头用于预测车辆的规划控制轨迹，输出未来的行驶路径。

配置示例:
    pnc_head = dict(
        type='PNCHead',
        in_channels=256,
        num_fut_ts=12,
        task_loss_weight=1.0,
    )
"""
