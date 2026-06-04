lidar_encoder = dict(
    type='VoxelNet',
    in_channels=4,
    out_channels=256,
    voxel_size=[0.1, 0.1, 0.2],
    point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
)

lidar_cfg = dict(
    point_cloud_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
    voxel_size=[0.1, 0.1, 0.2],
    max_num_points=10,
    max_voxels=(120000, 160000),
)
