pv_encoder = dict(
    type='PVEncoder',
    in_channels=256,
    out_channels=256,
    num_layers=4,
)

pv_cfg = dict(
    num_cams=6,
    img_size=(900, 1600),
    img_norm_cfg=dict(
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
    ),
)
