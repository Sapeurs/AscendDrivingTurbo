bev_encoder = dict(
    type='BEVFormerEncoder',
    num_layers=6,
    return_intermediate=True,
    transformerlayers=dict(
        type='BEVFormerLayer',
        attn_cfgs=[
            dict(
                type='TemporalSelfAttention',
                embed_dims=256,
                num_levels=1),
            dict(
                type='SpatialCrossAttention',
                embed_dims=256,
                num_cams=6,
                deformable_attention=dict(
                    type='MSDeformableAttention3D',
                    embed_dims=256,
                    num_points=8,
                    num_levels=1),
                embed_dims=256,
            )
        ],
        feedforward_channels=1024,
        ffn_dropout=0.1,
        operation_order=('self_attn', 'norm', 'cross_attn', 'norm', 'ffn', 'norm')),
)

bev_cfg = dict(
    bev_range=[-51.2, -51.2, -5.0, 51.2, 51.2, 3.0],
    bev_h=200,
    bev_w=200,
    bev_dim=256,
)
