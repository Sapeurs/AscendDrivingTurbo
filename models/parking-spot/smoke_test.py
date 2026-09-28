"""Quick smoke test: verify model builds, forward pass works, shapes are correct."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from configs.default import get_config
from models.parking_model import ParkingSpotModel
from data.mock_dataset import get_mock_dataloader

print("=" * 60)
print("SMOKE TEST: Parking Spot Detection Model")
print("Architecture: Backbone → FPN → BEV Encoder → Query Decoder")
print("=" * 60)

cfg = get_config()
print(f"\n[1] Building model...")
model = ParkingSpotModel(cfg)
num_params = sum(p.numel() for p in model.parameters())
print(f"    Parameters: {num_params:,} ({num_params/1e6:.2f}M)")
print(f"    num_query: {cfg.model.num_query}")
print(f"    num_decoder_layers: {cfg.model.num_decoder_layers}")
print(f"    num_cls: {cfg.model.num_cls}")
print(f"    coord_dim: {cfg.model.coord_dim}")

print(f"\n[2] Testing backbone shapes...")
from models.backbone import ResNetBackbone
backbone = ResNetBackbone()
x = torch.randn(2, 3, 480, 640)
feats = backbone(x)
for i, f in enumerate(feats):
    print(f"    Stage {i}: {list(f.shape)}")

print(f"\n[3] Testing FPN neck shapes...")
from models.neck import FPNNeck
neck = FPNNeck()
neck_out = neck(feats)
print(f"    FPN output: {list(neck_out.shape)}")

print(f"\n[4] Testing Instance Bank...")
from models.instance_bank import InstanceBank
bank = InstanceBank(num_query=cfg.model.num_query, embed_dims=cfg.model.embed_dims)
query, anchor = bank(2)
print(f"    Query: {list(query.shape)}")
print(f"    Anchor: {list(anchor.shape)}")

print(f"\n[5] Testing forward_train...")
dataloader = get_mock_dataloader(num_samples=2, batch_size=1)
batch = next(iter(dataloader))
print(f"    imgs: {list(batch['imgs'].shape)}")

model.train()
losses = model.forward_train(
    batch['imgs'],
    batch['intrinsic'],
    batch['extrinsic'],
    batch['gt_targets']
)
print(f"    Loss keys: {list(losses.keys())}")
print(f"    total_loss: {losses['total_loss'].item():.4f}")
print(f"    loss_cls: {losses['loss_cls'].item():.4f}")
print(f"    loss_coord: {losses['loss_coord'].item():.4f}")

print(f"\n[6] Testing inference (输出格式验证)...")
model.eval()
outputs = model.inference(
    batch['imgs'],
    batch['intrinsic'],
    batch['extrinsic']
)
print(f"    Output keys: {list(outputs.keys())}")
print(f"    cls_logits: {list(outputs['cls_logits'].shape)} (期望: [4, B, 64, 3])")
print(f"    occ_logits: {list(outputs['occ_logits'].shape)} (期望: [4, B, 64, 2])")
print(f"    fuzzy_logits: {list(outputs['fuzzy_logits'].shape)} (期望: [4, B, 64, 2])")
print(f"    coords: {list(outputs['coords'].shape)} (期望: [4, B, 64, 8])")

# 验证 coords 在 [0, 1] 范围内 (sigmoid 归一化)
assert outputs['coords'].min() >= 0, "coords should be >= 0 (sigmoid)"
assert outputs['coords'].max() <= 1, "coords should be <= 1 (sigmoid)"
print(f"    coords range: [{outputs['coords'].min():.4f}, {outputs['coords'].max():.4f}] ✓")

print(f"\n[7] Testing backward pass...")
model.train()
losses = model.forward_train(
    batch['imgs'],
    batch['intrinsic'],
    batch['extrinsic'],
    batch['gt_targets']
)
losses['total_loss'].backward()
grad_norms = []
for name, p in model.named_parameters():
    if p.grad is not None:
        grad_norms.append(p.grad.norm().item())
print(f"    Params with gradients: {len(grad_norms)}")
if len(grad_norms) > 0:
    print(f"    Mean grad norm: {sum(grad_norms)/len(grad_norms):.6f}")

print("\n" + "=" * 60)
print("ALL TESTS PASSED [OK]")
print("=" * 60)
print("\n输出格式总结:")
print(f"  cls_logits:   [4, B, 64, 3] - 分类 (平行/垂直/倾斜)")
print(f"  occ_logits:   [4, B, 64, 2] - 占用 (占用/空闲)")
print(f"  fuzzy_logits: [4, B, 64, 2] - 模糊 (清晰/模糊)")
print(f"  coords:       [4, B, 64, 8] - sigmoid归一化坐标 (4角点×2)")
