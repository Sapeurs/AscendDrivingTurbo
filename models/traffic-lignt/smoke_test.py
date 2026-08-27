"""Quick smoke test: verify model builds, forward pass works, shapes are correct."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from configs.default import get_config
from models.traffic_light_model import TrafficLightModel
from data.mock_dataset import get_mock_dataloader

print("=" * 60)
print("SMOKE TEST: Traffic Light Model")
print("=" * 60)

cfg = get_config()
print(f"\n[1] Building model...")
model = TrafficLightModel(cfg)
num_params = sum(p.numel() for p in model.parameters())
print(f"    Parameters: {num_params:,} ({num_params/1e6:.2f}M)")

print(f"\n[2] Testing backbone shapes...")
from models.backbone import HENet
backbone = HENet()
x = torch.randn(3, 3, 512, 1024)  # B=1, 3 cams
feats = backbone(x)
for i, f in enumerate(feats):
    print(f"    Stage {i}: {list(f.shape)}")

print(f"\n[3] Testing neck shapes...")
from models.neck import FPN_LSS
neck = FPN_LSS()
neck_out = neck(feats)
print(f"    Neck output: {list(neck_out.shape)}")

print(f"\n[4] Testing dim reduce...")
from models.dim_reduce import DimReduce
dr = DimReduce()
dr_out = dr(neck_out, num_cams=3)
print(f"    DimReduce output: {list(dr_out.shape)}")

print(f"\n[5] Testing forward_train...")
dataloader = get_mock_dataloader(num_samples=2, batch_size=1)
batch = next(iter(dataloader))
print(f"    imgs: {list(batch['imgs'].shape)}")
print(f"    proj_mat: {list(batch['projection_mat'].shape)}")
print(f"    time_interval: {list(batch['time_interval'].shape)}")

model.train()
losses = model.forward_train(
    batch['imgs'],
    batch['projection_mat'],
    batch['time_interval'],
    batch['gt_targets']
)
print(f"    Loss keys: {list(losses.keys())}")
print(f"    total_loss: {losses['total_loss'].item():.4f}")

print(f"\n[6] Testing inference...")
model.eval()
model.reset_tracking()
results = model.inference(
    batch['imgs'],
    batch['projection_mat'],
    batch['time_interval']
)
print(f"    Results: {len(results)} batch elements")
r = results[0]
print(f"    Detections: {len(r['scores'])}")
print(f"    Keys: {list(r.keys())}")
if len(r['scores']) > 0:
    print(f"    Sample score: {r['scores'][0].item():.4f}")
    print(f"    Sample pos: {r['positions'][0].tolist()}")

print(f"\n[7] Testing backward pass...")
model.train()
model.reset_tracking()
losses = model.forward_train(
    batch['imgs'],
    batch['projection_mat'],
    batch['time_interval'],
    batch['gt_targets']
)
losses['total_loss'].backward()
grad_norms = []
for name, p in model.named_parameters():
    if p.grad is not None:
        grad_norms.append(p.grad.norm().item())
print(f"    Params with gradients: {len(grad_norms)}")
print(f"    Mean grad norm: {sum(grad_norms)/len(grad_norms):.6f}")

print("\n" + "=" * 60)
print("ALL TESTS PASSED [OK]")
print("=" * 60)
