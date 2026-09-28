"""
Inference script for Parking Spot detection model.

Usage:
    python inference.py
    python inference.py --checkpoint checkpoints/final.pt --num_frames 5

输出格式:
    cls_logits: [4, B, 64, 3] - 分类 logits (平行/垂直/倾斜)
    occ_logits: [4, B, 64, 2] - 占用 logits (占用/空闲)
    fuzzy_logits: [4, B, 64, 2] - 模糊 logits (清晰/模糊)
    coords: [4, B, 64, 8] - sigmoid 归一化坐标 (4角点×2)
"""

import torch
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default import get_config
from models.parking_model import ParkingSpotModel
from data.mock_dataset import MockParkingDataset

# 类别名称 (consistent with config: 0=parallel, 1=perpendicular, 2=angled)
SPOT_TYPE_NAMES = {0: "PARALLEL", 1: "PERPENDICULAR", 2: "ANGLED"}
OCC_NAMES = {0: "OCCUPIED", 1: "FREE"}
FUZZY_NAMES = {0: "CLEAR", 1: "FUZZY"}


def format_outputs(outputs, idx=0):
    """格式化输出用于显示。"""
    # 使用最后一层输出
    cls_logits = outputs['cls_logits'][-1, idx]     # [64, 3]
    occ_logits = outputs['occ_logits'][-1, idx]     # [64, 2]
    fuzzy_logits = outputs['fuzzy_logits'][-1, idx] # [64, 2]
    coords = outputs['coords'][-1, idx]             # [64, 8]

    # 分类分数
    cls_probs = cls_logits.softmax(dim=-1)
    scores, classes = cls_probs.max(dim=-1)

    # 占用和模糊预测
    occ_preds = occ_logits.argmax(dim=-1)
    fuzzy_preds = fuzzy_logits.argmax(dim=-1)

    lines = [f"Frame {idx}: 64 queries"]
    for i in range(min(5, len(scores))):  # 只显示前5个
        score = scores[i].item()
        cls = classes[i].item()
        occ = occ_preds[i].item()
        fuzzy = fuzzy_preds[i].item()
        coord = coords[i].tolist()

        type_name = SPOT_TYPE_NAMES.get(cls, f"cls_{cls}")
        occ_name = OCC_NAMES.get(occ, f"occ_{occ}")
        fuzzy_name = FUZZY_NAMES.get(fuzzy, f"fuzzy_{fuzzy}")

        lines.append(
            f"  [{i}] {type_name} {occ_name} {fuzzy_name} "
            f"score={score:.3f} coords=[{coord[0]:.3f},{coord[1]:.3f},...]"
        )
    if len(scores) > 5:
        lines.append(f"  ... and {len(scores) - 5} more")

    return "\n".join(lines)


def run_inference(args):
    """Run inference on mock data."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    cfg = get_config()
    model = ParkingSpotModel(cfg).to(device)
    model.eval()

    if args.checkpoint and os.path.exists(args.checkpoint):
        state_dict = torch.load(args.checkpoint, map_location=device)
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint loaded — using random weights (demo mode)")

    dataset = MockParkingDataset(
        num_samples=args.num_frames,
        num_cams=cfg.model.num_cams,
        img_h=cfg.model.img_h,
        img_w=cfg.model.img_w,
    )

    print(f"\nRunning inference on {args.num_frames} frame(s)...\n")

    for i in range(len(dataset)):
        sample = dataset[i]
        imgs = sample['imgs'].unsqueeze(0).to(device)
        intrinsic = sample['intrinsic'].unsqueeze(0).to(device)
        extrinsic = sample['extrinsic'].unsqueeze(0).to(device)

        outputs = model.inference(imgs, intrinsic, extrinsic)

        # 打印输出形状
        if i == 0:
            print("Output shapes:")
            for k, v in outputs.items():
                print(f"  {k}: {list(v.shape)}")
            print()

        print(format_outputs(outputs, idx=i))
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parking Spot Inference")
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--num_frames', type=int, default=3)
    args = parser.parse_args()

    run_inference(args)
