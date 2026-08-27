"""
Inference script for Traffic Light detection model.

Usage:
    # Run with random weights (demo):
    python inference.py

    # Run with trained checkpoint:
    python inference.py --checkpoint checkpoints/final.pt

    # Run on a sequence of frames (with temporal tracking):
    python inference.py --num_frames 5
"""

import torch
import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default import get_config
from models.traffic_light_model import TrafficLightModel
from data.mock_dataset import MockTrafficLightDataset

# Class name mappings
TL_CLASS_NAMES = {
    0: "ROUND", 1: "ARROW_UP", 2: "ARROW_LEFT", 3: "ARROW_RIGHT",
    4: "ARROW_U_TURN", 5: "COUNTDOWN", 6: "ARROW_DOWN",
    7: "ARROW_U_TURN_LEFT", 8: "ARROW_UP_LEFT", 9: "ARROW_UP_RIGHT",
    10: "BICYCLE", 11: "PEDESTRIAN", 12: "CROSS",
    13: "ARROW_OTHERS", 14: "SHAPE_UNKNOWN", 15: "CHINESE", 16: "SHAPE_OTHER",
}
COLOR_NAMES = {0: "RED", 1: "YELLOW", 2: "GREEN", 3: "BLACK", 4: "UNKNOWN"}
BLINK_NAMES = {0: "FALSE", 1: "TRUE"}


def format_result(result, idx=0):
    """Format detection results for display."""
    lines = [f"Frame {idx}: {len(result['scores'])} detections"]
    for i in range(len(result['scores'])):
        pos = result['positions'][i].tolist()
        score = result['scores'][i].item()
        cls_id = result['classes'][i].item()
        color_id = result['colors'][i].item()
        blink_id = result['blinks'][i].item()
        cd_status = result['countdown_status'][i].item()

        cls_name = TL_CLASS_NAMES.get(cls_id, f"cls_{cls_id}")
        color_name = COLOR_NAMES.get(color_id, f"color_{color_id}")
        blink_name = BLINK_NAMES.get(blink_id, f"blink_{blink_id}")

        cd_str = ""
        if cd_status == 1:
            tens = result['countdown_tens'][i].item()
            ones = result['countdown_ones'][i].item()
            cd_str = f" countdown={tens}{ones}"

        lines.append(
            f"  [{i}] {cls_name} {color_name} {blink_name}{cd_str} "
            f"score={score:.3f} pos=({pos[0]:.1f}, {pos[1]:.1f}, {pos[2]:.1f})"
        )
    return "\n".join(lines)


def run_inference(args):
    """Run inference on mock data."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    cfg = get_config()

    # Build model
    model = TrafficLightModel(cfg).to(device)
    model.eval()

    # Load checkpoint if provided
    if args.checkpoint and os.path.exists(args.checkpoint):
        state_dict = torch.load(args.checkpoint, map_location=device)
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        model.load_state_dict(state_dict)
        print(f"Loaded checkpoint: {args.checkpoint}")
    else:
        print("No checkpoint loaded — using random weights (demo mode)")

    # Generate mock data
    dataset = MockTrafficLightDataset(
        num_samples=args.num_frames,
        num_cams=cfg.model.num_cams,
        img_h=cfg.model.img_h,
        img_w=cfg.model.img_w,
    )

    print(f"\nRunning inference on {args.num_frames} frame(s)...\n")

    # Reset temporal state for the sequence
    model.reset_tracking()

    for i in range(len(dataset)):
        sample = dataset[i]
        imgs = sample['imgs'].unsqueeze(0).to(device)
        proj_mat = sample['projection_mat'].unsqueeze(0).to(device)
        time_interval = sample['time_interval'].unsqueeze(0).to(device)

        results = model.inference(imgs, proj_mat, time_interval)
        print(format_result(results[0], idx=i))
        print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Traffic Light Inference")
    parser.add_argument('--checkpoint', type=str, default=None,
                        help="Path to model checkpoint")
    parser.add_argument('--num_frames', type=int, default=3,
                        help="Number of frames to run inference on")
    args = parser.parse_args()

    run_inference(args)
