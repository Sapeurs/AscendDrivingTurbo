"""
Training script for Traffic Light detection model.

Usage:
    python train.py --epochs 5 --batch_size 1 --lr 5e-5 --num_samples 100
"""

import torch
import torch.nn as nn
import os
import sys
import time
import argparse

# Ensure local imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.default import get_config
from models.traffic_light_model import TrafficLightModel
from data.mock_dataset import get_mock_dataloader


def get_lr_scheduler(optimizer, warmup_iters, total_iters):
    """Cosine annealing with linear warmup."""
    def lr_lambda(step):
        if step < warmup_iters:
            return float(step) / float(max(1, warmup_iters))
        progress = (step - warmup_iters) / max(1, total_iters - warmup_iters)
        return max(0.0, 0.5 * (1.0 + __import__('math').cos(3.14159 * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train(cfg, args):
    """Main training loop."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Build model
    model = TrafficLightModel(cfg).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,} ({num_params/1e6:.1f}M)")

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.train.lr,
        weight_decay=cfg.train.weight_decay,
        betas=(0.9, 0.999),
    )

    # DataLoader
    dataloader = get_mock_dataloader(
        num_samples=args.num_samples,
        batch_size=cfg.train.batch_size,
        num_cams=cfg.model.num_cams,
        img_h=cfg.model.img_h,
        img_w=cfg.model.img_w,
        num_workers=0,
    )

    total_iters = len(dataloader) * cfg.train.max_epochs
    scheduler = get_lr_scheduler(optimizer, cfg.train.warmup_iters, total_iters)

    # Training loop
    global_step = 0
    checkpoint_dir = args.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    for epoch in range(cfg.train.max_epochs):
        model.train()
        epoch_loss = 0.0
        epoch_start = time.time()

        for batch_idx, batch in enumerate(dataloader):
            imgs = batch['imgs'].to(device)
            proj_mat = batch['projection_mat'].to(device)
            time_interval = batch['time_interval'].to(device)
            gt_targets = [{
                k: v.to(device) for k, v in gt.items()
            } for gt in batch['gt_targets']]

            # Forward
            losses = model.forward_train(imgs, proj_mat, time_interval, gt_targets)
            total_loss = losses['total_loss']

            # Backward
            optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip)
            optimizer.step()
            scheduler.step()

            epoch_loss += total_loss.item()
            global_step += 1

            if batch_idx % 10 == 0:
                lr = optimizer.param_groups[0]['lr']
                print(
                    f"  Epoch {epoch} [{batch_idx}/{len(dataloader)}] "
                    f"loss={total_loss.item():.4f} lr={lr:.2e}"
                )

        epoch_time = time.time() - epoch_start
        avg_loss = epoch_loss / len(dataloader)
        print(
            f"Epoch {epoch} done | avg_loss={avg_loss:.4f} "
            f"time={epoch_time:.1f}s"
        )

        # Save checkpoint
        ckpt_path = os.path.join(checkpoint_dir, f"epoch_{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss,
        }, ckpt_path)
        print(f"  Saved checkpoint: {ckpt_path}")

    # Save final model
    final_path = os.path.join(checkpoint_dir, "final.pt")
    torch.save(model.state_dict(), final_path)
    print(f"Training complete. Final model saved to: {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Traffic Light Model")
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--num_samples', type=int, default=100,
                        help="Number of mock training samples")
    parser.add_argument('--checkpoint_dir', type=str, default='checkpoints')
    args = parser.parse_args()

    cfg = get_config()
    cfg.train.max_epochs = args.epochs
    cfg.train.batch_size = args.batch_size
    cfg.train.lr = args.lr

    train(cfg, args)
