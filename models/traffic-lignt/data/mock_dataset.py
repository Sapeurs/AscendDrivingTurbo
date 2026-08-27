"""
Mock dataset for Traffic Light detection.

Generates synthetic data matching the real data format:
- imgs: [num_cams, 3, img_h, img_w] (3 cameras)
- projection_mat: [num_cams, 3, 4] (realistic camera projections)
- time_interval: scalar
- gt_targets: variable-length GT annotations per sample
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader


def _make_projection_mat(fx, fy, cx, cy):
    """Create a 3×4 projection matrix [K | 0]."""
    mat = np.zeros((3, 4), dtype=np.float32)
    mat[0, 0] = fx
    mat[1, 1] = fy
    mat[0, 2] = cx
    mat[1, 2] = cy
    mat[2, 2] = 1.0
    return mat


# Camera intrinsics for 3 front cameras
CAMERA_PARAMS = [
    {"fx": 350, "fy": 350, "cx": 512, "cy": 256},   # H110 (110° wide)
    {"fx": 700, "fy": 700, "cx": 512, "cy": 256},   # H60 (60° medium)
    {"fx": 1400, "fy": 1400, "cx": 512, "cy": 256},  # H30 (30° tele)
]


class MockTrafficLightDataset(Dataset):
    """Mock dataset generating synthetic traffic light detection data.

    Args:
        num_samples: Total number of samples.
        num_cams: Number of cameras (3).
        img_h: Image height (512).
        img_w: Image width (1024).
        max_gt: Maximum number of GT traffic lights per sample.
        seed: Random seed.
    """

    def __init__(self, num_samples=100, num_cams=3, img_h=512, img_w=1024,
                 max_gt=8, seed=42):
        self.num_samples = num_samples
        self.num_cams = num_cams
        self.img_h = img_h
        self.img_w = img_w
        self.max_gt = max_gt

        self.rng = np.random.RandomState(seed)

        # Pre-compute projection matrices
        self.proj_mats = np.stack([
            _make_projection_mat(**CAMERA_PARAMS[i])
            for i in range(num_cams)
        ])  # [3, 3, 4]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Use different seed per sample for variety
        rng = np.random.RandomState(idx * 31 + 7)

        # Random RGB images normalized to [0, 1]
        imgs = torch.rand(self.num_cams, 3, self.img_h, self.img_w)

        # Projection matrices (same for all samples in mock)
        projection_mat = torch.from_numpy(self.proj_mats.copy())

        # Time interval
        time_interval = torch.tensor(rng.uniform(0.05, 0.2), dtype=torch.float32)

        # Generate random GT annotations
        n_gt = rng.randint(1, self.max_gt + 1)

        gt = {
            'positions': torch.tensor(
                rng.uniform([20, -5, 1], [100, 5, 5], size=(n_gt, 3)),
                dtype=torch.float32
            ),
            'cls': torch.tensor(rng.randint(0, 17, size=(n_gt,)), dtype=torch.long),
            'color': torch.tensor(rng.randint(0, 5, size=(n_gt,)), dtype=torch.long),
            'blink': torch.tensor(rng.randint(0, 2, size=(n_gt,)), dtype=torch.long),
            'countdown_status': torch.tensor(
                rng.randint(0, 2, size=(n_gt,)), dtype=torch.long
            ),
            'countdown_ones': torch.tensor(
                rng.randint(0, 10, size=(n_gt,)), dtype=torch.long
            ),
            'countdown_tens': torch.tensor(
                rng.randint(0, 10, size=(n_gt,)), dtype=torch.long
            ),
        }

        return {
            'imgs': imgs,
            'projection_mat': projection_mat,
            'time_interval': time_interval,
            'gt_targets': gt,
        }


def collate_fn(batch):
    """Custom collate function handling variable-length GT.

    Returns:
        Dict with stacked tensors and list of GT dicts.
    """
    result = {
        'imgs': torch.stack([b['imgs'] for b in batch]),
        'projection_mat': torch.stack([b['projection_mat'] for b in batch]),
        'time_interval': torch.stack([b['time_interval'] for b in batch]),
        'gt_targets': [b['gt_targets'] for b in batch],
    }
    return result


def get_mock_dataloader(num_samples=100, batch_size=1, num_cams=3,
                        img_h=512, img_w=1024, num_workers=0, shuffle=True):
    """Create a DataLoader with MockTrafficLightDataset.

    Args:
        num_samples: Number of mock samples.
        batch_size: Batch size.
        num_cams: Number of cameras.
        img_h: Image height.
        img_w: Image width.
        num_workers: DataLoader workers.
        shuffle: Whether to shuffle.

    Returns:
        DataLoader instance.
    """
    dataset = MockTrafficLightDataset(
        num_samples=num_samples,
        num_cams=num_cams,
        img_h=img_h,
        img_w=img_w,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=num_workers,
        shuffle=shuffle,
        drop_last=False,
    )
