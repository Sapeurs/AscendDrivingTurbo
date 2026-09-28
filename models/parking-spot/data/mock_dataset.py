"""
Mock dataset for Parking Spot detection.

Generates synthetic surround-view camera data with parking spot annotations:
- imgs: [num_cams, 3, img_h, img_w] (4 surround cameras)
- intrinsic: [num_cams, 3, 3] (camera intrinsic matrices)
- extrinsic: [num_cams, 4, 4] (camera extrinsic matrices)
- gt_targets:
    - corners: [N, 4, 2] BEV corner coordinates in meters
    - types: [N] parking spot type (0=parallel, 1=perpendicular, 2=angled)
    - occupied: [N] occupancy status (0=free, 1=occupied)
    - fuzzy: [N] boundary clarity (0=clear, 1=fuzzy)
"""

import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader


def _make_intrinsic(fx, fy, cx, cy):
    """Create a 3x3 camera intrinsic matrix."""
    mat = np.zeros((3, 3), dtype=np.float32)
    mat[0, 0] = fx
    mat[1, 1] = fy
    mat[0, 2] = cx
    mat[1, 2] = cy
    mat[2, 2] = 1.0
    return mat


def _make_extrinsic(x, y, z, yaw):
    """Create a 4x4 camera extrinsic matrix (world-to-camera)."""
    mat = np.eye(4, dtype=np.float32)
    cos_y, sin_y = np.cos(yaw), np.sin(yaw)
    mat[0, :3] = [cos_y, -sin_y, 0]
    mat[1, :3] = [sin_y, cos_y, 0]
    mat[2, :3] = [0, 0, 1]
    mat[0, 3] = x
    mat[1, 3] = y
    mat[2, 3] = z
    return mat


# Surround-view camera parameters (front, rear, left, right)
# Fish-eye cameras mounted at ~1.5m height, pointing outward
CAMERA_PARAMS = [
    # Front camera
    {"intrinsic": _make_intrinsic(280, 280, 320, 240),
     "extrinsic": _make_extrinsic(0.0, 1.5, 0.0, 0.0)},
    # Rear camera
    {"intrinsic": _make_intrinsic(280, 280, 320, 240),
     "extrinsic": _make_extrinsic(0.0, -1.5, 0.0, np.pi)},
    # Left camera
    {"intrinsic": _make_intrinsic(280, 280, 320, 240),
     "extrinsic": _make_extrinsic(-1.0, 0.0, 0.0, np.pi / 2)},
    # Right camera
    {"intrinsic": _make_intrinsic(280, 280, 320, 240),
     "extrinsic": _make_extrinsic(1.0, 0.0, 0.0, -np.pi / 2)},
]


def _generate_parking_spots(rng, max_spots=8):
    """Generate random parking spots in BEV coordinates.

    Returns:
        corners: [N, 4, 2] - 4 corner (x, y) per spot in meters
        types: [N] - parking spot type (0=parallel, 1=perpendicular, 2=angled)
        occupied: [N] - occupancy status (0=occupied, 1=free)
        fuzzy: [N] - boundary clarity (0=clear, 1=fuzzy)
    """
    n_spots = rng.randint(2, max_spots + 1)

    corners_list = []
    types_list = []
    occupied_list = []
    fuzzy_list = []

    for _ in range(n_spots):
        spot_type = rng.randint(0, 3)
        is_occupied = rng.randint(0, 2)
        is_fuzzy = rng.randint(0, 2)  # boundary clarity

        # Generate spot corners based on type
        # 0=parallel, 1=perpendicular, 2=angled (consistent with README)
        if spot_type == 0:  # Parallel (平行车位)
            w, h = 2.0, 6.0
        elif spot_type == 1:  # Perpendicular (垂直车位)
            w, h = 2.5, 5.0
        else:  # Angled (斜列车位, 45 degrees)
            w, h = 2.5, 5.0

        # Random center position (within sensor range)
        cx = rng.uniform(-15.0, 15.0)
        cy = rng.uniform(-10.0, 10.0)
        angle = rng.uniform(-0.3, 0.3)  # slight rotation

        cos_a, sin_a = np.cos(angle), np.sin(angle)
        # 4 corners relative to center
        local_corners = np.array([
            [-w / 2, -h / 2],
            [w / 2, -h / 2],
            [w / 2, h / 2],
            [-w / 2, h / 2],
        ], dtype=np.float32)

        # Rotate and translate
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=np.float32)
        world_corners = local_corners @ rot.T + np.array([cx, cy])

        corners_list.append(world_corners)
        types_list.append(spot_type)
        occupied_list.append(is_occupied)
        fuzzy_list.append(is_fuzzy)

    return (
        np.stack(corners_list, axis=0),
        np.array(types_list, dtype=np.int64),
        np.array(occupied_list, dtype=np.int64),
        np.array(fuzzy_list, dtype=np.int64),
    )


class MockParkingDataset(Dataset):
    """Mock dataset generating synthetic parking spot detection data.

    Args:
        num_samples: Total number of samples.
        num_cams: Number of surround cameras (4).
        img_h: Image height (480).
        img_w: Image width (640).
        max_spots: Maximum parking spots per sample.
        seed: Random seed.
    """

    def __init__(self, num_samples=100, num_cams=4, img_h=480, img_w=640,
                 max_spots=8, seed=42):
        self.num_samples = num_samples
        self.num_cams = num_cams
        self.img_h = img_h
        self.img_w = img_w
        self.max_spots = max_spots

        self.rng = np.random.RandomState(seed)

        # Pre-compute camera matrices
        self.intrinsics = np.stack(
            [CAMERA_PARAMS[i]["intrinsic"] for i in range(num_cams)]
        )  # [4, 3, 3]
        self.extrinsics = np.stack(
            [CAMERA_PARAMS[i]["extrinsic"] for i in range(num_cams)]
        )  # [4, 4, 4]

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        rng = np.random.RandomState(idx * 37 + 11)

        # Random RGB images (simulating surround-view)
        imgs = torch.rand(self.num_cams, 3, self.img_h, self.img_w)

        # Camera matrices
        intrinsic = torch.from_numpy(self.intrinsics.copy())
        extrinsic = torch.from_numpy(self.extrinsics.copy())

        # Generate random parking spot annotations
        corners, types, occupied, fuzzy = _generate_parking_spots(rng, self.max_spots)

        gt = {
            'corners': torch.tensor(corners, dtype=torch.float32),    # [N, 4, 2]
            'types': torch.tensor(types, dtype=torch.long),           # [N] 0=parallel, 1=perpendicular, 2=angled
            'occupied': torch.tensor(occupied, dtype=torch.long),     # [N] 0=free, 1=occupied
            'fuzzy': torch.tensor(fuzzy, dtype=torch.long),           # [N] 0=clear, 1=fuzzy
        }

        return {
            'imgs': imgs,
            'intrinsic': intrinsic,
            'extrinsic': extrinsic,
            'gt_targets': gt,
        }


def collate_fn(batch):
    """Custom collate function handling variable-length GT."""
    result = {
        'imgs': torch.stack([b['imgs'] for b in batch]),
        'intrinsic': torch.stack([b['intrinsic'] for b in batch]),
        'extrinsic': torch.stack([b['extrinsic'] for b in batch]),
        'gt_targets': [b['gt_targets'] for b in batch],
    }
    return result


def get_mock_dataloader(num_samples=100, batch_size=2, num_cams=4,
                        img_h=480, img_w=640, num_workers=0, shuffle=True):
    """Create a DataLoader with MockParkingDataset.

    Args:
        num_samples: Number of mock samples.
        batch_size: Batch size.
        num_cams: Number of surround cameras.
        img_h: Image height.
        img_w: Image width.
        num_workers: DataLoader workers.
        shuffle: Whether to shuffle.

    Returns:
        DataLoader instance.
    """
    dataset = MockParkingDataset(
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
