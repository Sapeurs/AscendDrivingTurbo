"""
Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

Unit tests for nms_rotated (vectorized boxes_overlap_bev_v1 + gather_nms3d_mask).
Compares NPU result against a CPU reference implementation.

Test strategy:
  1. Precision alignment — random data NPU vs CPU, various scales/thresholds
  2. No suppression — threshold=1.0, all boxes kept
  3. All suppressed — identical boxes + threshold=0, only top-1 survives
  4. Ordered output — keep sorted by score descending
  5. Angle sensitivity — same position, different angles, verify rotated IoU
  6. Mixed box sizes — small and large boxes coexist
  7. Threshold boundary — IoU exactly at threshold (> vs >=)
  8. Minimal input — 1 box, 2 boxes degenerate cases
"""
import numpy as np
import torch
import torch_npu
from torch_npu.testing.common_utils import create_common_tensor
from torch_npu.testing.testcase import TestCase, run_tests
import ad_driving

torch.npu.config.allow_internal_format = False
torch_npu.npu.set_compile_mode(jit_compile=False)


# ========== CPU reference implementation ==========

def nms_rotated_cpu(boxes, scores, iou_threshold):
    """CPU reference: greedy NMS with rotated box IoU."""
    order = scores.sort(0, descending=True)[1]
    boxes_sorted = boxes[order].contiguous().clone()

    keep = []
    suppressed = torch.zeros(boxes_sorted.shape[0], dtype=torch.bool)

    for i in range(boxes_sorted.shape[0]):
        if suppressed[i]:
            continue
        keep.append(i)

        for j in range(i + 1, boxes_sorted.shape[0]):
            if suppressed[j]:
                continue
            iou = _rotated_iou_single(boxes_sorted[i], boxes_sorted[j])
            if iou > iou_threshold:
                suppressed[j] = True

    keep_indices = order[torch.tensor(keep, dtype=torch.long)]
    return keep_indices


def _rotated_iou_single(box1, box2):
    """Compute IoU of two rotated boxes (cx, cy, w, h, angle_rad) using polygon intersection."""
    poly1 = _box_to_polygon(box1[0].item(), box1[1].item(),
                            box1[2].item(), box1[3].item(), box1[4].item())
    poly2 = _box_to_polygon(box2[0].item(), box2[1].item(),
                            box2[2].item(), box2[3].item(), box2[4].item())

    inter_area = _polygon_intersection_area(poly1, poly2)
    area1 = box1[2].item() * box1[3].item()
    area2 = box2[2].item() * box2[3].item()
    union_area = area1 + area2 - inter_area
    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def _box_to_polygon(cx, cy, w, h, angle):
    """Convert rotated box to 4 corner points."""
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)
    hw, hh = w / 2.0, h / 2.0
    corners = [
        (cx + hw * cos_a - hh * sin_a, cy + hw * sin_a + hh * cos_a),
        (cx - hw * cos_a - hh * sin_a, cy - hw * sin_a + hh * cos_a),
        (cx - hw * cos_a + hh * sin_a, cy - hw * sin_a - hh * cos_a),
        (cx + hw * cos_a + hh * sin_a, cy + hw * sin_a - hh * cos_a),
    ]
    return corners


def _polygon_intersection_area(poly1, poly2):
    """Compute intersection area of two convex polygons using Sutherland-Hodgman."""
    output = list(poly1)
    for i in range(len(poly2)):
        if not output:
            break
        input_list = output
        output = []
        a = poly2[i]
        b = poly2[(i + 1) % len(poly2)]
        for j in range(len(input_list)):
            current = input_list[j]
            prev = input_list[j - 1]
            if _is_inside(current, a, b):
                if not _is_inside(prev, a, b):
                    output.append(_line_intersection(prev, current, a, b))
                output.append(current)
            elif _is_inside(prev, a, b):
                output.append(_line_intersection(prev, current, a, b))

    if len(output) < 3:
        return 0.0

    area = 0.0
    for i in range(len(output)):
        j = (i + 1) % len(output)
        area += output[i][0] * output[j][1]
        area -= output[j][0] * output[i][1]
    return abs(area) / 2.0


def _is_inside(p, a, b):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0


def _line_intersection(p1, p2, p3, p4):
    denom = (p4[1] - p3[1]) * (p2[0] - p1[0]) - (p4[0] - p3[0]) * (p2[1] - p1[1])
    if abs(denom) < 1e-12:
        return p2
    ua = ((p4[0] - p3[0]) * (p1[1] - p3[1]) - (p4[1] - p3[1]) * (p1[0] - p3[0])) / denom
    x = p1[0] + ua * (p2[0] - p1[0])
    y = p1[1] + ua * (p2[1] - p1[1])
    return (x, y)


# ========== Test helpers ==========

def _make_random_boxes(num_boxes, scale=100.0, min_wh=0.5, seed=None):
    """Generate random rotated boxes (cx, cy, w, h, angle_rad)."""
    if seed is not None:
        torch.manual_seed(seed)
    boxes = torch.rand(num_boxes, 5, dtype=torch.float32) * scale
    boxes[:, 2] = boxes[:, 2].clamp(min=min_wh)  # w >= min_wh
    boxes[:, 3] = boxes[:, 3].clamp(min=min_wh)  # h >= min_wh
    boxes[:, 4] = (boxes[:, 4] - 0.5) * np.pi    # angle in [-pi/2, pi/2)
    return boxes


def _make_random_scores(num_boxes, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    return torch.rand(num_boxes, dtype=torch.float32)


# ========== Test cases ==========

class TestNmsRotated(TestCase):
    def driving_npu_to_exec(self, boxes, scores, threshold):
        keep = ad_driving.nms_rotated(boxes, scores, threshold)
        return keep.cpu()

    def cpu_reference_exec(self, boxes, scores, threshold):
        boxes_cpu = boxes.cpu().to(torch.float32)
        scores_cpu = scores.cpu().to(torch.float32)
        return nms_rotated_cpu(boxes_cpu, scores_cpu, threshold)

    def _assert_keep_match(self, boxes, scores, threshold, label=""):
        out_cpu = self.cpu_reference_exec(boxes.cpu(), scores.cpu(), threshold)
        out_npu = self.driving_npu_to_exec(boxes.npu(), scores.npu(), threshold)
        cpu_set = set(out_cpu.tolist())
        npu_set = set(out_npu.tolist())
        print(f"[{label}] threshold={threshold} cpu_keep={len(cpu_set)}, npu_keep={len(npu_set)}")
        self.assertEqual(cpu_set, npu_set,
                         f"Keep set mismatch [{label}]: "
                         f"only_cpu={cpu_set - npu_set}, only_npu={npu_set - cpu_set}")

    # --- 1. Precision alignment ---

    def test_nms_rotated_float32(self):
        """NPU vs CPU with various box counts and thresholds."""
        shape_format = [
            [[np.float32, -1, [5, 5]], [np.float32, -1, [5]], 0.2],
            [[np.float32, -1, [100, 5]], [np.float32, -1, [100]], 0.2],
            [[np.float32, -1, [500, 5]], [np.float32, -1, [500]], 0.1],
            [[np.float32, -1, [1000, 5]], [np.float32, -1, [1000]], 0.5],
        ]
        for item in shape_format:
            boxes_cpu, boxes_npu = create_common_tensor(item[0], 0, 3)
            scores_cpu, scores_npu = create_common_tensor(item[1], 0, 1)
            threshold = item[2]
            self._assert_keep_match(boxes_npu, scores_npu, threshold,
                                    label=f"shape={item[0][2]}")

    # --- 2. No suppression ---

    def test_nms_rotated_no_suppression(self):
        """Threshold=1.0: no boxes suppressed."""
        boxes = _make_random_boxes(100, seed=42)
        scores = _make_random_scores(100, seed=43)
        keep = ad_driving.nms_rotated(boxes.npu(), scores.npu(), 1.0)
        keep_cpu = keep.cpu()
        self.assertEqual(keep_cpu.numel(), 100,
                         f"No suppression expected, got {keep_cpu.numel()}/100")

    # --- 3. All suppressed ---

    def test_nms_rotated_all_suppressed(self):
        """Identical boxes + threshold=0: only top-1 survives."""
        num_boxes = 10
        boxes = torch.zeros(num_boxes, 5, dtype=torch.float32)
        boxes[:, 0] = 10.0
        boxes[:, 1] = 10.0
        boxes[:, 2] = 2.0
        boxes[:, 3] = 1.5
        boxes[:, 4] = 0.0
        scores = torch.linspace(0.9, 0.1, num_boxes, dtype=torch.float32)

        keep = ad_driving.nms_rotated(boxes.npu(), scores.npu(), 0.0)
        keep_cpu = keep.cpu()
        self.assertEqual(keep_cpu.numel(), 1,
                         f"Expected 1 keep, got {keep_cpu.numel()}")

    # --- 4. Ordered output ---

    def test_nms_rotated_ordered_output(self):
        """Output sorted by score descending."""
        boxes = _make_random_boxes(200, seed=42)
        scores = _make_random_scores(200, seed=43)
        keep = ad_driving.nms_rotated(boxes.npu(), scores.npu(), 0.2)
        keep_cpu = keep.cpu()
        kept_scores = scores[keep_cpu]
        for i in range(len(kept_scores) - 1):
            self.assertTrue(kept_scores[i] >= kept_scores[i + 1],
                            f"Scores not descending at index {i}: "
                            f"{kept_scores[i]} < {kept_scores[i + 1]}")

    # --- 5. Angle sensitivity ---

    def test_nms_rotated_angle_sensitivity(self):
        """Same position/size, different angles: verify rotated IoU suppresses correctly."""
        num_per_ring = 8
        centers = [(10.0, 10.0), (50.0, 50.0), (90.0, 20.0)]
        boxes_list = []
        scores_list = []
        score_val = 0.99
        for cx, cy in centers:
            for i in range(num_per_ring):
                angle = i * (np.pi / num_per_ring)  # [0, pi)
                boxes_list.append([cx, cy, 4.0, 2.0, angle])
                scores_list.append(score_val)
                score_val -= 0.01

        boxes = torch.tensor(boxes_list, dtype=torch.float32)
        scores = torch.tensor(scores_list, dtype=torch.float32)

        self._assert_keep_match(boxes, scores, 0.2, label="angle_sensitivity")

    def test_nms_rotated_45deg_overlap(self):
        """Two boxes at 45 degrees should have different IoU than axis-aligned."""
        boxes = torch.tensor([
            [10.0, 10.0, 4.0, 2.0, 0.0],       # axis-aligned
            [10.0, 10.0, 4.0, 2.0, np.pi / 4],  # 45 degrees
            [10.0, 10.0, 4.0, 2.0, np.pi / 2],  # 90 degrees (same as 0 for square-ish)
        ], dtype=torch.float32)
        scores = torch.tensor([0.9, 0.8, 0.7], dtype=torch.float32)

        self._assert_keep_match(boxes, scores, 0.1, label="45deg_overlap")

    # --- 6. Mixed box sizes ---

    def test_nms_rotated_mixed_sizes(self):
        """Small and large boxes coexist."""
        torch.manual_seed(42)
        num_small, num_large = 50, 50
        # Small boxes scattered
        small_boxes = torch.zeros(num_small, 5, dtype=torch.float32)
        small_boxes[:, 0] = torch.rand(num_small) * 100
        small_boxes[:, 1] = torch.rand(num_small) * 100
        small_boxes[:, 2] = 0.5 + torch.rand(num_small) * 0.5   # w: 0.5~1.0
        small_boxes[:, 3] = 0.5 + torch.rand(num_small) * 0.5   # h: 0.5~1.0
        small_boxes[:, 4] = (torch.rand(num_small) - 0.5) * np.pi
        # Large boxes scattered
        large_boxes = torch.zeros(num_large, 5, dtype=torch.float32)
        large_boxes[:, 0] = torch.rand(num_large) * 100
        large_boxes[:, 1] = torch.rand(num_large) * 100
        large_boxes[:, 2] = 10.0 + torch.rand(num_large) * 20   # w: 10~30
        large_boxes[:, 3] = 5.0 + torch.rand(num_large) * 15    # h: 5~20
        large_boxes[:, 4] = (torch.rand(num_large) - 0.5) * np.pi

        boxes = torch.cat([small_boxes, large_boxes], dim=0)
        scores = torch.rand(100, dtype=torch.float32)

        self._assert_keep_match(boxes, scores, 0.3, label="mixed_sizes")

    # --- 7. Threshold boundary ---

    def test_nms_rotated_threshold_boundary(self):
        """IoU exactly at threshold: verify > (not >=) semantics."""
        # Two identical boxes: IoU = 1.0
        # threshold = 1.0 means 1.0 > 1.0 is False → both kept
        boxes = torch.tensor([
            [10.0, 10.0, 4.0, 2.0, 0.0],
            [10.0, 10.0, 4.0, 2.0, 0.0],
        ], dtype=torch.float32)
        scores = torch.tensor([0.9, 0.8], dtype=torch.float32)

        # threshold=1.0: IoU=1.0, 1.0 > 1.0 is False → both survive
        keep = ad_driving.nms_rotated(boxes.npu(), scores.npu(), 1.0)
        keep_cpu = keep.cpu()
        self.assertEqual(keep_cpu.numel(), 2,
                         f"threshold=1.0 with IoU=1.0 should keep both, got {keep_cpu.numel()}")

        # threshold=0.9999: IoU=1.0 > 0.9999 → suppress
        keep = ad_driving.nms_rotated(boxes.npu(), scores.npu(), 0.9999)
        keep_cpu = keep.cpu()
        self.assertEqual(keep_cpu.numel(), 1,
                         f"threshold=0.9999 with IoU=1.0 should suppress, got {keep_cpu.numel()}")

    # --- 8. Minimal input ---

    def test_nms_rotated_single_box(self):
        """Single box: should always be kept."""
        boxes = torch.tensor([[10.0, 10.0, 4.0, 2.0, 0.3]], dtype=torch.float32)
        scores = torch.tensor([0.9], dtype=torch.float32)

        keep = ad_driving.nms_rotated(boxes.npu(), scores.npu(), 0.2)
        keep_cpu = keep.cpu()
        self.assertEqual(keep_cpu.numel(), 1, f"Single box should be kept, got {keep_cpu.numel()}")
        self.assertEqual(keep_cpu[0].item(), 0)

    def test_nms_rotated_two_boxes_no_overlap(self):
        """Two non-overlapping boxes: both kept."""
        boxes = torch.tensor([
            [0.0, 0.0, 1.0, 1.0, 0.0],
            [100.0, 100.0, 1.0, 1.0, 0.0],
        ], dtype=torch.float32)
        scores = torch.tensor([0.9, 0.8], dtype=torch.float32)

        keep = ad_driving.nms_rotated(boxes.npu(), scores.npu(), 0.2)
        keep_cpu = keep.cpu()
        self.assertEqual(keep_cpu.numel(), 2, f"Both should be kept, got {keep_cpu.numel()}")

    def test_nms_rotated_two_boxes_full_overlap(self):
        """Two identical boxes: lower score suppressed."""
        boxes = torch.tensor([
            [10.0, 10.0, 4.0, 2.0, 0.0],
            [10.0, 10.0, 4.0, 2.0, 0.0],
        ], dtype=torch.float32)
        scores = torch.tensor([0.9, 0.8], dtype=torch.float32)

        keep = ad_driving.nms_rotated(boxes.npu(), scores.npu(), 0.2)
        keep_cpu = keep.cpu()
        self.assertEqual(keep_cpu.numel(), 1, f"Expected 1 keep, got {keep_cpu.numel()}")
        self.assertEqual(keep_cpu[0].item(), 0, "Top-scored box should be kept")


if __name__ == '__main__':
    run_tests()
