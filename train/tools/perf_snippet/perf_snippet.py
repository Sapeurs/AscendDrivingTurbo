import torch

# 1. matmul优化为mul
# 前提：matmul的第二个输入shape最后一维为1,例如：(3,3,1)
# 原理：当第二个输入最后一维为1，使用cube核利用率太低；使用vector核逐元素乘+规约求和更适合。
# 原始：
torch.matmul(t1, t2)
# 修改为：
torch.mul(t1, t2.reshape([:-2]+(shape[-1], shape[-2]))).sum(-1).unsqueeze(-1)

# 2. Nonezero优化
## 2.1 根据索引张量取值，改为torch.masked_select
# 原理：index算子会使用nonzero算子，nonzero算子对npu不友好
# 原来：
a = t[mask]
# 修改为：
a = torch.masked_select(p, mask)

## 2.2 根据索引张量赋值为0，转为点乘
# 原理：index算子会使用nonzero算子，nonzero算子对npu不友好
# 前提：mask是布尔型张量
# 原来：
t[mask] = 0
# 优化为：
t *= ~mask

## 2.3 根据索引求和，转为点乘求和
# 原来：
t[mask].sum()
# 修改为：
(mask.float() * t).sum()


# 3. 点到线的最短距离sharply库单点计算优化为整体并行计算
# 说明：points shape [m,2]， line_points shape[n,2] 
# 原来：
l_s = LineString(line_points)
dist = np.stack(
    [l_s.distance(Point(_)) for _ in points]
)
dist = points_to_segments_distance_maxtrix(points, g)
# 优化为：
import numpy as np
def points_to_segments_distance_maxtrix(points, line_points):
    points = np.asarray(points)
    start_pts = line_points[: -1]
    end_pts = line_points[1:]
    A = np.asarray(start_pts)
    B = np.asarray(end_pts)
    M = points.shape[0]
    N = A.shape[0]
    P = points[:, np.newaxis, :]
    A = A[np.newaxis, :, :]
    B = B[np.newaxis, :, :]
    AB = B - A
    AP = P - A
    ab2 = np.sum(AB * AB, axis=2)
    ap_ab = np.sum(AP * AB, axis=2)
    t = np.divide(ap_ab, ab2, out=np.zeros_like(ap_ab), where=ab2 != 0)
    t = np.clip(t, 0.0, 1.0)
    closest = A + t[..., np.newaxis] * AB
    dist = np.linalg.norm(P - closest, axis=2)
    dist = np.min(dist, axis=1)
    return dist
dist = points_to_segments_distance_maxtrix(points, line_points)

# 4.unique_dim优化算子替换
# 原来：
pc, inverse = torch.unique(pc_, dim=0, return_inverse=True)
# 优化为：
if pc_.numel() != 0:
    import mx_driving_cloud
    pc, inverse = mx_driving_cloud.unique_dim(pc_.int(), dim=0, return_inverse=True)
else:
    pc, inverse = torch.unique(pc_, dim=0, return_inverse=True)    


