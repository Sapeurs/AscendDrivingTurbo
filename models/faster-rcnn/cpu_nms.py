import torch

def cpu_nms(dets, scores, thresh):
    """
    Pure PyTorch CPU NMS
    dets: Tensor[N, 4] (x1, y1, x2, y2)
    scores: Tensor[N]
    thresh: float
    """
    if dets.numel() == 0:
        return torch.empty(0, dtype=torch.long)

    x1 = dets[:, 0]
    y1 = dets[:, 1]
    x2 = dets[:, 2]
    y2 = dets[:, 3]

    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.sort(descending=True).indices

    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i.item())

        if order.numel() == 1:
            break

        xx1 = torch.max(x1[i], x1[order[1:]])
        yy1 = torch.max(y1[i], y1[order[1:]])
        xx2 = torch.min(x2[i], x2[order[1:]])
        yy2 = torch.min(y2[i], y2[order[1:]])

        w = torch.clamp(xx2 - xx1 + 1, min=0)
        h = torch.clamp(yy2 - yy1 + 1, min=0)
        inter = w * h

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = torch.where(ovr <= thresh)[0]
        order = order[inds + 1]

    return torch.tensor(keep, dtype=torch.long)