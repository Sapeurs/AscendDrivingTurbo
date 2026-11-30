// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

constexpr int32_t MAX_BOX_NUM = 15000;
constexpr int32_t DATA_ALIGN = 16;
constexpr int64_t FORMAT_FLAG_XYZWHDR = 3;
constexpr int64_t MODE_FLAG_IOU = 1;

// 优化版 nms_rotated：用向量化的 boxes_overlap_bev_v1 计算 N×N IoU 矩阵，
// 再阈值化成抑制 mask，最后用 gather_nms3d_mask 贪心提取 keep 下标。
// 替代标量 nms_rotated_dist 的 distance check，1220 框 ~25ms -> ~5ms。
std::tuple<at::Tensor, at::Tensor> nms_rotated(const at::Tensor &boxes, double threshold)
{
    int32_t boxNum = boxes.size(0);
    TORCH_CHECK(boxNum <= MAX_BOX_NUM, "Input box number must be less than or equal to 15000.");
    int32_t maskNum = ((boxNum - 1) / DATA_ALIGN + 1) * DATA_ALIGN;

    // 1) 扩展 (N,5)->(N,7): (x,y,w,h,angle) -> (x,y,z=0,w,h,d=0,angle)
    at::Tensor zeroCol = at::zeros({boxNum, 1}, boxes.options());
    at::Tensor boxes7 = at::cat(
        {boxes.narrow(1, 0, 1), boxes.narrow(1, 1, 1), zeroCol, boxes.narrow(1, 2, 1), boxes.narrow(1, 3, 1), zeroCol,
         boxes.narrow(1, 4, 1)},
        1);

    // 2) 向量化计算 N×N IoU 矩阵
    int64_t formatFlag = FORMAT_FLAG_XYZWHDR;
    int64_t modeFlag = MODE_FLAG_IOU;
    bool clockwise = true;
    bool aligned = false;
    double margin = 1e-5;
    at::Tensor iou = at::zeros({boxNum, boxNum}, boxes.options());
    EXEC_NPU_CMD(aclnnAdBoxesOverlapBevV1, boxes7, boxes7, formatFlag, clockwise, modeFlag, aligned, margin, iou);

    // 3) 生成抑制 mask（int16）：mask[i][j] = (i >= j) || (iou[i][j] <= threshold) ? 1 : 0
    at::Tensor idx = at::arange(boxNum, boxes.options());
    at::Tensor upper = idx.view({boxNum, 1}).lt(idx.view({1, boxNum}));
    at::Tensor suppress = at::logical_and(upper, iou.gt(threshold));
    at::Tensor maskI32 = at::ones({boxNum, maskNum}, boxes.options().dtype(at::kInt));
    maskI32.slice(1, 0, boxNum).masked_fill_(suppress, 0);
    at::Tensor mask = maskI32.to(at::kShort);

    // 4) 贪心 NMS 提取保留下标
    at::Tensor keep = at::zeros({boxNum}, mask.options());
    at::Tensor numOut = at::zeros(1, mask.options());
    EXEC_NPU_CMD(aclnnGatherNms3dMask, mask, keep, numOut);
    return std::tie(keep, numOut);
}
