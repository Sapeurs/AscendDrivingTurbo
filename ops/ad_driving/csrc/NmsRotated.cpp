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
// [circle-prefilter] 列空间排序：boxes_b（IoU kernel 的列侧）按网格 key 稳定排序后
// 喂 kernel——列 tile 内框空间聚集，kernel 的外接圆 tile 级早退跳过率 ~50% → ~90%
// （BEV 混合分布仿真：58%→93%；致密分布：17%→85%）。行（box1）保持分数序：
// IoU 值与顺序无关，但贪心 NMS 依赖行序=分数优先级（gather kernel 按行序贪心，
// 行序错会翻转 keep 集合——贪心 NMS 是顺序敏感的），故只排序列、不排序行。
// 阈值化在「行=分数位 × 列=空间位」的混合空间做（上三角判定 i < colOrder[j]，
// colOrder[j] = 空间位 j 的分数位），suppress 随后经 invCol 列逆映射回纯分数空间
// ——gather kernel 看到的 mask 与未排序版逐位一致，kernel 零改动；keep 输出 =
// 分数位，Python 侧 order[keep] 契约不变。排序总开销：argsort + 2 次 index_select
// + 1 次布尔矩阵列选 ≈ 0.3ms，远小于 kernel 省下的 ~3-4ms。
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

    // [circle-prefilter] 列空间排序（仅列侧，行保持分数序）：
    //   gridKey = floor(x/10)*1000 + floor(y/10)：10m 网格分桶，stable 保同格内
    //   分数序。floor 取整（非截断）：BEV 负坐标下 [-10,0) 与 [0,10) 分属不同格
    //   （截断会把正负两侧混进同一格，聚集度略降）；Long 排序对负 key 单调，
    //   floor(y/10) ∈ ±(BEV半径/10) ≈ ±10，远小于 x 的 1000 进位间隔，格间无
    //   碰撞（|y| < 5000m 均安全）。
    //   colOrder[s] = 空间位 s 的分数位（argsort indices）——[spatialPos]→[scorePos]
    //   invCol[k]  = 分数位 k 的空间位（colOrder 之逆）——[scorePos]→[spatialPos]
    //   index_fill 语义：invCol[colOrder[s]] = s（对每个空间位 s 填其自身）
    at::Tensor gridKey = at::div(boxes7.narrow(1, 0, 1), 10, "floor").to(at::kLong) * 1000 +
                         at::div(boxes7.narrow(1, 1, 1), 10, "floor").to(at::kLong);
    at::Tensor colOrder = std::get<1>(at::sort(gridKey.squeeze(1), /*stable=*/true, /*dim=*/0, /*descending=*/false));
    // 逆映射 invCol[colOrder[s]] = s：
    //   index_fill_ 的 NPU 实现要求 value 为 0 维张量（ERR01003）；
    //   scatter_ 的 NPU 实现要求 self/index/src 维度一致（EZ1001）——self 也须
    //   unsqueeze 成 (N,1)。三者同维后逐元素语义：invCol[colOrder[s]] = s。
    at::Tensor invCol = at::empty({boxNum, 1}, colOrder.options());
    invCol.scatter_(0, colOrder.unsqueeze(1),
                    at::arange(boxNum, colOrder.options()).unsqueeze(1));
    invCol = invCol.squeeze(1);
    at::Tensor boxes7Cols = boxes7.index_select(0, colOrder).contiguous();  // 列 = 空间序

    // 2) 向量化计算 N×N IoU 矩阵：行 = 分数序（boxes7），列 = 空间序（boxes7Cols）
    int64_t formatFlag = FORMAT_FLAG_XYZWHDR;
    int64_t modeFlag = MODE_FLAG_IOU;
    bool clockwise = true;
    bool aligned = false;
    double margin = 1e-5;
    at::Tensor iou = at::zeros({boxNum, boxNum}, boxes.options());
    EXEC_NPU_CMD(aclnnAdBoxesOverlapBevV1, boxes7, boxes7Cols, formatFlag, clockwise, modeFlag, aligned, margin, iou);

    // 3) 生成抑制 mask（int16）。[phase2-fuse] 链路合并：
    //    旧链 8 kernel（arange/lt-broadcast/gt/logical_and/index_select-bool/
    //    ones-int32/masked_fill/to-kShort）。
    //    新链 6 kernel：先列逆映射回分数空间（fp32 gather），再 triu 一刀
    //    切上三角（i<j 即高分行抑制低分列——分数空间里上三角是纯三角，
    //    混合空间的 i<colOrder[j] 判定不再需要），阈值比较直接得 suppress。
    //    mask 走 int32 中转（masked_fill_ 的 NPU 实现不支持 DT_INT16，
    //    aclnnInplaceMaskedFillScalar 的 dtype 白名单无 int16——原代码的
    //    int32→cast 链不是冗余而是 NPU 兼容性必需）。
    //    语义逐位等价：suppress[k1][k2] = (k1<k2) && iou_score[k1][k2] > thr。
    at::Tensor iouScore = iou.index_select(1, invCol);  // 列：空间位 → 分数位（fp32）
    at::Tensor suppress = at::triu(iouScore, /*diagonal=*/1).gt(threshold);
    at::Tensor maskI32 = at::ones({boxNum, maskNum}, boxes.options().dtype(at::kInt));
    maskI32.slice(1, 0, boxNum).masked_fill_(suppress, 0);
    at::Tensor mask = maskI32.to(at::kShort);

    // 4) 贪心 NMS 提取保留下标（mask 纯分数空间，行序 = 分数优先级，逐位等价）
    at::Tensor keep = at::zeros({boxNum}, mask.options());
    at::Tensor numOut = at::zeros(1, mask.options());
    EXEC_NPU_CMD(aclnnGatherNms3dMask, mask, keep, numOut);
    return std::tie(keep, numOut);
}

