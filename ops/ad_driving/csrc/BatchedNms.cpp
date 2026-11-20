// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

// csrc↔host 分叉门控共同契约：N ∈ (0, N_VEC_MAX] 时 csrc 构造批聚集布局、host 选
// VECTOR 路径（op_host/batched_nms.cpp N_VEC_MAX 同值 12000）。
// 排序链（torchvision.ops.nms 同构）：score 降序 argsort → idxs 升序 stable argsort
// 得批聚集布局（idx 升序、批内分数降序，= kernel "输入已按 (idx asc, score desc) 排序"
// 契约）；keep 映射链把布局行位映射回原始索引并按分数降序输出。
// 第 4 输入 scoreOrder（int32）为 aclnn 参数表占位（kernel 不消费）。
constexpr int64_t N_VEC_MAX = 12000;

std::tuple<at::Tensor, at::Tensor> batched_nms(const at::Tensor &boxes, const at::Tensor &scores,
                                               const at::Tensor &idxs, double iou_threshold, int64_t offset) {
    int64_t box_num = boxes.size(0);
    at::Tensor num_out = at::zeros(1, boxes.options().dtype(at::kLong));
    if (box_num == 0) {
        at::Tensor keep = at::zeros({0}, boxes.options().dtype(at::kLong));
        return std::make_tuple(keep, num_out); // 空输入：num_out 预置 0 即终态
    }
    // [mmcv 设计] 排序在算子内部完成（torchvision.ops.nms 同构：算子接受任意顺序输入，
    // score 降序 argsort -> index_select 重排 -> kernel（假定已按布局序）-> keep
    // 映射回输入空间索引）。tie 时非稳定排序，与 mmcv/torchvision 内部 sort 同款语义
    // （测试生成器保证 score 无重复以规避）。
    at::Tensor order = at::argsort(scores, /*dim=*/0, /*descending=*/true);
    at::Tensor boxes_sort = boxes.index_select(0, order).contiguous();
    at::Tensor scores_sort = scores.index_select(0, order).contiguous();
    at::Tensor idxs_sort = idxs.index_select(0, order).to(at::kLong).contiguous();
    at::Tensor keep_k = at::full({box_num}, -1, boxes.options().dtype(at::kLong));
    at::Tensor keep;
    if (box_num <= N_VEC_MAX) {
        // 批聚集布局（kernel 契约 (idx asc, score desc)）：gOrder = 对 fp32(idxs_sort) 的
        // stable argsort（升序）——stable 保分数序 ⇒ 批号升序、批内分数降序。布局行 r 的
        // 分数位 = gOrder[r]。
        at::Tensor gOrder = at::argsort(idxs_sort.to(at::kFloat), /*stable=*/true, /*dim=*/0,
                                        /*descending=*/false);
        at::Tensor boxes_g = boxes_sort.index_select(0, gOrder).contiguous();
        at::Tensor scores_g = scores_sort.index_select(0, gOrder).contiguous();
        at::Tensor idxs_g = idxs_sort.index_select(0, gOrder).contiguous();
        // scoreOrder = argsort(gOrder)（gInv，分数位 p -> 布局行）：kernel 不消费，
        // 传参占位（op 定义 REQUIRED）。gOrder 为 [0,N) 置换，N ≤ 12000 < 2^24 恒
        // fp32 精确且无 tie ⇒ fp32 argsort 与 int64 argsort 逐位一致。
        at::Tensor scoreOrder = at::argsort(gOrder.to(at::kFloat), /*dim=*/0,
                                            /*descending=*/false).to(at::kInt).contiguous();
        // 实参序：输入张量 -> Attr -> 输出张量（scoreOrder 第 4 输入）
        EXEC_NPU_CMD(aclnnBatchedNms, boxes_g, scores_g, idxs_g, scoreOrder, iou_threshold, offset,
                     keep_k, num_out);
        // keep 映射（稀疏/通用）：keep_k 为布局位（kernel 贪心写入 [0,M) 有效段，-1 哨兵
        // masked_select 取精确 M，无 .item() 同步）→ gOrder 映到分数位 → 升序排序
        // （分数位小 = 分数高，顺便归一输出序）→ order 映回原始索引。
        at::Tensor kp = keep_k.masked_select(keep_k.ge(0));
        at::Tensor kpos = gOrder.index_select(0, kp);
        // kpos 值域 [0,N) < 2^24 恒 fp32 精确且无重复（置换子集）⇒ fp32 sort 值序与
        // int64 逐位一致。
        at::Tensor kposAsc = std::get<0>(at::sort(kpos.to(at::kFloat), 0, false)).to(at::kLong);
        keep = order.index_select(0, kposAsc).contiguous();
    } else {
        // N > N_VEC_MAX：分数序布局（kernel SCALAR 契约零改动）；scoreOrder 该路径 kernel
        // 不读，传 (N,) int32 占位（op 定义 REQUIRED）-1 哨兵 + masked_select 无同步语义。
        at::Tensor scoreOrder = at::zeros({box_num}, boxes.options().dtype(at::kInt));
        EXEC_NPU_CMD(aclnnBatchedNms, boxes_sort, scores_sort, idxs_sort, scoreOrder, iou_threshold,
                     offset, keep_k, num_out);
        // 分数序布局下保序 masked 即分数降序
        keep = order.index_select(0, keep_k.masked_select(keep_k.ge(0))).contiguous();
    }
    return std::make_tuple(keep, num_out);
}
