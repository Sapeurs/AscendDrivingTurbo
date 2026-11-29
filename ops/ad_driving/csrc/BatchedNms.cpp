// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

#include <cstdlib>

// [perf-opt] 排序链/keep 映射/输出契约还原从 python wrapper 下沉到 csrc（C++ dispatch，
// 消除 python 侧每次调用 ~20-24 个小算子的 dispatch 开销：Sort×4/Index×10/Cast×5/
// NonZero/Greater/Contiguous×5，op_statistic 实锚 Sort 433/Index 1955/Cast 2430 的
// 重要贡献源）。契约与原 python 版逐位等价：keep = 降序 score 的保留框原始索引。
// csrc↔host 分叉门控：N ∈ (0, N_VEC_MAX] 时构造批聚集布局（idx 升序、批内分数降序
// = kernel "输入已按 (idx asc, score desc) 排序"契约）；keep 映射链把布局行位映射回
// 原始索引并按分数降序输出。
constexpr int64_t N_VEC_MAX = 12000;

namespace {
// [precheck] 全局无抑制预检开关：**默认关闭**（优化专题实测：本 workload 100 份现场输入
// 0/100 命中，每次调用固定付出 ~0.4ms host 成本属纯开销；且历史实现把控制位借 scores[0]
// 走私进 kernel，存在「直调 aclnn/图直连时首分数>=0.5 即错输出全保留」的语义风险）。
// export AD_NMS_PRECHECK=1 显式启用；static 缓存首调结果，进程内切换需重启。
bool PrecheckEnabled()
{
    static const bool on = []() {
        const char *e = std::getenv("AD_NMS_PRECHECK");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

// 全局无 AABB 相交的保守充分判定（与输入行序无关，直接作用于原始 boxes）：
// 以全体最大边长 msz 为单元尺寸，每框至多触及 2x2 个单元，取四角 key = cx*2^20 + cy
// （int64 精确，避免 float 在该量级碰撞）；排序后比较「跨框重复数 == 自身重复数」。
// 充分非必要 ⇒ 误判方向只能是保守回退（flag=0 走完整 NMS），不影响正确性。
bool NoAabbOverlap(const at::Tensor &boxes, int64_t offset)
{
    at::Tensor wdt = (boxes.select(1, 2) - boxes.select(1, 0)).clamp_min(0);
    at::Tensor hgt = (boxes.select(1, 3) - boxes.select(1, 1)).clamp_min(0);
    at::Tensor msz = at::maximum(wdt.max(), hgt.max()) + static_cast<double>(offset) + 1.0e-3;
    at::Tensor cx1 = at::floor(boxes.select(1, 0) / msz).to(at::kLong);
    at::Tensor cx2 = at::floor(boxes.select(1, 2) / msz).to(at::kLong);
    at::Tensor cy1 = at::floor(boxes.select(1, 1) / msz).to(at::kLong);
    at::Tensor cy2 = at::floor(boxes.select(1, 3) / msz).to(at::kLong);
    const int64_t K2 = int64_t(1) << 20;
    at::Tensor kall = at::cat({cx1 * K2 + cy1, cx1 * K2 + cy2, cx2 * K2 + cy1, cx2 * K2 + cy2}, 0);
    at::Tensor ksort = std::get<0>(at::sort(kall, 0, false));
    at::Tensor alldup =
        at::eq(ksort.slice(0, 1, kall.numel()), ksort.slice(0, 0, kall.numel() - 1)).to(at::kInt).sum();
    at::Tensor nuniq = (1 + at::ne(cx1, cx2).to(at::kInt)) * (1 + at::ne(cy1, cy2).to(at::kInt));
    at::Tensor selfdup = (4 - nuniq).sum();
    return at::eq(alldup, selfdup).item<bool>();
}
} // namespace

std::tuple<at::Tensor, at::Tensor> batched_nms(const at::Tensor &boxes, const at::Tensor &scores,
                                               const at::Tensor &idxs, double iou_threshold, int64_t offset) {
    int64_t box_num = boxes.size(0);
    at::Tensor num_out = at::zeros(1, boxes.options().dtype(at::kLong));
    if (box_num == 0) {
        at::Tensor keep = at::zeros({0}, boxes.options().dtype(at::kLong));
        return std::make_tuple(keep, num_out); // 空输入：num_out 预置 0 即终态
    }
    // [mmcv 设计] 排序在算子内部完成（torchvision.ops.nms 同构：算子接受任意顺序输入，
    // score 降序 argsort -> index_select 重排 -> kernel -> keep 映射回输入空间索引）。
    // tie 时非稳定排序，与 mmcv/torchvision 内部 sort 同款语义（测试生成器保证 score
    // 无重复以规避）。
    at::Tensor order = at::argsort(scores, /*dim=*/0, /*descending=*/true);
    // [precheck] 命中即短路返回：全局无相交 ⇒ 无抑制 ⇒ 全保留。契约要求 keep 为
    // 「分数降序的原始索引」，即 order 本身（注意：不能返回 arange(N)——那仅在输入恰好
    // 已按分数降序时才成立；对照 kernel FastPathOut 输出的布局行位经 gOrder→order 逆
    // 映射后的等价结果也是 order）。省掉 3 次 index_select、gOrder argsort、scores
    // cat 链与 kernel 启动。
    if (PrecheckEnabled() && box_num <= N_VEC_MAX && NoAabbOverlap(boxes, offset)) {
        num_out.fill_(box_num);
        return std::make_tuple(order, num_out);
    }
    at::Tensor boxes_sort = boxes.index_select(0, order).contiguous();
    at::Tensor scores_sort = scores.index_select(0, order).contiguous();
    at::Tensor idxs_sort = idxs.index_select(0, order).to(at::kLong).contiguous();
    at::Tensor keep_k = at::full({box_num}, -1, boxes.options().dtype(at::kLong));
    at::Tensor keep;
    if (box_num <= N_VEC_MAX) {
        // 批聚集布局（kernel 契约 (idx asc, score desc)）：gOrder = 对 fp32(idxs_sort) 的
        // stable argsort（升序）——stable 保分数序 -> 批号升序、批内分数降序。布局行 r 的
        // 分数位 = gOrder[r]。
        at::Tensor gOrder = at::argsort(idxs_sort.to(at::kFloat), /*stable=*/true, /*dim=*/0,
                                        /*descending=*/false);
        at::Tensor boxes_g = boxes_sort.index_select(0, gOrder).contiguous();
        at::Tensor scores_g = scores_sort.index_select(0, gOrder).contiguous();
        at::Tensor idxs_g = idxs_sort.index_select(0, gOrder).contiguous();
        // [precheck-opt] 预检已前移到本函数入口（默认关闭、命中早返回）；scores[0] 控制位
        // 走私与 scores_ctrl 的 cat/slice/contiguous 链已删，scores 原样透传——kernel 不再
        // 读 scores（输入契约只依赖「布局序 = (idx asc, score desc)」，分数值不参与计算）。
        // [ops 适配] 本工程 aclnnBatchedNms 参数表无 scoreOrder 占位（7 参），实参序：
        // 输入张量 -> Attr -> 输出张量。
        EXEC_NPU_CMD(aclnnBatchedNms, boxes_g, scores_g, idxs_g, iou_threshold, offset,
                     keep_k, num_out);
        // keep 映射（稀疏-通用）：keep_k 为布局位（kernel 贪心写入 [0,M) 有效段，-1 哨兵）
        // masked_select 取精确 M，无 .item() 同步）-> gOrder 映到分数位 -> 升序排序
        // （分数位小 = 分数高，顺便归一输出序）-> order 映回原始索引。
        at::Tensor kp = keep_k.masked_select(keep_k.ge(0));
        at::Tensor kpos = gOrder.index_select(0, kp);
        // [revert-scatter] index_put_ scatter 在本 torch 版本语义异常（UT 三类契约失败：
        // 重复索引/越界/非降序），回退 self_driving 同款 sort 还原：kpos 值域 [0,N) < 2^24
        // 恒 fp32 精确且无重复 → fp32 sort 值序与 int64 逐位一致。
        at::Tensor kposAsc = std::get<0>(at::sort(kpos.to(at::kFloat), 0, false)).to(at::kLong);
        keep = order.index_select(0, kposAsc).contiguous();
    } else {
        // [V2 mode=4] group-sorted layout (same contract as VECTOR): kernel runs each idx
        // run through the vector pipeline per-core.
        at::Tensor gOrder = at::argsort(idxs_sort.to(at::kFloat), /*stable=*/true, /*dim=*/0,
                                        /*descending=*/false);
        at::Tensor boxes_g = boxes_sort.index_select(0, gOrder).contiguous();
        at::Tensor scores_g = scores_sort.index_select(0, gOrder).contiguous();
        at::Tensor idxs_g = idxs_sort.index_select(0, gOrder).to(at::kLong).contiguous();
        // [precheck-opt] 同 mode=2 分支：scores[0]=0 控制位走私已删，scores 原样透传。
        EXEC_NPU_CMD(aclnnBatchedNms, boxes_g, scores_g, idxs_g, iou_threshold,
                     offset, keep_k, num_out);
        at::Tensor kp = keep_k.masked_select(keep_k.ge(0));
        at::Tensor kpos = gOrder.index_select(0, kp);
        at::Tensor kposAsc = std::get<0>(at::sort(kpos.to(at::kFloat), 0, false)).to(at::kLong);
        keep = order.index_select(0, kposAsc).contiguous();
    }
    return std::make_tuple(keep, num_out);
}
