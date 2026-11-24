/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
 *
 * pybind 桥接：npu_delta2bbox。
 * 与 mmdet delta_xywh_bbox_coder.delta2bbox 对齐：
 *   rois [N,4] float32，deltas [N, C*4] float32 -> output [N, C*4] float32。
 */
#include <vector>
#include "csrc/OpApiCommon.h"
#include "csrc/functions.h"

at::Tensor npu_delta2bbox(const at::Tensor& rois, const at::Tensor& deltas,
                          std::vector<double> means, std::vector<double> stds,
                          double wh_ratio_clip, int64_t max_h, int64_t max_w,
                          bool clip_border, bool add_ctr_clamp, double ctr_clamp)
{
    TORCH_CHECK(rois.dim() == 2 && rois.size(1) == 4, "rois must be [N,4]");
    TORCH_CHECK(deltas.dim() == 2 && deltas.size(1) % 4 == 0,
                "deltas must be [N, 4*num_classes]");
    TORCH_CHECK(rois.size(0) == deltas.size(0), "rois/deltas row mismatch");

    const int64_t N = deltas.size(0);
    const int64_t cols = deltas.size(1); // C*4

    // [边界对齐] mmdet golden 在 N==0 时原样返回 deltas；直接走 kernel 会在
    // tiling 的 n<=0 检查处 GRAPH_FAILED，提前返回对齐语义。
    if (N == 0) {
        return deltas;
    }

    // kernel 契约：rois[N,4] 行主序直通（上游 Faster R-CNN 天然行主序连续，免 InplaceCopy_Transpose；
    // kernel 侧 MTE2 交织载入 + GatherMask mod-4 位图解交织，见 delta2bbox.cpp）。
    // deltas 判型（kernel/tiling 同规则，三处互斥完备）：
    //   cols∈{4,8,16,32}（C∈{1,2,4,8}）且 N!=cols → 行主序直通免 transpose
    //   （OD-120 GatherMask 每调用 keep 须 8 倍数：S∈{4,8} 单段相位提取 keep∈{16,8}，
    //    S∈{16,32} 两段级联列组提取 keep∈{16,8}；S=64 无合法方案不入白名单）；
    //   其余（cols 为 12/20/64... 或 N==cols 方阵——[N,N] 双解释 kernel 无法区分）
    //   → transpose 成 [cols,N] 通道主序老路径。
    // output[cols, align8(N)]。
    // [精度 fix] 输出行距按 8 元素（32B）对齐预留：kernel store 走对齐 MTE3 事务，
    // 尾核会把 [N, align8(N)) 预留列一并写出（值未定义），此处 slice 丢弃。
    const int64_t nPad = (N + 7) / 8 * 8;
    const bool deltasRowMajor = (N != cols) &&
        (cols == 4 || cols == 8 || cols == 16 || cols == 32);
    at::Tensor deltas_cm = deltasRowMajor ? deltas : deltas.transpose(0, 1).contiguous();
    at::Tensor out_cm = at::empty({cols, nPad}, deltas.options());

    // AddParamToBuf 需要非 const 左值，全部显式建局部变量。
    // [ABI fix] aclnn 生成 API 的 Float 属性形参是 double（BboxOverlaps/BatchedNms 先例），
    // 传 float 会因寄存器 ABI 错位（float 占低 32 位、double 读满 64 位）读到脏数据。
    // [契约兜底] kernel 直读 GM 按行主序线性寻址，.contiguous() 在上游已连续时是
    // 零开销直通（TensorImpl 原样返回，不派发 op），非连续 view 时才物化拷贝。
    at::Tensor rois_l = rois.contiguous();
    at::Tensor deltas_l = deltas_cm.contiguous();
    at::Tensor output_l = out_cm;
    double m0 = means[0], m1 = means[1], m2 = means[2], m3 = means[3];
    double s0 = stds[0], s1 = stds[1], s2 = stds[2], s3 = stds[3];
    double wh = wh_ratio_clip;
    int64_t mh = max_h;
    int64_t mw = max_w;
    bool cb = clip_border;
    bool acc = add_ctr_clamp;
    double cc = ctr_clamp;

    // [ops 适配] 实参序 = 输入张量 -> Attr 标量 -> 输出张量（≠ OpDef 声明序 Input→Output→Attr；
    // EXEC_NPU_CMD dlsym 直调错位无编译期报错，先例 DotProdWithIdxV3/BatchedNms）。
    // [coredump fix] 旧调用把 output_l 插在属性前：aarch64 PCS 整型/指针与浮点分属独立
    // 寄存器组，浮点属性偶然对齐，但整型槽位整体错一位 -> output 形参落到 add_ctr_clamp
    // (bool) 实参上：false -> nullptr -> plog "Check out != nullptr failed"(161001)；
    // true -> 0x1 野指针 -> host coredump。
    EXEC_NPU_CMD(aclnnAdDrivingDelta2bbox, rois_l, deltas_l,
                 m0, m1, m2, m3, s0, s1, s2, s3,
                 wh, mh, mw, cb, acc, cc, output_l);
    return out_cm.narrow(1, 0, N).transpose(0, 1).contiguous(); // [cols,nPad] -> 去预留列 -> [N, cols]
}

// =============================================================================
// 反向：npu_delta2bbox_backward。
// 语义 = torch.autograd 对纯 torch 版 delta2bbox 求导（denorm 仿射 + clamp/clip
// straight-through 掩码一致）。输入/输出均为外部行主序 [N,4] / [N,C*4]：
//   grad_output [N, C*4]  → grad_deltas [N, C*4]、grad_rois [N,4]
// kernel 契约（同前向）：rois 恒行主序 [N,4] 直读；deltas/grad_out 白名单
// （cols∈{4,8,16,32} 且 N!=cols）行主序直通免 transpose，其余（cols=64、方阵
// N==cols——[N,N] 双解释 kernel 无法区分）归一 transpose 通道主序老路径。
// 输出侧恒通道主序（AscendC 无 scatter 交织写原语，MTE3 子-32B blockLen 实证不
// 生效），桥接层 narrow+transpose 转回行主序——微秒级开销不可避免。
// =============================================================================
std::tuple<at::Tensor, at::Tensor> npu_delta2bbox_backward(const at::Tensor &grad_output,
                                                           const at::Tensor &rois,
                                                           const at::Tensor &deltas,
                                                           std::vector<double> means,
                                                           std::vector<double> stds,
                                                           double wh_ratio_clip, int64_t max_h,
                                                           int64_t max_w, bool clip_border,
                                                           bool add_ctr_clamp, double ctr_clamp)
{
    TORCH_CHECK(rois.dim() == 2 && rois.size(1) == 4, "rois must be [N,4]");
    TORCH_CHECK(deltas.dim() == 2 && deltas.size(1) % 4 == 0,
                "deltas must be [N, 4*num_classes]");
    TORCH_CHECK(grad_output.dim() == 2 && grad_output.size(1) % 4 == 0,
                "grad_output must be [N, 4*num_classes]");
    TORCH_CHECK(rois.size(0) == deltas.size(0) && deltas.size(0) == grad_output.size(0),
                "rois/deltas/grad_output row mismatch");

    const int64_t N = deltas.size(0);
    const int64_t cols = deltas.size(1); // C*4

    // [边界对齐] N==0 时前向原样返回 deltas，其梯度为形状一致的零张量。
    if (N == 0) {
        return std::make_tuple(at::zeros_like(deltas), at::zeros_like(rois));
    }

    const int64_t nPad = (N + 7) / 8 * 8;
    // [契约对齐前向] rois 恒行主序 [N,4] 直通（autograd 链路天然连续；已连续时
    // .contiguous() 原样返回零开销），kernel LoadRows4 交织整载 + GatherMask mod-4 分离。
    at::Tensor rois_l = rois.contiguous();
    // deltas/grad_out 判型（kernel/host 同规则，三处互斥完备）：
    //   cols∈{4,8,16,32}（C∈{1,2,4,8}）且 N!=cols → 行主序直通免 transpose
    //   （OD-120 GatherMask 每调用 keep 须 8 倍数，同前向白名单）；
    //   其余 → transpose 归一 [cols,N] 通道主序老路径。
    const bool rowMajor = (N != cols) &&
        (cols == 4 || cols == 8 || cols == 16 || cols == 32);
    at::Tensor deltas_l = rowMajor ? deltas.contiguous()
                                   : deltas.transpose(0, 1).contiguous();
    at::Tensor grad_out_l = rowMajor ? grad_output.contiguous()
                                     : grad_output.transpose(0, 1).contiguous();
    at::Tensor grad_deltas_cm = at::empty({cols, nPad}, deltas.options());
    at::Tensor grad_rois_cm = at::empty({4, nPad}, deltas.options());

    at::Tensor grad_deltas_l = grad_deltas_cm;
    at::Tensor grad_rois_l = grad_rois_cm;
    double m0 = means[0], m1 = means[1], m2 = means[2], m3 = means[3];
    double s0 = stds[0], s1 = stds[1], s2 = stds[2], s3 = stds[3];
    double wh = wh_ratio_clip;
    int64_t mh = max_h;
    int64_t mw = max_w;
    bool cb = clip_border;
    bool acc = add_ctr_clamp;
    double cc = ctr_clamp;

    // [ops 适配] 实参序 = 输入张量 -> Attr 标量 -> 输出张量（多输出先例 DotProdWithIdxV3Grad）
    EXEC_NPU_CMD(aclnnAdDrivingDelta2bboxGrad, grad_out_l, rois_l, deltas_l,
                 m0, m1, m2, m3, s0, s1, s2, s3,
                 wh, mh, mw, cb, acc, cc, grad_deltas_l, grad_rois_l);

    at::Tensor grad_deltas =
        grad_deltas_cm.narrow(1, 0, N).transpose(0, 1).contiguous(); // [cols,nPad] -> [N,cols]
    at::Tensor grad_rois = grad_rois_cm.narrow(1, 0, N).transpose(0, 1).contiguous(); // [4,nPad] -> [N,4]
    return std::make_tuple(grad_deltas, grad_rois);
}
