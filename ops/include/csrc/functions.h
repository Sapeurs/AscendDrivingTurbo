// Copyright (c) 2026, Huawei Technologies.All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Empty functions.h - Add your operator function declarations here
#ifndef CSRC_FUNCTIONS_H_
#define CSRC_FUNCTIONS_H_
 
#include <ATen/ATen.h>

#include <vector>

std::tuple<at::Tensor, at::Tensor> npu_dvr(
    const at::Tensor &sigma, const at::Tensor &origin,
    const at::Tensor &points, const at::Tensor &tindex,
    const std::string &phase_name);
 
std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_dvr_render(
    const at::Tensor &sigma, const at::Tensor &origin,
    const at::Tensor &points, const at::Tensor &tindex);
 
at::Tensor npu_dvr_render_grad(
    const at::Tensor &sigma, const at::Tensor &path_buf,
    const at::Tensor &pred_dist, const at::Tensor &gt_dist,
    const std::string &loss_name);

at::Tensor npu_bbox_overlaps(
    const at::Tensor &boxes_a, const at::Tensor &boxes_b, int32_t mode_flag, bool aligned, double margin);

std::tuple<at::Tensor, at::Tensor> npu_bbox_overlaps_backward(
    const at::Tensor &boxes_a, const at::Tensor &boxes_b, const at::Tensor &grad_out,
    int32_t mode_flag, bool aligned, double margin);

std::tuple<at::Tensor, at::Tensor> npu_rotate(const at::Tensor &x, const at::Tensor &y, float angle);

std::tuple<int32_t, at::Tensor, at::Tensor, at::Tensor, at::Tensor> unique_voxel(const at::Tensor &voxels);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> dynamic_scatter_zyx(
    const at::Tensor &feats, const at::Tensor &coors, const char *reduce_type);
void dynamic_scatter_zyx_grad(at::Tensor &grad_point_feats, const at::Tensor &grad_voxel_feats,
    const at::Tensor &prefix_sum_point_per_voxel, const at::Tensor &argsort_coor, const at::Tensor &compare_mask,
    const char *reduce_type);
 
at::Tensor npu_sparse_max(const at::Tensor &features, const at::Tensor &unique_indices_offset,
    const at::Tensor &sorted_idx_to_former_indices, at::IntArrayRef kernel_size);
 
std::tuple<at::Tensor, at::Tensor> npu_sparse_conv3d(const at::Tensor &indices, at::IntArrayRef kernel_size,
    at::IntArrayRef stride, at::IntArrayRef padding, int out_channel, at::IntArrayRef outSpatialShape, int batch_size);

at::Tensor npu_bev_pool_v3(const c10::optional<at::Tensor>& depth, const at::Tensor& feat,
    const c10::optional<at::Tensor>& ranks_depth, const c10::optional<at::Tensor>& ranks_feat,
    const at::Tensor& ranks_bev, int64_t b, int64_t d, int64_t h, int64_t w);

std::tuple<at::Tensor, at::Tensor> scatter_min(
    const at::Tensor &src, const at::Tensor &index, c10::optional<at::Tensor> out);

at::Tensor scatter_min_backward(const at::Tensor &x, const at::Tensor &segment_ids, const at::Tensor &num_segments);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gru_forward(
        const at::Tensor &input, const at::Tensor &h0, const at::Tensor &ih_weight, 
        const at::Tensor &hh_weight, const at::Tensor &ih_bias, const at::Tensor &hh_bias
    );
 
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gru_backward(
        const at::Tensor &grad_output, const at::Tensor &grad_hn, 
        const at::Tensor &input, const at::Tensor &h0, const at::Tensor &ih_weight, 
        const at::Tensor &hh_weight, const at::Tensor &ih_bias, const at::Tensor &hh_bias,
        const at::Tensor &h_prev, const at::Tensor &z, const at::Tensor &r, const at::Tensor &n, const at::Tensor &n2
    );

at::Tensor npu_cloud_solve_inv(const at::Tensor& x);

void sigmoid_focal_loss(const at::Tensor &input, const at::Tensor &target, const at::Tensor &weight, const at::Tensor &output, double gamma, double alpha);
void sigmoid_focal_loss_backward(const at::Tensor &input, const at::Tensor &target, const at::Tensor &weight, const at::Tensor &grad_input, double gamma, double alpha);
at::Tensor batch_norm_elemt_backward(
    const at::Tensor& grad_out, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& invstd, const c10::optional<at::Tensor>& weight,
    const at::Tensor& sum_dy, const at::Tensor& sum_dy_xmu, const at::Tensor& count);

at::Tensor npu_farthest_point_sampling(const at::Tensor& xyz, const at::Tensor& offset, const at::Tensor& new_offset);

std::tuple<at::Tensor, at::Tensor> npu_knn_query(const at::Tensor& xyz, const at::Tensor& new_xyz,
    const at::Tensor& offset, const at::Tensor& new_offset, int64_t nsample, bool pad_start = false);
std::tuple<c10::optional<at::Tensor>, at::Tensor> npu_bev_pool_v3_backward(const at::Tensor& grad_out,
    const c10::optional<at::Tensor>& depth, const at::Tensor& feat, const c10::optional<at::Tensor>& ranks_depth,
    const c10::optional<at::Tensor>& ranks_feat, const at::Tensor& ranks_bev);

at::Tensor solve_triangular(const at::Tensor &A, const at::Tensor &B, bool upper, bool left, bool unitriangular);

at::Tensor npu_sine_positional_encoding(const at::Tensor& mask, int num_feats,
     double temperature, double scale, double offset, double eps, bool normalize);

// pos2posemb2d（MV2D MixedCrossAttention.pos2posemb2d 同构）：
// pos [..., 2] fp32（最后一维 x/y），输出 [..., 2*num_pos_feats] fp32，行内 = concat(emb_y, emb_x)
at::Tensor npu_pos2posemb2d(const at::Tensor& pos, int num_pos_feats, double temperature);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_kinectics(const at::Tensor& x,
    const at::Tensor& y, const at::Tensor& theta,
    const at::Tensor& v_r, const at::Tensor& a_steer,
    const at::Tensor& a_accl, const at::Tensor& dt,
    double eps, double l_whl, double spd_min, double spd_max);
    
at::Tensor npu_collision_segment(const at::Tensor &ego_traj, const at::Tensor &seg_pack, const at::Tensor &mask,
    double zero_compat_m, double default_value, bool latch_after_zero);
at::Tensor npu_l2_distance(const at::Tensor& x1, const at::Tensor& x2);

at::Tensor npu_delta2bbox(const at::Tensor &rois, const at::Tensor &deltas,
                         std::vector<double> means, std::vector<double> stds,
                         double wh_ratio_clip, int64_t max_h, int64_t max_w,
                         bool clip_border, bool add_ctr_clamp, double ctr_clamp);

std::tuple<at::Tensor, at::Tensor> npu_delta2bbox_backward(const at::Tensor &grad_output,
    const at::Tensor &rois, const at::Tensor &deltas, std::vector<double> means,
    std::vector<double> stds, double wh_ratio_clip, int64_t max_h, int64_t max_w,
    bool clip_border, bool add_ctr_clamp, double ctr_clamp);

at::Tensor npu_bbox2delta(const at::Tensor& proposals, const at::Tensor& gt,
                          std::vector<double> means, std::vector<double> stds);

at::Tensor npu_grouping(const at::Tensor &idx, const at::Tensor &feat, const c10::optional<at::Tensor> &xyz,
    const c10::optional<at::Tensor> &new_xyz, bool with_xyz);

std::tuple<at::Tensor, at::Tensor> nms_rotated(const at::Tensor &boxes, double threshold);

std::tuple<at::Tensor, at::Tensor> nms_rotated_dist(const at::Tensor &boxes, double threshold);

std::tuple<at::Tensor, at::Tensor> batched_nms(const at::Tensor &boxes, const at::Tensor &scores,
    const at::Tensor &idxs, double iou_threshold, int64_t offset = 0);

at::Tensor npu_pad_replicate(const at::Tensor &x, int64_t pad_h_l, int64_t pad_h_r,
    int64_t pad_w_l, int64_t pad_w_r);
    
at::Tensor npu_pad_replicate_backward(const at::Tensor &grad_y, int64_t N, int64_t C1,
    int64_t H, int64_t W, int64_t pad_h_l, int64_t pad_h_r,
    int64_t pad_w_l, int64_t pad_w_r);
	
at::Tensor npu_dot_prod_with_idx(const at::Tensor &q, const at::Tensor &index, const at::Tensor &table,
    const at::Tensor &rel_idx);
std::tuple<at::Tensor, at::Tensor> npu_dot_prod_with_idx_backward(const at::Tensor &grad_out, const at::Tensor &q,
    const at::Tensor &index, const at::Tensor &table, const at::Tensor &rel_idx);
// dot_prod_with_idx_v3（fwd+bwd 成对；n_max 为兼容透传 Attr）
at::Tensor npu_dot_prod_with_idx_v3(const at::Tensor &q, const at::Tensor &index_q_offsets, int64_t n_max,
    const at::Tensor &k, const at::Tensor &index_k, const at::Tensor &table_q, const at::Tensor &table_k,
    const at::Tensor &rel_idx);

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_dot_prod_with_idx_v3_grad(
    const at::Tensor &grad_out, const at::Tensor &q, const at::Tensor &index_q_offsets, int64_t n_max,
    const at::Tensor &k, const at::Tensor &index_k, const at::Tensor &table_q, const at::Tensor &table_k,
    const at::Tensor &rel_idx);
// attention_step2: 索引加权 value 散射聚合（参考实现同构；fwd/bwd 成对）
// 实参序约定见 ad_driving/csrc/AttentionStep2.cpp；标量尾参 int64
at::Tensor npu_attention_step2(const at::Tensor &attn, const at::Tensor &v, const at::Tensor &index0,
    const at::Tensor &index1, int64_t n_q, int64_t m, int64_t h, int64_t c);

std::tuple<at::Tensor, at::Tensor> npu_attention_step2_backward(const at::Tensor &grad_output,
    const at::Tensor &attn, const at::Tensor &v, const at::Tensor &index0, const at::Tensor &index1, int64_t n_q,
    int64_t m, int64_t h, int64_t c);
// attention_step1_v2: q·k 段定位点积注意力权重（参考实现同构；fwd/bwd 成对）
// 实参序约定见 ad_driving/csrc/AttentionStep1V2.cpp；n_max ≤1024 校验 + hdim∈{16,32} 报错路径
// 在桥接层抛显式异常（双道报错之首道）
at::Tensor npu_attention_step1_v2(const at::Tensor &q, const at::Tensor &k, const at::Tensor &index1,
    const at::Tensor &index0_offsets, int64_t n_max);

std::tuple<at::Tensor, at::Tensor> npu_attention_step1_v2_backward(const at::Tensor &grad_out,
    const at::Tensor &index1, const at::Tensor &index0_offsets, const at::Tensor &q, const at::Tensor &k,
    int64_t n_max);
// attention_step2_with_rel_pos_value_v2: 段定位相对位置编码 value 聚合（参考实现同构；fwd/bwd 成对）
// 实参序约定见 ad_driving/csrc/AttentionStep2V2.cpp；hdim∈{16,32} 报错路径在桥接层抛
// 显式异常（双道报错之首道）
at::Tensor npu_attention_step2_with_rel_pos_value_v2(const at::Tensor &attn, const at::Tensor &v,
    const at::Tensor &index0_offsets, const at::Tensor &index1, const at::Tensor &table, const at::Tensor &rel_idx,
    int64_t n_max);

std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_attention_step2_with_rel_pos_value_v2_backward(
    const at::Tensor &grad_output, const at::Tensor &attn, const at::Tensor &v, const at::Tensor &index0_offsets,
    const at::Tensor &index1, const at::Tensor &table, const at::Tensor &rel_idx, int64_t n_max);

at::Tensor npu_interpolation_forward(const at::Tensor &feat, const at::Tensor &idx, const at::Tensor &weight);
at::Tensor npu_interpolation_backward(const at::Tensor &grad_out, const at::Tensor &idx, const at::Tensor &weight,
    int64_t m);

at::Tensor npu_in_group_inds(const at::Tensor &group_inds, int N, int max_group_id);

at::Tensor gauss_focal_loss(const at::Tensor &pred, const at::Tensor &gaussian_target,
   double alpha, double gamma, double pos_weight, double neg_weight, double eps);

at::Tensor gauss_focal_loss_grad(const at::Tensor &pred, const at::Tensor &gaussian_target,
   const at::Tensor &grad_output, double alpha, double gamma, double pos_weight, double neg_weight, double eps);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> gru_forward(
        const at::Tensor &input, const at::Tensor &h0, const at::Tensor &ih_weight, 
        const at::Tensor &hh_weight, const at::Tensor &ih_bias, const at::Tensor &hh_bias
    );

at::Tensor npu_fake_tensor_quant(const at::Tensor& inputs, const at::Tensor& amax,
    int num_bits, bool is_unsigned, bool narrow_range);

at::Tensor npu_fake_tensor_quant_inplace(const at::Tensor& inputs, const at::Tensor& amax,
    int num_bits, bool is_unsigned, bool narrow_range);

at::Tensor npu_fake_tensor_quant_with_axis(const at::Tensor& inputs, const at::Tensor& amax,
    int axis, int num_bits, bool is_unsigned, bool narrow_range);

at::Tensor npu_scatter_add(at::Tensor& src, at::Tensor& indices, c10::optional<at::Tensor> out,
    c10::optional<int> dim, c10::optional<int> dim_size);
at::Tensor npu_interpolation_forward(const at::Tensor &feat, const at::Tensor &idx, const at::Tensor &weight);
// knn_query_and_group（单 OpDef 融合 KNN+分组; xyz/new_xyz 为 (3,n)/(3,m) 转置布局, python 侧 t().contiguous()）
std::tuple<at::Tensor, at::Tensor> npu_knn_query_and_group(const at::Tensor &feat, const at::Tensor &xyz,
    const at::Tensor &new_xyz, const at::Tensor &offset, const at::Tensor &new_offset, int64_t nsample, bool with_xyz);
// query_and_group（单 OpDef 融合 KNN+分组+相对坐标; v2 padding=批首 start; xyz_plane: true=(3,n) 分量平面, false=(n,3) 行主; H1 双布局）
std::tuple<at::Tensor, c10::optional<at::Tensor>> npu_query_and_group_forward(int64_t nsample,
    const at::Tensor &xyz, const at::Tensor &new_xyz, const at::Tensor &feat, const at::Tensor &offset,
    const at::Tensor &new_offset, bool with_xyz, bool return_idx, bool xyz_plane);
at::Tensor point_to_voxel(const at::Tensor &coords, const std::string &order);
at::Tensor voxel_to_point(const at::Tensor &voxels, const std::string &order);
// max_pool2d（NCHW fp32，padding=0，padding 语义由 python 侧前置处理）
at::Tensor npu_max_pool2d(const at::Tensor &self, int64_t kernel_size_h, int64_t kernel_size_w,
    int64_t stride_h, int64_t stride_w);

// npu_roi_align_rotated（正向输出 NHWC 布局，python 侧后处理转 NCHW）
void npu_roi_align_rotated_forward(const at::Tensor &input, const at::Tensor &rois_map, at::Tensor &output,
    double spatial_scale, int32_t sampling_ratio, int32_t pooled_height, int32_t pooled_width, bool aligned,
    bool clockwise);
at::Tensor npu_roi_align_rotated_grad(const at::Tensor &input, const at::Tensor &rois, const at::Tensor &grad_output,
    int32_t pooled_height, int32_t pooled_width, double spatial_scale, int32_t sampling_ratio, bool aligned,
    bool clockwise);

// BatchNorm(training) + Add + ReLU 融合算子：返回 (out, running_mean', running_var', save_mean, save_rstd)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_batchnorm_addrelu(const at::Tensor& x,
    const at::Tensor& gamma, const at::Tensor& beta, const at::Tensor& running_mean, const at::Tensor& running_var,
    const at::Tensor& identity, double epsilon, double momentum);

// BatchNorm(training/eval) + ReLU 融合算子：返回 (y, running_mean', running_var', save_mean, save_rstd)
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor> npu_batchnorm_relu(
    const at::Tensor& x, const at::Tensor& weight, const at::Tensor& bias, const at::Tensor& running_mean,
    const at::Tensor& running_var, double epsilon, double momentum, bool is_training);

// AdDrivingDiffGiouRotation：旋转框 GIoU 回归损失（mmcv diff_iou_rotated 链融合；仅前向-only，反向走 eager 双轨）
// pred [..,7] / target [..,7] FP32 -> giou [..]；attr: mode(0=3D/1=BEV) / eps(>0) / gt_swap_xy(0/1)
at::Tensor npu_diff_giou_rotation(const at::Tensor& pred, const at::Tensor& target, int64_t mode, double eps,
    int64_t gt_swap_xy);

// get_valid_ratio: BEVFusion padding-mask valid ratio
// mask (B,H,W) bool|float32（True/1.0 = padded）-> (B,2) float32 [valid_ratio_w, valid_ratio_h]
at::Tensor npu_get_valid_ratio(const at::Tensor &mask);

// loss_by_feat v1 (vector-only data plane): emits the SimOTA cost / iou
// matrices plus the dense all-GT argmin. Selection runs in the framework.
std::vector<at::Tensor> npu_loss_by_feat(
    const at::Tensor& cls, const at::Tensor& obj,
    const at::Tensor& dx, const at::Tensor& dy, const at::Tensor& dw, const at::Tensor& dh,
    const at::Tensor& px, const at::Tensor& py, const at::Tensor& sw, const at::Tensor& sh,
    const at::Tensor& gtConst, const at::Tensor& ignConst);

// Input-contract version of the pair above (see LossByFeat.cpp).
int64_t npu_loss_by_feat_contract();

// ReluGrad + BatchNormGradV3(training) 融合算子：返回 (dx, dweight, dbias)
std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_relugrad_batchnormgrad(const at::Tensor& grad_relu_out,
    const at::Tensor& relu_out, const at::Tensor& x, const at::Tensor& weight, const at::Tensor& running_mean,
    const at::Tensor& running_var, const at::Tensor& save_mean, const at::Tensor& save_rstd);

// AdDrivingSteerAccIntegrate: (steer, acc) 序列 -> 自行车运动学积分 -> waypoints（仅前向-only 融合）
// steer_acc [B, seg, 2] / gt_ts [B, N] / init_state [B, 4] / gt_loc(可选) [B, N, 2]
// -> pred_traj [B, N, 2], v_batch [B, N], ts_mask [B, N]
std::tuple<at::Tensor, at::Tensor, at::Tensor> npu_steer_acc_integrate(const at::Tensor& steer_acc,
    const at::Tensor& gt_ts, const at::Tensor& init_state, const c10::optional<at::Tensor>& gt_loc);

// AdDrivingMaxFreespaceCal: 最大可行驶区域权重（freespace 主域 CCL + 权重）
// gt [B, H, W] INT32 / classIds [8] INT32 / classWeights [9] FLOAT32
// -> gtOut [B, H, W] INT32, weights [B, H, W] FLOAT32；属性 dilate_size / fill_mode
std::tuple<at::Tensor, at::Tensor> npu_max_freespace_cal(const at::Tensor& gt,
    const at::Tensor& classIds, const at::Tensor& classWeights, int64_t dilateSize, int64_t fillMode);
#endif // CSRC_FUNCTIONS_H_
