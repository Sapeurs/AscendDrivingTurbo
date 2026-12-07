// Copyright (c) 2024-2025 Huawei Technologies Co., Ltd
// All rights reserved.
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

#include <torch/extension.h>

#include <mutex>
#include <string>

#include "csrc/functions.h"

// Declared here as well as in csrc/functions.h: the definition lives in
// LossByFeat.cpp, and this keeps pybind.cpp self-sufficient if an out-of-date
// copy of the shared header is picked up. Redundant declarations are legal.
int64_t npu_loss_by_feat_contract();

std::string g_opApiSoPath;
std::once_flag init_flag; // Flag for one-time initialization

void init_op_api_so_path(const std::string &path) {
    std::call_once(init_flag, [&]() { g_opApiSoPath = path; });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("_init_op_api_so_path", &init_op_api_so_path);

    // npu_dvr
    m.def("npu_dvr", &npu_dvr, "npu_dvr NPU version");
    // npu_dvr_render
    m.def("npu_dvr_render", &npu_dvr_render, "npu_dvr_render NPU version");
    m.def("npu_dvr_render_grad", &npu_dvr_render_grad, "npu_dvr_render_grad NPU version");
    // npu_bbox_overlaps
    m.def("npu_bbox_overlaps", &npu_bbox_overlaps, "bbox_overlaps NPU version");
    m.def("npu_bbox_overlaps_backward", &npu_bbox_overlaps_backward, "bbox_overlaps backward NPU version");
    m.def("npu_rotate", &npu_rotate);
    // npu_sparse_max
    m.def("npu_sparse_max", &npu_sparse_max);
    m.def("unique_voxel", &unique_voxel);
    // dynamic_scatter_zyx（(z, y, x) 体素坐标 DynamicScatter；fwd 返回 5 元组，bwd 原地写 grad_point_feats）
    m.def("dynamic_scatter_zyx", &dynamic_scatter_zyx);
    m.def("dynamic_scatter_zyx_grad", &dynamic_scatter_zyx_grad);
    m.def("point_to_voxel", [](const at::Tensor &coords, py::list, py::list, const std::string &order) {
        return point_to_voxel(coords, order);
    });
    m.def("voxel_to_point", [](const at::Tensor &voxels, py::list, py::list, const std::string &order) {
        return voxel_to_point(voxels, order);
    });
    // npu_sparse_conv3d
    m.def("npu_sparse_conv3d", &npu_sparse_conv3d);
    m.def("npu_bev_pool_v3", &npu_bev_pool_v3, "npu_bev_pool_v3 NPU version");
    m.def("npu_bev_pool_v3_backward", &npu_bev_pool_v3_backward, "npu_bev_pool_v3_backward NPU version");
    m.def("scatter_min", &scatter_min);
    m.def("scatter_min_backward", &scatter_min_backward);
    // gru
    m.def("gru_forward", &gru_forward);
    m.def("gru_backward", &gru_backward);
    m.def("npu_cloud_solve_inv", &npu_cloud_solve_inv, "npu_cloud_solve_inv NPU version");
    m.def("batch_norm_elemt_backward", &batch_norm_elemt_backward, "batch_norm_elemt_backward NPU version");
    m.def("sigmoid_focal_loss", &sigmoid_focal_loss, "sigmoid_focal_loss NPU version");
    m.def("sigmoid_focal_loss_backward", &sigmoid_focal_loss_backward, "sigmoid_focal_loss backward NPU version");
    m.def("solve_triangular", &solve_triangular, "solve_triangular NPU version");
    m.def("npu_sine_positional_encoding", &npu_sine_positional_encoding);
    // npu_pos2posemb2d（MV2D pos2posemb2d；num_pos_feats/temperature 默认值与参考实现一致）
    m.def("npu_pos2posemb2d", &npu_pos2posemb2d, "npu_pos2posemb2d NPU version",
        py::arg("pos"), py::arg("num_pos_feats") = 128, py::arg("temperature") = 20.0);
    m.def("npu_farthest_point_sampling", &npu_farthest_point_sampling, "npu_farthest_point_sampling NPU version");
    m.def("npu_kinectics", &npu_kinectics);
    // npu_knn_query: pad_start defaults to false for v1 backward compatibility (v2 padding = batch start index, queryandgroup D4)
    m.def("npu_knn_query", &npu_knn_query, "npu_knn_query NPU version", py::arg("xyz"), py::arg("new_xyz"),
        py::arg("offset"), py::arg("new_offset"), py::arg("nsample"), py::arg("pad_start") = false);
    // npu_knn_query_and_group（单 OpDef 融合 KNN+分组）
    m.def("npu_knn_query_and_group", &npu_knn_query_and_group, "npu_knn_query_and_group NPU version");
    // npu_query_and_group_forward（单 OpDef 融合 KNN+分组+相对坐标, queryandgroup 主路径; xyz_plane 双布局 H1）
    m.def("npu_query_and_group_forward", &npu_query_and_group_forward, "npu_query_and_group_forward NPU version");
    m.def("npu_collision_segment", &npu_collision_segment, "collision_segment NPU version");
    // npu_l2_distance
    m.def("npu_l2_distance", &npu_l2_distance);
    // npu_delta2bbox
    m.def("npu_delta2bbox", &npu_delta2bbox,
          py::arg("rois"), py::arg("deltas"),
          py::arg("means") = std::vector<double>{0, 0, 0, 0},
          py::arg("stds") = std::vector<double>{1, 1, 1, 1},
          py::arg("wh_ratio_clip") = 0.016,
          py::arg("max_h") = 0, py::arg("max_w") = 0,
          py::arg("clip_border") = true, py::arg("add_ctr_clamp") = false,
          py::arg("ctr_clamp") = 32.0);
    // npu_delta2bbox_backward（fwd/bwd 成对）
    // npu_bbox2delta
    m.def("npu_bbox2delta", &npu_bbox2delta,
          py::arg("proposals"), py::arg("gt"),
          py::arg("means") = std::vector<double>{0, 0, 0, 0},
          py::arg("stds") = std::vector<double>{1, 1, 1, 1});
    m.def("npu_delta2bbox_backward", &npu_delta2bbox_backward,
          py::arg("grad_output"), py::arg("rois"), py::arg("deltas"),
          py::arg("means") = std::vector<double>{0, 0, 0, 0},
          py::arg("stds") = std::vector<double>{1, 1, 1, 1},
          py::arg("wh_ratio_clip") = 0.016,
          py::arg("max_h") = 0, py::arg("max_w") = 0,
          py::arg("clip_border") = true, py::arg("add_ctr_clamp") = false,
          py::arg("ctr_clamp") = 32.0);
    // npu_grouping
    m.def("npu_grouping", &npu_grouping, "npu_grouping NPU version");
    // nms_rotated (optimized: vectorized boxes_overlap_bev_v1 + gather_nms3d_mask)
    m.def("nms_rotated", &nms_rotated);
    // nms_rotated_dist
    m.def("nms_rotated_dist", &nms_rotated_dist);
    m.def("batched_nms", &batched_nms);
    // npu_pad_replicate
    m.def("npu_pad_replicate", &npu_pad_replicate);
    m.def("npu_pad_replicate_backward", &npu_pad_replicate_backward);
    // npu_max_pool2d（max_pool2d 算子；NCHW fp32，padding=0）
    m.def("npu_max_pool2d", &npu_max_pool2d, "max_pool2d NPU version",
        py::arg("self"), py::arg("kernel_size_h"), py::arg("kernel_size_w"),
        py::arg("stride_h"), py::arg("stride_w"));
    // npu_in_group_inds
    m.def("npu_in_group_inds", &npu_in_group_inds, "in_group_inds NPU version");
    // npu_interpolation: D1 忠实形态——kernel 为纯 gather/scatter 载体, 权重三步在 torch 侧（TL-1）
    m.def("npu_interpolation_forward", &npu_interpolation_forward, "npu_interpolation_forward NPU version",
        py::arg("feat"), py::arg("idx"), py::arg("weight"));
    m.def("npu_interpolation_backward", &npu_interpolation_backward, "npu_interpolation_backward NPU version",
        py::arg("grad_out"), py::arg("idx"), py::arg("weight"), py::arg("m"));
    // npu_dot_prod_with_idx
    m.def("npu_dot_prod_with_idx", &npu_dot_prod_with_idx, "npu_dot_prod_with_idx NPU version");
	m.def("npu_dot_prod_with_idx_backward", &npu_dot_prod_with_idx_backward, "npu_dot_prod_with_idx_backward NPU version");

    m.def("gauss_focal_loss", &gauss_focal_loss);
    m.def("gauss_focal_loss_grad", &gauss_focal_loss_grad);
    // npu_scatter_add
    m.def("npu_scatter_add", &npu_scatter_add, "scatter_add NPU version");
    // fake_tensor_quant
    m.def("npu_fake_tensor_quant", &npu_fake_tensor_quant, "fake_tensor_quant NPU version");
    // npu_dot_prod_with_idx_v3（fwd+bwd 成对）
    m.def("npu_dot_prod_with_idx_v3", &npu_dot_prod_with_idx_v3, "npu_dot_prod_with_idx_v3 NPU version");
    m.def("npu_dot_prod_with_idx_v3_grad", &npu_dot_prod_with_idx_v3_grad, "npu_dot_prod_with_idx_v3_grad NPU version");
    // npu_attention_step2: 索引加权 value 散射聚合（fwd/bwd 成对；4 输入 1 输出 / backward 双梯度）
    m.def("npu_attention_step2", &npu_attention_step2, "npu_attention_step2 NPU version");
    m.def("npu_attention_step2_backward", &npu_attention_step2_backward, "npu_attention_step2_backward NPU version");
    // npu_attention_step1_v2: q·k 段定位点积注意力权重（fwd/bwd 成对；5 输入 1 输出 / backward 双梯度）
    m.def("npu_attention_step1_v2", &npu_attention_step1_v2, "npu_attention_step1_v2 NPU version");
    m.def("npu_attention_step1_v2_backward", &npu_attention_step1_v2_backward,
        "npu_attention_step1_v2_backward NPU version");
    // npu_attention_step2_with_rel_pos_value_v2: 段定位相对位置编码 value 聚合（fwd/bwd 成对；
    // 6 输入 1 标量 1 输出 / backward 三梯度，返回序 (grad_attn, grad_v, grad_table)）
    m.def("npu_attention_step2_with_rel_pos_value_v2", &npu_attention_step2_with_rel_pos_value_v2,
        "npu_attention_step2_with_rel_pos_value_v2 NPU version");
    m.def("npu_attention_step2_with_rel_pos_value_v2_backward", &npu_attention_step2_with_rel_pos_value_v2_backward,
        "npu_attention_step2_with_rel_pos_value_v2_backward NPU version");
    m.def("npu_fake_tensor_quant_inplace", &npu_fake_tensor_quant_inplace, "fake_tensor_quant_inplace NPU version");
    m.def("npu_fake_tensor_quant_with_axis", &npu_fake_tensor_quant_with_axis, "fake_tensor_quant_with_axis NPU version");
    // npu_roi_align_rotated_forward
    m.def("npu_roi_align_rotated_forward", &npu_roi_align_rotated_forward);
    // npu_roi_align_rotated_grad
    m.def("npu_roi_align_rotated_grad", &npu_roi_align_rotated_grad);

    // npu_batchnorm_addrelu
    m.def("npu_batchnorm_addrelu", &npu_batchnorm_addrelu, "npu_batchnorm_addrelu NPU version");

    // npu_batchnorm_relu
    m.def("npu_batchnorm_relu", &npu_batchnorm_relu, "npu_batchnorm_relu NPU version");

    // npu_diff_giou_rotation
    m.def("npu_diff_giou_rotation", &npu_diff_giou_rotation, "npu_diff_giou_rotation NPU version");

    // npu_get_valid_ratio: BEVFusion padding-mask valid ratio（(B,H,W) bool|fp32 -> (B,2) fp32）
    m.def("npu_get_valid_ratio", &npu_get_valid_ratio, "get_valid_ratio NPU version");

    // npu_loss_by_feat (v1, vector-only data plane)
    m.def("npu_loss_by_feat", &npu_loss_by_feat, "npu_loss_by_feat v1 NPU version");
    m.def("npu_loss_by_feat_contract", &npu_loss_by_feat_contract,
          "npu_loss_by_feat v1 input-contract version");

    // npu_relugrad_batchnormgrad
    m.def("npu_relugrad_batchnormgrad", &npu_relugrad_batchnormgrad, "npu_relugrad_batchnormgrad NPU version");

    // npu_steer_acc_integrate
    m.def("npu_steer_acc_integrate", &npu_steer_acc_integrate, "npu_steer_acc_integrate NPU version",
        py::arg("steer_acc"), py::arg("gt_ts"), py::arg("init_state"), py::arg("gt_loc") = py::none());

    // npu_max_freespace_cal
    m.def("npu_max_freespace_cal", &npu_max_freespace_cal, "npu_max_freespace_cal NPU version",
        py::arg("gt"), py::arg("classIds"), py::arg("classWeights"),
        py::arg("dilate_size"), py::arg("fill_mode") = 0);
}
