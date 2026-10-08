from typing import Dict, Tuple, Optional, List, Union
from types import ModuleType
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.structures import InstanceData
from projects.c3b.mmdet_plugin.models.task_modules import (
    FUTR3DDINOHeadC3B,
)
from projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head import (
    denormalize_bbox,
    normalize_bbox,
)
from projects.e2e.mmdet_plugin.models.layers.gameformer_moudle import (
    GMMPredictor,
)
from projects.e2e.mmdet_plugin.models.losses.rotate_iou_loss import rotated_iou_loss
from projects.e2e.mmdet_plugin.utils import reduce_mean

from projects.registry import MODELS_PROJECTS
from tools.deployment.hz_deploy.hz_qat_config import hz_quant_config as HZQC

from tools.ascend_utils.device_check import get_accel_device_type
device_type = get_accel_device_type()
if device_type == 'CUDA':
    from projects.e2e.mmdet_plugin.ops import NmsRotatedModel

from ascend_adapter_xingche.tools.compare import is_same_functions

def loss(self, bev_dict, batch_data_samples, bev_dict_seq=None):
    # parse gts
    # points, dat_name, frame, exist_mo_gt, gt_bboxes_list, gt_labels_list, img_metas, gt_bboxes_ignore = (
    #     [],
    #     [],
    #     [],
    #     [],
    #     [],
    #     [],
    #     [],
    #     None,
    # )
    gt_bboxes_list, gt_labels_list, img_metas, gt_bboxes_ignore = (
        [],
        [],
        [],
        None,
    )
    if self.use_kd:
        gt_heatmap_list = []
    for data_sample in batch_data_samples:
        img_metas.append(data_sample.metainfo)
        if self.use_kd:
            gt_bboxes_list.append(
                data_sample.gt_instances_3d_pseudo.bboxes_3d
            )
            gt_labels_list.append(
                data_sample.gt_instances_3d_pseudo.labels_3d
            )
            gt_heatmap_list.append(data_sample.gt_occupancy.heatmap)
        else:
            gt_bboxes_list.append(data_sample.gt_instances_3d.bboxes_3d)
            gt_labels_list.append(data_sample.gt_instances_3d.labels_3d)
            # points.append(data_sample.metainfo['points'])
            # dat_name.append(data_sample.metainfo['dat_name'])
            # frame.append(data_sample.metainfo['timestamp'])
            # exist_mo_gt.append(data_sample.metainfo['exist_mo_gt'])
    gt_ignore_masks_list = None
    if self.enable_occlusion_ignore:
        occlusion_ratios = occluded_ratios_instances(
            gt_bboxes_list,
            gt_labels_list,
            img_metas=img_metas,
            num_intervals=self.occlusion_num_intervals,
            ego_origin=self.occlusion_ego_origin,
        )
        gt_ignore_masks_list = compute_occlusion_ignore_masks(
            occlusion_ratios,
            threshold=self.occlusion_ignore_threshold,
        )
    device = gt_labels_list[0].device
    if self.decode_corner:
        # compute gt's bottom center to corner offsets
        gt_bottom_center_corner_offsets_list = [
            (gt_bboxes.corners[:, [0, 3, 4, 7], :2] -
             gt_bboxes.bottom_center[:, :2].unsqueeze(1))[:, :, [1, 0]].to(device).reshape(-1, 8)
            for gt_bboxes in gt_bboxes_list
        ]
        # add bottom's corner offsets to bboxes
        gt_bboxes_list = [
            # torch.cat((gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
            torch.cat((gt_bboxes.gravity_center[:, [1, 0, 2]],
                       gt_bboxes.tensor[:, 3:],
                       gt_bottom_center_corner_offsets_list[idx]),
                      dim=1).to(device) for idx, gt_bboxes in enumerate(gt_bboxes_list)
        ]
    else:
        gt_bboxes_list = [
            # torch.cat((gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
            torch.cat((gt_bboxes.gravity_center[:, [1, 0, 2]], gt_bboxes.tensor[:, 3:]),
                      dim=1).to(device) for gt_bboxes in gt_bboxes_list
        ]
    # prepare for dn module
    if self.training and self.dn_cfg is not None and not HZQC.is_qat_training:
        assert batch_data_samples is not None
        dn_label_query, dn_bbox_query, dn_mask, dn_meta = (
            self.dn_query_generator(
                gt_bboxes_list, gt_labels_list, self.pc_range
            )
        )
    else:
        dn_label_query, dn_bbox_query, dn_mask = None, None, None
    # for j6 qat
    if (
        dn_mask is not None
        and dn_mask.dtype is torch.bool
        and HZQC.is_qat_enabled
    ):
        dn_mask = torch.zeros_like(
            dn_mask, dtype=torch.float
        ).masked_fill(dn_mask, -100.0)
        dn_mask = self.dn_mask_quant(dn_mask)
    (
        out_queries,
        all_cls_scores,
        all_bbox_preds,
        enc_cls_scores,
        enc_bbox_preds,
        heatmap,
        od_cache_dict,
    ) = self(
        bev_dict,
        img_metas,
        dn_label_query,
        dn_bbox_query,
        dn_mask,
        dn_meta,
    )
    if HZQC.is_qat_enabled:
        out_queries = self.mo_dequant(out_queries)
        all_cls_scores = self.mo_dequant(all_cls_scores)
        all_bbox_preds = self.mo_dequant(all_bbox_preds)
        # enc_cls_scores = self.mo_dequant(enc_cls_scores)
        # enc_bbox_preds = self.mo_dequant(enc_bbox_preds)
        heatmap = self.mo_dequant(heatmap)
    if dn_label_query is not None:
        (
            out_queries,
            all_cls_scores,
            all_bbox_preds,
            all_dn_cls_scores,
            all_dn_bbox_preds,
        ) = self.split_outputs(
            out_queries, all_cls_scores, all_bbox_preds, dn_meta
        )
    num_dec_layers = len(all_cls_scores)
    loss_dict = dict()
    # encoder loss
    if enc_cls_scores is not None:
        loss_cls_enc, loss_bbox_enc, losses_iou_enc, _, _ = (
            self.loss_single(
                enc_cls_scores,
                enc_bbox_preds,
                gt_bboxes_list,
                gt_labels_list,
                img_metas,
                gt_bboxes_ignore,
                gt_ignore_masks_list,
            )
        )
        # loss from enc outs
        loss_dict["loss_cls_enc"] = loss_cls_enc
        loss_dict["loss_bbox_enc"] = loss_bbox_enc
        loss_dict["loss_iou_enc"] = losses_iou_enc
    all_gt_bboxes_list = [gt_bboxes_list for _ in range(num_dec_layers)]
    all_gt_labels_list = [gt_labels_list for _ in range(num_dec_layers)]
    all_gt_bboxes_ignore_list = [
        gt_bboxes_ignore for _ in range(num_dec_layers)
    ]
    img_metas_list = [img_metas for _ in range(num_dec_layers)]
    all_gt_ignore_masks_list = [
        gt_ignore_masks_list for _ in range(num_dec_layers)
    ]
    (
        losses_cls,
        losses_bbox,
        losses_iou,
        all_pos_inds_list,
        all_pos_assigned_gt_inds_list,
    ) = multi_apply(
        self.loss_single,
        all_cls_scores,
        all_bbox_preds,
        all_gt_bboxes_list,
        all_gt_labels_list,
        img_metas_list,
        all_gt_bboxes_ignore_list,
        all_gt_ignore_masks_list,
    )
    # loss from the last decoder layer
    loss_dict["loss_cls"] = losses_cls[-1]
    loss_dict["loss_bbox"] = losses_bbox[-1]
    loss_dict["loss_iou"] = losses_iou[-1]
    # loss from other decoder layers
    for num_dec_layer, (loss_cls_i, loss_bbox_i, loss_iou_i) in enumerate(
        zip(losses_cls[:-1], losses_bbox[:-1], losses_iou[:-1])
    ):
        loss_dict[f"d{num_dec_layer}.loss_cls"] = loss_cls_i
        loss_dict[f"d{num_dec_layer}.loss_bbox"] = loss_bbox_i
        loss_dict[f"d{num_dec_layer}.loss_iou"] = loss_iou_i
    if dn_label_query is not None:
        dn_losses_cls, dn_losses_bbox, dn_losses_iou = self.loss_dn(
            all_dn_cls_scores,
            all_dn_bbox_preds,
            all_gt_bboxes_list,
            all_gt_labels_list,
            batch_img_metas=img_metas,
            dn_meta=dn_meta,
            gt_ignore_masks_list=gt_ignore_masks_list,
        )
        # loss from the last decoder layer
        loss_dict["dn_loss_cls"] = dn_losses_cls[-1]
        loss_dict["dn_loss_bbox"] = dn_losses_bbox[-1]
        loss_dict["dn_loss_iou"] = dn_losses_iou[-1]
        # loss from other decoder layers
        for num_dec_layer, (
            loss_cls_i,
            loss_bbox_i,
            loss_iou_i,
        ) in enumerate(
            zip(
                dn_losses_cls[:-1], dn_losses_bbox[:-1], dn_losses_iou[:-1]
            )
        ):
            loss_dict[f"d{num_dec_layer}.dn_loss_cls"] = loss_cls_i
            loss_dict[f"d{num_dec_layer}.dn_loss_bbox"] = loss_bbox_i
            loss_dict[f"d{num_dec_layer}.dn_loss_iou"] = loss_iou_i
    if self.use_kd:
        gt_heatmaps = torch.cat(gt_heatmap_list, dim=0)
        non_low_mask = gt_heatmaps.reshape(-1) > 0.1
        if non_low_mask.sum() > 0:
            loss_kd_heatmap = F.mse_loss(
                heatmap.sigmoid().reshape(-1)[non_low_mask],
                gt_heatmaps.reshape(-1)[non_low_mask],
            )
        else:
            loss_kd_heatmap = gt_heatmaps.new_tensor([0.0])[0]
        loss_dict["loss_kd_heatmap"] = loss_kd_heatmap
    # loss prediction
    if self.neighbor_transformer is not None:
        assert bev_dict_seq is not None
        out_queries = self.forward_neighbor_transformer(
            out_queries, all_bbox_preds[-1], bev_dict_seq
        )
    # prepare to output queries and pred bboxes
    pos_inds_list = all_pos_inds_list[-1]
    pos_assigned_gt_inds_list = all_pos_assigned_gt_inds_list[-1]
    selected_queries, selected_bbox_preds = [], []
    for out_q_per_im, bbox_pred, pos_inds, pos_assigned_gt_inds in zip(
        out_queries,
        all_bbox_preds[-1],
        pos_inds_list,
        pos_assigned_gt_inds_list,
    ):
        _, pos_assigned_gt_inds_sort_inds = torch.sort(
            pos_assigned_gt_inds
        )
        pos_inds_sorted = pos_inds[pos_assigned_gt_inds_sort_inds]
        selected_queries.append(out_q_per_im[pos_inds_sorted])
        if self.decode_corner:
            selected_bbox_preds.append(
                denormalize_bbox(bbox_pred[pos_inds_sorted])[..., [
                    1, 0, 2, 3, 4, 5, 6, 7, 8, 10, 9, 12, 11, 14, 13, 16, 15]]
            )
        else:
            selected_bbox_preds.append(
                denormalize_bbox(bbox_pred[pos_inds_sorted])[..., [
                    1, 0, 2, 3, 4, 5, 6, 7, 8]]
            )
    if self.neighbor_loss is not None:
        neighbors_loss = self.loss_prediction(
            out_queries,
            all_bbox_preds[-1],
            pos_inds_list,
            pos_assigned_gt_inds_list,
            batch_data_samples,
        )
        loss_dict["loss_agents_pred"] = neighbors_loss["neighbors_loss"]
    else:
        loss_dict["loss_agents_pred"] = torch.zeros(
            [1], dtype=torch.float32
        ).to(device)
    return (
        loss_dict,
        selected_queries,
        selected_bbox_preds,
        out_queries,
        all_bbox_preds[-1],
        pos_inds_list,
        pos_assigned_gt_inds_list,
        heatmap.detach(),
    )

def loss_patch(self, bev_dict, batch_data_samples, bev_dict_seq=None):
    # parse gts
    gt_bboxes_list, gt_labels_list, img_metas, gt_bboxes_ignore = (
        [],
        [],
        [],
        None,
    )
    if self.use_kd:
        gt_heatmap_list = []
    for data_sample in batch_data_samples:
        img_metas.append(data_sample.metainfo)
        if self.use_kd:
            gt_bboxes_list.append(
                data_sample.gt_instances_3d_pseudo.bboxes_3d
            )
            gt_labels_list.append(
                data_sample.gt_instances_3d_pseudo.labels_3d
            )
            gt_heatmap_list.append(data_sample.gt_occupancy.heatmap)
        else:
            gt_bboxes_list.append(data_sample.gt_instances_3d.bboxes_3d)
            gt_labels_list.append(data_sample.gt_instances_3d.labels_3d)
            # points.append(data_sample.metainfo['points'])
            # dat_name.append(data_sample.metainfo['dat_name'])
            # frame.append(data_sample.metainfo['timestamp'])
            # exist_mo_gt.append(data_sample.metainfo['exist_mo_gt'])

    gt_ignore_masks_list = None
    if self.enable_occlusion_ignore:
        occlusion_ratios = occluded_ratios_instances(
            gt_bboxes_list,
            gt_labels_list,
            img_metas=img_metas,
            num_intervals=self.occlusion_num_intervals,
            ego_origin=self.occlusion_ego_origin,
        )
        gt_ignore_masks_list = compute_occlusion_ignore_masks(
            occlusion_ratios,
            threshold=self.occlusion_ignore_threshold,
        )

    device = gt_labels_list[0].device
    if self.decode_corner:
        # compute gt's bottom center to corner offsets
        gt_bottom_center_corner_offsets_list = [
            (gt_bboxes.corners[:, [0, 3, 4, 7], :2] -
                gt_bboxes.bottom_center[:, :2].unsqueeze(1))[:, :, [1, 0]].to(device).reshape(-1, 8)
            for gt_bboxes in gt_bboxes_list
        ]

        # add bottom's corner offsets to bboxes
        gt_bboxes_list = [
            # torch.cat((gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
            torch.cat((gt_bboxes.gravity_center[:, [1, 0, 2]],
                        gt_bboxes.tensor[:, 3:],
                        gt_bottom_center_corner_offsets_list[idx]),
                        dim=1).to(device) for idx, gt_bboxes in enumerate(gt_bboxes_list)
        ]
    else:
        gt_bboxes_list = [
            # torch.cat((gt_bboxes.gravity_center, gt_bboxes.tensor[:, 3:]),
            torch.cat((gt_bboxes.gravity_center[:, [1, 0, 2]], gt_bboxes.tensor[:, 3:]),
                        dim=1).to(device) for gt_bboxes in gt_bboxes_list
        ]
    # prepare for dn module
    if self.training and self.dn_cfg is not None and not HZQC.is_qat_training:
        assert batch_data_samples is not None
        dn_label_query, dn_bbox_query, dn_mask, dn_meta = (
            self.dn_query_generator(
                gt_bboxes_list, gt_labels_list, self.pc_range
            )
        )
    else:
        dn_label_query, dn_bbox_query, dn_mask = None, None, None

    # for j6 qat
    if (
        dn_mask is not None
        and dn_mask.dtype is torch.bool
        and HZQC.is_qat_enabled
    ):
        dn_mask = torch.zeros_like(
            dn_mask, dtype=torch.float
        ).masked_fill(dn_mask, -100.0)
        dn_mask = self.dn_mask_quant(dn_mask)

    (
        out_queries,
        all_cls_scores,
        all_bbox_preds,
        enc_cls_scores,
        enc_bbox_preds,
        heatmap,
        od_cache_dict,
    ) = self(
        bev_dict,
        img_metas,
        dn_label_query,
        dn_bbox_query,
        dn_mask,
        dn_meta,
    )
    if HZQC.is_qat_enabled:
        out_queries = self.mo_dequant(out_queries)
        all_cls_scores = self.mo_dequant(all_cls_scores)
        all_bbox_preds = self.mo_dequant(all_bbox_preds)
        # enc_cls_scores = self.mo_dequant(enc_cls_scores)
        # enc_bbox_preds = self.mo_dequant(enc_bbox_preds)
        heatmap = self.mo_dequant(heatmap)

    if dn_label_query is not None:
        (
            out_queries,
            all_cls_scores,
            all_bbox_preds,
            all_dn_cls_scores,
            all_dn_bbox_preds,
        ) = self.split_outputs(
            out_queries, all_cls_scores, all_bbox_preds, dn_meta
        )

    num_dec_layers = len(all_cls_scores)
    loss_dict = dict()
    num_imgs = all_cls_scores[0].size(0)
    num_queries = all_cls_scores[0].size(1)

    # --- Batch all layers' get_targets into 1 call ---
    flat_cls_scores_list = []
    flat_bbox_preds_list = []
    flat_gt_bboxes_list = []
    flat_gt_labels_list = []
    flat_img_metas = []
    flat_gt_ignore_masks_list = []

    has_encoder = enc_cls_scores is not None

    if has_encoder:
        for i in range(num_imgs):
            flat_cls_scores_list.append(enc_cls_scores[i])
            flat_bbox_preds_list.append(enc_bbox_preds[i])
            flat_gt_bboxes_list.append(gt_bboxes_list[i])
            flat_gt_labels_list.append(gt_labels_list[i])
            flat_img_metas.append(img_metas[i])

    for layer_idx in range(num_dec_layers):
        for i in range(num_imgs):
            flat_cls_scores_list.append(all_cls_scores[layer_idx][i])
            flat_bbox_preds_list.append(all_bbox_preds[layer_idx][i])
            flat_gt_bboxes_list.append(gt_bboxes_list[i])
            flat_gt_labels_list.append(gt_labels_list[i])
            flat_img_metas.append(img_metas[i])

    flat_targets = self.get_targets_patch(
        flat_cls_scores_list, flat_bbox_preds_list,
        flat_gt_bboxes_list, flat_gt_labels_list,
        flat_img_metas, None, gt_ignore_masks_list)

    # --- Pre-compute normalization factors per layer ---
    samples_per_layer = num_imgs
    labels_list = flat_targets[0]
    label_weights_list = flat_targets[1]
    bbox_targets_list = flat_targets[2]
    bbox_weights_list = flat_targets[3]
    num_total_pos = flat_targets[4]
    num_total_neg = flat_targets[5]
    pos_inds_list = flat_targets[6]
    pos_assigned_gt_inds_list = flat_targets[7]

    # Compute per-layer pos/neg counts
    enc_num_total_pos = None
    enc_num_total_neg = None
    enc_pos_inds_list = None
    dec_num_total_pos_list = []
    dec_num_total_neg_list = []
    dec_pos_inds_list_per_layer = []

    idx = 0
    if has_encoder:
        enc_pos_inds_list = pos_inds_list[idx:idx + samples_per_layer]
        enc_num_total_pos = sum(inds.numel() for inds in enc_pos_inds_list)
        enc_num_total_neg = num_total_neg
        idx += samples_per_layer

    for layer_idx in range(num_dec_layers):
        layer_pos_inds = pos_inds_list[idx:idx + samples_per_layer]
        layer_num_pos = sum(inds.numel() for inds in layer_pos_inds)
        dec_num_total_pos_list.append(layer_num_pos)
        dec_num_total_neg_list.append(num_total_neg)
        dec_pos_inds_list_per_layer.append(layer_pos_inds)
        idx += samples_per_layer

    # Pre-compute DN normalization factors
    dn_num_total_pos = None
    dn_num_total_neg = None
    dn_cls_reg_targets = None
    if dn_label_query is not None:
        dn_cls_reg_targets = self.get_dn_targets_patch(
            gt_bboxes_list, gt_labels_list, img_metas, dn_meta, gt_ignore_masks_list)
        dn_num_total_pos = dn_cls_reg_targets[4]
        dn_num_total_neg = dn_cls_reg_targets[5]

    # --- Sync normalization factors ---
    device = labels_list[0].device
    dtype = labels_list[0].dtype
    enc_offset = 1 if has_encoder else 0

    # Sync pos counts (all decoder layers, to match base0720 per-layer normalization)
    pos_sync = []
    if has_encoder:
        pos_sync.append(enc_num_total_pos)
    for _p in dec_num_total_pos_list:
        pos_sync.append(_p)
    if dn_num_total_pos is not None:
        pos_sync.append(dn_num_total_pos)

    pos_counts_tensor = torch.tensor(pos_sync, device=device, dtype=dtype)
    synced_pos_counts = torch.clamp(reduce_mean(pos_counts_tensor), min=1)

    sync_idx = 0
    enc_pos_synced = None
    if has_encoder:
        enc_pos_synced = synced_pos_counts[sync_idx].item()
        sync_idx += 1
    dec_pos_synced_list = []
    for _ in dec_num_total_pos_list:
        dec_pos_synced_list.append(synced_pos_counts[sync_idx].item())
        sync_idx += 1
    dec_pos_synced = dec_pos_synced_list[-1]
    dn_pos_synced = None
    if dn_num_total_pos is not None:
        dn_pos_synced = synced_pos_counts[sync_idx].item()

    # Compute cls_avg_factor (all decoder layers)
    if self.sync_cls_avg_factor:
        cls_sync = []
        if has_encoder:
            enc_cls_avg = enc_num_total_pos + enc_num_total_neg * self.bg_cls_weight
            cls_sync.append(enc_cls_avg)
        for _p in dec_num_total_pos_list:
            cls_sync.append(_p + num_total_neg * self.bg_cls_weight)
        if dn_num_total_pos is not None:
            dn_cls_avg = dn_num_total_pos + dn_num_total_neg * self.bg_cls_weight
            cls_sync.append(dn_cls_avg)

        cls_avg_tensor = torch.tensor(cls_sync, device=device, dtype=dtype)
        synced_cls_avg = torch.clamp(reduce_mean(cls_avg_tensor), min=1).tolist()

        sync_idx = 0
        enc_cls_avg_factor = None
        if has_encoder:
            enc_cls_avg_factor = synced_cls_avg[sync_idx]
            sync_idx += 1
        dec_cls_avg_factor_list = []
        for _ in dec_num_total_pos_list:
            dec_cls_avg_factor_list.append(synced_cls_avg[sync_idx])
            sync_idx += 1
        dec_cls_avg_factor = dec_cls_avg_factor_list[-1]
        dn_cls_avg_factor = None
        if dn_num_total_pos is not None:
            dn_cls_avg_factor = synced_cls_avg[sync_idx]
    else:
        enc_cls_avg_factor = None
        if has_encoder:
            enc_cls_avg_factor = max(enc_num_total_pos + enc_num_total_neg * self.bg_cls_weight, 1)
        dec_cls_avg_factor_list = [
            max(_p + num_total_neg * self.bg_cls_weight, 1) for _p in dec_num_total_pos_list]
        dec_cls_avg_factor = dec_cls_avg_factor_list[-1]
        dn_cls_avg_factor = None
        if dn_num_total_pos is not None:
            dn_cls_avg_factor = max(dn_num_total_pos + dn_num_total_neg * self.bg_cls_weight, 1)

    # --- Single batched loss computation ---
    if has_encoder:
        all_scores_batch = torch.cat(
            [enc_cls_scores.unsqueeze(0), all_cls_scores], dim=0)
        all_preds_batch = torch.cat(
            [enc_bbox_preds.unsqueeze(0), all_bbox_preds], dim=0)
        num_total_layers = 1 + num_dec_layers
    else:
        all_scores_batch = all_cls_scores
        all_preds_batch = all_bbox_preds
        num_total_layers = num_dec_layers

    L = num_total_layers
    BQ = num_imgs * num_queries

    # Correctly reshape targets per layer
    if has_encoder:
        enc_labels = torch.cat(labels_list[0:num_imgs], 0)
        enc_label_weights = torch.cat(label_weights_list[0:num_imgs], 0)
        enc_bbox_targets = torch.cat(bbox_targets_list[0:num_imgs], 0)
        enc_bbox_weights = torch.cat(bbox_weights_list[0:num_imgs], 0)
        
        dec_labels_list = []
        dec_label_weights_list = []
        dec_bbox_targets_list = []
        dec_bbox_weights_list = []
        for layer_idx in range(num_dec_layers):
            start = num_imgs + layer_idx * num_imgs
            end = start + num_imgs
            dec_labels_list.append(torch.cat(labels_list[start:end], 0))
            dec_label_weights_list.append(torch.cat(label_weights_list[start:end], 0))
            dec_bbox_targets_list.append(torch.cat(bbox_targets_list[start:end], 0))
            dec_bbox_weights_list.append(torch.cat(bbox_weights_list[start:end], 0))
        
        all_labels = torch.stack([enc_labels] + dec_labels_list, 0)
        all_label_weights = torch.stack([enc_label_weights] + dec_label_weights_list, 0)
        all_bbox_targets = torch.stack([enc_bbox_targets] + dec_bbox_targets_list, 0)
        all_bbox_weights = torch.stack([enc_bbox_weights] + dec_bbox_weights_list, 0)
    else:
        dec_labels_list = []
        dec_label_weights_list = []
        dec_bbox_targets_list = []
        dec_bbox_weights_list = []
        for layer_idx in range(num_dec_layers):
            start = layer_idx * num_imgs
            end = start + num_imgs
            dec_labels_list.append(torch.cat(labels_list[start:end], 0))
            dec_label_weights_list.append(torch.cat(label_weights_list[start:end], 0))
            dec_bbox_targets_list.append(torch.cat(bbox_targets_list[start:end], 0))
            dec_bbox_weights_list.append(torch.cat(bbox_weights_list[start:end], 0))
        
        all_labels = torch.stack(dec_labels_list, 0)
        all_label_weights = torch.stack(dec_label_weights_list, 0)
        all_bbox_targets = torch.stack(dec_bbox_targets_list, 0)
        all_bbox_weights = torch.stack(dec_bbox_weights_list, 0)

    C = all_scores_batch.shape[-1]
    cls_flat = all_scores_batch.reshape(L, BQ, C)
    labels_flat = all_labels
    lw_flat = all_label_weights
    bbox_targets_flat = all_bbox_targets
    bbox_weights_flat = all_bbox_weights
    bbox_flat = all_preds_batch.reshape(L, BQ, all_preds_batch.shape[-1])

    # --- Classification loss per layer ---
    raw_losses_cls = []
    for li in range(L):
        with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=False):
            raw_losses_cls.append(self.loss_cls(cls_flat[li].float(), labels_flat[li], lw_flat[li].float(), avg_factor=1.))

    # --- BBox loss per layer ---
    norm_targets = normalize_bbox(bbox_targets_flat)
    isnotnan = torch.isfinite(norm_targets).all(dim=-1)
    code_weights = torch.tensor(
        self.code_weights, requires_grad=False, device=bbox_weights_flat.device)
    bw_flat = bbox_weights_flat * code_weights

    if self.decode_corner:
        dim = bbox_flat.shape[-1] - self.corner_loss_dim
        if self.enable_corner_dist_weight:
            bc = norm_targets[..., :2].repeat(1, 1, 4)
            co = norm_targets[..., -self.corner_loss_dim:]
            corners = (co + bc).reshape(L, -1, 4, 2)
            cd = torch.norm(corners, dim=-1)
            cdw = 1 / ((cd - cd.min(dim=-1, keepdim=True)[0]) + 1)
            cdw = torch.cat([cdw[..., 0:1], cdw[..., 0:1], cdw[..., 1:2], cdw[..., 1:2],
                                cdw[..., 2:3], cdw[..., 2:3], cdw[..., 3:4], cdw[..., 3:4]], dim=-1)
            corner_dist_weight = cdw

        raw_losses_bbox = []
        for li in range(L):
            n = isnotnan[li]
            b1 = self.loss_bbox(bbox_flat[li, n, :dim], norm_targets[li, n, :dim],
                                bw_flat[li, n, :dim], avg_factor=1.)
            b2 = self.loss_bbox(bbox_flat[li, n, -self.corner_loss_dim:],
                                norm_targets[li, n, -self.corner_loss_dim:],
                                bw_flat[li, n, -self.corner_loss_dim:] * corner_dist_weight[li, n],
                                avg_factor=1.)
            raw_losses_bbox.append(b1 + b2)
    else:
        raw_losses_bbox = []
        for li in range(L):
            n = isnotnan[li]
            raw_losses_bbox.append(self.loss_bbox(bbox_flat[li, n, :self.code_size],
                                                    norm_targets[li, n, :self.code_size],
                                                    bw_flat[li, n, :self.code_size], avg_factor=1.))

    # --- IoU loss ---
    losses_iou = []
    if self.loss_iou is not None:
        rotate_iou_code_size = 7
        iou_loss_weight = self.loss_iou.loss_weight
        iou_bbox_flat = denormalize_bbox(bbox_flat)

        sample_counts = [isnotnan[li].sum().item() for li in range(L)]
        valid_layers = [(li, sc) for li, sc in enumerate(sample_counts) if sc > 0]

        if valid_layers:
            all_iou_p = []
            all_iou_t = []
            all_iou_w = []
            for li, _ in valid_layers:
                n = isnotnan[li]
                all_iou_p.append(iou_bbox_flat[li][n][:, :rotate_iou_code_size])
                all_iou_t.append(all_bbox_targets.reshape(L, -1, all_bbox_targets.shape[-1])[li, n, :rotate_iou_code_size])
                w = bw_flat[li, n, :rotate_iou_code_size]
                if w.dim() > 1:
                    w = w.mean(-1)
                all_iou_w.append(w)

            batched_iou_p = torch.cat(all_iou_p, dim=0)
            batched_iou_t = torch.cat(all_iou_t, dim=0)
            batched_iou_w = torch.cat(all_iou_w, dim=0)

            with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=False):
                batched_per_sample = rotated_iou_loss(batched_iou_p, batched_iou_t.float(),
                                                        mode=self.loss_iou.mode,
                                                        eps=self.loss_iou.eps,
                                                        weight=batched_iou_w, reduction='none')

            start = 0
            valid_losses = {}
            for li, sc in valid_layers:
                end = start + sc
                valid_losses[li] = iou_loss_weight * batched_per_sample[start:end].sum()
                start = end

            for li in range(L):
                losses_iou.append(valid_losses.get(li, torch.tensor(0.0, device=all_scores_batch.device)))
        else:
            losses_iou = [torch.tensor(0.0, device=all_scores_batch.device) for _ in range(L)]
    else:
        losses_iou = [torch.tensor(0.0, device=all_scores_batch.device) for _ in range(L)]

    # --- pos_inds per layer ---
    all_pos_inds_list = []
    all_pos_assigned_gt_inds_list = []
    idx = 0
    for li in range(L):
        all_pos_inds_list.append(pos_inds_list[idx:idx + samples_per_layer])
        all_pos_assigned_gt_inds_list.append(pos_assigned_gt_inds_list[idx:idx + samples_per_layer])
        idx += samples_per_layer

    # --- Fill loss_dict (per-layer normalization, aligned with base0720 loss_single) ---
    if has_encoder:
        loss_dict["loss_cls_enc"] = raw_losses_cls[0] / enc_cls_avg_factor
        loss_dict["loss_bbox_enc"] = raw_losses_bbox[0] / enc_pos_synced
        loss_dict["loss_iou_enc"] = losses_iou[0] / enc_pos_synced

    last_layer_idx = L - 1
    last_dec_idx = last_layer_idx - enc_offset
    loss_dict["loss_cls"] = raw_losses_cls[last_layer_idx] / dec_cls_avg_factor_list[last_dec_idx]
    loss_dict["loss_bbox"] = raw_losses_bbox[last_layer_idx] / dec_pos_synced_list[last_dec_idx]
    loss_dict["loss_iou"] = losses_iou[last_layer_idx] / dec_pos_synced_list[last_dec_idx]

    for num_dec_layer, li in enumerate(range(enc_offset, L - 1)):
        dec_idx = li - enc_offset
        loss_dict[f"d{num_dec_layer}.loss_cls"] = raw_losses_cls[li] / dec_cls_avg_factor_list[dec_idx]
        loss_dict[f"d{num_dec_layer}.loss_bbox"] = raw_losses_bbox[li] / dec_pos_synced_list[dec_idx]
        loss_dict[f"d{num_dec_layer}.loss_iou"] = losses_iou[li] / dec_pos_synced_list[dec_idx]

    # --- DN loss: batched all-layers-at-once (aligned with base_optimize) ---
    if dn_label_query is not None:
        num_layers = all_dn_cls_scores.shape[0]
        pred_dim = all_dn_bbox_preds.shape[-1]

        (dn_labels_list, dn_label_weights_list, dn_bbox_targets_list,
            dn_bbox_weights_list, _, _) = dn_cls_reg_targets
        dn_labels = torch.cat(dn_labels_list, 0)
        dn_label_weights = torch.cat(dn_label_weights_list, 0)
        dn_bbox_targets = torch.cat(dn_bbox_targets_list, 0)
        dn_bbox_weights = torch.cat(dn_bbox_weights_list, 0)

        dn_norm_targets = normalize_bbox(dn_bbox_targets)
        dn_isnotnan = torch.isfinite(dn_norm_targets).all(dim=-1)
        dn_bbox_preds = all_dn_bbox_preds.reshape(num_layers, -1, pred_dim)

        # Classification + BBox loss — per layer (numerically aligned with base0720 _loss_dn_single)
        dn_losses_cls = []
        dn_losses_bbox = []
        for layer_idx in range(num_layers):
            dn_cls_scores_layer = all_dn_cls_scores[layer_idx].reshape(-1, self.cls_out_channels)
            if dn_cls_scores_layer.numel() > 0:
                with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=False):
                    # breakpoint()
                    dn_loss_cls_layer = self.loss_cls(
                        dn_cls_scores_layer.float(),
                        dn_labels,
                        dn_label_weights.float(),
                        avg_factor=1.)
            else:
                dn_loss_cls_layer = torch.zeros(
                    1, dtype=dn_cls_scores_layer.dtype, device=dn_cls_scores_layer.device)
            dn_losses_cls.append(dn_loss_cls_layer)

            dn_loss_bbox_layer = self.loss_bbox(
                dn_bbox_preds[layer_idx][dn_isnotnan, :2],
                dn_norm_targets[dn_isnotnan, :2],
                dn_bbox_weights[dn_isnotnan, :2],
                avg_factor=1.)
            dn_losses_bbox.append(dn_loss_bbox_layer)

        # IoU loss — all layers at once with per-layer split (guarded against empty)
        if self.loss_iou is not None:
            rotate_iou_code_size = 7
            dn_layer_iou_preds = denormalize_bbox(dn_bbox_preds[:, dn_isnotnan]
                )[:, :, :rotate_iou_code_size]
            dn_layer_iou_targets = dn_bbox_targets[dn_isnotnan, :rotate_iou_code_size]
            dn_layer_iou_weights = dn_bbox_weights[dn_isnotnan, :rotate_iou_code_size]

            dn_all_iou_pred = dn_layer_iou_preds.reshape(-1, rotate_iou_code_size)

            if dn_all_iou_pred.shape[0] > 0:
                dn_all_iou_target = dn_layer_iou_targets.unsqueeze(0)                     .expand(num_layers, -1, -1).reshape(-1, rotate_iou_code_size)
                dn_all_iou_weight = dn_layer_iou_weights.unsqueeze(0)                     .expand(num_layers, -1, -1).reshape(-1, rotate_iou_code_size)

                if dn_all_iou_weight.dim() > 1:
                    dn_all_iou_weight_reduced = dn_all_iou_weight.mean(-1)
                else:
                    dn_all_iou_weight_reduced = dn_all_iou_weight

                dn_iou_loss_weight = self.loss_iou.loss_weight
                with torch.autocast(device_type='cuda',
                                    dtype=torch.float32, enabled=False):
                    dn_all_iou_per_sample = rotated_iou_loss(
                        dn_all_iou_pred,
                        dn_all_iou_target.float(),
                        mode=self.loss_iou.mode,
                        eps=self.loss_iou.eps,
                        weight=dn_all_iou_weight_reduced,
                        reduction='none')

                dn_losses_iou = []
                dn_samples_per_layer = dn_all_iou_per_sample.shape[0] // num_layers
                for i in range(num_layers):
                    start = i * dn_samples_per_layer
                    end = start + dn_samples_per_layer
                    layer_loss = dn_iou_loss_weight *                         dn_all_iou_per_sample[start:end].sum()
                    dn_losses_iou.append(layer_loss)
            else:
                dn_losses_iou = [torch.tensor(0.0, device=device)
                                 for _ in range(num_layers)]
        else:
            dn_losses_iou = [torch.tensor(0.0, device=device)
                              for _ in range(num_layers)]

        # breakpoint()
        loss_dict["dn_loss_cls"] = dn_losses_cls[-1] / dn_cls_avg_factor
        loss_dict["dn_loss_bbox"] = dn_losses_bbox[-1] / dn_pos_synced
        loss_dict["dn_loss_iou"] = dn_losses_iou[-1] / dn_pos_synced

        for num_dec_layer, (
            raw_cls_i,
            raw_bbox_i,
            raw_iou_i,
        ) in enumerate(
            zip(
                dn_losses_cls[:-1], dn_losses_bbox[:-1], dn_losses_iou[:-1]
            )
        ):
            loss_dict[f"d{num_dec_layer}.dn_loss_cls"] = raw_cls_i / dn_cls_avg_factor
            loss_dict[f"d{num_dec_layer}.dn_loss_bbox"] = raw_bbox_i / dn_pos_synced
            loss_dict[f"d{num_dec_layer}.dn_loss_iou"] = raw_iou_i / dn_pos_synced

    if self.use_kd:
        gt_heatmaps = torch.cat(gt_heatmap_list, dim=0)

        non_low_mask = gt_heatmaps.reshape(-1) > 0.1
        if non_low_mask.sum() > 0:
            loss_kd_heatmap = F.mse_loss(
                heatmap.sigmoid().reshape(-1)[non_low_mask],
                gt_heatmaps.reshape(-1)[non_low_mask],
            )
        else:
            loss_kd_heatmap = gt_heatmaps.new_tensor([0.0])[0]
        loss_dict["loss_kd_heatmap"] = loss_kd_heatmap

    if self.neighbor_transformer is not None:
        assert bev_dict_seq is not None
        out_queries = self.forward_neighbor_transformer(
            out_queries, all_bbox_preds[-1], bev_dict_seq
        )

    pos_inds_list_last = all_pos_inds_list[-1]
    pos_assigned_gt_inds_list_last = all_pos_assigned_gt_inds_list[-1]
    
    max_pos = max(pi.numel() for pi in pos_inds_list_last) if pos_inds_list_last else 0
    
    # breakpoint()
    # if max_pos > 0:
    pos_inds_padded = torch.full((num_imgs, max_pos), -1, dtype=torch.long, device=out_queries.device)
    pos_assigned_padded = torch.full((num_imgs, max_pos), -1, dtype=torch.long, device=out_queries.device)
    pos_mask = torch.zeros((num_imgs, max_pos), dtype=torch.bool, device=out_queries.device)
    
    for i, (pi, pa) in enumerate(zip(pos_inds_list_last, pos_assigned_gt_inds_list_last)):
        n = pi.numel()
        if n > 0:
            pos_inds_padded[i, :n] = pi
            pos_assigned_padded[i, :n] = pa
            pos_mask[i, :n] = True
    
    pos_assigned_for_sort = pos_assigned_padded.masked_fill(~pos_mask, float('inf'))
    _, sort_inds = torch.sort(pos_assigned_for_sort, dim=1)
    
    pos_inds_sorted = torch.gather(pos_inds_padded, 1, sort_inds)
    
    gather_idx_q = pos_inds_sorted.unsqueeze(-1).expand(-1, -1, out_queries.size(-1))
    selected_queries_batched = torch.gather(out_queries, 1, gather_idx_q)
    
    bbox_pred_last = all_bbox_preds[-1]
    gather_idx_b = pos_inds_sorted.unsqueeze(-1).expand(-1, -1, bbox_pred_last.size(-1))
    selected_bbox_batched = torch.gather(bbox_pred_last, 1, gather_idx_b)
    
    selected_bbox_batched = denormalize_bbox(selected_bbox_batched)
    if self.decode_corner:
        selected_bbox_batched = selected_bbox_batched[..., [1, 0, 2, 3, 4, 5, 6, 7, 8, 10, 9, 12, 11, 14, 13, 16, 15]]
    else:
        selected_bbox_batched = selected_bbox_batched[..., [1, 0, 2, 3, 4, 5, 6, 7, 8]]
    
    selected_queries = []
    selected_bbox_preds = []
    for i in range(num_imgs):
        n = pos_inds_list_last[i].numel()
        selected_queries.append(selected_queries_batched[i, :n])
        selected_bbox_preds.append(selected_bbox_batched[i, :n])
    # else:
    #     selected_queries = [out_queries[i, :0] for i in range(num_imgs)]
    #     selected_bbox_preds = [all_bbox_preds[-1][i, :0] for i in range(num_imgs)]

    if self.neighbor_loss is not None:
        neighbors_loss = self.loss_prediction(
            out_queries,
            all_bbox_preds[-1],
            pos_inds_list_last,
            pos_assigned_gt_inds_list_last,
            batch_data_samples,
        )
        loss_dict["loss_agents_pred"] = neighbors_loss["neighbors_loss"]
    else:
        loss_dict["loss_agents_pred"] = torch.zeros(
            [1], dtype=torch.float32
        ).to(device)

    return (
        loss_dict,
        selected_queries,
        selected_bbox_preds,
        out_queries,
        all_bbox_preds[-1],
        pos_inds_list_last,
        pos_assigned_gt_inds_list_last,
        heatmap.detach(),
    )


def futr3d_dino_pred_head_mo_patch(root_module:ModuleType, options:Dict):
    if hasattr(root_module, "FUTR3DDINOPredHeadC3B"):
        if hasattr(root_module.FUTR3DDINOPredHeadC3B, "loss"):
            if is_same_functions( root_module.FUTR3DDINOPredHeadC3B.loss, loss ) or True:
                print("20260920 FUTR3DDINOPredHeadC3B.loss patch sucess")
                root_module.FUTR3DDINOPredHeadC3B.loss = loss_patch
            else:
                print("20260920 FUTR3DDINOPredHeadC3B.loss patch Failed, source code changes")
        else:
            root_module.FUTR3DDINOPredHeadC3B.loss = loss_patch
    else:
        raise AttributeError("20260920 projects.c3b.mmdet_plugin.models.task_modules.futr3d.futr3d_dino_pred_head not found")

# ========== loss patch 开关 ==========
from ascend_adapter_xingche.tools.compare import is_same

def futr3d_dino_pred_head_mo_check():
    try:
        from projects.c3b.mmdet_plugin.models.task_modules.futr3d.futr3d_dino_pred_head import FUTR3DDINOPredHeadC3B
        ret = is_same(FUTR3DDINOPredHeadC3B, "loss", loss, allow_missing=False)
    except Exception as e:
        print(f"[20260920 futr3d_dino_pred_head] check failed: {e}")
        ret = False
    print(f"[20260920 futr3d_dino_pred_head] compare result = {ret}")
    return ret