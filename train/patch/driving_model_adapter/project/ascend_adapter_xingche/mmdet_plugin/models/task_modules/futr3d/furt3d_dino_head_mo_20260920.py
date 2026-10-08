import copy

import torch
from torch import Tensor
from typing import Dict, List, Tuple
import torch.nn as nn
from mmcv.cnn import build_activation_layer

from projects.e2e.mmdet_plugin.models.dense_heads.futr3d_dino_head import (
    FUTR3DDINOHead,
)
from projects.e2e.mmdet_plugin.models.utils import multi_apply, inverse_sigmoid
from projects.registry import MODELS_PROJECTS
from tools.deployment.hz_deploy.hz_qat_config import hz_quant_config as HZQC

from projects.e2e.mmdet_plugin.models.losses.rotate_iou_loss import \
    rotated_iou_loss
from mmengine.structures import InstanceData
EPSILON = 1e-3

from types import ModuleType
from projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head import FUTR3DDINOHeadC3B

from ascend_adapter_xingche.tools.compare import is_same_functions

def _get_target_single(self,
                       cls_score,
                       bbox_pred,
                       gt_bboxes,
                       gt_labels,
                       img_meta,
                       gt_bboxes_ignore=None,
                       gt_ignore_mask=None):
    """"Compute regression and classification targets for one image.
    Outputs from a single decoder layer of a single feature level are used.
    Args:
        cls_score (Tensor): Box score logits from a single decoder layer
            for one image. Shape [num_query, cls_out_channels].
        bbox_pred (Tensor): Sigmoid outputs from a single decoder layer
            for one image, with normalized coordinate (cx, cy, w, h) and
            shape [num_query, 4].
        gt_bboxes (Tensor): Ground truth bboxes for one image with
            shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
        gt_labels (Tensor): Ground truth class indices for one image
            with shape (num_gts, ).
        img_meta (dict): Meta information for one image.
        gt_bboxes_ignore (Tensor, optional): Bounding boxes
            which can be ignored. Default None.
    Returns:
        tuple[Tensor]: a tuple containing the following for one image.
            - labels (Tensor): Labels of each image.
            - label_weights (Tensor]): Label weights of each image.
            - bbox_targets (Tensor): BBox targets of each image.
            - bbox_weights (Tensor): BBox weights of each image.
            - pos_inds (Tensor): Sampled positive indices for each image.
            - neg_inds (Tensor): Sampled negative indices for each image.
    """
    num_bboxes = bbox_pred.size(0)
    if gt_ignore_mask is not None and len(gt_ignore_mask) != len(gt_labels):
        raise ValueError(
            "gt_ignore_mask must have the same length as gt_labels"
        )
    if gt_ignore_mask is not None:
        gt_ignore_mask = gt_ignore_mask.to(
            device=gt_labels.device, dtype=torch.bool
        )
    bbox_pred = bbox_pred.detach()
    # assigner and sampler
    with torch.autocast(device_type='cuda', dtype=torch.float32, enabled=False):
        assign_result = self.assigner.assign(bbox_pred.float(), cls_score.float(),
                                            gt_bboxes.float(), gt_labels, img_meta,
                                            self.train_cfg, gt_bboxes_ignore)
        if 'PseudoSampler' == self.sampler.__class__.__name__:
            bbox_pred_sample = InstanceData(priors=bbox_pred)
            gt_bboxes_sample = InstanceData(bboxes=gt_bboxes)
            sampling_result = self.sampler.sample(assign_result, bbox_pred_sample, gt_bboxes_sample)
        else:
            sampling_result = self.sampler.sample(assign_result, bbox_pred, gt_bboxes)
    pos_inds = sampling_result.pos_inds
    neg_inds = sampling_result.neg_inds
    pos_assigned_gt_inds = sampling_result.pos_assigned_gt_inds
    pos_gt_bboxes = sampling_result.pos_gt_bboxes
    ignored_query_inds = pos_inds.new_tensor([], dtype=torch.long)
    if gt_ignore_mask is not None and pos_inds.numel() > 0:
        ignored_matches = gt_ignore_mask[pos_assigned_gt_inds].to(
            torch.bool
        )
        ignored_query_inds = pos_inds[ignored_matches]
        keep_matches = ~ignored_matches
        pos_inds = pos_inds[keep_matches]
        pos_assigned_gt_inds = pos_assigned_gt_inds[keep_matches]
        pos_gt_bboxes = pos_gt_bboxes[keep_matches]
        if ignored_query_inds.numel() > 0:
            ignored_query_mask = torch.zeros(
                num_bboxes, dtype=torch.bool, device=bbox_pred.device
            )
            ignored_query_mask[ignored_query_inds] = True
            neg_inds = neg_inds[~ignored_query_mask[neg_inds]]
    # label targets
    labels = gt_bboxes.new_full((num_bboxes, ),
                                self.num_classes,
                                dtype=torch.long)
    labels[pos_inds] = gt_labels[pos_assigned_gt_inds]
    label_weights = gt_bboxes.new_ones(num_bboxes)
    if ignored_query_inds.numel() > 0:
        label_weights[ignored_query_inds] = 0.0
    # bbox targets
    bbox_targets = torch.zeros_like(bbox_pred)[..., :self.code_size - 1]
    bbox_weights = torch.zeros_like(bbox_pred)
    if pos_inds.shape[0] > 0:
        bbox_weights[pos_inds] = 1.0
        bbox_targets[pos_inds] = pos_gt_bboxes.to(bbox_pred.dtype)
        if self.enable_near_loss_weight:
            near_dist_weight = torch.ones_like(bbox_targets[..., 1:2])
            mask = (bbox_targets[..., 1:2] > self.near_dist_range[0]) & \
                   (bbox_targets[..., 1:2] < self.near_dist_range[1]) & \
                   (bbox_targets[..., 0:1] > self.near_dist_range[2]) & \
                   (bbox_targets[..., 0:1] < self.near_dist_range[3])
            near_dist_weight[mask] = self.near_dist_weight
            bbox_weights = bbox_weights * near_dist_weight
    # improve small objects detection.
    # max distance is smaller than 200, reference pc range.
    if pos_inds.shape[0] > 0 and self.dist_loss_weight:
        # Case: here exists num gt_bboxes larger than num_query (default: 200)
        pos_gts = pos_assigned_gt_inds
        bbox_weights[pos_inds] += (
            (torch.sqrt(gt_bboxes[pos_gts, 0] ** 2 + gt_bboxes[pos_gts, 1] ** 2) / 200)
            .unsqueeze(0)
            .view(len(pos_inds), -1)
        )
    bbox_weights = self._get_bbox_weights(labels, bbox_weights, pos_inds)
    if ignored_query_inds.numel() > 0:
        bbox_weights[ignored_query_inds] = 0.0
    # max_ious = assign_result.max_overlaps
    # if pos_inds.shape[0] > 0:
    #     max_ious = torch.clamp(max_ious, min=0.0, max=1.0)
    #     mean_iou = max_ious[pos_inds].sum() / max(len(pos_inds), 1)
    # else:
    #     mean_iou = 0.
    return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
            neg_inds, pos_assigned_gt_inds)

def get_targets(self,
                cls_scores_list,
                bbox_preds_list,
                gt_bboxes_list,
                gt_labels_list,
                img_metas,
                gt_bboxes_ignore_list=None,
                gt_ignore_masks_list=None):
    """"Compute regression and classification targets for a batch image.
    Outputs from a single decoder layer of a single feature level are used.
    Args:
        cls_scores_list (list[Tensor]): Box score logits from a single
            decoder layer for each image with shape [num_query,
            cls_out_channels].
        bbox_preds_list (list[Tensor]): Sigmoid outputs from a single
            decoder layer for each image, with normalized coordinate
            (cx, cy, w, h) and shape [num_query, 4].
        gt_bboxes_list (list[Tensor]): Ground truth bboxes for each image
            with shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.
        gt_labels_list (list[Tensor]): Ground truth class indices for each
            image with shape (num_gts, ).
        img_metas (list[dict]): List of image meta information.
        gt_bboxes_ignore_list (list[Tensor], optional): Bounding
            boxes which can be ignored for each image. Default None.
    Returns:
        tuple: a tuple containing the following targets.
            - labels_list (list[Tensor]): Labels for all images.
            - label_weights_list (list[Tensor]): Label weights for all \
                images.
            - bbox_targets_list (list[Tensor]): BBox targets for all \
                images.
            - bbox_weights_list (list[Tensor]): BBox weights for all \
                images.
            - num_total_pos (int): Number of positive samples in all \
                images.
            - num_total_neg (int): Number of negative samples in all \
                images.
    """
    assert gt_bboxes_ignore_list is None, \
        'Only supports for gt_bboxes_ignore setting to None.'
    num_imgs = len(cls_scores_list)
    gt_bboxes_ignore_list = [
        gt_bboxes_ignore_list for _ in range(num_imgs)
    ]
    if gt_ignore_masks_list is None:
        gt_ignore_mask_args = [None for _ in range(num_imgs)]
    else:
        assert len(gt_ignore_masks_list) == num_imgs
        gt_ignore_mask_args = list(gt_ignore_masks_list)
    # import ipdb; ipdb.set_trace()
    (labels_list, label_weights_list, bbox_targets_list,
     bbox_weights_list, pos_inds_list, neg_inds_list,
     pos_assigned_gt_inds_list) = multi_apply(
         self._get_target_single, cls_scores_list, bbox_preds_list,
         gt_bboxes_list, gt_labels_list, img_metas, gt_bboxes_ignore_list,
         gt_ignore_mask_args)
    num_total_pos = sum((inds.numel() for inds in pos_inds_list))
    num_total_neg = sum((inds.numel() for inds in neg_inds_list))
    # Filter weights based on exist_mo_gt flag
    for i in range(num_imgs):
        if img_metas[i].get('exist_mo_gt', 1) == 0:
            label_weights_list[i] = torch.zeros_like(label_weights_list[i])
            bbox_weights_list[i] = torch.zeros_like(bbox_weights_list[i])
    # matched_ious = np.mean(mean_iou_list)
    return (labels_list, label_weights_list, bbox_targets_list,
            bbox_weights_list, num_total_pos, num_total_neg,
            pos_inds_list, pos_assigned_gt_inds_list)

def get_dn_targets(self, gt_bboxes_list: list,
                   gt_labels_list: list,
                   batch_img_metas: dict, dn_meta: Dict[str,
        int],
        gt_ignore_masks_list: list = None) -> tuple:
    """Get targets in denoising part for a batch of images.
    Args:
        batch_gt_instances (list[:obj:`InstanceData`]): Batch of
            gt_instance. It usually includes ``bboxes`` and ``labels``
            attributes.
        batch_img_metas (list[dict]): Meta information of each image, e.g.,
            image size, scaling factor, etc.
        dn_meta (Dict[str, int]): The dictionary saves information about
          group collation, including 'num_denoising_queries' and
          'num_denoising_groups'. It will be used for split outputs of
          denoising and matching parts and loss calculation.
    Returns:
        tuple: a tuple containing the following targets.
        - labels_list (list[Tensor]): Labels for all images.
        - label_weights_list (list[Tensor]): Label weights for all images.
        - bbox_targets_list (list[Tensor]): BBox targets for all images.
        - bbox_weights_list (list[Tensor]): BBox weights for all images.
        - num_total_pos (int): Number of positive samples in all images.
        - num_total_neg (int): Number of negative samples in all images.
    """
    if gt_ignore_masks_list is None:
        gt_ignore_mask_args = [None for _ in range(len(gt_labels_list))]
    else:
        assert len(gt_ignore_masks_list) == len(gt_labels_list)
        gt_ignore_mask_args = list(gt_ignore_masks_list)
    (labels_list, label_weights_list, bbox_targets_list, bbox_weights_list,
     pos_inds_list, neg_inds_list) = multi_apply(
        self._get_dn_targets_single,
        gt_bboxes_list,
        gt_labels_list,
        batch_img_metas,
        gt_ignore_mask_args,
        dn_meta=dn_meta,
        )
    num_total_pos = sum(
        (label_weights[pos_inds].gt(0).sum().item()
         for label_weights, pos_inds in zip(
             label_weights_list, pos_inds_list
         ))
    )
    num_total_neg = sum(
        (label_weights[neg_inds].gt(0).sum().item()
         for label_weights, neg_inds in zip(
             label_weights_list, neg_inds_list
         ))
    )
    # Filter weights based on exist_mo_gt flag
    num_imgs = len(gt_labels_list)
    for i in range(num_imgs):
        if batch_img_metas[i].get('exist_mo_gt', 1) == 0:
            label_weights_list[i] = torch.zeros_like(label_weights_list[i])
            bbox_weights_list[i] = torch.zeros_like(bbox_weights_list[i])
    return (labels_list, label_weights_list, bbox_targets_list,
            bbox_weights_list, num_total_pos, num_total_neg)
def _get_dn_targets_single(self, gt_bboxes: Tensor, gt_labels: Tensor,
                           img_meta: dict,
                           gt_ignore_mask: Tensor = None,
                           dn_meta: Dict[str, int] = None) -> tuple:
    """Get targets in denoising part for one image.
    Args:
        gt_instances (:obj:`InstanceData`): Ground truth of instance
            annotations. It should includes ``bboxes`` and ``labels``
            attributes.
        img_meta (dict): Meta information for one image.
        dn_meta (Dict[str, int]): The dictionary saves information about
          group collation, including 'num_denoising_queries' and
          'num_denoising_groups'. It will be used for split outputs of
          denoising and matching parts and loss calculation.
    Returns:
        tuple[Tensor]: a tuple containing the following for one image.
        - labels (Tensor): Labels of each image.
        - label_weights (Tensor]): Label weights of each image.
        - bbox_targets (Tensor): BBox targets of each image.
        - bbox_weights (Tensor): BBox weights of each image.
        - pos_inds (Tensor): Sampled positive indices for each image.
        - neg_inds (Tensor): Sampled negative indices for each image.
    """
    num_groups = dn_meta['num_denoising_groups']
    num_denoising_queries = dn_meta['num_denoising_queries']
    num_queries_each_group = int(num_denoising_queries / num_groups)
    device = gt_bboxes.device
    if gt_ignore_mask is not None and len(gt_ignore_mask) != len(gt_labels):
        raise ValueError(
            "gt_ignore_mask must have the same length as gt_labels"
        )
    if gt_ignore_mask is not None:
        gt_ignore_mask = gt_ignore_mask.to(
            device=gt_labels.device, dtype=torch.bool
        )
    if len(gt_labels) > 0:
        t = torch.arange(len(gt_labels), dtype=torch.long, device=device)
        t = t.unsqueeze(0).repeat(num_groups, 1)
        pos_assigned_gt_inds = t.flatten()
        pos_inds = torch.arange(
            num_groups, dtype=torch.long, device=device)
        pos_inds = pos_inds.unsqueeze(1) * num_queries_each_group + t
        pos_inds = pos_inds.flatten()
    else:
        pos_inds = pos_assigned_gt_inds = \
            gt_bboxes.new_tensor([], dtype=torch.long)
    neg_inds = pos_inds + num_queries_each_group // 2
    # label targets
    labels = gt_bboxes.new_full((num_denoising_queries,),
                                self.num_classes,
                                dtype=torch.long)
    labels[pos_inds] = gt_labels[pos_assigned_gt_inds]
    label_weights = gt_bboxes.new_ones(num_denoising_queries)
    # bbox targetss
    bbox_targets = torch.zeros(
        num_denoising_queries, gt_bboxes.shape[-1], device=device)
    bbox_weights = torch.zeros(
        num_denoising_queries, gt_bboxes.shape[-1], device=device)
    bbox_weights[pos_inds] = 1.0
    if gt_ignore_mask is not None and pos_inds.shape[0] > 0:
        ignored_matches = gt_ignore_mask[pos_assigned_gt_inds].to(
            torch.bool
        )
        label_weights[pos_inds[ignored_matches]] = 0.0
        bbox_weights[pos_inds[ignored_matches]] = 0.0
        if neg_inds.numel() > 0:
            label_weights[neg_inds[ignored_matches]] = 0.0
    # DETR regress the relative position of boxes (cxcywh) in the image.
    # Thus the learning target should be normalized by the image size, also
    # the box format should be converted from defaultly x1y1x2y2 to cxcywh.
    bbox_targets[pos_inds] = gt_bboxes.repeat([num_groups, 1])
    return (labels, label_weights, bbox_targets, bbox_weights, pos_inds,
            neg_inds)

def get_targets_patch(self,
                cls_scores_list,
                bbox_preds_list,
                gt_bboxes_list,
                gt_labels_list,
                img_metas,
                gt_bboxes_ignore_list=None,
                gt_ignore_masks_list=None):
    """Batched get_targets using assign_batched for improved efficiency.
    
    Key optimization: calls assign_batched once instead of assign N times,
    batching cost computation on GPU with single CPU transfer.
    """
    assert gt_bboxes_ignore_list is None, \
        'Only supports for gt_bboxes_ignore setting to None.'
    
    num_imgs = len(cls_scores_list)
    device = cls_scores_list[0].device
    num_queries = cls_scores_list[0].size(0)
    dtype = cls_scores_list[0].dtype

    # if gt_ignore_masks_list is None:
    #     gt_ignore_mask_args = [None for _ in range(num_imgs)]
    # else:
    #     assert len(gt_ignore_masks_list) == num_imgs
    #     gt_ignore_mask_args = list(gt_ignore_masks_list)
    
    # Stack predictions into batch tensors for batched assign
    bbox_preds_batch = torch.stack(bbox_preds_list, dim=0).detach()  # [B, Q, code_size]
    cls_preds_batch = torch.stack(cls_scores_list, dim=0)  # [B, Q, num_classes]
    
    # Call batched assign (batches cost computation, single GPU->CPU transfer)
    assign_results = self.assigner.assign_batched(
        bbox_preds_batch, cls_preds_batch,
        gt_bboxes_list, gt_labels_list,
        img_metas, self.train_cfg, None)
    
    # Pre-allocate batch output tensors
    all_labels = torch.full(
        (num_imgs, num_queries), self.num_classes,
        dtype=torch.long, device=device)
    all_label_weights = torch.ones(
        (num_imgs, num_queries), dtype=dtype, device=device)
    all_bbox_targets = torch.zeros(
        (num_imgs, num_queries, self.code_size - 1), dtype=dtype, device=device)
    all_bbox_weights = torch.zeros(
        (num_imgs, num_queries, bbox_preds_batch.size(-1)), dtype=dtype, device=device)
    
    pos_inds_list = []
    neg_inds_list = []
    pos_assigned_gt_inds_list = []
    
    # Batched sampling: process all assign_results at once
    if True:
        batched_result = self.sampler.sample_batched(
            assign_results, bbox_preds_list, gt_bboxes_list)
    else:
        batched_result = []
        for i in range(num_imgs):
            batched_result.append(self.sampler.sample(
                assign_results[i], bbox_preds_list[i], gt_bboxes_list[i]))

    # Collect global indices and data from all samples
    total_query_dim = bbox_preds_batch.size(-1)
    global_pos_inds_list = []
    all_assigned_labels_list = []
    all_pos_assigned_gt_inds_list_data = []
    all_pos_gt_bboxes_list = []

    for i, sampling_result in enumerate(batched_result):
        pos_inds = sampling_result.pos_inds
        if pos_inds.numel() > 0:
            neg_inds = sampling_result.neg_inds
            pos_assigned_gt_inds = sampling_result.pos_assigned_gt_inds
            pos_gt_bboxes = sampling_result.pos_gt_bboxes
            gt_ignore_mask = gt_ignore_masks_list
            if gt_ignore_mask is not None:
                ignored_matches = gt_ignore_mask[pos_assigned_gt_inds].to(
                    torch.bool
                )
                ignored_query_inds = pos_inds[ignored_matches]
                keep_matches = ~ignored_matches
                pos_inds = pos_inds[keep_matches]
                pos_assigned_gt_inds = pos_assigned_gt_inds[keep_matches]
                pos_gt_bboxes = pos_gt_bboxes[keep_matches]

                if ignored_query_inds.numel() > 0:
                    ignored_query_mask = torch.zeros(
                        num_bboxes, dtype=torch.bool, device=bbox_pred.device
                    )
                    ignored_query_mask[ignored_query_inds] = True
                    neg_inds = neg_inds[~ignored_query_mask[neg_inds]]

            global_pos_inds_list.append(pos_inds + i * num_queries)
            all_assigned_labels_list.append(gt_labels_list[i][pos_assigned_gt_inds])
            all_pos_assigned_gt_inds_list_data.append(pos_assigned_gt_inds)
            all_pos_gt_bboxes_list.append(pos_gt_bboxes)

    # Batch scatter writes for all samples with positive matches
    if global_pos_inds_list:
        global_pos_inds = torch.cat(global_pos_inds_list)
        all_assigned_labels = torch.cat(all_assigned_labels_list)
        all_pos_gt_bboxes = torch.cat(all_pos_gt_bboxes_list)

        all_labels_flat = all_labels.view(-1)
        all_labels_flat[global_pos_inds] = all_assigned_labels
        all_bbox_weights_flat = all_bbox_weights.view(-1, total_query_dim)
        all_bbox_weights_flat[global_pos_inds] = 1.0
        all_bbox_targets_flat = all_bbox_targets.view(-1, self.code_size - 1)
        all_bbox_targets_flat[global_pos_inds] = all_pos_gt_bboxes.to(dtype)

        if self.enable_near_loss_weight:
            bt = all_bbox_targets
            mask = (bt[:, :, 1:2] > self.near_dist_range[0]) & \
                    (bt[:, :, 1:2] < self.near_dist_range[1]) & \
                    (bt[:, :, 0:1] > self.near_dist_range[2]) & \
                    (bt[:, :, 0:1] < self.near_dist_range[3])
            near_dist_weight = torch.ones_like(all_bbox_weights[..., :1])
            near_dist_weight[mask] = self.near_dist_weight
            all_bbox_weights *= near_dist_weight

        if self.dist_loss_weight:
            all_pos_assigned = torch.cat(all_pos_assigned_gt_inds_list_data)
            all_gt_bboxes = torch.cat(gt_bboxes_list)
            dist_w = (torch.sqrt(
                all_gt_bboxes[all_pos_assigned, 0] ** 2 +
                all_gt_bboxes[all_pos_assigned, 1] ** 2
            ) / 200).unsqueeze(-1)
            all_bbox_weights_flat[global_pos_inds] += dist_w

        if 'label_weights' in self.train_cfg:
            label_weights = torch.tensor(
                self.train_cfg['label_weights'], device=device)
            pos_label_w = label_weights[all_labels_flat[global_pos_inds]].unsqueeze(-1)
            all_bbox_weights_flat[global_pos_inds] *= pos_label_w

    # Light per-sample list collection
    for sampling_result in batched_result:
        pos_inds_list.append(sampling_result.pos_inds)
        neg_inds_list.append(sampling_result.neg_inds)
        pos_assigned_gt_inds_list.append(sampling_result.pos_assigned_gt_inds)
    
    num_total_pos = sum(inds.numel() for inds in pos_inds_list)
    num_total_neg = sum(inds.numel() for inds in neg_inds_list)
    
    # Filter weights based on exist_mo_gt flag
    for i in range(num_imgs):
        if img_metas[i].get('exist_mo_gt', 1) == 0:
            all_label_weights[i].zero_()
            all_bbox_weights[i].zero_()
    
    # 修改：用 split(1, dim=0) 代替 list(tensor)
    # split 是单次 NPU 视图操作（基于 narrow），不产生逐行 select 调用
    # 原代码 list(all_labels) 调用 __iter__ → unbind → N 次 select，产生 1430 次小算子
    labels_list = [t.squeeze(0) for t in all_labels.split(1, dim=0)]
    label_weights_list = [t.squeeze(0) for t in all_label_weights.split(1, dim=0)]
    bbox_targets_list = [t.squeeze(0) for t in all_bbox_targets.split(1, dim=0)]
    bbox_weights_list = [t.squeeze(0) for t in all_bbox_weights.split(1, dim=0)]
    
    return (labels_list, label_weights_list, bbox_targets_list,
            bbox_weights_list, num_total_pos, num_total_neg,
            pos_inds_list, pos_assigned_gt_inds_list)

def get_dn_targets_patch(self, gt_bboxes_list: list,
                    gt_labels_list: list,
                    batch_img_metas: dict, dn_meta: Dict[str,int],
                    gt_ignore_masks_list: list = None) -> tuple:
    """Get targets in denoising part for a batch of images.

    Args:
        batch_gt_instances (list[:obj:`InstanceData`]): Batch of
            gt_instance. It usually includes ``bboxes`` and ``labels``
            attributes.
        batch_img_metas (list[dict]): Meta information of each image, e.g.,
            image size, scaling factor, etc.
        dn_meta (Dict[str, int]): The dictionary saves information about
            group collation, including 'num_denoising_queries' and
            'num_denoising_groups'. It will be used for split outputs of
            denoising and matching parts and loss calculation.

    Returns:
        tuple: a tuple containing the following targets.

        - labels_list (list[Tensor]): Labels for all images.
        - label_weights_list (list[Tensor]): Label weights for all images.
        - bbox_targets_list (list[Tensor]): BBox targets for all images.
        - bbox_weights_list (list[Tensor]): BBox weights for all images.
        - num_total_pos (int): Number of positive samples in all images.
        - num_total_neg (int): Number of negative samples in all images.
    """
    if gt_ignore_masks_list is None:
        gt_ignore_mask_args = [None for _ in range(len(gt_labels_list))]
    else:
        assert len(gt_ignore_masks_list) == len(gt_labels_list)
        gt_ignore_mask_args = list(gt_ignore_masks_list)

    num_groups = dn_meta['num_denoising_groups']
    num_denoising_queries = dn_meta['num_denoising_queries']
    num_queries_each_group = int(num_denoising_queries / num_groups)
    num_imgs = len(gt_labels_list)
    pred_dim = gt_bboxes_list[0].shape[-1]
    device = gt_bboxes_list[0].device

    labels_list = []
    label_weights_list = []
    bbox_targets_list = []
    bbox_weights_list = []
    num_total_pos = 0
    num_total_neg = 0

    for i in range(num_imgs):
        gt_bboxes = gt_bboxes_list[i]
        gt_labels = gt_labels_list[i]
        gt_ignore_mask = gt_ignore_mask_args[i]
        if gt_ignore_mask is not None:
            gt_ignore_mask = gt_ignore_mask.to(
                device=gt_labels.device, dtype=torch.bool
            )

        n_gt = len(gt_labels)

        if n_gt > 0:
            t = torch.arange(n_gt, dtype=torch.long, device=device)
            t = t.unsqueeze(0).repeat(num_groups, 1)
            pos_assigned_gt_inds = t.flatten()
            pos_inds = torch.arange(
                num_groups, dtype=torch.long, device=device)
            pos_inds = pos_inds.unsqueeze(1) * num_queries_each_group + t
            pos_inds = pos_inds.flatten()
        else:
            pos_inds = pos_assigned_gt_inds = \
                gt_bboxes.new_tensor([], dtype=torch.long)
        
        neg_inds = pos_inds + num_queries_each_group // 2

        # label targets
        labels = gt_bboxes.new_full((num_denoising_queries,),
                                    self.num_classes,
                                    dtype=torch.long)
        if n_gt > 0:
            labels[pos_inds] = gt_labels[pos_assigned_gt_inds]
        label_weights = gt_bboxes.new_ones(num_denoising_queries)

        # bbox targets
        bbox_targets = torch.zeros(
            num_denoising_queries, pred_dim, device=device)
        bbox_weights = torch.zeros(
            num_denoising_queries, pred_dim, device=device)
        if n_gt > 0:
            bbox_weights[pos_inds] = 1.0
            bbox_targets[pos_inds] = gt_bboxes.repeat([num_groups, 1])
        
        if gt_ignore_mask is not None and pos_inds.shape[0] > 0:
            ignored_matches = gt_ignore_mask[pos_assigned_gt_inds].to(
                torch.bool
            )
            label_weights[pos_inds[ignored_matches]] = 0.0
            bbox_weights[pos_inds[ignored_matches]] = 0.0
            if neg_inds.numel() > 0:
                label_weights[neg_inds[ignored_matches]] = 0.0

        # exist_mo_gt filter
        if batch_img_metas[i].get('exist_mo_gt', 1) == 0:
            label_weights = torch.zeros_like(label_weights)
            bbox_weights = torch.zeros_like(bbox_weights)

        num_total_pos += label_weights[pos_inds].gt(0).sum().item()
        num_total_neg += label_weights[neg_inds].gt(0).sum().item()

        labels_list.append(labels)
        label_weights_list.append(label_weights)
        bbox_targets_list.append(bbox_targets)
        bbox_weights_list.append(bbox_weights)

    return (labels_list, label_weights_list,
            bbox_targets_list, bbox_weights_list,
            num_total_pos, num_total_neg)

def furt3d_dino_head_mo_patch(root_module:ModuleType, options:Dict):
    if hasattr(root_module, "FUTR3DDINOHeadC3B"):
        if hasattr(root_module.FUTR3DDINOHeadC3B, "get_targets"):
            if is_same_functions( root_module.FUTR3DDINOHeadC3B.get_targets, get_targets ):
                print("20260920 FUTR3DDINOHeadC3B.get_targets patch sucess")
                root_module.FUTR3DDINOHeadC3B.get_targets_patch = get_targets_patch
            else:
                print("20260920 FUTR3DDINOHeadC3B.get_targets patch Failed, source code changes")
        else:
            root_module.FUTR3DDINOHeadC3B.get_targets_patch = get_targets_patch
        
        if hasattr(root_module.FUTR3DDINOHeadC3B, "get_dn_targets"):
            if is_same_functions( root_module.FUTR3DDINOHeadC3B.get_dn_targets, get_dn_targets ):
                print("20260920 FUTR3DDINOHeadC3B.get_dn_targets patch sucess")
                root_module.FUTR3DDINOHeadC3B.get_dn_targets_patch = get_dn_targets_patch
            else:
                print("20260920 FUTR3DDINOHeadC3B.get_dn_targets patch Failed, source code changes")
        else:
            root_module.FUTR3DDINOHeadC3B.get_dn_targets_patch = get_dn_targets_patch


    else:
        raise AttributeError("projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head not found")

# ========== loss patch 开关 ==========
from ascend_adapter_xingche.tools.compare import is_same

def furt3d_dino_head_mo_check():
    try:
        from projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head import FUTR3DDINOHeadC3B
        ret = True
        if not is_same(FUTR3DDINOHeadC3B, "get_targets", get_targets, allow_missing=False):
            print("20260920 projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head.get_targets not equals. Failed")
            ret = False
        if not is_same(FUTR3DDINOHeadC3B, "get_dn_targets", get_dn_targets, allow_missing=False):
            print("20260920 projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head.get_dn_targets not equals. Faileds")
            ret = False
        if not is_same(FUTR3DDINOHeadC3B, "_get_dn_targets_single", _get_dn_targets_single, allow_missing=False):
            print("20260920 projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head._get_dn_targets_single not equals")
            ret = False
        if not is_same(FUTR3DDINOHeadC3B, "_get_target_single", _get_target_single, allow_missing=False):
            print("20260920 projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head._get_target_single not equals")
            ret = False
    except Exception as e:
        print(f"[20260920 furt3d_dino_head] check failed: {e}")
        ret = False
    print(f"[20260920 furt3d_dino_head] compare result = {ret}")
    return ret
