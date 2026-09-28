### 替换所有@cuda.jit和@torch.compile()
import torch
import types
import sys
from types import ModuleType
from typing import Dict

from mx_driving.patcher import PatcherBuilder, Patch

# om
from .mmdet_plugin.models.necks.fpn_with_mask import FPNWithMask_patch
from .mmdet_plugin.models.dense_heads.bvm_omseg_head import bvm_omseg_head_patch
from .mmdet_plugin.models.losses.bvm_omseg_loss import bvm_omseg_loss_patch

# occ
from .mmdet_plugin.models.dense_heads.simple_2docc_head_c3b import simple_2docc_head_c3b_patch
from .mmdet_plugin.models.utils.camera.distort_func import distort_func_patch 
from .mmdet_plugin.models.detectors.bevfusion import BEVFusion_patch
from .mmdet_plugin.models.voxel_encoders.utils import PFNLayer_patch_occ
#from .mmdet_plugin.models.detectors.bevfusion_e2e_homo_perception_planning import bevfusion_e2e_homo_perception_planning_occ_patch
from .mmdet_plugin.models.data_preprocessors.data_preprocessor_3d import data_preprocessor_3d_occ_patch
from .mmdet_plugin.models.dense_heads.simple_big_2docc_head_c3b import simple_big_2docc_head_c3b_patch
# mo
#from .mmdet_plugin.models.detectors.bevfusion_e2e_homo_perception_planning_mo import  bevfusion_e2e_homo_perception_planning_mo_patch
from .mmdet_plugin.models.task_modules.sequential.temp_spat_seq_fuser_mo import temp_spat_seq_fuser_mo_patch
from .mmdet_plugin.models.voxel_encoders.pillar_scatter_mo import pillar_scatter_mo_patch
#from .mmdet_plugin.models.data_preprocessors.data_preprocessor_3d_mo import data_preprocessor_3d_mo_patch
from .mmdet_plugin.models.losses.rotate_iou_loss_mo import rotate_iou_loss_mo_patch
# from .mmdet_plugin.engine.runner.mtl_loops_mo import mtl_loops_mo_patch
# from .mmdet_plugin.datasets.mtl_dataloader_mo import mtl_dataloader_mo_patch
from .mmdet_plugin.models.necks.volume_remapper_c3b_mo import VolumeRemapperC3B_mo_patch
from .mmdet_plugin.utils.logger_mo import logger_mo_patch
from .mmdet_plugin.datasets.transforms.transforms_e2e import transforms_e2e_mo_patch


from .mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head_mo import (
    furt3d_dino_head_mo_patch, furt3d_dino_head_mo_check)
from .mmdet_plugin.models.task_modules.futr3d.futr3d_dino_pred_head_mo import (
    futr3d_dino_pred_head_mo_patch, futr3d_dino_pred_head_mo_check)
from .mmdet_plugin.models.task_modules.samplers.pseudo_sampler_mm2_mo import (
    pseudo_sampler_mm2_mo_patch, pseudo_sampler_mm2_mo_check)
from .mmdet_plugin.models.utils.misc_mo import (
    misc_mo_patch, misc_mo_check)
from .mmdet_plugin.models.task_modules.coders.utils import (
    HungarianAssigner3DFutr3d_mo_patch, HungarianAssigner3DFutr3d_mo_check)
from .mmdet_plugin.models.task_modules.assigners.match_cost_mm2_mo import (
    match_cost_mm2_mo_patch, match_cost_mm2_mo_check)

from .mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head_mo_20260920 import (
    furt3d_dino_head_mo_patch as furt3d_dino_head_mo_patch_20260920, 
    furt3d_dino_head_mo_check as furt3d_dino_head_mo_check_20260920)
from .mmdet_plugin.models.task_modules.futr3d.futr3d_dino_pred_head_mo_20260920 import (
    futr3d_dino_pred_head_mo_patch as futr3d_dino_pred_head_mo_patch_20260920, 
    futr3d_dino_pred_head_mo_check as futr3d_dino_pred_head_mo_check_20260920 )


def patch_loss( patcher_builder ):
    head_ok = furt3d_dino_head_mo_check()
    pred_ok = futr3d_dino_pred_head_mo_check()
    sampler_ok = pseudo_sampler_mm2_mo_check()
    misc_ok = misc_mo_check()
    assigner_ok = HungarianAssigner3DFutr3d_mo_check()
    match_cost_ok = match_cost_mm2_mo_check()
    if (head_ok and pred_ok and sampler_ok and misc_ok and assigner_ok and match_cost_ok):
        patcher_builder.add_module_patch("projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head", Patch(furt3d_dino_head_mo_patch)) \
            .add_module_patch("projects.c3b.mmdet_plugin.models.task_modules.futr3d.futr3d_dino_pred_head", Patch(futr3d_dino_pred_head_mo_patch)) \
            .add_module_patch("projects.e2e.mmdet_plugin.models.task_modules.samplers.pseudo_sampler_mm2", Patch(pseudo_sampler_mm2_mo_patch)) \
            .add_module_patch("projects.e2e.mmdet_plugin.models.utils.misc", Patch(misc_mo_patch)) \
            .add_module_patch("projects.e2e.mmdet_plugin.models.task_modules.coders.utils", Patch(HungarianAssigner3DFutr3d_mo_patch)) \
            .add_module_patch("projects.e2e.mmdet_plugin.models.task_modules.assigners.match_cost_mm2", Patch(match_cost_mm2_mo_patch))
        print(f"loss patch skip: head={head_ok}, pred={pred_ok}, sampler={sampler_ok}, misc={misc_ok}, assigner={assigner_ok}, match_cost={match_cost_ok}")
        return True
    head_ok = furt3d_dino_head_mo_check_20260920()
    pred_ok = futr3d_dino_pred_head_mo_check_20260920()
    if (head_ok and pred_ok and sampler_ok and misc_ok and assigner_ok and match_cost_ok):
        patcher_builder.add_module_patch("projects.c3b.mmdet_plugin.models.task_modules.futr3d.furt3d_dino_head", Patch(furt3d_dino_head_mo_patch_20260920)) \
            .add_module_patch("projects.c3b.mmdet_plugin.models.task_modules.futr3d.futr3d_dino_pred_head", Patch(futr3d_dino_pred_head_mo_patch_20260920)) \
            .add_module_patch("projects.e2e.mmdet_plugin.models.task_modules.samplers.pseudo_sampler_mm2", Patch(pseudo_sampler_mm2_mo_patch)) \
            .add_module_patch("projects.e2e.mmdet_plugin.models.utils.misc", Patch(misc_mo_patch)) \
            .add_module_patch("projects.e2e.mmdet_plugin.models.task_modules.coders.utils", Patch(HungarianAssigner3DFutr3d_mo_patch)) \
            .add_module_patch("projects.e2e.mmdet_plugin.models.task_modules.assigners.match_cost_mm2", Patch(match_cost_mm2_mo_patch))
        print(f"loss patch skip: head={head_ok}, pred={pred_ok}, sampler={sampler_ok}, misc={misc_ok}, assigner={assigner_ok}, match_cost={match_cost_ok}")
        return True
    return False
        

# 在这里调用所有patch
def generate_patcher_builder():
    print("generate_patcher_builder start")

    stagetwo_patcher_builder = (
        PatcherBuilder()
        # omseg
        .add_module_patch("projects.c3b.mmdet_plugin.models.necks.fpn_with_mask", Patch(FPNWithMask_patch))
        .add_module_patch("projects.perception.mmdet_plugin.models.dense_heads.bvm_omseg_head", Patch(bvm_omseg_head_patch))
        .add_module_patch("projects.perception.mmdet_plugin.models.losses.bvm_omseg_loss", Patch(bvm_omseg_loss_patch))

        # occ
        .add_module_patch("projects.e2e.mmdet_plugin.models.dense_heads.simple_2docc_head_c3b", Patch(simple_2docc_head_c3b_patch))
        .add_module_patch("projects.e2e.mmdet_plugin.models.dense_heads.simple_big_2docc_head_c3b", Patch(simple_big_2docc_head_c3b_patch))
        #########!!!.add_module_patch("projects.e2e.mmdet_plugin.models.detectors.bevfusion_e2e_homo_perception_planning", Patch(bevfusion_e2e_homo_perception_planning_occ_patch))
        .add_module_patch("projects.perception.mmdet_plugin.models.utils.camera.distort_func", Patch(distort_func_patch))
        .add_module_patch("projects.e2e.mmdet_plugin.models.detectors.bevfusion", Patch(BEVFusion_patch))
        .add_module_patch("projects.e2e.mmdet_plugin.models.data_preprocessors.data_preprocessor_3d", Patch(data_preprocessor_3d_occ_patch))        
        # mo
        #######!!!.add_module_patch("projects.e2e.mmdet_plugin.models.detectors.bevfusion_e2e_homo_perception_planning", Patch(bevfusion_e2e_homo_perception_planning_mo_patch))
        .add_module_patch("projects.e2e.mmdet_plugin.models.task_modules.sequential.temp_spat_seq_fuser", Patch(temp_spat_seq_fuser_mo_patch))
        .add_module_patch("projects.e2e.mmdet_plugin.models.voxel_encoders.pillar_scatter", Patch(pillar_scatter_mo_patch)) # AssertionError: pts pad shape err !
        ########.add_module_patch("projects.e2e.mmdet_plugin.models.data_preprocessors.data_preprocessor_3d", Patch(data_preprocessor_3d_mo_patch)) # ValueError: inputs must be on the npu device
        .add_module_patch("projects.e2e.mmdet_plugin.models.losses.rotate_iou_loss", Patch(rotate_iou_loss_mo_patch))
        .add_module_patch("projects.c3b.mmdet_plugin.models.necks.volume_remapper_c3b", Patch(VolumeRemapperC3B_mo_patch))
        .add_module_patch("projects.e2e.mmdet_plugin.utils.logger", Patch(logger_mo_patch))
        .add_module_patch("projects.e2e.mmdet_plugin.datasets.transforms.transforms_e2e", Patch(transforms_e2e_mo_patch))
    )
    if not patch_loss( stagetwo_patcher_builder ):
        print("loss patch Failed")
    
    return stagetwo_patcher_builder
