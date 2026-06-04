from typing import Dict, Union

import torch
import torch.nn as nn
from mmengine.registry import RUNNERS
from mmengine.runner import Runner

from project.mmdet3d_plugin.engine.dataloader import MultiTaskDataLoader


@RUNNERS.register_module()
class E2ERunner(Runner):
    def __init__(
        self,
        model: Union[nn.Module, Dict],
        work_dir: str,
        train_dataloader: Union[Dict, torch.utils.data.DataLoader],
        optim_wrapper: Union[Dict, torch.optim.Optimizer],
        train_cfg: Dict,
        val_dataloader: Union[Dict, torch.utils.data.DataLoader, None] = None,
        val_cfg: Dict = None,
        test_dataloader: Union[Dict, torch.utils.data.DataLoader, None] = None,
        test_cfg: Dict = None,
        val_evaluator: Union[Dict, object, None] = None,
        test_evaluator: Union[Dict, object, None] = None,
        data_preprocessor: Union[nn.Module, Dict, None] = None,
        load_from: str = None,
        resume: bool = False,
        auto_scale_lr: Union[Dict, bool, None] = None,
        default_hooks: Dict = None,
        custom_hooks: list = None,
        **kwargs,
    ):
        super().__init__(
            model=model,
            work_dir=work_dir,
            train_dataloader=train_dataloader,
            optim_wrapper=optim_wrapper,
            train_cfg=train_cfg,
            val_dataloader=val_dataloader,
            val_cfg=val_cfg,
            test_dataloader=test_dataloader,
            test_cfg=test_cfg,
            val_evaluator=val_evaluator,
            test_evaluator=test_evaluator,
            data_preprocessor=data_preprocessor,
            load_from=load_from,
            resume=resume,
            auto_scale_lr=auto_scale_lr,
            default_hooks=default_hooks,
            custom_hooks=custom_hooks,
            **kwargs,
        )

    def build_model(self, model: Union[nn.Module, Dict]) -> nn.Module:
        if isinstance(model, nn.Module):
            return model
        elif isinstance(model, dict):
            from project.mmdet3d_plugin.registry import MODELS
            model = MODELS.build(model)
            return model
        else:
            raise TypeError(f'model must be a nn.Module or dict, got {type(model)}')

    def build_dataloader(
        self,
        dataloader: Union[Dict, torch.utils.data.DataLoader],
        seed: int = None,
        diff_rank_seed: bool = False,
    ) -> Union[torch.utils.data.DataLoader, MultiTaskDataLoader]:
        """重写 build_dataloader 以支持多任务 DataLoader。

        如果配置是字典形式（多任务），则分别构建每个任务的 DataLoader
        并封装为 MultiTaskDataLoader 返回。否则使用默认逻辑。
        """
        if isinstance(dataloader, dict):
            task_loaders = {}
            for task_name, cfg in dataloader.items():
                task_loaders[task_name] = super().build_dataloader(cfg, seed, diff_rank_seed)
            return MultiTaskDataLoader(task_loaders)
        return super().build_dataloader(dataloader, seed, diff_rank_seed)
