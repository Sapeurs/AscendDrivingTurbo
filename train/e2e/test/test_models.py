import sys
import os
import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch

# 确保项目根目录在 sys.path 中
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from project.mmdet3d_plugin.models.detectors import E2EBaseModel


class DummyModule(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.linear = nn.Linear(10, 10)

    def forward(self, x):
        return x

    def loss(self, x, data_samples):
        return {'loss': x.mean()}


class TestE2EBaseModel:
    @pytest.fixture(autouse=True)
    def setup(self):
        # Mock MODELS.build to return DummyModule
        self.mock_build = patch('project.mmdet3d_plugin.models.detectors.e2e_base_model.MODELS.build')
        self.mock_build_cls = self.mock_build.start()
        self.mock_build_cls.side_effect = lambda cfg: DummyModule(cfg.get('type', 'Unknown'))
        yield
        self.mock_build.stop()

    def test_init_shared_modules(self):
        shared_cfg = {'backbone': {'type': 'SharedBackbone'}}
        task_cfgs = [
            {'type': 'TaskA', 'backbone': {'type': 'SharedBackbone', 'shared': True, 'shared_name': 'backbone'}},
        ]
        model = E2EBaseModel(tasks=task_cfgs, shared_modules=shared_cfg)
        assert 'backbone' in model.shared_modules
        assert model.task_models['TaskA'].image_backbone is model.shared_modules['backbone']

    def test_invalid_task_name(self):
        model = E2EBaseModel(tasks=[{'type': 'TaskA'}])
        with pytest.raises(ValueError, match="Invalid task_name"):
            model.loss(torch.randn(1, 10), task_name='InvalidTask')

    def test_train_step_accumulates_gradients(self):
        model = E2EBaseModel(tasks=[{'type': 'TaskA'}])
        
        # Mock optim_wrapper
        mock_optim = MagicMock()
        mock_data = {'inputs': torch.randn(1, 10)}
        
        # Run train_step
        model.train_step(mock_data, mock_optim, task_name='TaskA')
        
        # Verify backward is called, but step/zero_grad are NOT called here
        mock_optim.backward.assert_called_once()
        mock_optim.step.assert_not_called()
        mock_optim.zero_grad.assert_not_called()
