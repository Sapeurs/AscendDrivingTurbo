import sys
import os
import pytest
import torch
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from project.mmdet3d_plugin.engine.loops import MultiTaskTrainLoop


class TestMultiTaskTrainLoop:
    @pytest.fixture(autouse=True)
    def setup(self):
        # Mock Runner
        self.mock_runner = MagicMock()
        self.mock_runner.model = MagicMock()
        self.mock_runner.model.train_step.return_value = {'loss': torch.tensor(1.0)}
        self.mock_runner.optim_wrapper = MagicMock()
        
        # Mock MultiTaskDataLoader
        self.mock_dataloader = MagicMock()
        self.mock_dataloader.task_names = ['TaskA', 'TaskB']
        self.mock_dataloader.__len__ = MagicMock(return_value=5)
        
        self.loop = MultiTaskTrainLoop(
            runner=self.mock_runner,
            dataloader=self.mock_dataloader,
            max_epochs=1
        )

    def test_run_iter_accumulates_gradients(self):
        self.loop.run_iter(idx=0)
        
        # train_step should be called for each task
        assert self.mock_runner.model.train_step.call_count == 2
        
        # step and zero_grad should be called ONCE after all tasks
        self.mock_runner.optim_wrapper.step.assert_called_once()
        self.mock_runner.optim_wrapper.zero_grad.assert_called_once()

    def test_hooks_called(self):
        self.loop.run_iter(idx=0)
        
        self.mock_runner.call_hook.assert_any_call('before_train_iter', batch_idx=0)
        self.mock_runner.call_hook.assert_any_call(
            'after_train_iter', 
            batch_idx=0, 
            outputs={'TaskA_loss': 1.0, 'TaskB_loss': 1.0}
        )
