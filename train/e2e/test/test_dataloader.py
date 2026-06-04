import sys
import os
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from project.mmdet3d_plugin.engine.dataloader import MultiTaskDataLoader


class TestMultiTaskDataLoader:
    def setup_method(self):
        # Create dummy datasets
        data_a = torch.randn(10, 3)
        data_b = torch.randn(5, 3)  # Different length
        self.loader_a = DataLoader(TensorDataset(data_a), batch_size=2)
        self.loader_b = DataLoader(TensorDataset(data_b), batch_size=2)
        
        self.multi_dl = MultiTaskDataLoader({
            'TaskA': self.loader_a,
            'TaskB': self.loader_b
        })

    def test_get_task_data(self):
        data = self.multi_dl.get_task_data('TaskA')
        assert isinstance(data, list)
        assert len(data) == 1
        assert data[0].shape == (2, 3)

    def test_auto_reset_iterator(self):
        # Exhaust TaskB (length 5, batch_size 2 -> 3 batches)
        for _ in range(3):
            self.multi_dl.get_task_data('TaskB')
        
        # Should reset and return data without error
        data = self.multi_dl.get_task_data('TaskB')
        assert data is not None

    def test_get_all_task_data(self):
        all_data = self.multi_dl.get_all_task_data()
        assert 'TaskA' in all_data
        assert 'TaskB' in all_data

    def test_len(self):
        # Length should be max of all loaders
        assert len(self.multi_dl) == max(len(self.loader_a), len(self.loader_b))
