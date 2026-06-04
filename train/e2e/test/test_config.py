import sys
import os
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from mmengine.config import Config


class TestConfig:
    def test_entry_config_structure(self):
        config_path = os.path.join(
            os.path.dirname(__file__), 
            '..', 'project', 'configs', 'e2e', 'mo_occ_train', 'entry.py'
        )
        cfg = Config.fromfile(config_path)
        
        # Check runner_type
        assert cfg.runner_type == 'E2ERunner'
        
        # Check train_dataloader is dict
        assert isinstance(cfg.train_dataloader, dict)
        assert 'MoTask' in cfg.train_dataloader
        assert 'OccTask' in cfg.train_dataloader

    def test_model_config_inheritance(self):
        config_path = os.path.join(
            os.path.dirname(__file__), 
            '..', 'project', 'configs', 'e2e', 'mo_occ_train', 'model.py'
        )
        cfg = Config.fromfile(config_path)
        
        # Check model type
        assert cfg.model.type == 'E2EBaseModel'
        
        # Check shared_modules
        assert 'image_backbone' in cfg.model.shared_modules
        assert 'bev_encoder' in cfg.model.shared_modules
        
        # Check tasks list
        assert len(cfg.model.tasks) == 2
