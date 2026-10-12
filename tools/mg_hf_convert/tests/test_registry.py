import pytest

from mg_hf_convert.registry import REGISTRY, register_mapping, get_mapping, list_architectures
from mg_hf_convert.mapping.base import BaseMapping


class TestRegistryRegistration:
    def test_register_mapping_decorator(self):
        @register_mapping("test_arch_1")
        class TestMapping(BaseMapping):
            def hf_to_mg(self, state_dict, config):
                return state_dict
            
            def mg_to_hf(self, state_dict, config):
                return state_dict
        
        assert "test_arch_1" in REGISTRY
        assert callable(REGISTRY["test_arch_1"][0])
        assert callable(REGISTRY["test_arch_1"][1])

    def test_register_mapping_requires_methods(self):
        with pytest.raises(ValueError, match="must implement hf_to_mg and mg_to_hf"):
            @register_mapping("test_arch_invalid")
            class InvalidMapping:
                pass


class TestRegistryLookup:
    def test_get_mapping_found(self):
        @register_mapping("test_arch_2")
        class TestMapping(BaseMapping):
            def hf_to_mg(self, state_dict, config):
                return state_dict
            
            def mg_to_hf(self, state_dict, config):
                return state_dict
        
        hf_to_mg, mg_to_hf = get_mapping("test_arch_2")
        
        assert callable(hf_to_mg)
        assert callable(mg_to_hf)

    def test_get_mapping_missing(self):
        with pytest.raises(KeyError, match="Unknown architecture"):
            get_mapping("nonexistent_arch")

    def test_list_architectures(self):
        @register_mapping("test_arch_3")
        class TestMapping(BaseMapping):
            def hf_to_mg(self, state_dict, config):
                return state_dict
            
            def mg_to_hf(self, state_dict, config):
                return state_dict
        
        archs = list_architectures()
        
        assert "test_arch_3" in archs
        assert isinstance(archs, list)
        assert archs == sorted(archs)


class TestLlamaLikeRegistered:
    def test_llama_like_is_registered(self):
        from mg_hf_convert.mapping import llama_like
        
        assert "llama_like" in REGISTRY

    def test_llama_like_has_correct_methods(self):
        from mg_hf_convert.mapping import llama_like
        
        hf_to_mg, mg_to_hf = get_mapping("llama_like")
        
        assert callable(hf_to_mg)
        assert callable(mg_to_hf)
