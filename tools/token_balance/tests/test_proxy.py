from __future__ import annotations

import math
import sys
import textwrap

import pytest

from token_balance.config import ProxyConfig
from token_balance.estimate.proxy import (
    PROXY_ESTIMATORS,
    QwenProxyEstimator,
    count_cjk,
    estimate_sample,
    estimate_text_tokens,
    get_estimator,
    pre_resize,
    smart_resize,
)
from token_balance.models import EstimateRecord, MediaItem, Sample



class TestPreResize:
    def test_cap_applies_to_long_side(self):
        assert pre_resize(2000, 1000, 1000, 32) == (1000, 500)

    def test_null_cap_no_change(self):
        assert pre_resize(500, 300, None, 32) == (500, 300)

    def test_min_side_upscaling(self):
        assert pre_resize(20, 10, None, 32) == (64, 32)

    def test_aspect_preserved(self):
        w, h = pre_resize(800, 400, 400, 32)
        assert w / h == pytest.approx(800 / 400, abs=0.01)

    def test_cap_and_min_side_combined(self):
        w, h = pre_resize(2000, 100, 500, 64)
        assert h >= 64
        assert w / h == pytest.approx((2000 * 64 / 100) / 64, abs=0.1)



class TestSmartResize:
    def test_already_multiple_unchanged(self):
        h, w = smart_resize(1024, 768, 32, 3136, 12845056)
        assert h % 32 == 0 and w % 32 == 0
        assert (h, w) == (768, 1024)

    def test_exceeds_max_pixels_shrinks(self):
        h, w = smart_resize(4000, 3000, 32, 3136, 1_000_000)
        assert h % 32 == 0 and w % 32 == 0
        assert h * w <= 1_000_000

    def test_below_min_pixels_grows(self):
        h, w = smart_resize(32, 32, 32, 10000, 12845056)
        assert h % 32 == 0 and w % 32 == 0
        assert h * w >= 10000

    def test_tiny_clamped_to_factor(self):
        h, w = smart_resize(1, 1, 32, 3136, 12845056)
        assert h >= 32 and w >= 32
        assert h % 32 == 0 and w % 32 == 0

    def test_aspect_ratio_over_200_raises(self):
        with pytest.raises(ValueError, match="aspect ratio"):
            smart_resize(32, 10000, 32, 3136, 12845056)

    def test_rounding_to_factor(self):
        h, w = smart_resize(50, 50, 32, 3136, 12845056)
        assert h % 32 == 0 and w % 32 == 0
        assert h == 64 and w == 64



class TestTextTokens:
    def test_pure_cjk_count(self):
        assert count_cjk("你好世界") == 4

    def test_mixed_cjk_english(self):
        assert estimate_text_tokens("你好hello") == math.ceil(2 + 5 / 4)

    def test_token_count_override(self):
        assert estimate_text_tokens("anything", token_count=100) == 100

    def test_fullwidth_punctuation_is_non_cjk(self):
        assert count_cjk("你好！") == 2
        assert estimate_text_tokens("你好！") == math.ceil(2 + 1 / 4)

    def test_empty_text(self):
        assert estimate_text_tokens("") == 0

    def test_token_count_zero_ignored(self):
        assert estimate_text_tokens("hello", token_count=0) == math.ceil(5 / 4)



class TestImageTokens:
    def _cfg(self, **kw):
        defaults = dict(min_media_tokens=1)
        defaults.update(kw)
        return ProxyConfig(**defaults)

    def test_known_1024x768(self):
        cfg = self._cfg()
        est = QwenProxyEstimator(cfg)
        item = MediaItem(kind="image", width=1024, height=768)
        sample = Sample(sample_id="s1", index=0, modality="image", images=[item])
        result = est.estimate(sample)
        assert result["image_tokens"] == 768

    def test_missing_resolution_default(self):
        cfg = self._cfg(default_image_tokens=256)
        est = QwenProxyEstimator(cfg)
        item = MediaItem(kind="image")
        sample = Sample(sample_id="s2", index=1, modality="image", images=[item])
        result = est.estimate(sample)
        assert result["image_tokens"] == 256

    def test_min_media_tokens_floor(self):
        cfg = self._cfg(min_media_tokens=500, default_image_tokens=500)
        est = QwenProxyEstimator(cfg)
        item = MediaItem(kind="image", width=32, height=32)
        sample = Sample(sample_id="s3", index=2, modality="image", images=[item])
        result = est.estimate(sample)
        assert result["image_tokens"] >= 500



class TestVideoTokens:
    def test_temporal_scaling(self):
        cfg_a = ProxyConfig(temporal_patch_size=2, default_video_frames=8)
        cfg_b = ProxyConfig(temporal_patch_size=1, default_video_frames=8)
        item = MediaItem(kind="video", width=256, height=256, frames=8)
        s = Sample(sample_id="v1", index=0, modality="video", videos=[item])
        tok_a = QwenProxyEstimator(cfg_a).estimate(s)["video_tokens"]
        tok_b = QwenProxyEstimator(cfg_b).estimate(s)["video_tokens"]
        assert tok_b == tok_a * 2

    def test_unknown_frames_uses_default(self):
        cfg = ProxyConfig(default_video_frames=8, temporal_patch_size=2)
        est = QwenProxyEstimator(cfg)
        item = MediaItem(kind="video", width=256, height=256)
        sample = Sample(sample_id="v2", index=1, modality="video", videos=[item])
        result = est.estimate(sample)
        frame_tok = QwenProxyEstimator(cfg)._image_tokens(
            MediaItem(kind="image", width=256, height=256)
        )
        expected = frame_tok * math.ceil(8 / 2)
        assert result["video_tokens"] == expected

    def test_missing_resolution_default_frame_tokens(self):
        cfg = ProxyConfig(default_image_tokens=128, temporal_patch_size=2, default_video_frames=6)
        est = QwenProxyEstimator(cfg)
        item = MediaItem(kind="video", frames=6)
        sample = Sample(sample_id="v3", index=2, modality="video", videos=[item])
        result = est.estimate(sample)
        assert result["video_tokens"] == 128 * math.ceil(6 / 2)



class TestEstimatorIntegration:
    def test_estimate_record_fields(self):
        cfg = ProxyConfig()
        sample = Sample(
            sample_id="x1",
            index=0,
            modality="image",
            text="hello",
            images=[MediaItem(kind="image", width=1024, height=768)],
            dataset="ds1",
        )
        rec = estimate_sample(sample, cfg, stratum="train")
        assert isinstance(rec, EstimateRecord)
        assert rec.sample_id == "x1"
        assert rec.stratum == "train"
        assert rec.dataset == "ds1"
        assert rec.tokens_proxy == rec.text_tokens + rec.image_tokens + rec.video_tokens

    def test_determinism(self):
        cfg = ProxyConfig()
        sample = Sample(
            sample_id="d1",
            index=0,
            modality="image",
            text="test",
            images=[MediaItem(kind="image", width=640, height=480)],
        )
        r1 = QwenProxyEstimator(cfg).estimate(sample)
        r2 = QwenProxyEstimator(cfg).estimate(sample)
        assert r1 == r2

    def test_bad_geometry_fallback(self):
        cfg = ProxyConfig(default_image_tokens=256)
        est = QwenProxyEstimator(cfg)
        item = MediaItem(kind="image", width=1, height=100000)
        sample = Sample(sample_id="bad", index=0, modality="image", images=[item])
        result = est.estimate(sample)
        assert result["is_bad"] is True
        assert result["error"]
        assert result["image_tokens"] == 256



class TestRegistryCustom:
    def test_qwen_registered(self):
        assert "qwen" in PROXY_ESTIMATORS

    def test_get_estimator_built_in(self):
        cfg = ProxyConfig(estimator="qwen")
        est = get_estimator(cfg)
        assert isinstance(est, QwenProxyEstimator)

    def test_custom_plugin(self, tmp_path):
        mod_file = tmp_path / "my_est.py"
        mod_file.write_text(
            textwrap.dedent("""\
            class _Est:
                def __init__(self, cfg):
                    self.cfg = cfg
                def estimate(self, sample):
                    return {
                        "text_tokens": 42,
                        "image_tokens": 0,
                        "video_tokens": 0,
                        "tokens_proxy": 42,
                        "is_bad": False,
                        "error": "",
                    }

            def make(cfg):
                return _Est(cfg)
            """)
        )
        sys.path.insert(0, str(tmp_path))
        try:
            cfg = ProxyConfig(estimator="custom:my_est:make")
            est = get_estimator(cfg)
            sample = Sample(sample_id="c1", index=0, modality="text", text="hi")
            result = est.estimate(sample)
            assert result["tokens_proxy"] == 42
        finally:
            sys.path.pop(0)
            sys.modules.pop("my_est", None)
