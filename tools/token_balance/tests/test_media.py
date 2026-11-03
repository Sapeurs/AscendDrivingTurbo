"""Tests for media layer: image_backend, video_backend, loader."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from token_balance.config import MediaConfig
from token_balance.errors import MediaFatalError
from token_balance.models import MediaItem, Sample
from token_balance.media.image_backend import image_size
from token_balance.media.video_backend import video_meta
from token_balance.media.loader import probe_item, probe_sample, probe_samples


class TestImageBackend:
    def test_real_png(self, tmp_path):
        p = tmp_path / "test.png"
        Image.new("RGB", (320, 240)).save(str(p))
        assert image_size(str(p)) == (320, 240)

    def test_missing_file(self):
        with pytest.raises(MediaFatalError):
            image_size("/nonexistent/path.png")


class TestVideoBackend:
    def test_no_backend_raises(self):
        with patch.dict(sys.modules, {"av": None, "decord": None}):
            with pytest.raises(MediaFatalError, match="no video backend"):
                video_meta("/fake.mp4")


class TestProbeItem:
    def test_metadata_complete_no_disk(self, tmp_path):
        item = MediaItem(kind="image", path="/nonexistent/x.png", width=224, height=224)
        media_cfg = MediaConfig(root="")

        def fail_image_size(p):
            raise RuntimeError("should not be called")

        with patch("token_balance.media.loader.image_size", side_effect=fail_image_size):
            result, err = probe_item(item, media_cfg)
        assert err is None
        assert result.width == 224
        assert result.height == 224

    def test_real_png_probe(self, tmp_path):
        p = tmp_path / "real.png"
        Image.new("RGB", (640, 480)).save(str(p))
        item = MediaItem(kind="image", path=str(p))
        media_cfg = MediaConfig(root="")
        result, err = probe_item(item, media_cfg)
        assert err is None
        assert result.width == 640
        assert result.height == 480

    def test_missing_file_non_strict(self, tmp_path):
        item = MediaItem(kind="image", path=str(tmp_path / "missing.png"))
        media_cfg = MediaConfig(root="")
        result, err = probe_item(item, media_cfg, strict=False)
        assert err is not None
        assert "failed to probe" in err

    def test_missing_file_strict(self, tmp_path):
        item = MediaItem(kind="image", path=str(tmp_path / "missing.png"))
        media_cfg = MediaConfig(root="")
        with pytest.raises(MediaFatalError):
            probe_item(item, media_cfg, strict=True)

    def test_relative_path_with_root(self, tmp_path):
        p = tmp_path / "sub" / "img.png"
        p.parent.mkdir()
        Image.new("RGB", (100, 100)).save(str(p))
        item = MediaItem(kind="image", path="sub/img.png")
        media_cfg = MediaConfig(root=str(tmp_path))
        result, err = probe_item(item, media_cfg)
        assert err is None
        assert result.width == 100

    def test_custom_loader(self, tmp_path):
        def my_loader(item, media_cfg):
            return {"width": 999, "height": 888}

        item = MediaItem(kind="image", path="fake.png")
        media_cfg = MediaConfig(loader="custom:__not_used__")

        with patch("token_balance.media.loader.load_object", return_value=my_loader):
            with patch("token_balance.media.loader.is_custom", return_value=True):
                result, err = probe_item(item, media_cfg)
        assert err is None
        assert result.width == 999
        assert result.height == 888


class TestProbeSample:
    def test_marks_bad_on_error(self, tmp_path):
        sample = Sample(
            sample_id="s1", index=0, modality="image",
            images=[MediaItem(kind="image", path=str(tmp_path / "nope.png"))],
        )
        media_cfg = MediaConfig(root="")
        errs = probe_sample(sample, media_cfg, strict=False)
        assert len(errs) > 0
        assert sample.is_bad
        assert sample.error


class TestProbeSamples:
    def test_count_failures(self, tmp_path):
        samples = [
            Sample(
                sample_id="s1", index=0, modality="image",
                images=[MediaItem(kind="image", path=str(tmp_path / "nope1.png"))],
            ),
            Sample(
                sample_id="s2", index=1, modality="image",
                images=[MediaItem(kind="image", path=str(tmp_path / "nope2.png"))],
            ),
            Sample(
                sample_id="s3", index=2, modality="text",
            ),
        ]
        media_cfg = MediaConfig(root="")
        failures = probe_samples(samples, media_cfg, strict=False)
        assert failures == 2
