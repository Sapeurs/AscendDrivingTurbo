"""Tests for token_balance.calibrate package."""

from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from token_balance.calibrate import (
    CALIBRATORS,
    LinearModel,
    MultiplicativeModel,
    apply_calibration,
    assign_stratum,
    fit_calibration,
    frame_bucket,
    kendall,
    load_calibration,
    mape,
    res_bucket,
    save_calibration,
    spearman,
    stratified_sample,
)
from token_balance.calibrate.calibration import _resolve_model
from token_balance.config import CalibrationConfig, SamplingConfig
from token_balance.errors import ConfigError
from token_balance.models import EstimateRecord, MediaItem, Sample


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _make_record(
    sample_id: str = "s1",
    index: int = 0,
    modality: str = "image",
    stratum: str = "dataset=default|modality=image",
    dataset: str = "default",
    tokens_proxy: int = 100,
    tokens_real: float | None = 100.0,
) -> EstimateRecord:
    return EstimateRecord(
        sample_id=sample_id,
        index=index,
        modality=modality,
        stratum=stratum,
        dataset=dataset,
        tokens_proxy=tokens_proxy,
        tokens_real=tokens_real,
    )


def _make_sample(
    images: list[MediaItem] | None = None,
    videos: list[MediaItem] | None = None,
    dataset: str = "default",
    modality: str = "image",
) -> Sample:
    return Sample(
        sample_id="s1",
        index=0,
        modality=modality,
        images=images or [],
        videos=videos or [],
        dataset=dataset,
    )


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------

class TestMetrics:
    def test_spearman_monotone(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        assert spearman(x, y) == pytest.approx(1.0)

    def test_spearman_reverse(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [10.0, 8.0, 6.0, 4.0, 2.0]
        assert spearman(x, y) == pytest.approx(-1.0)

    def test_spearman_none_short(self):
        assert spearman([1.0], [2.0]) is None

    def test_spearman_none_constant(self):
        assert spearman([1.0, 1.0, 1.0], [2.0, 3.0, 4.0]) is None

    def test_kendall_monotone(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [2.0, 4.0, 6.0, 8.0, 10.0]
        assert kendall(x, y) == pytest.approx(1.0)

    def test_kendall_reverse(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        y = [10.0, 8.0, 6.0, 4.0, 2.0]
        assert kendall(x, y) == pytest.approx(-1.0)

    def test_kendall_none_short(self):
        assert kendall([1.0], [2.0]) is None

    def test_kendall_none_constant(self):
        assert kendall([5.0, 5.0], [1.0, 2.0]) is None

    def test_mape_known(self):
        y_true = [100.0, 200.0, 300.0]
        y_pred = [110.0, 190.0, 330.0]
        expected = (10 / 100 + 10 / 200 + 30 / 300) / 3
        assert mape(y_true, y_pred) == pytest.approx(expected)

    def test_mape_none_no_valid(self):
        assert mape([0.0, 0.0], [1.0, 2.0]) is None

    def test_mape_skips_zero_true(self):
        y_true = [0.0, 100.0]
        y_pred = [50.0, 110.0]
        assert mape(y_true, y_pred) == pytest.approx(10 / 100)


# ---------------------------------------------------------------------------
# strata
# ---------------------------------------------------------------------------

class TestStrata:
    def test_res_bucket_none(self):
        s = _make_sample()
        assert res_bucket(s) == "none"

    def test_res_bucket_unknown(self):
        s = _make_sample(images=[MediaItem(kind="image", width=None, height=100)])
        assert res_bucket(s) == "unknown"

    def test_res_bucket_boundaries(self):
        for long_side, expected in [
            (256, "<=256"),
            (512, "<=512"),
            (1024, "<=1024"),
            (2048, "<=2048"),
            (2049, ">2048"),
        ]:
            s = _make_sample(images=[MediaItem(kind="image", width=long_side, height=long_side)])
            assert res_bucket(s) == expected

    def test_res_bucket_mixed_media(self):
        s = _make_sample(
            images=[MediaItem(kind="image", width=200, height=200)],
            videos=[MediaItem(kind="video", width=600, height=400, frames=4)],
        )
        assert res_bucket(s) == "<=1024"

    def test_frame_bucket_none(self):
        s = _make_sample()
        assert frame_bucket(s) == "none"

    def test_frame_bucket_no_videos(self):
        s = _make_sample(images=[MediaItem(kind="image", width=100, height=100)])
        assert frame_bucket(s) == "none"

    def test_frame_bucket_unknown(self):
        s = _make_sample(videos=[MediaItem(kind="video", width=100, height=100, frames=None)])
        assert frame_bucket(s) == "unknown"

    def test_frame_bucket_boundaries(self):
        for frames, expected in [(8, "<=8"), (32, "<=32"), (33, ">32")]:
            s = _make_sample(videos=[MediaItem(kind="video", width=100, height=100, frames=frames)])
            assert frame_bucket(s) == expected

    def test_assign_stratum_default(self):
        s = _make_sample()
        cfg = SamplingConfig(strata=["dataset", "modality"])
        assert assign_stratum(s, cfg) == "dataset=default|modality=image"

    def test_assign_stratum_all_keys(self):
        s = _make_sample(
            images=[MediaItem(kind="image", width=800, height=600)],
            videos=[MediaItem(kind="video", width=100, height=100, frames=4)],
        )
        cfg = SamplingConfig()
        result = assign_stratum(s, cfg)
        assert "dataset=default" in result
        assert "modality=image" in result
        assert "res_bucket=<=1024" in result
        assert "frame_bucket=<=8" in result

    def test_assign_stratum_disabled_keys(self):
        s = _make_sample()
        cfg = SamplingConfig(strata=["modality"])
        assert assign_stratum(s, cfg) == "modality=image"

    def test_assign_stratum_stable(self):
        s = _make_sample()
        cfg = SamplingConfig(strata=["dataset", "modality"])
        r1 = assign_stratum(s, cfg)
        r2 = assign_stratum(s, cfg)
        assert r1 == r2

    def test_assign_stratum_unknown_key_raises(self):
        s = _make_sample()
        cfg = SamplingConfig(strata=["nonexistent"])
        with pytest.raises(ConfigError):
            assign_stratum(s, cfg)


# ---------------------------------------------------------------------------
# sampler
# ---------------------------------------------------------------------------

class TestSampler:
    def test_determinism(self):
        records = [_make_record(sample_id=f"s{i}", index=i, tokens_real=100.0 + i) for i in range(20)]
        cfg = SamplingConfig(per_stratum=10, seed=42)
        r1 = stratified_sample(records, cfg)
        r2 = stratified_sample(records, cfg)
        assert [r.sample_id for r in r1] == [r.sample_id for r in r2]

    def test_per_stratum_cap(self):
        records = [_make_record(sample_id=f"s{i}", index=i, tokens_real=100.0) for i in range(50)]
        cfg = SamplingConfig(per_stratum=5)
        result = stratified_sample(records, cfg)
        assert len(result) == 5

    def test_only_real_records(self):
        records = [
            _make_record(sample_id="s1", tokens_real=100.0),
            _make_record(sample_id="s2", tokens_real=None),
            _make_record(sample_id="s3", tokens_real=0.0),
            _make_record(sample_id="s4", tokens_real=200.0),
        ]
        cfg = SamplingConfig(per_stratum=100)
        result = stratified_sample(records, cfg, require_real=True)
        assert len(result) == 2
        assert all(r.tokens_real is not None and r.tokens_real > 0 for r in result)

    def test_multiple_strata(self):
        records = [
            _make_record(sample_id=f"a{i}", index=i, stratum="stratum_a", tokens_real=100.0)
            for i in range(10)
        ] + [
            _make_record(sample_id=f"b{i}", index=i, stratum="stratum_b", tokens_real=200.0)
            for i in range(10)
        ]
        cfg = SamplingConfig(per_stratum=3)
        result = stratified_sample(records, cfg)
        assert len(result) == 6
        strata_seen = {r.stratum for r in result}
        assert strata_seen == {"stratum_a", "stratum_b"}

    def test_sorted_stratum_order(self):
        records = [
            _make_record(sample_id="z1", stratum="z_stratum", tokens_real=100.0),
            _make_record(sample_id="a1", stratum="a_stratum", tokens_real=100.0),
        ]
        cfg = SamplingConfig(per_stratum=10)
        result = stratified_sample(records, cfg)
        assert result[0].stratum == "a_stratum"
        assert result[1].stratum == "z_stratum"


# ---------------------------------------------------------------------------
# multiplicative model
# ---------------------------------------------------------------------------

class TestMultiplicative:
    def test_fit_k(self):
        model = MultiplicativeModel()
        pairs = [(float(i), 3.0 * float(i)) for i in range(1, 101)]
        params = model.fit(pairs)
        assert params["k"] == pytest.approx(3.0, abs=1e-9)

    def test_apply_mape_zero(self):
        model = MultiplicativeModel()
        pairs = [(float(i), 3.0 * float(i)) for i in range(1, 51)]
        params = model.fit(pairs)
        proxy_vals = [p[0] for p in pairs]
        real_vals = [p[1] for p in pairs]
        pred_vals = [model.apply(x, params) for x in proxy_vals]
        assert mape(real_vals, pred_vals) == pytest.approx(0.0, abs=1e-12)

    def test_spearman_stays_one(self):
        model = MultiplicativeModel()
        pairs = [(float(i), 3.0 * float(i)) for i in range(1, 51)]
        params = model.fit(pairs)
        proxy_vals = [p[0] for p in pairs]
        pred_vals = [model.apply(x, params) for x in proxy_vals]
        assert spearman(proxy_vals, pred_vals) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# linear model
# ---------------------------------------------------------------------------

class TestLinear:
    def test_fit_ab(self):
        model = LinearModel()
        pairs = [(float(i), 2.0 * float(i) + 50.0) for i in range(1, 101)]
        params = model.fit(pairs)
        assert params["a"] == pytest.approx(2.0, abs=1e-6)
        assert params["b"] == pytest.approx(50.0, abs=1e-6)

    def test_constant_proxy(self):
        model = LinearModel()
        pairs = [(5.0, 10.0), (5.0, 20.0), (5.0, 30.0)]
        params = model.fit(pairs)
        assert params["a"] == 0.0
        assert params["b"] == pytest.approx(20.0)


# ---------------------------------------------------------------------------
# fit_calibration / apply_calibration
# ---------------------------------------------------------------------------

class TestFitCalibration:
    def _make_records(self, n: int, k: float = 3.0, stratum: str = "s1") -> list[EstimateRecord]:
        return [
            _make_record(
                sample_id=f"s{i}",
                index=i,
                stratum=stratum,
                tokens_proxy=i + 1,
                tokens_real=k * (i + 1),
            )
            for i in range(n)
        ]

    def test_per_stratum_wins(self):
        records = self._make_records(20, k=2.0, stratum="a") + self._make_records(20, k=5.0, stratum="b")
        cfg = CalibrationConfig(model="multiplicative")
        sampling_cfg = SamplingConfig(min_samples_per_stratum=8)
        payload = fit_calibration(records, cfg, sampling_cfg)
        assert "a" in payload["strata"]
        assert "b" in payload["strata"]
        assert payload["strata"]["a"]["k"] == pytest.approx(2.0, abs=1e-9)
        assert payload["strata"]["b"]["k"] == pytest.approx(5.0, abs=1e-9)

    def test_small_stratum_falls_back(self):
        records = self._make_records(20, k=3.0, stratum="big") + self._make_records(3, k=7.0, stratum="tiny")
        cfg = CalibrationConfig(model="multiplicative")
        sampling_cfg = SamplingConfig(min_samples_per_stratum=8)
        payload = fit_calibration(records, cfg, sampling_cfg)
        assert "big" in payload["strata"]
        assert "tiny" not in payload["strata"]

    def test_missing_stratum_falls_back_to_global(self):
        records = self._make_records(30, k=3.0, stratum="known")
        cfg = CalibrationConfig(model="multiplicative")
        sampling_cfg = SamplingConfig(min_samples_per_stratum=8)
        payload = fit_calibration(records, cfg, sampling_cfg)

        unknown_record = _make_record(sample_id="u1", stratum="unknown_stratum", tokens_proxy=10, tokens_real=30.0)
        result = apply_calibration([unknown_record], payload)
        assert result[0].tokens_calibrated is not None
        assert result[0].tokens_calibrated == pytest.approx(30.0, abs=0.1)

    def test_apply_clamps_negatives(self):
        records = [_make_record(tokens_proxy=10, tokens_real=10.0)]
        payload = {
            "version": 1,
            "model": "multiplicative",
            "global": {"k": -2.0},
            "strata": {},
            "metrics": {},
            "counts": {"total": 1, "global": 1, "per_stratum": {}},
            "fallback_global": True,
        }
        result = apply_calibration(records, payload)
        assert result[0].tokens_calibrated == 0.0

    def test_apply_does_not_mutate(self):
        records = [_make_record(tokens_proxy=10, tokens_real=30.0)]
        original = copy.deepcopy(records)
        payload = {
            "version": 1,
            "model": "multiplicative",
            "global": {"k": 3.0},
            "strata": {},
            "metrics": {},
            "counts": {"total": 1, "global": 1, "per_stratum": {}},
            "fallback_global": True,
        }
        result = apply_calibration(records, payload)
        assert records[0].tokens_calibrated == original[0].tokens_calibrated
        assert result[0].tokens_calibrated is not None

    def test_no_usable_records_raises(self):
        records = [_make_record(tokens_proxy=0, tokens_real=10.0)]
        cfg = CalibrationConfig()
        sampling_cfg = SamplingConfig()
        with pytest.raises(ConfigError):
            fit_calibration(records, cfg, sampling_cfg)

    def test_json_serializable(self):
        records = self._make_records(20)
        cfg = CalibrationConfig()
        sampling_cfg = SamplingConfig(min_samples_per_stratum=8)
        payload = fit_calibration(records, cfg, sampling_cfg)
        json.dumps(payload)


# ---------------------------------------------------------------------------
# save / load
# ---------------------------------------------------------------------------

class TestSaveLoad:
    def test_roundtrip(self, tmp_path):
        payload = {
            "version": 1,
            "model": "multiplicative",
            "global": {"k": 3.0},
            "strata": {},
            "metrics": {"before": {}, "after": {}},
            "counts": {"total": 10, "global": 10, "per_stratum": {}},
            "fallback_global": True,
        }
        path = str(tmp_path / "calib.json")
        save_calibration(payload, path)
        loaded = load_calibration(path)
        assert loaded == payload

    def test_missing_file_raises(self):
        with pytest.raises(ConfigError):
            load_calibration("/nonexistent/path/calib.json")

    def test_invalid_json_raises(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("not json")
        with pytest.raises(ConfigError):
            load_calibration(str(path))

    def test_unsupported_version_raises(self, tmp_path):
        path = tmp_path / "v2.json"
        path.write_text(json.dumps({"version": 99}))
        with pytest.raises(ConfigError):
            load_calibration(str(path))


# ---------------------------------------------------------------------------
# custom plugin
# ---------------------------------------------------------------------------

class TestCustomPlugin:
    def test_custom_model(self, tmp_path):
        plugin_code = '''
class MyModel:
    def __init__(self, cfg=None):
        pass
    def fit(self, pairs):
        xs = [p[0] for p in pairs]
        ys = [p[1] for p in pairs]
        k = sum(x * y for x, y in pairs) / sum(x * x for x in xs)
        return {"k": k}
    def apply(self, x, params):
        return params["k"] * x

def factory(cfg=None):
    return MyModel(cfg)
'''
        plugin_dir = tmp_path / "plugin"
        plugin_dir.mkdir()
        (plugin_dir / "my_calib.py").write_text(plugin_code)
        sys.path.insert(0, str(plugin_dir))
        try:
            cfg = CalibrationConfig(model="custom:my_calib:factory")
            model = _resolve_model(cfg)
            pairs = [(float(i), 4.0 * float(i)) for i in range(1, 51)]
            params = model.fit(pairs)
            assert params["k"] == pytest.approx(4.0, abs=1e-9)
            assert model.apply(10.0, params) == pytest.approx(40.0)
        finally:
            sys.path.pop(0)
            sys.modules.pop("my_calib", None)
