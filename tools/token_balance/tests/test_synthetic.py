"""Tests for synthetic dataset generator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from token_balance.synthetic import generate_dataset, make_row, main


class TestMakeRow:
    def test_has_required_fields(self):
        rng = np.random.default_rng(42)
        row = make_row(rng, 0)
        assert "id" in row
        assert "text" in row
        assert "index" in row
        assert "_tokens_real" in row
        assert isinstance(row["_tokens_real"], int)
        assert row["_tokens_real"] >= 1

    def test_deterministic(self):
        rng1 = np.random.default_rng(99)
        rng2 = np.random.default_rng(99)
        r1 = make_row(rng1, 0)
        r2 = make_row(rng2, 0)
        assert r1 == r2


class TestGenerateDataset:
    def test_basic(self, tmp_path):
        meta = generate_dataset(str(tmp_path / "out"), num_samples=100, seed=0)
        assert meta["num_samples"] == 100

        samples_path = tmp_path / "out" / "samples.jsonl"
        truth_path = tmp_path / "out" / "truth.jsonl"
        meta_path = tmp_path / "out" / "meta.json"

        assert samples_path.exists()
        assert truth_path.exists()
        assert meta_path.exists()

        with open(samples_path) as f:
            lines = [l for l in f if l.strip()]
        assert len(lines) == 100

        for line in lines:
            row = json.loads(line)
            assert "id" in row
            assert "text" in row
            assert "_tokens_real" not in row

        with open(truth_path) as f:
            truth_lines = [l for l in f if l.strip()]
        assert len(truth_lines) == 100
        for line in truth_lines:
            t = json.loads(line)
            assert "id" in t
            assert "tokens_real" in t
            assert isinstance(t["tokens_real"], int)

    def test_determinism(self, tmp_path):
        d1 = tmp_path / "run1"
        d2 = tmp_path / "run2"
        generate_dataset(str(d1), num_samples=50, seed=42)
        generate_dataset(str(d2), num_samples=50, seed=42)

        with open(d1 / "samples.jsonl") as f1, open(d2 / "samples.jsonl") as f2:
            assert f1.read() == f2.read()

    def test_modality_coverage(self, tmp_path):
        meta = generate_dataset(str(tmp_path / "out"), num_samples=5000, seed=0)
        mc = meta["modality_counts"]
        assert "text" in mc
        assert "image" in mc
        assert "video" in mc
        assert "image_video" in mc
        assert mc["text"] > 0
        assert mc["image"] > 0
        assert mc["video"] > 0
        assert mc["image_video"] > 0

    def test_no_truth(self, tmp_path):
        meta = generate_dataset(str(tmp_path / "out"), num_samples=10, seed=0, with_truth=False)
        assert not meta["with_truth"]
        truth_path = tmp_path / "out" / "truth.jsonl"
        with open(truth_path) as f:
            lines = [l for l in f if l.strip()]
        assert len(lines) == 0


class TestMain:
    def test_cli(self, tmp_path):
        out_dir = str(tmp_path / "cli_out")
        main(["--out", out_dir, "--num-samples", "20", "--seed", "7"])
        p = Path(out_dir)
        assert (p / "samples.jsonl").exists()
        assert (p / "truth.jsonl").exists()
        assert (p / "meta.json").exists()

        with open(p / "samples.jsonl") as f:
            lines = [l for l in f if l.strip()]
        assert len(lines) == 20
