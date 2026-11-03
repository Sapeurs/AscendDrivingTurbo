"""Tests for data layer: schema, reader, diagnose."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from token_balance.config import Config, DataConfig, SchemaConfig, MediaConfig
from token_balance.data.schema import (
    get_field,
    parse_frames,
    parse_resolution,
    to_sample,
)
from token_balance.data.reader import iter_raw_records, load_samples
from token_balance.data.diagnose import diagnose_dataset, render_diagnose_text
from token_balance.errors import SchemaError
from token_balance.models import Sample


class TestParseResolution:
    def test_list(self):
        assert parse_resolution([1920, 1080]) == (1920, 1080)

    def test_tuple(self):
        assert parse_resolution((512, 384)) == (512, 384)

    def test_dict_width_height(self):
        assert parse_resolution({"width": 224, "height": 224}) == (224, 224)

    def test_dict_w_h(self):
        assert parse_resolution({"w": 1024, "h": 768}) == (1024, 768)

    def test_string_x(self):
        assert parse_resolution("1920x1080") == (1920, 1080)

    def test_string_x_spaces(self):
        assert parse_resolution(" 512 x 384 ") == (512, 384)

    def test_none(self):
        assert parse_resolution(None) is None

    def test_invalid_string(self):
        assert parse_resolution("abc") is None

    def test_invalid_list(self):
        assert parse_resolution([1, 2, 3]) is None

    def test_zero(self):
        assert parse_resolution([0, 100]) is None

    def test_negative(self):
        assert parse_resolution([-1, 100]) is None


class TestParseFrames:
    def test_from_schema_key(self):
        schema = SchemaConfig()
        assert parse_frames({"frames": 16}, schema) == 16

    def test_from_num_frames(self):
        schema = SchemaConfig()
        assert parse_frames({"num_frames": 8}, schema) == 8

    def test_from_timestamps(self):
        schema = SchemaConfig()
        assert parse_frames({"timestamps": [0.0, 0.5, 1.0]}, schema) == 3

    def test_priority_schema_key(self):
        schema = SchemaConfig()
        raw = {"frames": 4, "num_frames": 8, "timestamps": [0.0, 1.0]}
        assert parse_frames(raw, schema) == 4

    def test_none(self):
        schema = SchemaConfig()
        assert parse_frames({}, schema) is None


class TestGetField:
    def test_basic(self):
        assert get_field({"a": 1}, "a") == 1

    def test_default(self):
        assert get_field({"a": 1}, "b", 42) == 42

    def test_non_dict(self):
        assert get_field("not a dict", "a", "def") == "def"


class TestToSample:
    def test_text_only(self):
        schema = SchemaConfig()
        raw = {"text": "hello world"}
        s = to_sample(raw, 0, schema)
        assert s.modality == "text"
        assert s.text == "hello world"
        assert s.sample_id == "0"
        assert not s.is_bad

    def test_with_id(self):
        schema = SchemaConfig()
        raw = {"id": "abc", "text": "hi"}
        s = to_sample(raw, 0, schema)
        assert s.sample_id == "abc"

    def test_image_modality(self):
        schema = SchemaConfig()
        raw = {"text": "t", "images": [{"path": "a.png", "resolution": [224, 224]}]}
        s = to_sample(raw, 0, schema)
        assert s.modality == "image"
        assert len(s.images) == 1
        assert s.images[0].width == 224

    def test_video_modality(self):
        schema = SchemaConfig()
        raw = {"text": "t", "videos": [{"path": "v.mp4", "resolution": [640, 480], "frames": 8}]}
        s = to_sample(raw, 0, schema)
        assert s.modality == "video"
        assert len(s.videos) == 1
        assert s.videos[0].frames == 8

    def test_image_video_modality(self):
        schema = SchemaConfig()
        raw = {
            "text": "t",
            "images": [{"path": "a.png"}],
            "videos": [{"path": "v.mp4"}],
        }
        s = to_sample(raw, 0, schema)
        assert s.modality == "image_video"

    def test_token_count_positive(self):
        schema = SchemaConfig()
        raw = {"text": "t", "token_count": 42}
        s = to_sample(raw, 0, schema)
        assert s.token_count == 42

    def test_token_count_zero(self):
        schema = SchemaConfig()
        raw = {"text": "t", "token_count": 0}
        s = to_sample(raw, 0, schema)
        assert s.token_count is None

    def test_token_count_negative(self):
        schema = SchemaConfig()
        raw = {"text": "t", "token_count": -5}
        s = to_sample(raw, 0, schema)
        assert s.token_count is None

    def test_tokens_real_in_extra(self):
        schema = SchemaConfig()
        raw = {"text": "t", "tokens_real": 123.5}
        s = to_sample(raw, 0, schema)
        assert s.extra["tokens_real"] == 123.5

    def test_tokens_real_non_numeric(self):
        schema = SchemaConfig()
        raw = {"text": "t", "tokens_real": "abc"}
        s = to_sample(raw, 0, schema)
        assert "tokens_real" not in s.extra

    def test_non_str_text(self):
        schema = SchemaConfig()
        raw = {"text": 123}
        s = to_sample(raw, 0, schema)
        assert s.text == "123"

    def test_lenient_malformed(self):
        schema = SchemaConfig()
        s = to_sample("not a dict", 0, schema)
        assert s.is_bad
        assert "not a dict" in s.error

    def test_strict_malformed(self):
        schema = SchemaConfig()
        with pytest.raises(SchemaError):
            to_sample("not a dict", 0, schema, strict=True)

    def test_dataset_from_field(self):
        schema = SchemaConfig()
        raw = {"text": "t", "dataset": "my_ds"}
        s = to_sample(raw, 0, schema)
        assert s.dataset == "my_ds"

    def test_dataset_default(self):
        schema = SchemaConfig()
        raw = {"text": "t"}
        s = to_sample(raw, 0, schema, dataset_label="fallback")
        assert s.dataset == "fallback"

    def test_sample_passthrough(self):
        schema = SchemaConfig()
        existing = Sample(sample_id="x", index=99, modality="text")
        s = to_sample(existing, 5, schema)
        assert s.index == 5
        assert s.sample_id == "x"


class TestReaderJsonl:
    def test_roundtrip(self, tmp_path):
        p = tmp_path / "data.jsonl"
        rows = [{"id": "a", "text": "hello"}, {"id": "b", "text": "world"}]
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        cfg = Config(data=DataConfig(path=str(p), format="jsonl"))
        samples = load_samples(cfg)
        assert len(samples) == 2
        assert samples[0].sample_id == "a"
        assert samples[1].text == "world"

    def test_blank_lines_skipped(self, tmp_path):
        p = tmp_path / "data.jsonl"
        p.write_text('{"text":"a"}\n\n{"text":"b"}\n\n', encoding="utf-8")
        cfg = Config(data=DataConfig(path=str(p), format="jsonl"))
        samples = load_samples(cfg)
        assert len(samples) == 2


class TestReaderParquet:
    def test_roundtrip(self, tmp_path):
        import pyarrow as pa
        import pyarrow.parquet as pq

        p = tmp_path / "data.parquet"
        table = pa.table({"id": ["x", "y"], "text": ["hello", "world"]})
        pq.write_table(table, str(p))

        cfg = Config(data=DataConfig(path=str(p), format="parquet"))
        samples = load_samples(cfg)
        assert len(samples) == 2
        assert samples[0].sample_id == "x"


class TestReaderCustom:
    def test_custom_reader(self, tmp_path):
        mod_file = tmp_path / "my_reader.py"
        mod_file.write_text(
            "def read_data(data_cfg):\n"
            "    return [{'id': 'c1', 'text': 'custom1'}, {'id': 'c2', 'text': 'custom2'}]\n",
            encoding="utf-8",
        )
        sys.path.insert(0, str(tmp_path))
        try:
            cfg = Config(data=DataConfig(path="", format="custom:my_reader:read_data"))
            samples = load_samples(cfg)
            assert len(samples) == 2
            assert samples[0].sample_id == "c1"
        finally:
            sys.path.pop(0)


class TestDiagnose:
    def test_basic(self, tmp_path):
        p = tmp_path / "data.jsonl"
        rows = [
            {"id": "a", "text": "hello"},
            {"id": "b", "text": "world"},
            {"id": "a", "text": "dup"},
        ]
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        cfg = Config(data=DataConfig(path=str(p), format="jsonl"))
        diag = diagnose_dataset(cfg)
        assert diag["total_samples"] == 3
        assert diag["duplicate_sample_ids"] == {"a": 2}
        assert diag["modality_counts"]["text"] == 3

    def test_render(self):
        diag = {
            "total_samples": 10,
            "bad_samples": 1,
            "format_errors": 1,
            "media_errors": 0,
            "dataset_counts": {"default": 10},
            "modality_counts": {"text": 10},
            "missing_fields": {},
            "missing_image_resolution": 0,
            "missing_video_resolution": 0,
            "unknown_video_frames": 0,
            "duplicate_sample_ids": {},
        }
        text = render_diagnose_text(diag)
        assert "total_samples: 10" in text
        assert "bad_samples: 1" in text
