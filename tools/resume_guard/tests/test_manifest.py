import json
from pathlib import Path

import pytest

from resume_guard.identity import Identity
from resume_guard.manifest import (
    CATEGORIES,
    FileEntry,
    ManifestError,
    ResumeManifest,
    build_file_entries,
    categories_present,
    missing_categories,
    sha256_file,
    validate_data_position,
    verify_digest_file,
    verify_manifest_files,
)


def _position():
    return {
        "cycle": 2,
        "epoch": 1,
        "worker_positions": {0: 10, 1: 12},
        "seed_offset": 0,
        "topology": {"world_size": 1, "num_workers": 2},
    }


def _manifest(tmp_path: Path, files=None):
    entries = files or [
        FileEntry("model", "model.pt", "a" * 64, 10),
        FileEntry("optimizer", "optim.pt", "b" * 64, 20),
    ]
    manifest = ResumeManifest(
        identity=Identity(num_workers=2).to_dict(),
        identity_fingerprint=Identity(num_workers=2).fingerprint(),
        data_position=_position(),
        files=list(entries),
        ckpt_format="torch_dist",
        tool_version="0.1.0",
    )
    return manifest.finalize(created_at="2026-11-02T00:00:00+00:00")


def test_content_hash_is_deterministic_and_order_independent(tmp_path: Path):
    one = _manifest(tmp_path)
    two = _manifest(tmp_path)
    two.files = list(reversed(two.files))
    two.finalize(created_at="2026-11-02T00:00:00+00:00")
    assert one.content_hash == two.content_hash
    assert len(one.content_hash) == 64


def test_serialization_is_byte_stable(tmp_path: Path):
    one = _manifest(tmp_path).to_json()
    two = _manifest(tmp_path).to_json()
    assert one == two
    keys = list(json.loads(one).keys())
    assert keys == sorted(keys)


def test_write_and_self_check(tmp_path: Path):
    manifest = _manifest(tmp_path)
    paths = manifest.write(tmp_path / "out")
    assert paths["manifest"].is_file()
    assert paths["digest"].is_file()
    assert verify_digest_file(paths["manifest"])
    loaded = ResumeManifest.load(paths["manifest"])
    assert loaded.content_hash == manifest.content_hash
    assert loaded.identity_fingerprint == manifest.identity_fingerprint


def test_tampered_manifest_detected(tmp_path: Path):
    paths = _manifest(tmp_path).write(tmp_path / "out")
    data = json.loads(paths["manifest"].read_text(encoding="utf-8"))
    data["data_position"]["cycle"] = 99
    paths["manifest"].write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ManifestError, match="sha256 mismatch"):
        ResumeManifest.load(paths["manifest"])


def test_migration_from_unversioned_payload():
    legacy = {
        "identity": Identity().to_dict(),
        "files": [
            {
                "category": "model",
                "path": "model.pt",
                "sha256": "c" * 64,
                "size": 1,
            }
        ],
    }
    manifest = ResumeManifest.from_dict(legacy)
    assert manifest.schema_version == 1
    assert manifest.files[0].meta == {}
    assert manifest.content_hash


def test_future_schema_rejected():
    with pytest.raises(ManifestError, match="newer than supported"):
        ResumeManifest.from_dict({"schema_version": 99})


def test_missing_categories_and_file_verification(tmp_path: Path):
    model = tmp_path / "model.pt"
    model.write_bytes(b"weights")
    entries = build_file_entries(tmp_path, "model", [model])
    manifest = ResumeManifest(
        identity=Identity().to_dict(),
        identity_fingerprint=Identity().fingerprint(),
        data_position=_position(),
        files=entries,
    ).finalize(created_at="2026-11-02T00:00:00+00:00")
    assert categories_present(manifest) == ["model"]
    assert "optimizer" in missing_categories(manifest)
    assert verify_manifest_files(manifest, tmp_path) == []
    model.write_bytes(b"changed-content")
    issues = verify_manifest_files(manifest, tmp_path)
    kinds = {issue.kind for issue in issues}
    assert "size" in kinds
    assert "hash" in kinds


def test_build_file_entries_rejects_unknown_category(tmp_path: Path):
    target = tmp_path / "x.bin"
    target.write_bytes(b"x")
    with pytest.raises(ManifestError):
        build_file_entries(tmp_path, "nope", [target])
    assert "model" in CATEGORIES


def test_data_position_validation():
    assert validate_data_position(_position()) == []
    problems = validate_data_position({"cycle": 1})
    assert any("epoch" in problem for problem in problems)