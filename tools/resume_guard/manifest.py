from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

SCHEMA_VERSION = 1

CATEGORIES: Tuple[str, ...] = (
    "model",
    "optimizer",
    "scheduler",
    "rng",
    "dataloader",
)

CATEGORY_LABELS: Dict[str, str] = {
    "model": "model weights",
    "optimizer": "optimizer state (m/v, fp32 master, shard metadata, step)",
    "scheduler": "scheduler and scalars (LR, iteration, consumed samples, AMP)",
    "rng": "randomness (python/numpy/torch/cuda, tracker, worker seeds)",
    "dataloader": "data position (cycle/epoch, worker offsets, topology)",
}

REQUIRED_POSITION_KEYS = ("cycle", "epoch", "worker_positions", "topology")


class ManifestError(ValueError):
    pass


@dataclass(frozen=True)
class FileEntry:
    category: str
    path: str
    sha256: str
    size: int
    meta: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "path": self.path,
            "sha256": self.sha256,
            "size": self.size,
            "meta": dict(self.meta),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FileEntry":
        if data.get("category") not in CATEGORIES:
            raise ManifestError(f"invalid file category: {data.get('category')!r}")
        return cls(
            category=str(data["category"]),
            path=str(data["path"]),
            sha256=str(data["sha256"]),
            size=int(data["size"]),
            meta=dict(data.get("meta") or {}),
        )


@dataclass
class ResumeManifest:
    identity: Dict[str, Any] = field(default_factory=dict)
    identity_fingerprint: str = ""
    data_position: Dict[str, Any] = field(default_factory=dict)
    files: List[FileEntry] = field(default_factory=list)
    ckpt_format: str = "torch_dist"
    schema_version: int = SCHEMA_VERSION
    tool_version: str = ""
    created_at: str = ""
    content_hash: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)

    def normalized_files(self) -> List[FileEntry]:
        return sorted(self.files, key=lambda e: (e.category, e.path))

    def compute_content_hash(self) -> str:
        payload = {
            "schema_version": self.schema_version,
            "identity_fingerprint": self.identity_fingerprint,
            "data_position": self.data_position,
            "ckpt_format": self.ckpt_format,
            "files": [
                [e.category, e.path, e.sha256, e.size]
                for e in self.normalized_files()
            ],
        }
        blob = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def finalize(self, created_at: Optional[str] = None) -> "ResumeManifest":
        self.files = self.normalized_files()
        if created_at:
            self.created_at = created_at
        self.content_hash = self.compute_content_hash()
        return self

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "tool_version": self.tool_version,
            "created_at": self.created_at,
            "ckpt_format": self.ckpt_format,
            "identity": dict(self.identity),
            "identity_fingerprint": self.identity_fingerprint,
            "data_position": dict(self.data_position),
            "content_hash": self.content_hash,
            "files": [entry.to_dict() for entry in self.normalized_files()],
            "extras": dict(self.extras),
        }

    def to_json(self) -> str:
        return (
            json.dumps(
                self.to_dict(),
                sort_keys=True,
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )

    def write(self, out_dir: str | Path) -> Dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / "manifest.json"
        digest_path = out / "manifest.sha256"
        manifest_path.write_text(self.to_json(), encoding="utf-8")
        digest = sha256_file(manifest_path)
        digest_path.write_text(f"{digest}  manifest.json\n", encoding="utf-8")
        return {"manifest": manifest_path, "digest": digest_path}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ResumeManifest":
        payload = _migrate(dict(data))
        manifest = cls(
            identity=dict(payload.get("identity") or {}),
            identity_fingerprint=str(payload.get("identity_fingerprint") or ""),
            data_position=dict(payload.get("data_position") or {}),
            files=[FileEntry.from_dict(item) for item in payload.get("files") or []],
            ckpt_format=str(payload.get("ckpt_format") or "torch_dist"),
            schema_version=int(payload.get("schema_version", SCHEMA_VERSION)),
            tool_version=str(payload.get("tool_version") or ""),
            created_at=str(payload.get("created_at") or ""),
            content_hash=str(payload.get("content_hash") or ""),
            extras=dict(payload.get("extras") or {}),
        )
        if not manifest.content_hash:
            manifest.content_hash = manifest.compute_content_hash()
        return manifest

    @classmethod
    def load(
        cls,
        path: str | Path,
        verify_digest: bool = True,
    ) -> "ResumeManifest":
        manifest_path = Path(path)
        if manifest_path.is_dir():
            manifest_path = manifest_path / "manifest.json"
        if not manifest_path.is_file():
            raise ManifestError(f"manifest not found: {manifest_path}")
        if verify_digest:
            digest_file = manifest_path.parent / "manifest.sha256"
            if digest_file.is_file() and not verify_digest_file(manifest_path):
                raise ManifestError(
                    f"manifest.sha256 mismatch for {manifest_path}"
                )
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ManifestError(f"invalid manifest JSON: {exc}") from exc
        return cls.from_dict(raw)


@dataclass(frozen=True)
class ManifestIssue:
    kind: str
    path: str
    detail: str

    def describe(self) -> str:
        return f"[{self.kind}] {self.path}: {self.detail}"


def _migrate(payload: Dict[str, Any]) -> Dict[str, Any]:
    version = int(payload.get("schema_version", 0) or 0)
    if version > SCHEMA_VERSION:
        raise ManifestError(
            f"manifest schema_version {version} is newer than supported {SCHEMA_VERSION}"
        )
    if version < 1:
        payload.setdefault("identity", {})
        payload.setdefault("identity_fingerprint", "")
        payload.setdefault("data_position", {})
        payload.setdefault("ckpt_format", "torch_dist")
        payload.setdefault("extras", {})
        payload["schema_version"] = 1
        for entry in payload.get("files") or []:
            entry.setdefault("meta", {})
    return payload


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verify_digest_file(manifest_path: str | Path) -> bool:
    manifest_path = Path(manifest_path)
    digest_file = manifest_path.parent / "manifest.sha256"
    if not digest_file.is_file():
        return False
    expected = digest_file.read_text(encoding="utf-8").split()[0].strip()
    return expected == sha256_file(manifest_path)


def build_file_entries(
    root: str | Path,
    category: str,
    paths: Iterable[str | Path],
) -> List[FileEntry]:
    if category not in CATEGORIES:
        raise ManifestError(f"invalid file category: {category!r}")
    base = Path(root)
    entries: List[FileEntry] = []
    for item in paths:
        path = Path(item)
        if not path.is_file():
            raise ManifestError(f"state file not found: {path}")
        try:
            rel = path.resolve().relative_to(base.resolve()).as_posix()
        except ValueError:
            rel = path.resolve().as_posix()
        entries.append(
            FileEntry(
                category=category,
                path=rel,
                sha256=sha256_file(path),
                size=path.stat().st_size,
            )
        )
    return entries


def validate_data_position(position: Mapping[str, Any]) -> List[str]:
    problems: List[str] = []
    if not position:
        return ["data_position is empty"]
    for key in REQUIRED_POSITION_KEYS:
        if key not in position:
            problems.append(f"data_position missing key: {key}")
    workers = position.get("worker_positions")
    if not isinstance(workers, dict):
        problems.append("data_position.worker_positions must be a mapping")
    elif any(not isinstance(k, (str, int)) or not isinstance(v, int) for k, v in workers.items()):
        problems.append("data_position.worker_positions must map worker id to int offset")
    if not isinstance(position.get("topology"), dict):
        problems.append("data_position.topology must be a mapping")
    return problems


def verify_manifest_files(
    manifest: ResumeManifest,
    root: str | Path,
    check_hashes: bool = True,
) -> List[ManifestIssue]:
    base = Path(root)
    issues: List[ManifestIssue] = []
    seen: set[str] = set()
    for entry in manifest.files:
        if entry.path in seen:
            issues.append(
                ManifestIssue("duplicate", entry.path, "duplicate file entry")
            )
            continue
        seen.add(entry.path)
        target = base / entry.path
        if not target.is_file():
            issues.append(ManifestIssue("missing", entry.path, "file not found"))
            continue
        if target.stat().st_size != entry.size:
            issues.append(
                ManifestIssue(
                    "size",
                    entry.path,
                    f"size mismatch: manifest={entry.size} actual={target.stat().st_size}",
                )
            )
        if check_hashes:
            actual = sha256_file(target)
            if actual != entry.sha256:
                issues.append(
                    ManifestIssue(
                        "hash",
                        entry.path,
                        f"sha256 mismatch: manifest={entry.sha256} actual={actual}",
                    )
                )
    if not manifest.files:
        issues.append(ManifestIssue("empty", "", "manifest contains no state files"))
    actual_hash = manifest.compute_content_hash()
    if manifest.content_hash and actual_hash != manifest.content_hash:
        issues.append(
            ManifestIssue(
                "content_hash",
                "manifest.json",
                f"content_hash mismatch: stored={manifest.content_hash} computed={actual_hash}",
            )
        )
    return issues


def categories_present(manifest: ResumeManifest) -> List[str]:
    present = {entry.category for entry in manifest.files}
    return [category for category in CATEGORIES if category in present]


def missing_categories(manifest: ResumeManifest) -> List[str]:
    present = set(categories_present(manifest))
    return [category for category in CATEGORIES if category not in present]