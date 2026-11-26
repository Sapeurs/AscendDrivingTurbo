"""Byte-range object stores used by the portable data fetcher.

The fetcher only needs four primitives: ``head`` (size), ``read`` (a byte
range), ``read_all`` and ``put``.  This is the same contract that Lance needs
from an object store, which is why swapping ``obs_pack`` for ``cafs_lance`` in
production does not touch the training code.

Two backends ship here:

``LocalStore``
    A directory tree.  Used for the "warm local cache" mode and unit tests.

``ObsStore``
    Huawei OBS through ``esdk-obs-python``.  Reads use HTTP ``Range`` so a frame
    fetch downloads only the requested columns instead of the whole DAT pack.

``FaultyStore`` wraps another store and injects deterministic latency/errors.
It exists so the acceptance suite can prove the retry/resample/fuse paths
without waiting for a real outage.
"""
from __future__ import annotations

import logging
import os
import threading
import time
import zlib
from pathlib import Path
from typing import Dict, Optional

from .config import ConfigError

LOGGER = logging.getLogger("edge_fetch.store")


class ObjectStore:
    """Minimal byte-range object store contract."""

    name = "abstract"
    origin_name = "abstract"
    read_only = True

    def head(self, key: str) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def read(self, key: str, start: int, length: int) -> bytes:  # pragma: no cover
        raise NotImplementedError

    def read_all(self, key: str) -> bytes:  # pragma: no cover
        return self.read(key, 0, self.head(key))

    def put(self, key: str, data: bytes) -> None:  # pragma: no cover - interface
        raise NotImplementedError("this store is read-only")

    def close(self) -> None:
        pass

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"


class LocalStore(ObjectStore):
    """A plain directory.  ``key`` is a POSIX-style relative path."""

    name = "local"
    origin_name = "local"

    def __init__(self, root: str):
        self.root = Path(root)
        if not self.root.exists():
            raise ConfigError(f"local store root does not exist: {self.root}")
        self.bytes_read = 0
        self.requests = 0
        self._lock = threading.Lock()

    def _path(self, key: str) -> Path:
        rel = str(key).lstrip("/")
        if ".." in Path(rel).parts:
            raise ValueError(f"illegal object key: {key!r}")
        return self.root / rel

    def head(self, key: str) -> int:
        path = self._path(key)
        if not path.exists():
            raise FileNotFoundError(f"object not found: {key}")
        return path.stat().st_size

    def read(self, key: str, start: int, length: int) -> bytes:
        path = self._path(key)
        if not path.exists():
            raise FileNotFoundError(f"object not found: {key}")
        with path.open("rb") as fh:
            fh.seek(start)
            data = fh.read(length)
        with self._lock:
            self.bytes_read += len(data)
            self.requests += 1
        return data

    def put(self, key: str, data: bytes) -> None:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)


class ObsStore(ObjectStore):
    """Huawei OBS store backed by ``esdk-obs-python``.

    The SDK is imported lazily so that local-mode tests and CPU-only laptops do
    not need it installed.
    """

    name = "obs"
    origin_name = "obs"

    def __init__(self, cfg: Dict) -> None:
        try:
            import obs  # type: ignore
        except ImportError as exc:  # pragma: no cover - env dependent
            raise ConfigError(
                "esdk-obs-python is required for the obs backend: pip install esdk-obs-python"
            ) from exc
        self._obs = obs
        self.bucket = cfg["BUCKET"]
        self.prefix = str(cfg.get("PREFIX") or "").strip("/")
        self.endpoint = cfg["ENDPOINT"]
        timeout = int(cfg.get("OBJECT_READ_TIMEOUT_S", 30))
        # esdk-obs-python expects `server` (host only) and `is_secure` as the
        # third positional/keyword; passing the full URL here raises
        # "server is not set correctly".
        secure = str(self.endpoint).lower().startswith("https")
        host = str(self.endpoint).split("://", 1)[-1].rstrip("/")
        self._client = obs.ObsClient(
            cfg["_AK"],
            cfg["_SK"],
            server=host,
            is_secure=secure,
            timeout=timeout,
            max_retry_count=int(cfg.get("OBJECT_MAX_RETRIES", 2)),
        )
        self._lock = threading.Lock()
        self.bytes_read = 0
        self.requests = 0

    def _key(self, key: str) -> str:
        key = str(key).lstrip("/")
        return f"{self.prefix}/{key}" if self.prefix else key

    def head(self, key: str) -> int:
        resp = self._client.headObject(self.bucket, self._key(key))
        if resp.status >= 300:
            raise FileNotFoundError(f"object not found: {key} (status={resp.status})")
        headers = resp.header
        if isinstance(headers, list):
            headers = {str(k).lower(): v for k, v in headers}
        else:
            headers = {str(k).lower(): v for k, v in dict(headers).items()}
        return int(headers.get("content-length") or 0)

    def read(self, key: str, start: int, length: int) -> bytes:
        if length <= 0:
            return b""
        end = start + length - 1
        # esdk expects a GetObjectHeader object here; a plain dict fails inside
        # the SDK with "'dict' object has no attribute 'range'".
        header = self._obs.model.GetObjectHeader(range=f"bytes={start}-{end}")
        with self._lock:
            self.requests += 1
        resp = self._client.getObject(
            self.bucket,
            self._key(key),
            headers=header,
            loadStreamInMemory=True,
        )
        if resp.status >= 300:
            raise OSError(f"OBS range read failed: key={key} status={resp.status}")
        body = resp.body.buffer
        data = bytes(body) if body is not None else b""
        if len(data) > length:
            data = data[:length]
        with self._lock:
            self.bytes_read += len(data)
        return data

    def put(self, key: str, data: bytes) -> None:
        resp = self._client.putContent(self.bucket, self._key(key), data)
        if resp.status >= 300:
            raise OSError(f"OBS put failed: key={key} status={resp.status}")

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:  # pragma: no cover - best effort
            pass


class FaultyStore(ObjectStore):
    """Deterministic fault injection wrapper.

    ``fail_rate=0.05`` fails 5% of keys based on CRC32, so every process sees the
    same failures for the same key.  ``delay_ms`` sleeps before every read.
    """

    name = "faulty"
    origin_name = "faulty"

    def __init__(
        self,
        inner: ObjectStore,
        fail_rate: float = 0.0,
        delay_ms: float = 0.0,
        seed: str = "edge-fetch",
        fail_on_reads_only: bool = True,
    ):
        self.inner = inner
        self.fail_rate = float(fail_rate)
        self.delay_ms = float(delay_ms)
        self.seed = seed
        self.fail_on_reads_only = fail_on_reads_only

    @property
    def origin_name(self) -> str:
        return getattr(self.inner, "origin_name", self.inner.name)

    def _should_fail(self, key: str) -> bool:
        if self.fail_rate <= 0:
            return False
        bucket = zlib.crc32(f"{self.seed}:{key}".encode("utf-8")) % 10_000
        return bucket < int(self.fail_rate * 10_000)

    def head(self, key: str) -> int:
        # HEAD failures are surfaced through the following range read as well;
        # keep head working so the reader can still locate the footer.
        return self.inner.head(key)

    def read(self, key: str, start: int, length: int) -> bytes:
        if self.delay_ms:
            time.sleep(self.delay_ms / 1000.0)
        if self.fail_on_reads_only and self._should_fail(f"{key}@{start}"):
            raise OSError(f"injected read failure: {key}@{start}+{length}")
        return self.inner.read(key, start, length)

    def read_all(self, key: str) -> bytes:
        if self._should_fail(f"{key}@all"):
            raise OSError(f"injected read failure: {key}@all")
        return self.inner.read_all(key)

    def put(self, key: str, data: bytes) -> None:
        self.inner.put(key, data)

    def close(self) -> None:
        self.inner.close()

    @property
    def bytes_read(self) -> int:  # type: ignore[override]
        return getattr(self.inner, "bytes_read", 0)

    @property
    def requests(self) -> int:  # type: ignore[override]
        return getattr(self.inner, "requests", 0)


def make_store(cfg: Dict, *, fault: Optional[Dict] = None) -> ObjectStore:
    backend = str(cfg.get("BACKEND", "local")).lower()
    if backend == "local":
        store: ObjectStore = LocalStore(cfg["ROOT"])
    elif backend == "obs":
        store = ObsStore(cfg)
    else:  # pragma: no cover - guarded by load_config
        raise ConfigError(f"unsupported backend: {backend!r}")
    if fault:
        store = FaultyStore(store, **fault)
    return store
