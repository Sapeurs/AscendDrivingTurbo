"""PackDataFetcher: concurrent, column-pruned frame fetching.

This is the reference backend used by the demo and by the skill's tests.  Its
public surface is the same as ``LanceDataFetcher``:

* ``fetch_frame_data(dat_name, frame_id, lance_infos, row_id=None)``
* ``prefetch_frames([{"dat_name": ..., "time_stamp": ..., "lance_infos": [...]}, ...])``
* ``stats()`` with source ratios, slow ratio, error ratio and byte counters.

Strategy dispatch (``getframe`` / ``rowid`` / ``multi_get``) and the error
budget live in the base class; this class only knows how to turn a locator into
bytes for the pack backend.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .base import (
    SOURCE_LOCAL,
    SOURCE_PREFETCH,
    SOURCE_REMOTE,
    BaseDataFetcher,
)
from .indices import DataFrameIndex, MultiFrameIndex
from .pack import FramePackReader

LOGGER = logging.getLogger("edge_fetch.fetcher")


class _BytesLRU:
    def __init__(self, capacity_bytes: int):
        self.capacity = max(int(capacity_bytes), 0)
        self._data: "OrderedDict[Tuple[str, int, str], bytes]" = OrderedDict()
        self._size = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def get(self, key) -> Optional[bytes]:
        with self._lock:
            value = self._data.get(key)
            if value is None:
                self.misses += 1
                return None
            self._data.move_to_end(key)
            self.hits += 1
            return value

    def put(self, key, value: bytes) -> None:
        if self.capacity <= 0:
            return
        with self._lock:
            if key in self._data:
                self._size -= len(self._data[key])
                del self._data[key]
            self._data[key] = value
            self._size += len(value)
            while self._size > self.capacity and self._data:
                _, old = self._data.popitem(last=False)
                self._size -= len(old)
                self.evictions += 1

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    @property
    def size(self) -> int:
        with self._lock:
            return self._size


class PackDataFetcher(BaseDataFetcher):
    def __init__(
        self,
        data_fetcher_config: str,
        cloud_identifier: str = "LOCAL",
        data_source: str = "pack",
        logger=None,
        allow_default_config: bool = True,
        *,
        fault: Dict[str, Any] | None = None,
    ):
        super().__init__(
            data_fetcher_config,
            cloud_identifier,
            data_source,
            logger,
            allow_default_config,
            fault=fault,
        )
        self._readers: Dict[str, FramePackReader] = {}
        self._reader_lock = threading.Lock()
        self._cache = _BytesLRU(int(self.cfg["PREFETCH_CACHE_MB"]) * 1024 * 1024)
        self._prefetch_executor = ThreadPoolExecutor(
            max_workers=max(1, int(self.cfg["PREFETCH_THREADS"])),
            thread_name_prefix="prefetch",
        )
        self._prefetch_lock = threading.Lock()
        self._prefetch_inflight: set = set()
        self._prefetch_futures: Dict[Tuple[str, int], Any] = {}
        self.prefetch_issued = 0
        self.prefetch_failed = 0

    # ------------------------------------------------------------------ readers
    def _reader(self, path: str) -> FramePackReader:
        with self._reader_lock:
            reader = self._readers.get(path)
            if reader is None:
                reader = FramePackReader(self.store, path)
                self._readers[path] = reader
            return reader

    @property
    def _origin_source(self) -> str:
        origin = getattr(self.store, "origin_name", self.store.name)
        return SOURCE_LOCAL if origin == "local" else SOURCE_REMOTE

    # ------------------------------------------------------------------ columns
    def _read_index(self, index: DataFrameIndex, allow_cache: bool = True):
        reader = self._reader(index.file_path)
        row = index.row_id if index.row_id is not None else reader.index_of(index.frame_key)
        cache_keys = [(index.file_path, row, col) for col in index.columns]
        data: Dict[str, bytes] = {}
        source_of: Dict[str, str] = {}
        # If a prefetch for this row is still in flight, wait for it instead of
        # issuing a duplicate range read.  Without this the same frame is often
        # downloaded twice (once by the prefetcher, once by the consumer).
        with self._prefetch_lock:
            pending = self._prefetch_futures.get((index.file_path, row))
        if pending is not None:
            try:
                pending.result(timeout=max(1.0, self.cfg["OBJECT_READ_TIMEOUT_S"]))
            except Exception:
                pass

        missing: List[str] = []
        for col, cache_key in zip(index.columns, cache_keys):
            cached = self._cache.get(cache_key) if allow_cache else None
            if cached is not None:
                data[col] = cached
                source_of[col] = SOURCE_PREFETCH
            else:
                missing.append(col)

        latency_ms = 0.0
        if missing:
            start = time.perf_counter()
            cells, _spans = reader.read_row(row, missing)
            latency_ms = (time.perf_counter() - start) * 1000.0
            for col in missing:
                data[col] = cells[col]
                source_of[col] = self._origin_source

        # Preserve the caller's column order in both the payload and the stats.
        ordered = {col: data[col] for col in index.columns}
        ordered_sources = [source_of[col] for col in index.columns]
        return ordered, ordered_sources, latency_ms, sum(len(v) for v in ordered.values())

    # -------------------------------------------------------------------- fetch
    def _fetch(self, index_list: Iterable[DataFrameIndex]):
        index_list = list(index_list)
        self.dynamic_expand_threads_pool(len(index_list))
        futures = []
        for idx in index_list:
            if idx.fetch_strategy not in ("getframe", "rowid"):
                raise RuntimeError(f"unsupported fetch strategy for pack backend: {idx.fetch_strategy}")
            futures.append(self.executor.submit(self._read_index, idx))

        payloads: List[Dict[str, bytes]] = []
        sources: List[List[str]] = []
        latencies: List[float] = []
        byte_counts: List[int] = []
        errors: List[str] = []
        first_error: Optional[BaseException] = None
        for idx, future in zip(index_list, futures):
            try:
                data, src, latency, nbytes = future.result()
                payloads.append(data)
                sources.append(src)
                latencies.append(latency)
                byte_counts.append(nbytes)
            except Exception as exc:  # aggregate, then surface the first type
                errors.append(f"{idx!r}: {type(exc).__name__}: {exc}")
                if first_error is None:
                    first_error = exc
        if errors:
            self.logger.warning("pack fetch failed for %d/%d locators", len(errors), len(index_list))
            if first_error is not None:
                raise first_error
            raise RuntimeError("; ".join(errors))
        stats = {
            "frame_source": sources,
            "frame_fetch_latency": latencies,
            "frame_bytes": byte_counts,
        }
        return payloads, stats

    def _fetch_frame_data_impl(self, dat_name, frame_id, lance_infos, row_id=None):
        if not lance_infos:
            raise ValueError("lance_infos must not be empty")
        index_list = [
            DataFrameIndex(dat_name, frame_id, path, columns, row_id)
            for path, columns in lance_infos
        ]
        start = time.perf_counter()
        payloads, frame_stats = self._get_frame_attempts(index_list)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        for idx, sources in zip(index_list, frame_stats["frame_source"]):
            for col, source in zip(idx.columns, sources):
                self._count_source(col, source)

        if elapsed_ms > self.fetch_data_timelimit_ms:
            self.slow_count += 1
            self.logger.warning(
                "slow fetch %.1fms > %.1fms, slow_ratio=%.2f%%, frame=%s_%s, latency=%s, source=%s",
                elapsed_ms,
                self.fetch_data_timelimit_ms,
                self.slow_ratio * 100,
                dat_name,
                frame_id,
                [round(x, 1) for x in frame_stats["frame_fetch_latency"]],
                frame_stats["frame_source"],
            )
        self.last_latency_ms = elapsed_ms
        return payloads

    def _fetch_frame_data_impl_multi(self, lance_infos, dat_name=None, frame_id=None, index_name="frame_key"):
        if not isinstance(frame_id, (list, tuple)):
            raise TypeError("multi-frame fetch needs a list of frame ids")
        results = []
        for path, columns in lance_infos:
            index = MultiFrameIndex(dat_name, list(frame_id), path, columns)
            for fid, key in zip(index.frame_ids, index.frame_keys):
                single = DataFrameIndex(dat_name, fid, path, columns)
                data, sources, latency, nbytes = self._read_index(single)
                for col, source in zip(columns, sources):
                    self._count_source(col, source)
                results.append({"key": key, "data": data, "latency_ms": latency, "bytes": nbytes})
        return results

    # ----------------------------------------------------------------- prefetch
    def prefetch_frames(self, prefetch_reqs: List[dict]) -> None:
        """Fire-and-forget prefetch of whole frames into the worker-local cache."""
        for req in prefetch_reqs:
            dat_name = req["dat_name"]
            frame_id = str(req["time_stamp"])
            row_id = req.get("row_id")
            for path, columns in req["lance_infos"]:
                index = DataFrameIndex(dat_name, frame_id, path, columns, row_id)
                reader = self._reader(path)
                row = index.row_id if index.row_id is not None else reader.index_of(index.frame_key)
                future_key = (path, row)
                if all(
                    self._cache.get((path, row, col)) is not None for col in index.columns
                ):
                    continue
                with self._prefetch_lock:
                    if future_key in self._prefetch_futures:
                        continue
                    self.prefetch_issued += 1
                    future = self._prefetch_executor.submit(
                        self._prefetch_one, index, reader, row, future_key
                    )
                    self._prefetch_futures[future_key] = future

    def _prefetch_one(self, index, reader, row, future_key) -> None:
        try:
            cells, _spans = reader.read_row(row, index.columns)
            for col in index.columns:
                self._cache.put((index.file_path, row, col), cells[col])
        except Exception as exc:
            self.prefetch_failed += 1
            self.logger.debug("prefetch failed for %s: %s", future_key, exc)
        finally:
            with self._prefetch_lock:
                self._prefetch_futures.pop(future_key, None)

    def flush_prefetch(self, timeout: float = 30.0) -> None:
        """Wait for outstanding prefetch tasks (used by tests/benchmarks)."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._prefetch_lock:
                if not self._prefetch_futures:
                    return
            time.sleep(0.01)

    def close(self) -> None:
        self._prefetch_executor.shutdown(wait=False, cancel_futures=True)
        super().close()

    def stats(self) -> Dict[str, Any]:
        out = super().stats()
        out.update(
            {
                "cache_entries": len(self._cache),
                "cache_bytes": self._cache.size,
                "cache_hits": self._cache.hits,
                "cache_misses": self._cache.misses,
                "cache_evictions": self._cache.evictions,
                "prefetch_issued": self.prefetch_issued,
                "prefetch_failed": self.prefetch_failed,
            }
        )
        return out
