"""Common fetcher behaviour: config, retries, error budget, stats, thread pool.

The retry policy is copied from the production ``BaseDataFetcher`` on purpose,
because that policy is part of the operating contract:

* a single bad frame raises to the dataset, which resamples another frame and
  marks it ``skip`` so the loss ignores it;
* a *systematic* failure (error ratio above ``DATA_TAKE_ERROR_THRESHOLD``) is
  promoted to ``RuntimeError`` so training stops instead of silently degrading.

Compared with the original implementation this version fixes two defects:

* the error ratio divides by ``max(total, 1)`` instead of crashing with
  ``ZeroDivisionError`` on the very first frame;
* ``FUSE_MIN_SAMPLES`` is configurable (the original hard-coded ``> 1000``),
  which makes the fuse testable on a small demo dataset.
"""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Sequence, Tuple

from . import config as config_mod
from .indices import DataFrameIndex
from .stores import make_store

LOGGER = logging.getLogger("edge_fetch.base")

SOURCE_PREFETCH = "prefetch"
SOURCE_LOCAL = "nas"
SOURCE_REMOTE = "image_bucket"


class BaseDataFetcher:
    def __init__(
        self,
        data_fetcher_config: str,
        cloud_identifier: str = "LOCAL",
        data_source: str = "pack",
        logger: logging.Logger | None = None,
        allow_default_config: bool = True,
        *,
        fault: Dict[str, Any] | None = None,
    ):
        self.cfg = config_mod.load_config(data_fetcher_config, cloud_identifier)
        config_mod.configure_logging(self.cfg)
        self.logger = logger or LOGGER
        self.data_source = data_source
        self.cloud_identifier = cloud_identifier
        self.store = make_store(self.cfg, fault=fault)

        self.get_frame_max_retries = int(self.cfg["GET_FRAME_MAX_RETRIES"])
        self.max_threads = int(self.cfg["GET_FRAME_MAX_THREADS"])
        self.error_threshold = float(self.cfg["DATA_TAKE_ERROR_THRESHOLD"])
        self.fuse_min_samples = int(self.cfg["FUSE_MIN_SAMPLES"])
        self.fetch_data_timelimit_ms = float(self.cfg["FETCH_DATA_TIME_THRESHOLD_MS"])

        self.fetch_frame_data_total_count = 0
        self.error_count = 0
        self.slow_count = 0
        self.source_counter: Dict[str, Dict[str, int]] = {}
        self.executor: ThreadPoolExecutor | None = None

        self.logger.info(
            "data fetcher ready: backend=%s section=%s threads=%d retries=%d threshold=%.1f%%",
            self.cfg["BACKEND"],
            cloud_identifier,
            self.max_threads,
            self.get_frame_max_retries,
            self.error_threshold * 100,
        )

    # ------------------------------------------------------------------ utils
    def _count_source(self, column: str, source: str) -> None:
        self.source_counter.setdefault(column, {})
        self.source_counter[column][source] = self.source_counter[column].get(source, 0) + 1

    @property
    def error_ratio(self) -> float:
        return self.error_count / max(self.fetch_frame_data_total_count, 1)

    @property
    def slow_ratio(self) -> float:
        return self.slow_count / max(self.fetch_frame_data_total_count, 1)

    def source_ratios(self) -> Dict[str, Dict[str, float]]:
        out: Dict[str, Dict[str, float]] = {}
        for column, counts in self.source_counter.items():
            total = sum(counts.values()) or 1
            out[column] = {src: round(cnt / total, 3) for src, cnt in counts.items()}
        return out

    # --------------------------------------------------------------- lifecycle
    def dynamic_expand_threads_pool(self, size: int) -> None:
        target = max(1, min(int(size), self.max_threads))
        current = self.executor._max_workers if self.executor else 0
        if target > current:
            if self.executor is not None:
                self.executor.shutdown(wait=True)
            self.executor = ThreadPoolExecutor(max_workers=target, thread_name_prefix="fetch")

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None
        self.store.close()

    # ---------------------------------------------------------------- fetching
    def _get_frame_attempts(self, indexes: Sequence[DataFrameIndex]) -> Tuple[Any, Dict[str, Any]]:
        data = stats = None
        for attempt in range(self.get_frame_max_retries):
            try:
                data, stats = self._fetch(indexes)
                return data, stats
            except (OSError, ValueError, IndexError, EOFError) as exc:
                self.error_count += 1
                ratio = self.error_ratio
                self.logger.warning(
                    "fetch failed (%s): %s; frame=%r; error_ratio=%.2f%%",
                    type(exc).__name__,
                    exc,
                    list(indexes)[0] if indexes else None,
                    ratio * 100,
                )
                if self.fetch_frame_data_total_count >= self.fuse_min_samples and ratio > self.error_threshold:
                    raise RuntimeError(
                        f"data fetch error rate {ratio:.2%} exceeds threshold "
                        f"{self.error_threshold:.2%} after {self.fetch_frame_data_total_count} fetches"
                    ) from exc
                raise
            except Exception as exc:  # unexpected backend bug -> bounded retries
                if attempt < self.get_frame_max_retries - 1:
                    self.logger.warning(
                        "unexpected fetch error: %s (attempt %d/%d)",
                        exc,
                        attempt + 1,
                        self.get_frame_max_retries,
                    )
                    continue
                raise RuntimeError(f"all retries failed: {exc}") from exc
        return data, stats

    def _fetch(self, data_frame_index) -> Tuple[Any, Dict[str, Any]]:
        raise NotImplementedError

    def _fetch_frame_data_impl(self, *args, **kwargs):
        raise NotImplementedError

    def fetch_frame_data(self, dat_name: str, frame_id: str, lance_infos: List[Tuple[str, List[str]]], row_id=None):
        """Fetch one frame: ``lance_infos=[(object_path, [columns...]), ...]``.

        Returns a list aligned with ``lance_infos``; each item is
        ``{column: bytes}``.  The name ``lance_infos`` is kept for drop-in
        compatibility with the production dataset code.
        """
        self.fetch_frame_data_total_count += 1
        return self._fetch_frame_data_impl(dat_name, frame_id, lance_infos, row_id)

    def fetch_multi_frame_data(self, lance_infos, dat_name=None, frame_id=None, index_name="frame_key"):
        self.fetch_frame_data_total_count += 1
        return self._fetch_frame_data_impl_multi(lance_infos, dat_name, frame_id, index_name)

    def _fetch_frame_data_impl_multi(self, *args, **kwargs):
        raise NotImplementedError

    # ------------------------------------------------------------------- stats
    def stats(self) -> Dict[str, Any]:
        return {
            "backend": self.cfg["BACKEND"],
            "section": self.cloud_identifier,
            "fetch_total": self.fetch_frame_data_total_count,
            "error_count": self.error_count,
            "error_ratio": round(self.error_ratio, 4),
            "slow_count": self.slow_count,
            "slow_ratio": round(self.slow_ratio, 4),
            "bytes_read": int(getattr(self.store, "bytes_read", 0)),
            "requests": int(getattr(self.store, "requests", 0)),
            "source_counter": {col: dict(counts) for col, counts in self.source_counter.items()},
            "source_ratios": self.source_ratios(),
        }
