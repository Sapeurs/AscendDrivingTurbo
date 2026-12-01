"""Frame locators.

These mirror ``LanceDataFrameIndex`` / ``LanceMultiFrameIndex`` from the
production package.  A locator says *what* to fetch (dat, frame, columns, row
id or key filter) without knowing *how* the backend works, which keeps the
strategy dispatch in the fetcher identical to the Lance path.
"""
from __future__ import annotations

from typing import Iterable, List, Optional


class DataFrameIndex:
    """Locate one frame: ``dat_name`` + ``frame_id`` (or ``row_id``)."""

    def __init__(
        self,
        dat_name: str,
        frame_id: str,
        file_path: str,
        columns: Iterable[str],
        row_id: Optional[int] = None,
    ):
        self.dat_name = str(dat_name)
        self.frame_id = str(frame_id)
        self.file_path = str(file_path)
        self.columns = list(columns)
        self.row_id = row_id
        if not self.columns:
            raise ValueError(f"empty columns for frame {self.dat_name}/{self.frame_id}")

    @property
    def frame_key(self) -> str:
        return f"{self.dat_name}_{self.frame_id}"

    @property
    def fetch_strategy(self) -> str:
        if self.row_id is None:
            return "getframe"
        if isinstance(self.row_id, int):
            return "rowid"
        raise RuntimeError(f"invalid row_id: {self.row_id!r}")

    def __repr__(self) -> str:
        return (
            f"DataFrameIndex(strategy={self.fetch_strategy}, dat={self.dat_name!r}, "
            f"frame={self.frame_id!r}, path={self.file_path!r}, columns={self.columns}, "
            f"row_id={self.row_id})"
        )


class MultiFrameIndex(DataFrameIndex):
    """Locate several frames of one DAT in one request group."""

    def __init__(self, dat_name: str, frame_ids: List[str], file_path: str, columns: Iterable[str]):
        super().__init__(dat_name=dat_name, frame_id="", file_path=file_path, columns=columns)
        self.frame_ids = [str(x) for x in frame_ids]
        if not self.frame_ids:
            raise ValueError(f"empty frame list for {dat_name}")

    @property
    def fetch_strategy(self) -> str:
        return "multi_get"

    @property
    def frame_keys(self) -> List[str]:
        return [f"{self.dat_name}_{fid}" for fid in self.frame_ids]

    def __repr__(self) -> str:
        return (
            f"MultiFrameIndex(dat={self.dat_name!r}, frames={len(self.frame_ids)}, "
            f"path={self.file_path!r}, columns={self.columns})"
        )
