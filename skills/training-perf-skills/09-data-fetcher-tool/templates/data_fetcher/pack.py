"""FramePack v1 - a tiny columnar, seekable object format.

Why this exists
---------------
The production pipeline stores frames in Lance and reads them through a
vendor-specific Lance wrapper (``remote_lance``).  A demo or a cluster without
the proprietary SDK still needs the
same *access pattern* to prove an edge-fetch retrofit:

* open a DAT once, read a small index;
* fetch a single frame by ``dat_name + frame_id``;
* fetch only the columns the model needs;
* never download the whole DAT.

FramePack is deliberately boring: a header, frame-major column bytes, and a JSON
index in the trailer.  A reader needs three small range reads to open a pack and
one range read per contiguous column span per frame.  That is enough to measure
column pruning and request latency on a real object store.

Layout::

    header   : b"FPK1" | u32 version | u32 header_len | header_json | pad8
    body     : for each frame: for each column: payload bytes | pad8
    index    : utf-8 JSON {"columns": [...], "rows": [{"k": key, "c": {col: [off, len]}}]}
    trailer  : b"FPKEND01" | u64 index_off | u64 index_len   (24 bytes, at EOF)
"""
from __future__ import annotations

import json
import time
from typing import Dict, Iterable, List, Sequence, Tuple

MAGIC = b"FPK1"
TRAILER_MAGIC = b"FPKEND01"
VERSION = 1
TRAILER_LEN = 24
_ALIGN = 8


class PackFormatError(ValueError):
    pass


def _pad8(n: int) -> int:
    return (n + _ALIGN - 1) // _ALIGN * _ALIGN


class FramePackWriter:
    """Build a FramePack in memory, then upload or write it locally."""

    def __init__(self, dat_name: str, columns: Sequence[str]):
        self.dat_name = dat_name
        self.columns = list(columns)
        if len(set(self.columns)) != len(self.columns):
            raise ValueError(f"duplicate columns: {self.columns}")
        self._rows: List[Tuple[str, Dict[str, bytes]]] = []
        self._keys: set = set()

    def add(self, key: str, cells: Dict[str, bytes]) -> None:
        if key in self._keys:
            raise ValueError(f"duplicate frame key: {key}")
        missing = [c for c in self.columns if c not in cells]
        if missing:
            raise ValueError(f"frame {key} missing columns: {missing}")
        extra = [c for c in cells if c not in self.columns]
        if extra:
            raise ValueError(f"frame {key} has undeclared columns: {extra}")
        self._keys.add(key)
        self._rows.append((key, {c: bytes(cells[c]) for c in self.columns}))

    def __len__(self) -> int:
        return len(self._rows)

    def build(self) -> bytes:
        if not self._rows:
            raise ValueError(f"cannot build empty pack for {self.dat_name}")
        header = json.dumps(
            {"dat_name": self.dat_name, "columns": self.columns, "version": VERSION},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        buf = bytearray()
        buf += MAGIC
        buf += VERSION.to_bytes(4, "little")
        buf += len(header).to_bytes(4, "little")
        buf += header
        while len(buf) % _ALIGN:
            buf += b"\x00"

        index_rows = []
        for key, cells in self._rows:
            entry = {}
            for col in self.columns:
                payload = cells[col]
                off = len(buf)
                buf += payload
                while len(buf) % _ALIGN:
                    buf += b"\x00"
                entry[col] = [off, len(payload)]
            index_rows.append({"k": key, "c": entry})

        index = json.dumps(
            {"columns": self.columns, "rows": index_rows},
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        index_off = len(buf)
        buf += index
        buf += TRAILER_MAGIC
        buf += index_off.to_bytes(8, "little")
        buf += len(index).to_bytes(8, "little")
        return bytes(buf)

    def write_to(self, store, key: str) -> int:
        data = self.build()
        store.put(key, data)
        return len(data)


class FramePackReader:
    """Read frames/columns from a FramePack through an ``ObjectStore``."""

    def __init__(self, store, path: str):
        self.store = store
        self.path = path
        self._loaded = False
        self._header: Dict = {}
        self._index: Dict[str, dict] = {}
        self._rows: List[dict] = []
        self._row_of: Dict[str, int] = {}
        self.value_bytes = 0

    def _load(self) -> None:
        if self._loaded:
            return
        size = self.store.head(self.path)
        if size < TRAILER_LEN + 16:
            raise PackFormatError(f"pack too small: {self.path} ({size} bytes)")
        tail = self.store.read(self.path, size - TRAILER_LEN, TRAILER_LEN)
        if tail[:8] != TRAILER_MAGIC or len(tail) != TRAILER_LEN:
            raise PackFormatError(f"bad trailer magic: {self.path}")
        index_off = int.from_bytes(tail[8:16], "little")
        index_len = int.from_bytes(tail[16:24], "little")
        if index_off + index_len != size - TRAILER_LEN:
            raise PackFormatError(f"corrupt trailer offsets: {self.path}")
        index_raw = self.store.read(self.path, index_off, index_len)
        self._index = json.loads(index_raw.decode("utf-8"))
        self._rows = self._index["rows"]
        prefix = self.store.read(self.path, 0, 12)
        if prefix[:4] != MAGIC:
            raise PackFormatError(f"bad header magic: {self.path}")
        header_len = int.from_bytes(prefix[8:12], "little")
        header_raw = self.store.read(self.path, 12, header_len)
        self._header = json.loads(header_raw.decode("utf-8"))
        if list(self._header.get("columns") or []) != list(self._index["columns"]):
            raise PackFormatError(f"header/index column mismatch: {self.path}")
        self._row_of = {row["k"]: i for i, row in enumerate(self._rows)}
        self._loaded = True

    @property
    def dat_name(self) -> str:
        self._load()
        return self._header.get("dat_name", "")

    @property
    def columns(self) -> List[str]:
        self._load()
        return list(self._header["columns"])

    @property
    def keys(self) -> List[str]:
        self._load()
        return [row["k"] for row in self._rows]

    @property
    def n_rows(self) -> int:
        self._load()
        return len(self._rows)

    def index_of(self, key: str) -> int:
        self._load()
        try:
            return self._row_of[key]
        except KeyError as exc:
            raise ValueError(f"frame key not found in {self.path}: {key!r}") from exc

    def read_row(self, row: int, columns: Iterable[str]) -> Tuple[Dict[str, bytes], List[Tuple[int, int]]]:
        """Return ``({column: bytes}, [(offset, length), ...])``."""
        self._load()
        if row < 0 or row >= len(self._rows):
            raise IndexError(f"row out of range: {row}")
        entry = self._rows[row]["c"]
        wanted = list(columns)
        unknown = [c for c in wanted if c not in entry]
        if unknown:
            raise ValueError(f"unknown columns {unknown}; available {list(entry)}")
        cells = [(col, entry[col][0], entry[col][1]) for col in wanted]
        spans = _merge_spans(cells)
        out: Dict[str, bytes] = {}
        for start, end, members in spans:
            chunk = self.store.read(self.path, start, end - start)
            self.value_bytes += len(chunk)
            for col, cell_off, cell_len in members:
                out[col] = chunk[cell_off - start : cell_off - start + cell_len]
        return out, [(start, end - start) for start, end, _ in spans]


def _merge_spans(cells):
    """Merge nearby byte ranges so one frame needs as few HTTP reads as possible."""
    ordered = sorted(cells, key=lambda item: item[1])
    spans: List[List] = []
    for col, off, length in ordered:
        end = off + length
        if spans and off <= spans[-1][1] + _ALIGN:
            spans[-1][1] = max(spans[-1][1], end)
            spans[-1][2].append((col, off, length))
        else:
            spans.append([off, end, [(col, off, length)]])
    return [(start, end, members) for start, end, members in spans]


class TimedPackReader(FramePackReader):
    """FramePackReader that records the wall time of each ``read_row``."""

    def read_row(self, row: int, columns: Iterable[str]):
        start = time.perf_counter()
        data, spans = super().read_row(row, columns)
        self.last_latency_ms = (time.perf_counter() - start) * 1000.0
        self.last_spans = spans
        return data, spans
