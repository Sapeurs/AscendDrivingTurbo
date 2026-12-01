"""Index-store unit tests.

Run this file in the same directory as ``index_store.py`` (the shipped
``../adapters`` layout is auto-detected); only the standard library and the
sibling file are required.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

# index_store.py lives in ../adapters in the shipped layout; when ported, copy
# it next to this test (or keep the relative layout).
_ADAPTERS = Path(__file__).resolve().parents[1] / "adapters"
if _ADAPTERS.is_dir() and str(_ADAPTERS) not in sys.path:
    sys.path.insert(0, str(_ADAPTERS))

from index_store import (  # noqa: E402
    build_index,
    fingerprint,
    index_meta,
    open_index,
    records,
)


def write_ann(tmp: Path) -> Path:
    ann = {
        "dats": [
            {
                "dat_name": "DAT_X",
                "pack_key": "pack/DAT_X.fpk",
                "frames": [
                    {"ts": "100", "frame_idx": 0, "label_cls": 0},
                    {"ts": "200", "frame_idx": 1, "label_cls": 2},
                ],
            },
            {
                "dat_name": "DAT_Y",
                "pack_key": "pack/DAT_Y.fpk",
                "frames": [{"ts": "300", "frame_idx": 0, "label_cls": 1}],
            },
        ]
    }
    path = tmp / "ann.json"
    path.write_text(json.dumps(ann), encoding="utf-8")
    return path


class IndexStoreTest(unittest.TestCase):
    def test_build_and_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ann = write_ann(tmp)
            cache = tmp / "cache"
            target = build_index(ann, cache)
            self.assertTrue((target / "index.sqlite").exists())
            self.assertEqual(target.name, fingerprint(ann))
            conn = open_index(cache, target.name)
            rows = records(conn)
            self.assertEqual([r["dat_name"] for r in rows], ["DAT_X", "DAT_X", "DAT_Y"])
            meta = index_meta(cache, target.name)
            self.assertEqual(meta["frames"], "3")
            conn.close()

    def test_cache_hit_and_force_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ann = write_ann(tmp)
            cache = tmp / "cache"
            first = build_index(ann, cache)
            mtime = (first / "index.sqlite").stat().st_mtime_ns
            second = build_index(ann, cache)
            self.assertEqual(first, second)
            self.assertEqual(mtime, (second / "index.sqlite").stat().st_mtime_ns)
            build_index(ann, cache, force=True)
            self.assertTrue((second / "index.sqlite").exists())

    def test_ann_change_changes_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            ann = write_ann(tmp)
            fp1 = fingerprint(ann)
            data = json.loads(ann.read_text(encoding="utf-8"))
            data["dats"][0]["frames"].append({"ts": "400", "frame_idx": 2, "label_cls": 1})
            ann.write_text(json.dumps(data), encoding="utf-8")
            self.assertNotEqual(fp1, fingerprint(ann))


if __name__ == "__main__":
    unittest.main()
