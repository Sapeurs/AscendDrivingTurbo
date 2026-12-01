import json
import tempfile
import unittest
import sys
from pathlib import Path

import yaml

# 让随附的 templates/data_fetcher 包可被直接运行时的脚本 import
_TEMPLATES_DIR = str(Path(__file__).resolve().parents[1])
if _TEMPLATES_DIR not in sys.path:
    sys.path.insert(0, _TEMPLATES_DIR)

from data_fetcher import FramePackWriter
from data_fetcher.stores import LocalStore
from data_fetcher import data_fetcher_creator


def make_layout(tmp: Path):
    (tmp / "root").mkdir(parents=True, exist_ok=True)
    writer = FramePackWriter("DAT_B", ["cam_front", "label"])
    for i in range(5):
        writer.add(
            f"DAT_B_{i}",
            {"cam_front": b"img" * (50 + i), "label": json.dumps({"cls": i % 3}).encode()},
        )
    store = LocalStore(str(tmp / "root"))
    store.put("pack/DAT_B.fpk", writer.build())
    cfg = {
        "BASE": {
            "GET_FRAME_MAX_THREADS": 4,
            "GET_FRAME_MAX_RETRIES": 2,
            "DATA_TAKE_ERROR_THRESHOLD": 0.05,
            "FUSE_MIN_SAMPLES": 5,
            "FETCH_DATA_TIME_THRESHOLD_MS": 500,
            "PREFETCH_THREADS": 2,
            "PREFETCH_CACHE_MB": 8,
        },
        "TEST": {"BACKEND": "local", "ROOT": str(tmp / "root")},
    }
    cfg_path = tmp / "fetcher.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return cfg_path


class FetcherTest(unittest.TestCase):
    def test_fetch_and_stats(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_layout(Path(tmp))
            fetcher = data_fetcher_creator(str(cfg), "TEST", "pack")
            try:
                payload = fetcher.fetch_frame_data(
                    "DAT_B", "1", [("pack/DAT_B.fpk", ["cam_front", "label"])]
                )[0]
                self.assertEqual(payload["cam_front"], b"img" * 51)
                self.assertIn("cam_front", fetcher.stats()["source_ratios"])
            finally:
                fetcher.close()

    def test_prefetch_hits_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_layout(Path(tmp))
            fetcher = data_fetcher_creator(str(cfg), "TEST", "pack")
            try:
                fetcher.prefetch_frames(
                    [{"dat_name": "DAT_B", "time_stamp": "3", "lance_infos": [("pack/DAT_B.fpk", ["label"])]}]
                )
                fetcher.flush_prefetch()
                fetcher.fetch_frame_data("DAT_B", "3", [("pack/DAT_B.fpk", ["label"])])
                stats = fetcher.stats()
                self.assertGreater(stats["cache_hits"], 0)
                self.assertIn("prefetch", stats["source_ratios"]["label"])
            finally:
                fetcher.close()

    def test_single_failure_surfaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_layout(Path(tmp))
            fetcher = data_fetcher_creator(
                str(cfg), "TEST", "pack", fault={"fail_rate": 1.0}
            )
            try:
                with self.assertRaises(OSError):
                    fetcher.fetch_frame_data("DAT_B", "1", [("pack/DAT_B.fpk", ["label"])])
            finally:
                fetcher.close()

    def test_error_budget_fuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_layout(Path(tmp))
            fetcher = data_fetcher_creator(
                str(cfg), "TEST", "pack", fault={"fail_rate": 1.0}
            )
            fused = False
            try:
                for i in range(20):
                    try:
                        fetcher.fetch_frame_data("DAT_B", str(i % 5), [("pack/DAT_B.fpk", ["label"])])
                    except RuntimeError as exc:
                        fused = "error rate" in str(exc).lower()
                        break
                    except OSError:
                        pass
            finally:
                fetcher.close()
            self.assertTrue(fused)

    def test_missing_frame_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_layout(Path(tmp))
            fetcher = data_fetcher_creator(str(cfg), "TEST", "pack")
            try:
                with self.assertRaises(ValueError):
                    fetcher.fetch_frame_data("DAT_B", "999", [("pack/DAT_B.fpk", ["label"])])
            finally:
                fetcher.close()


if __name__ == "__main__":
    unittest.main()
