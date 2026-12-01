import tempfile
import unittest
import sys
from pathlib import Path

# 让随附的 templates/data_fetcher 包可被直接运行时的脚本 import
_TEMPLATES_DIR = str(Path(__file__).resolve().parents[1])
if _TEMPLATES_DIR not in sys.path:
    sys.path.insert(0, _TEMPLATES_DIR)

from data_fetcher import FramePackReader, FramePackWriter, PackFormatError
from data_fetcher.stores import LocalStore


class FramePackTest(unittest.TestCase):
    def _build(self, tmp: Path):
        writer = FramePackWriter("DAT_A", ["cam_front", "cam_rear", "label"])
        for i in range(3):
            writer.add(
                f"DAT_A_{i}",
                {
                    "cam_front": b"F" * (100 + i),
                    "cam_rear": b"R" * (50 + i),
                    "label": f"label-{i}".encode(),
                },
            )
        store = LocalStore(str(tmp))
        store.put("pack/DAT_A.fpk", writer.build())
        return store

    def test_roundtrip_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._build(Path(tmp))
            reader = FramePackReader(store, "pack/DAT_A.fpk")
            self.assertEqual(reader.columns, ["cam_front", "cam_rear", "label"])
            self.assertEqual(reader.keys, ["DAT_A_0", "DAT_A_1", "DAT_A_2"])
            self.assertEqual(reader.n_rows, 3)
            row = reader.index_of("DAT_A_2")
            cells, spans = reader.read_row(row, ["label"])
            self.assertEqual(cells["label"], b"label-2")
            self.assertEqual(len(spans), 1)

    def test_column_pruning_reads_less(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._build(Path(tmp))
            reader = FramePackReader(store, "pack/DAT_A.fpk")
            row = reader.index_of("DAT_A_1")
            before = store.bytes_read
            cells, _spans = reader.read_row(row, ["label"])
            label_bytes = store.bytes_read - before
            before = store.bytes_read
            cells2, _spans2 = reader.read_row(row, ["cam_front", "cam_rear", "label"])
            full_bytes = store.bytes_read - before
            self.assertLess(label_bytes, full_bytes)
            self.assertEqual(cells2["cam_front"], b"F" * 101)
            self.assertEqual(cells2["cam_rear"], b"R" * 51)

    def test_missing_key_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = self._build(Path(tmp))
            reader = FramePackReader(store, "pack/DAT_A.fpk")
            with self.assertRaises(ValueError):
                reader.index_of("DAT_A_999")

    def test_corrupt_pack_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(tmp)
            store.put("pack/broken.fpk", b"not a pack")
            reader = FramePackReader(store, "pack/broken.fpk")
            with self.assertRaises(PackFormatError):
                reader.n_rows


if __name__ == "__main__":
    unittest.main()
