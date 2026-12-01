"""Pack raw frames into columnar FramePacks and emit the annotation index."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

# 让随附的 templates/data_fetcher 包可被直接运行时的脚本 import
_TEMPLATES_DIR = str(Path(__file__).resolve().parents[1])
if _TEMPLATES_DIR not in sys.path:
    sys.path.insert(0, _TEMPLATES_DIR)

from data_fetcher import FramePackWriter

# Demo surround-view camera set (previously imported from an unshipped demo
# module); replace with the real column list of your project.
CAMS = [
    "cam_front",
    "cam_front_left",
    "cam_front_right",
    "cam_back_left",
    "cam_back_right",
    "cam_back",
]

COLUMNS = CAMS + ["label", "meta"]
TRAIN_CAMS = ["cam_front", "cam_front_left", "cam_front_right"]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/local")
    parser.add_argument("--out", default="data/packs")
    parser.add_argument("--prefix", default="pack")
    args = parser.parse_args()

    raw = Path(args.raw)
    out = Path(args.out)
    if not (raw / "ann_raw.json").exists():
        raise SystemExit(f"missing {raw / 'ann_raw.json'}; prepare raw frames under {raw} first")
    ann_raw = json.loads((raw / "ann_raw.json").read_text(encoding="utf-8"))

    out.mkdir(parents=True, exist_ok=True)
    ann = {
        "version": "v1",
        "columns": COLUMNS,
        "camera_columns": CAMS,
        "train_cameras": TRAIN_CAMS,
        "label_column": "label",
        "meta_column": "meta",
        "dats": [],
    }
    column_bytes = {col: 0 for col in COLUMNS}
    counts = {col: 0 for col in COLUMNS}
    frame_full = []
    frame_train = []
    frame_label = []

    for dat in ann_raw["dats"]:
        dat_name = dat["dat_name"]
        writer = FramePackWriter(dat_name, COLUMNS)
        sizes_full, sizes_train, sizes_label = [], [], []
        for frame in dat["frames"]:
            frame_dir = raw / dat_name / str(frame["ts"])
            cells = {}
            for cam in CAMS:
                raw_bytes = (frame_dir / f"{cam}.jpg").read_bytes()
                cells[cam] = raw_bytes
                column_bytes[cam] += len(raw_bytes)
                counts[cam] += 1
            label_bytes = pickle.dumps(
                pickle.loads((frame_dir / "label.pkl").read_bytes()), protocol=4
            )
            meta = json.loads((frame_dir / "meta.json").read_text(encoding="utf-8"))
            meta_bytes = pickle.dumps(meta, protocol=4)
            cells["label"] = label_bytes
            cells["meta"] = meta_bytes
            column_bytes["label"] += len(label_bytes)
            column_bytes["meta"] += len(meta_bytes)
            counts["label"] += 1
            counts["meta"] += 1

            writer.add(f"{dat_name}_{frame['ts']}", cells)
            sizes_full.append(sum(len(v) for v in cells.values()))
            sizes_train.append(sum(len(cells[c]) for c in TRAIN_CAMS) + len(label_bytes))
            sizes_label.append(len(label_bytes))

        pack_key = f"{args.prefix}/{dat_name}.fpk"
        pack_path = out / pack_key
        pack_path.parent.mkdir(parents=True, exist_ok=True)
        pack_bytes = writer.build()
        pack_path.write_bytes(pack_bytes)
        ann["dats"].append(
            {
                "dat_name": dat_name,
                "dat_id": dat["dat_id"],
                "version": dat.get("version", "v1"),
                "pack_key": pack_key,
                "pack_bytes": len(pack_bytes),
                "frames": dat["frames"],
            }
        )
        frame_full.extend(sizes_full)
        frame_train.extend(sizes_train)
        frame_label.extend(sizes_label)
        print(f"packed {dat_name}: {len(dat['frames'])} frames, {len(pack_bytes)/1024:.1f} KiB")

    manifest = {
        "columns": COLUMNS,
        "camera_columns": CAMS,
        "train_cameras": TRAIN_CAMS,
        "label_column": "label",
        "column_bytes": column_bytes,
        "column_counts": counts,
        "avg_frame_bytes": {
            "full": sum(frame_full) // max(len(frame_full), 1),
            "train": sum(frame_train) // max(len(frame_train), 1),
            "label_only": sum(frame_label) // max(len(frame_label), 1),
        },
        "totals": {
            "full": sum(frame_full),
            "train": sum(frame_train),
            "label_only": sum(frame_label),
            "packs": sum(d["pack_bytes"] for d in ann["dats"]),
            "frames": len(frame_full),
        },
    }
    (out / "ann.json").write_text(json.dumps(ann, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        "totals: full={:.1f}MiB train={:.1f}MiB label_only={:.1f}KiB packs={:.1f}MiB frames={}".format(
            manifest["totals"]["full"] / 1024 / 1024,
            manifest["totals"]["train"] / 1024 / 1024,
            manifest["totals"]["label_only"] / 1024,
            manifest["totals"]["packs"] / 1024 / 1024,
            manifest["totals"]["frames"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
