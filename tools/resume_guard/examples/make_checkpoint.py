from __future__ import annotations

import shutil
import sys
from pathlib import Path

from resume_guard.adapters.backend_mini import MiniBackend
from resume_guard.config import load_config


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: make_checkpoint.py <config.yaml> [steps]", file=sys.stderr)
        return 4
    config = load_config(argv[1])
    steps = int(argv[2]) if len(argv) > 2 else config.run.save_interval * 2
    ckpt_root = Path(config.run.ckpt_dir)
    if ckpt_root.exists():
        shutil.rmtree(ckpt_root)
    backend = MiniBackend(config)
    backend.reset(seed=1234 + config.identity.seed_offset)
    save_at = max(1, steps // 2)
    records = backend.train_steps(steps, save_at_step=save_at)
    print(f"ckpt_dir: {ckpt_root}")
    print(f"steps: {len(records)} saved_at: {save_at}")
    print(f"last_loss: {records[-1].loss!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))