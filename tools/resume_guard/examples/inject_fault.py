from __future__ import annotations

import shutil
import sys
from pathlib import Path

from resume_guard.adapters.backend_mini import MiniBackend
from resume_guard.config import load_config

FAULTS = {
    "optimizer": "optimizer.pt",
    "rng": "rng.pt",
    "dataloader": "dataloader.pt",
}


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[2] not in FAULTS:
        print(
            f"usage: inject_fault.py <config.yaml> <{'|'.join(FAULTS)}>",
            file=sys.stderr,
        )
        return 4
    config = load_config(argv[1])
    fault = argv[2]
    backend = MiniBackend(config)
    source = backend.find_latest(config.run.ckpt_dir)
    if source is None:
        print("no checkpoint found; run make_checkpoint.py first", file=sys.stderr)
        return 4
    target = Path(config.run.ckpt_dir + f"_fault_{fault}") / source.name
    if target.parent.exists():
        shutil.rmtree(target.parent)
    shutil.copytree(source, target)
    victim = target / FAULTS[fault]
    if victim.exists():
        victim.unlink()
    print(str(target.parent))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))