"""Stratified sampling for calibration dataset construction."""

from __future__ import annotations

import random
import zlib
from typing import List

from ..config import SamplingConfig
from ..models import EstimateRecord


def stratified_sample(
    records: List[EstimateRecord],
    sampling_cfg: SamplingConfig,
    require_real: bool = True,
) -> List[EstimateRecord]:
    """Stratified sample from records, deterministic per stratum."""
    if require_real:
        records = [r for r in records if r.tokens_real is not None and r.tokens_real > 0]

    groups: dict[str, List[EstimateRecord]] = {}
    for r in records:
        groups.setdefault(r.stratum, []).append(r)

    result: List[EstimateRecord] = []
    for stratum in sorted(groups.keys()):
        group = groups[stratum]
        seed_val = sampling_cfg.seed + zlib.crc32(stratum.encode("utf-8"))
        rng = random.Random(seed_val)
        shuffled = list(group)
        rng.shuffle(shuffled)
        take = min(sampling_cfg.per_stratum, len(shuffled))
        result.extend(shuffled[:take])

    return result
