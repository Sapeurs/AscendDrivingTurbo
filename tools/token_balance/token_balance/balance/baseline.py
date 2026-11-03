"""Random baseline balancers for comparison."""

from __future__ import annotations

import random as _random
from typing import Sequence

from ..errors import BalanceError
from ..models import BalancePlan, EstimateRecord, PlanRow


def random_plan(
    records: Sequence[EstimateRecord],
    world_size: int,
    accum_steps: int,
    seed: int = 0,
) -> BalancePlan:
    """Assign each sample uniformly to a random slot."""
    if world_size < 1:
        raise BalanceError(f"world_size must be >= 1, got {world_size}")
    if accum_steps < 1:
        raise BalanceError(f"accum_steps must be >= 1, got {accum_steps}")
    rng = _random.Random(seed)
    total_slots = world_size * accum_steps
    rows: list[PlanRow] = []
    for rec in records:
        slot = rng.randint(0, total_slots - 1)
        dp_rank = slot // accum_steps
        accum_step = slot % accum_steps
        rows.append(PlanRow(
            sample_id=rec.sample_id,
            dp_rank=dp_rank,
            accum_step=accum_step,
            slot=slot,
            tokens=rec.cost,
        ))
    return BalancePlan(world_size=world_size, accum_steps=accum_steps, mode="random", rows=rows)


def random_streaming_plan(
    records: Sequence[EstimateRecord],
    world_size: int,
    accum_steps: int,
    seed: int = 0,
) -> BalancePlan:
    """Alias for random_plan (same deterministic random assignment)."""
    return random_plan(records, world_size, accum_steps, seed)
