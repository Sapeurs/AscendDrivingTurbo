"""LPT (Longest Processing Time) offline and streaming balancers."""

from __future__ import annotations

from typing import List, Sequence

from ..errors import BalanceError
from ..models import BalancePlan, EstimateRecord, PlanRow


def _validate(world_size: int, accum_steps: int) -> None:
    if world_size < 1:
        raise BalanceError(f"world_size must be >= 1, got {world_size}")
    if accum_steps < 1:
        raise BalanceError(f"accum_steps must be >= 1, got {accum_steps}")


def _greedy_assign(
    records: Sequence[EstimateRecord],
    world_size: int,
    accum_steps: int,
) -> List[PlanRow]:
    rank_totals = [0.0] * world_size
    slot_totals = [[0.0] * accum_steps for _ in range(world_size)]
    rows: List[PlanRow] = []

    for rec in records:
        best_rank = 0
        best_rank_total = rank_totals[0]
        for r in range(1, world_size):
            rt = rank_totals[r]
            if rt < best_rank_total or (rt == best_rank_total and r < best_rank):
                best_rank = r
                best_rank_total = rt

        best_step = 0
        best_slot_total = slot_totals[best_rank][0]
        for s in range(1, accum_steps):
            st = slot_totals[best_rank][s]
            if st < best_slot_total or (st == best_slot_total and s < best_step):
                best_step = s
                best_slot_total = st

        slot = best_rank * accum_steps + best_step
        rows.append(PlanRow(
            sample_id=rec.sample_id,
            dp_rank=best_rank,
            accum_step=best_step,
            slot=slot,
            tokens=rec.cost,
        ))
        rank_totals[best_rank] += rec.cost
        slot_totals[best_rank][best_step] += rec.cost

    return rows


def allocate(
    records: Sequence[EstimateRecord],
    world_size: int,
    accum_steps: int,
) -> BalancePlan:
    """Offline LPT allocation: sort by cost desc, greedy assign."""
    _validate(world_size, accum_steps)
    sorted_records = sorted(records, key=lambda r: (-r.cost, r.index))
    rows = _greedy_assign(sorted_records, world_size, accum_steps)
    return BalancePlan(world_size=world_size, accum_steps=accum_steps, mode="offline", rows=rows)


def allocate_streaming(
    records: Sequence[EstimateRecord],
    world_size: int,
    accum_steps: int,
) -> BalancePlan:
    """Streaming allocation: greedy assign in input order (no global reorder)."""
    _validate(world_size, accum_steps)
    rows = _greedy_assign(records, world_size, accum_steps)
    return BalancePlan(world_size=world_size, accum_steps=accum_steps, mode="streaming", rows=rows)
