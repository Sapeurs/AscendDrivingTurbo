"""Tests for balance layer: LPT, baseline, stats, integrity."""

from __future__ import annotations

import numpy as np
import pytest

from token_balance.balance import (
    allocate,
    allocate_streaming,
    assignment_map,
    compare_plans,
    plan_stats,
    random_plan,
    random_streaming_plan,
    verify_plan_integrity,
)
from token_balance.errors import BalanceError
from token_balance.models import BalancePlan, EstimateRecord, PlanRow


def _make_records(costs: list[float]) -> list[EstimateRecord]:
    return [
        EstimateRecord(
            sample_id=f"s{i}", index=i, modality="text", stratum="default",
            tokens_proxy=int(c), tokens_calibrated=None,
        )
        for i, c in enumerate(costs)
    ]


def _make_equal_records(n: int, cost: float = 10.0) -> list[EstimateRecord]:
    return _make_records([cost] * n)


class TestTinyHandComputed:
    def test_equal_costs_2ranks_2steps(self):
        recs = _make_equal_records(4, cost=10.0)
        plan = allocate(recs, world_size=2, accum_steps=2)
        assert len(plan.rows) == 4
        amap = {r.sample_id: (r.dp_rank, r.accum_step, r.slot) for r in plan.rows}
        assert amap["s0"] == (0, 0, 0)
        assert amap["s1"] == (1, 0, 2)
        assert amap["s2"] == (0, 1, 1)
        assert amap["s3"] == (1, 1, 3)

    def test_tie_break_rank(self):
        recs = _make_equal_records(2, cost=5.0)
        plan = allocate(recs, world_size=2, accum_steps=1)
        assert plan.rows[0].dp_rank == 0
        assert plan.rows[1].dp_rank == 1

    def test_tie_break_accum_step(self):
        recs = _make_equal_records(4, cost=5.0)
        plan = allocate(recs, world_size=1, accum_steps=4)
        steps = [r.accum_step for r in plan.rows]
        assert steps == [0, 1, 2, 3]


class TestEverySampleOnce:
    def test_all_samples_placed_exactly_once(self):
        recs = _make_records([1, 2, 3, 4, 5, 6, 7, 8])
        plan = allocate(recs, world_size=4, accum_steps=2)
        ids = [r.sample_id for r in plan.rows]
        assert sorted(ids) == [f"s{i}" for i in range(8)]
        assert len(set(ids)) == 8

    def test_slot_validity(self):
        recs = _make_records([10, 20, 30, 40, 50])
        plan = allocate(recs, world_size=3, accum_steps=2)
        for row in plan.rows:
            assert row.slot == row.dp_rank * plan.accum_steps + row.accum_step
            assert 0 <= row.dp_rank < plan.world_size
            assert 0 <= row.accum_step < plan.accum_steps

    def test_determinism(self):
        recs = _make_records([5, 3, 8, 1, 9, 2])
        p1 = allocate(recs, 4, 2)
        p2 = allocate(recs, 4, 2)
        t1 = tuple((r.sample_id, r.dp_rank, r.accum_step, r.slot) for r in p1.rows)
        t2 = tuple((r.sample_id, r.dp_rank, r.accum_step, r.slot) for r in p2.rows)
        assert t1 == t2


class TestQualityAcceptance:
    @pytest.fixture()
    def heavy_tail_records(self):
        rng = np.random.RandomState(0)
        raw = rng.lognormal(mean=3.0, sigma=1.5, size=5000)
        costs = [max(1, int(round(v))) for v in raw]
        return _make_records(costs)

    @pytest.mark.parametrize("world_size,accum_steps", [
        (1, 1), (2, 1), (8, 1), (64, 1),
        (1, 2), (2, 2), (8, 2), (64, 2),
    ])
    def test_lpt_beats_random(self, heavy_tail_records, world_size, accum_steps):
        lpt_plan = allocate(heavy_tail_records, world_size, accum_steps)
        lpt_stats = plan_stats(lpt_plan)

        random_covs = []
        random_mmrs = []
        for seed in range(3):
            rp = random_plan(heavy_tail_records, world_size, accum_steps, seed=seed)
            rs = plan_stats(rp)
            random_covs.append(rs["cov"])
            random_mmrs.append(rs["max_mean_ratio"])

        min_random_cov = min(random_covs)
        min_random_mmr = min(random_mmrs)

        if world_size == 1:
            assert lpt_stats["cov"] == 0.0
        else:
            assert lpt_stats["cov"] < min_random_cov * 0.2
            assert lpt_stats["cov"] < 0.05

        assert lpt_stats["max_mean_ratio"] <= min_random_mmr + 1e-12


class TestStreaming:
    def test_streaming_deterministic(self):
        recs = _make_records([10, 20, 30, 40, 50, 60])
        p1 = allocate_streaming(recs, 3, 2)
        p2 = allocate_streaming(recs, 3, 2)
        t1 = tuple((r.sample_id, r.dp_rank, r.accum_step, r.slot) for r in p1.rows)
        t2 = tuple((r.sample_id, r.dp_rank, r.accum_step, r.slot) for r in p2.rows)
        assert t1 == t2

    def test_streaming_beats_random(self):
        rng = np.random.RandomState(42)
        raw = rng.lognormal(mean=3.0, sigma=1.5, size=5000)
        costs = [max(1, int(round(v))) for v in raw]
        recs = _make_records(costs)

        ws, as_ = 8, 2
        sp = allocate_streaming(recs, ws, as_)
        ss = plan_stats(sp)

        random_covs = []
        for seed in range(3):
            rp = random_plan(recs, ws, as_, seed=seed)
            rs = plan_stats(rp)
            random_covs.append(rs["cov"])

        assert ss["cov"] < min(random_covs)
        for row in sp.rows:
            assert row.slot == row.dp_rank * as_ + row.accum_step
            assert 0 <= row.dp_rank < ws
            assert 0 <= row.accum_step < as_


class TestIntegrity:
    def test_ok_plan(self):
        recs = _make_records([10, 20, 30])
        plan = allocate(recs, 2, 1)
        result = verify_plan_integrity(recs, plan)
        assert result["ok"] is True
        assert result["missing"] == []
        assert result["duplicate"] == []
        assert result["unknown"] == []
        assert result["out_of_range"] == []

    def test_missing_detected(self):
        recs = _make_records([10, 20, 30])
        plan = allocate(recs[:2], 2, 1)
        result = verify_plan_integrity(recs, plan)
        assert result["ok"] is False
        assert "s2" in result["missing"]

    def test_duplicate_detected(self):
        plan = BalancePlan(
            world_size=2, accum_steps=1, mode="test",
            rows=[
                PlanRow(sample_id="s0", dp_rank=0, accum_step=0, slot=0, tokens=10),
                PlanRow(sample_id="s0", dp_rank=1, accum_step=0, slot=1, tokens=10),
            ],
        )
        result = verify_plan_integrity(["s0", "s1"], plan)
        assert result["ok"] is False
        assert "s0" in result["duplicate"]

    def test_unknown_detected(self):
        plan = BalancePlan(
            world_size=2, accum_steps=1, mode="test",
            rows=[
                PlanRow(sample_id="s0", dp_rank=0, accum_step=0, slot=0, tokens=10),
                PlanRow(sample_id="s99", dp_rank=1, accum_step=0, slot=1, tokens=10),
            ],
        )
        result = verify_plan_integrity(["s0", "s1"], plan)
        assert result["ok"] is False
        assert "s99" in result["unknown"]

    def test_out_of_range_slot(self):
        plan = BalancePlan(
            world_size=2, accum_steps=2, mode="test",
            rows=[
                PlanRow(sample_id="s0", dp_rank=0, accum_step=0, slot=99, tokens=10),
            ],
        )
        result = verify_plan_integrity(["s0"], plan)
        assert result["ok"] is False
        assert "s0" in result["out_of_range"]

    def test_string_ids_input(self):
        plan = BalancePlan(
            world_size=2, accum_steps=1, mode="test",
            rows=[
                PlanRow(sample_id="a", dp_rank=0, accum_step=0, slot=0, tokens=10),
                PlanRow(sample_id="b", dp_rank=1, accum_step=0, slot=1, tokens=20),
            ],
        )
        result = verify_plan_integrity(["a", "b"], plan)
        assert result["ok"] is True


class TestValidationErrors:
    def test_world_size_zero(self):
        with pytest.raises(BalanceError):
            allocate(_make_records([1]), world_size=0, accum_steps=1)

    def test_world_size_negative(self):
        with pytest.raises(BalanceError):
            allocate(_make_records([1]), world_size=-1, accum_steps=1)

    def test_accum_steps_zero(self):
        with pytest.raises(BalanceError):
            allocate(_make_records([1]), world_size=1, accum_steps=0)

    def test_streaming_world_size_zero(self):
        with pytest.raises(BalanceError):
            allocate_streaming(_make_records([1]), world_size=0, accum_steps=1)

    def test_streaming_accum_steps_zero(self):
        with pytest.raises(BalanceError):
            allocate_streaming(_make_records([1]), world_size=1, accum_steps=0)

    def test_random_plan_world_size_zero(self):
        with pytest.raises(BalanceError):
            random_plan(_make_records([1]), world_size=0, accum_steps=1, seed=0)


class TestStats:
    def test_plan_stats_basic(self):
        recs = _make_records([10, 20, 30])
        plan = allocate(recs, 2, 1)
        stats = plan_stats(plan)
        assert stats["world_size"] == 2
        assert stats["accum_steps"] == 1
        assert stats["num_samples"] == 3
        assert stats["mean"] > 0
        assert stats["variance"] >= 0
        assert stats["std"] >= 0
        assert len(stats["per_rank"]) == 2
        assert len(stats["per_slot"]) == 2

    def test_assignment_map(self):
        recs = _make_records([10, 20])
        plan = allocate(recs, 2, 1)
        amap = assignment_map(plan)
        assert set(amap.keys()) == {"s0", "s1"}
        for sid, (dr, as_) in amap.items():
            assert isinstance(dr, int)
            assert isinstance(as_, int)

    def test_compare_plans(self):
        recs = _make_records([10, 20, 30, 40])
        lpt = allocate(recs, 2, 1)
        rand = random_plan(recs, 2, 1, seed=0)
        result = compare_plans(lpt, rand)
        assert "cov_candidate" in result
        assert "cov_baseline" in result
        assert "cov_reduction_ratio" in result
        assert "improved" in result
        assert isinstance(result["improved"], bool)

    def test_compare_plans_zero_baseline_cov(self):
        plan_a = BalancePlan(
            world_size=2, accum_steps=1, mode="test",
            rows=[
                PlanRow("s0", 0, 0, 0, 10),
                PlanRow("s1", 1, 0, 1, 10),
            ],
        )
        plan_b = BalancePlan(
            world_size=2, accum_steps=1, mode="test",
            rows=[
                PlanRow("s0", 0, 0, 0, 10),
                PlanRow("s1", 1, 0, 1, 10),
            ],
        )
        result = compare_plans(plan_a, plan_b)
        assert result["cov_reduction_ratio"] == 0.0

    def test_random_streaming_plan_alias(self):
        recs = _make_records([10, 20, 30])
        p1 = random_plan(recs, 2, 1, seed=42)
        p2 = random_streaming_plan(recs, 2, 1, seed=42)
        t1 = tuple((r.sample_id, r.dp_rank, r.accum_step) for r in p1.rows)
        t2 = tuple((r.sample_id, r.dp_rank, r.accum_step) for r in p2.rows)
        assert t1 == t2
