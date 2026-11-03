import sys

import pyarrow.parquet as pq
import pytest
import yaml

from token_balance import cli
from token_balance.synthetic import generate_dataset

PLUGIN_SOURCE = '''
from token_balance.models import BalancePlan, PlanRow


def stratum_fn(sample, cfg):
    return "custom=" + sample.modality


class RoundRobinBalancer:
    def __init__(self, cfg):
        self.cfg = cfg

    def allocate(self, records, world_size, accum_steps):
        rows = []
        slots = world_size * accum_steps
        for i, record in enumerate(records):
            slot = i % slots
            rows.append(
                PlanRow(
                    sample_id=record.sample_id,
                    dp_rank=slot // accum_steps,
                    accum_step=slot % accum_steps,
                    slot=slot,
                    tokens=record.cost,
                )
            )
        return BalancePlan(
            world_size=world_size,
            accum_steps=accum_steps,
            mode="custom",
            rows=rows,
        )


def balancer_factory(cfg):
    return RoundRobinBalancer(cfg)
'''


@pytest.fixture()
def plugin_module(tmp_path):
    module = tmp_path / "custom_plugins.py"
    module.write_text(PLUGIN_SOURCE, encoding="utf-8")
    sys.path.insert(0, str(tmp_path))
    try:
        yield "custom_plugins"
    finally:
        sys.path.remove(str(tmp_path))
        sys.modules.pop("custom_plugins", None)


def make_config(tmp_path, module_name):
    generate_dataset(str(tmp_path / "data"), num_samples=120, seed=0)
    payload = {
        "data": {"path": "data/samples.jsonl"},
        "sampling": {
            "builder": f"custom:{module_name}:stratum_fn",
            "strata": ["modality"],
        },
        "balance": {
            "world_size": 2,
            "accum_steps": 2,
            "algorithm": f"custom:{module_name}:balancer_factory",
        },
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_custom_stratum_builder_and_balancer(tmp_path, plugin_module):
    config = make_config(tmp_path, plugin_module)
    out = tmp_path / "out"
    assert cli.main(["--config", str(config), "--mode", "plan", "--out", str(out)]) == 0
    samples = pq.read_table(out / "per_sample.parquet").to_pylist()
    assert samples
    assert all(row["stratum"].startswith("custom=") for row in samples)
    plan = pq.read_table(out / "balance_plan.parquet").to_pylist()
    assert len(plan) == len(samples)
    assert {row["sample_id"] for row in plan} == {
        row["sample_id"] for row in samples
    }
    assert all(row["slot"] == row["dp_rank"] * 2 + row["accum_step"] for row in plan)


def test_unknown_custom_balancer_exits_1(tmp_path):
    generate_dataset(str(tmp_path / "data"), num_samples=20, seed=0)
    payload = {
        "data": {"path": "data/samples.jsonl"},
        "balance": {"algorithm": "custom:module_that_does_not_exist:factory"},
    }
    config = tmp_path / "c.yaml"
    config.write_text(yaml.safe_dump(payload), encoding="utf-8")
    assert cli.main(["--config", str(config), "--mode", "plan", "--out", str(tmp_path / "o")]) == 1