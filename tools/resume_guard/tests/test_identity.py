from resume_guard.config import IdentityConfig
from resume_guard.identity import (
    Identity,
    compare_identity,
    identity_fingerprint,
    severity_for_field,
)


def test_fingerprint_is_stable_and_sensitive():
    base = Identity()
    assert base.fingerprint() == Identity().fingerprint()
    assert base.fingerprint() != Identity(num_workers=1).fingerprint()
    assert len(base.fingerprint()) == 64


def test_from_config_and_dict_agree():
    config = IdentityConfig(world_size=8, tp=2, num_workers=4)
    assert Identity.from_config(config).to_dict() == Identity.from_dict(
        Identity.from_config(config).to_dict()
    ).to_dict()
    assert identity_fingerprint(config) == Identity.from_config(config).fingerprint()


def test_compare_detects_and_classifies():
    saved = Identity()
    current = Identity(num_workers=4, tp=2, world_size=2, seed_offset=7)
    mismatches = compare_identity(saved, current)
    fields = {item.field: item.severity for item in mismatches}
    assert fields["num_workers"] == "dataloader"
    assert fields["tp"] == "topology"
    assert fields["world_size"] == "topology"
    assert fields["seed_offset"] == "critical"


def test_compare_ignores_equal_identity():
    assert compare_identity(Identity(), Identity()) == []


def test_severity_mapping():
    assert severity_for_field("data_version") == "critical"
    assert severity_for_field("accum_steps") == "critical"
    assert severity_for_field("dp") == "topology"
    assert severity_for_field("num_workers") == "dataloader"