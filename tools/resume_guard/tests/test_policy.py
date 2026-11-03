from resume_guard.config import PolicyConfig
from resume_guard.identity import compare_identity, Identity
from resume_guard.policy import (
    Issue,
    evaluate_identity,
    evaluate_issues,
    evaluate_verify,
    level_satisfies,
    worst_achievable_level,
)


def test_level_satisfies():
    assert level_satisfies("L0", "L0")
    assert level_satisfies("L2", "L0")
    assert level_satisfies("L0", "L1")
    assert not level_satisfies("L1", "L0")
    assert not level_satisfies(None, "L1")


def test_identity_mismatch_refuse():
    mismatches = compare_identity(Identity(), Identity(num_workers=2))
    decision = evaluate_identity(mismatches, PolicyConfig(on_mismatch="refuse"))
    assert decision.status == "refuse"
    assert decision.exit_code == 3
    assert "num_workers" in decision.reasons[0]


def test_identity_mismatch_degrade_marks_level():
    mismatches = compare_identity(Identity(), Identity(tp=2, world_size=2))
    decision = evaluate_identity(mismatches, PolicyConfig(on_mismatch="degrade"))
    assert decision.status == "degrade"
    assert decision.degraded is True
    assert decision.achieved_level == "L1"
    assert "topology" in " ".join(decision.reasons)


def test_identity_mismatch_warn():
    mismatches = compare_identity(Identity(), Identity(seed_offset=1))
    decision = evaluate_identity(mismatches, PolicyConfig(on_mismatch="warn"))
    assert decision.status == "warn"
    assert decision.exit_code == 1


def test_identity_match_is_ok():
    decision = evaluate_identity([], PolicyConfig())
    assert decision.status == "ok"
    assert decision.exit_code == 0
    assert worst_achievable_level([]) == "L2"


def test_verify_meets_target():
    decision = evaluate_verify("L0", PolicyConfig(target_level="L0"))
    assert decision.status == "ok"
    assert evaluate_verify("L2", PolicyConfig(target_level="L2")).status == "ok"
    assert evaluate_verify("L0", PolicyConfig(target_level="L1")).status == "ok"


def test_verify_below_target_modes():
    refused = evaluate_verify("L1", PolicyConfig(target_level="L0", on_mismatch="refuse"))
    assert refused.status == "refuse"
    degraded = evaluate_verify("L1", PolicyConfig(target_level="L0", on_mismatch="degrade"))
    assert degraded.status == "degrade" and degraded.degraded
    warned = evaluate_verify("L1", PolicyConfig(target_level="L0", on_mismatch="warn"))
    assert warned.status == "warn"


def test_verify_failure_with_issue_evidence():
    issue = Issue("optimizer_missing", "optimizer not restored", severity="error", category="optimizer")
    decision = evaluate_verify(
        "L1", PolicyConfig(target_level="L0", on_mismatch="refuse"), [issue]
    )
    assert decision.status == "refuse"
    assert "optimizer not restored" in decision.reasons[0]


def test_verify_meets_target_but_error_issue_is_not_silent():
    issue = Issue("rng_missing", "rng not restored", severity="error")
    decision = evaluate_verify("L0", PolicyConfig(target_level="L0"), [issue])
    assert decision.status == "warn"
    assert "rng not restored" in decision.reasons[0]


def test_evaluate_issues_severity_mapping():
    assert evaluate_issues([]).status == "ok"
    warn = evaluate_issues([Issue("x", "minor", severity="warn")])
    assert warn.status == "warn"
    error = evaluate_issues([Issue("y", "fatal", severity="error")])
    assert error.status == "refuse"
    assert error.exit_code == 3