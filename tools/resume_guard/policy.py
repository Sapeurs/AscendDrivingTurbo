from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence

from .config import PolicyConfig
from .identity import IdentityMismatch

EXIT_OK = 0
EXIT_WARN = 1
EXIT_DEGRADE = 2
EXIT_REFUSE = 3
EXIT_RUNTIME = 4

STATUS_EXIT = {
    "ok": EXIT_OK,
    "warn": EXIT_WARN,
    "degrade": EXIT_DEGRADE,
    "refuse": EXIT_REFUSE,
    "runtime": EXIT_RUNTIME,
}

LEVEL_RANK = {"L1": 1, "L0": 2, "L2": 3}
LEVEL_ORDER = ("L1", "L0", "L2")


@dataclass(frozen=True)
class Issue:
    code: str
    message: str
    severity: str = "warn"
    category: str = ""
    evidence: str = ""
    remedy: str = ""

    def describe(self) -> str:
        parts = [f"{self.code}: {self.message}"]
        if self.evidence:
            parts.append(f"evidence={self.evidence}")
        if self.remedy:
            parts.append(f"remedy={self.remedy}")
        return " | ".join(parts)


@dataclass
class Decision:
    status: str
    reasons: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    target_level: str = "L0"
    achieved_level: Optional[str] = None
    degraded: bool = False

    @property
    def exit_code(self) -> int:
        return STATUS_EXIT[self.status]

    @property
    def passed(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "exit_code": self.exit_code,
            "reasons": list(self.reasons),
            "notes": list(self.notes),
            "target_level": self.target_level,
            "achieved_level": self.achieved_level,
            "degraded": self.degraded,
        }


def level_satisfies(achieved: Optional[str], target: str) -> bool:
    if achieved is None:
        return False
    return LEVEL_RANK.get(achieved, 0) >= LEVEL_RANK.get(target, 0)


def worst_achievable_level(mismatches: Sequence[IdentityMismatch]) -> str:
    if not mismatches:
        return "L2"
    severities = {mismatch.severity for mismatch in mismatches}
    if "critical" in severities:
        return "L1"
    if "topology" in severities or "dataloader" in severities:
        return "L1"
    return "L1"


def evaluate_identity(
    mismatches: Sequence[IdentityMismatch],
    policy: PolicyConfig,
) -> Decision:
    if not mismatches:
        return Decision(
            status="ok", target_level=policy.target_level, achieved_level="L2"
        )
    reasons = [mismatch.describe() for mismatch in mismatches]
    achievable = worst_achievable_level(mismatches)
    modes = policy.on_mismatch
    notes = [
        "identity fingerprint mismatch (seed/topology/batch/data version changed)",
        f"best achievable level after mismatch is {achievable}",
    ]
    if modes == "refuse":
        return Decision(
            status="refuse",
            reasons=reasons,
            notes=notes,
            target_level=policy.target_level,
            achieved_level=achievable,
        )
    if modes == "degrade":
        return Decision(
            status="degrade",
            reasons=reasons,
            notes=notes,
            target_level=policy.target_level,
            achieved_level=achievable,
            degraded=True,
        )
    return Decision(
        status="warn",
        reasons=reasons,
        notes=notes,
        target_level=policy.target_level,
        achieved_level=achievable,
    )


def evaluate_verify(
    achieved_level: Optional[str],
    policy: PolicyConfig,
    issues: Iterable[Issue] = (),
) -> Decision:
    issue_list = list(issues)
    reasons = [issue.describe() for issue in issue_list if issue.severity == "error"]
    reasons.extend(
        issue.describe() for issue in issue_list if issue.severity != "error"
    )
    notes: List[str] = []
    if achieved_level is None:
        notes.append("verify produced no comparable replay window")
    if level_satisfies(achieved_level, policy.target_level):
        return Decision(
            status="warn" if issue_list else "ok",
            reasons=reasons,
            notes=notes,
            target_level=policy.target_level,
            achieved_level=achieved_level,
        )
    notes.append(
        f"achieved {achieved_level or 'none'} below target {policy.target_level}"
    )
    if policy.on_mismatch == "refuse":
        return Decision(
            status="refuse",
            reasons=reasons,
            notes=notes,
            target_level=policy.target_level,
            achieved_level=achieved_level,
        )
    if policy.on_mismatch == "degrade":
        return Decision(
            status="degrade",
            reasons=reasons,
            notes=notes,
            target_level=policy.target_level,
            achieved_level=achieved_level,
            degraded=True,
        )
    return Decision(
        status="warn",
        reasons=reasons,
        notes=notes,
        target_level=policy.target_level,
        achieved_level=achieved_level,
    )


def evaluate_issues(
    issues: Iterable[Issue],
    policy: Optional[PolicyConfig] = None,
) -> Decision:
    issue_list = list(issues)
    if not issue_list:
        return Decision(
            status="ok",
            target_level=policy.target_level if policy else "L0",
        )
    errors = [issue for issue in issue_list if issue.severity == "error"]
    warns = [issue for issue in issue_list if issue.severity != "error"]
    status = "refuse" if errors else "warn"
    return Decision(
        status=status,
        reasons=[issue.describe() for issue in errors + warns],
        target_level=policy.target_level if policy else "L0",
    )