from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence


def md_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    header_line = "| " + " | ".join(str(h) for h in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(_cell(value) for value in row) + " |" for row in rows
    ]
    return "\n".join([header_line, separator, *body])


def _cell(value: object) -> str:
    text = "" if value is None else str(value)
    return text.replace("|", "\\|").replace("\n", "<br>")


@dataclass
class ReportBuilder:
    title: str
    subtitle: str = ""
    _blocks: List[str] = field(default_factory=list)

    def paragraph(self, text: str) -> "ReportBuilder":
        self._blocks.append(text.rstrip() + "\n")
        return self

    def heading(self, text: str, level: int = 2) -> "ReportBuilder":
        self._blocks.append("#" * level + " " + text + "\n")
        return self

    def table(self, headers: Sequence[str], rows: Iterable[Sequence[object]]) -> "ReportBuilder":
        self._blocks.append(md_table(headers, rows) + "\n")
        return self

    def bullets(self, items: Iterable[str]) -> "ReportBuilder":
        lines = [f"- {item}" for item in items]
        self._blocks.append("\n".join(lines) + "\n" if lines else "\n")
        return self

    def code(self, text: str, language: str = "") -> "ReportBuilder":
        self._blocks.append(f"```{language}\n{text.rstrip()}\n```\n")
        return self

    def key_values(self, mapping: dict) -> "ReportBuilder":
        rows = [[key, value] for key, value in mapping.items()]
        self._blocks.append(md_table(["field", "value"], rows) + "\n")
        return self

    def render(self) -> str:
        parts = [f"# {self.title}\n"]
        if self.subtitle:
            parts.append(self.subtitle.rstrip() + "\n")
        parts.extend(self._blocks)
        return "\n".join(parts).rstrip() + "\n"

    def write(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.render(), encoding="utf-8")
        return target


def render_decision(decision) -> str:
    lines = [f"- status: **{decision.status}** (exit {decision.exit_code})"]
    lines.append(f"- target_level: {decision.target_level}")
    lines.append(f"- achieved_level: {decision.achieved_level or 'n/a'}")
    if decision.degraded:
        lines.append("- degraded: yes")
    if decision.reasons:
        lines.append("- reasons:")
        lines.extend(f"  - {reason}" for reason in decision.reasons)
    if decision.notes:
        lines.append("- notes:")
        lines.extend(f"  - {note}" for note in decision.notes)
    return "\n".join(lines)