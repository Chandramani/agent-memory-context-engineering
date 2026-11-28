"""Assemble what the model sees, inside a token budget.

Everything that could go into the prompt is added as a named section with a
priority. `build` fills the budget in priority order and then lays the sections
out in the order they were added. So the layout stays stable from call to call
(which keeps prompt caches warm) while the budget decides what's left out.

A section that doesn't fit is trimmed if it allows it, and dropped if not. The
report says what happened to every section, because a silently missing section
is the hardest kind of agent bug to find.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .tokens import Counter, estimate

TRIM_MARK = "[...trimmed]"


class BudgetExceeded(ValueError):
    """The required sections alone don't fit in the budget."""


@dataclass
class Context:
    text: str
    tokens: int
    report: list[dict] = field(default_factory=list)

    def status(self, name: str) -> str:
        return next(row["status"] for row in self.report if row["name"] == name)


class ContextBuilder:
    def __init__(self, budget: int, count: Counter = estimate):
        self.budget = budget
        self.count = count
        self._sections: list[dict] = []

    def add(self, name: str, text: str, priority: int = 5, required: bool = False,
            trim: str = "none") -> "ContextBuilder":
        """Add a section. Lower priority numbers are kept first.

        trim: "none" drops the section whole if it doesn't fit, "end" cuts lines
        from the end, "start" cuts lines from the start (for logs and history,
        where the newest lines matter most).
        """
        if trim not in ("none", "end", "start"):
            raise ValueError('trim must be "none", "end" or "start"')
        if text.strip():
            self._sections.append({"name": name, "text": text.strip(), "priority": priority,
                                   "required": required, "trim": trim})
        return self

    def build(self) -> Context:
        remaining = self.budget
        chosen: dict[str, str] = {}
        status: dict[str, str] = {}
        order = sorted(self._sections, key=lambda s: (not s["required"], s["priority"]))
        for section in order:
            block = self._render(section["name"], section["text"])
            cost = self.count(block)
            if cost <= remaining:
                chosen[section["name"]], status[section["name"]] = block, "included"
                remaining -= cost
                continue
            if section["required"]:
                raise BudgetExceeded(
                    f"Required section {section['name']!r} needs {cost} tokens, {remaining} left.")
            trimmed = self._trim(section, remaining) if section["trim"] != "none" else None
            if trimmed is None:
                status[section["name"]] = "dropped"
            else:
                chosen[section["name"]], status[section["name"]] = trimmed, "trimmed"
                remaining -= self.count(trimmed)

        blocks = [chosen[s["name"]] for s in self._sections if s["name"] in chosen]
        report = [{"name": s["name"], "status": status[s["name"]],
                   "tokens": self.count(chosen[s["name"]]) if s["name"] in chosen else 0}
                  for s in self._sections]
        text = "\n\n".join(blocks)
        return Context(text=text, tokens=self.budget - remaining, report=report)

    @staticmethod
    def _render(name: str, text: str) -> str:
        return f"## {name}\n{text}"

    def _trim(self, section: dict, remaining: int) -> str | None:
        """Keep as many whole lines as fit. None if not even one line fits."""
        lines = section["text"].splitlines()
        from_start = section["trim"] == "end"  # cutting the end keeps lines from the start
        kept: list[str] = []
        for line in (lines if from_start else reversed(lines)):
            candidate = kept + [line] if from_start else [line] + kept
            body = candidate + [TRIM_MARK] if from_start else [TRIM_MARK] + candidate
            if self.count(self._render(section["name"], "\n".join(body))) > remaining:
                break
            kept = candidate
        if not kept:
            return None
        body = kept + [TRIM_MARK] if from_start else [TRIM_MARK] + kept
        return self._render(section["name"], "\n".join(body))
