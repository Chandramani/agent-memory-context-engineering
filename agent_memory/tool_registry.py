"""A registry that offers the model only the tools a task needs.

Every tool description sent to the model costs tokens and competes for its
attention, and similar tools get confused with each other. The registry holds
all of them and returns the few whose descriptions match the task. Tools marked
`always` are returned every time.
"""
from __future__ import annotations

from typing import Callable

from .search import LexicalIndex


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, dict] = {}
        self._index = LexicalIndex()

    def register(self, name: str, description: str, function: Callable,
                 always: bool = False) -> None:
        if name in self._tools:
            raise ValueError(f"A tool named {name!r} is already registered.")
        self._tools[name] = {"name": name, "description": description,
                             "function": function, "always": always}
        self._index.add(name, f"{name.replace('_', ' ')} {description}")

    def find(self, task: str, limit: int = 3) -> list[dict]:
        """Always-on tools first, then the best matches for the task."""
        chosen = [t["name"] for t in self._tools.values() if t["always"]]
        for result in self._index.search(task, limit=len(self._tools)):
            if len(chosen) >= limit + sum(t["always"] for t in self._tools.values()):
                break
            if result["id"] not in chosen:
                chosen.append(result["id"])
        return [self._tools[name] for name in chosen]

    def call(self, name: str, **arguments):
        return self._tools[name]["function"](**arguments)

    def __len__(self) -> int:
        return len(self._tools)
