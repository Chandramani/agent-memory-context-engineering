"""A scratchpad: working material kept outside the context window.

A long document or tool result is saved to a file, and only a short reference
with a preview goes into the context. The agent reads back the part it needs,
when it needs it. Notes hold task state (the plan, what's done, what was found)
so it survives compaction.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .tokens import Counter, estimate


class Scratchpad:
    def __init__(self, directory: str | Path, count: Counter = estimate):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.count = count

    def _path(self, name: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name):
            raise ValueError("Names may use letters, digits, dots, dashes and underscores.")
        return self.directory / f"{name}.txt"

    def save(self, name: str, text: str, preview_lines: int = 3) -> str:
        """Save text and return the short reference to put in the context instead."""
        self._path(name).write_text(text, encoding="utf-8")
        lines = text.splitlines()
        preview = "\n".join(lines[:preview_lines])
        return (f"[Saved to scratchpad as {name!r}: {len(lines)} lines, about "
                f"{self.count(text)} tokens. Read it with read({name!r}).]\n{preview}")

    def read(self, name: str, start_line: int = 1, max_lines: int | None = None) -> str:
        """Read back all of a saved item, or a range of its lines (1-based)."""
        lines = self._path(name).read_text(encoding="utf-8").splitlines()
        end = None if max_lines is None else start_line - 1 + max_lines
        return "\n".join(lines[start_line - 1:end])

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.directory.glob("*.txt"))

    def note(self, key: str, value: object) -> None:
        """Record a piece of task state."""
        notes = self.notes()
        notes[key] = value
        (self.directory / "notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")

    def notes(self) -> dict:
        path = self.directory / "notes.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
