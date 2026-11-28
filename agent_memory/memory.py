"""Long-term memory that outlives a conversation.

Three kinds of memory, because they're used differently:

- "fact":      something true about the user or the world ("Plan: Enterprise").
- "episode":   something that happened ("2 March: export failed, fixed by re-auth").
- "procedure": how to do something ("For refunds over $500, ask a manager first").

Memories are stored one JSON object per line. A fact can carry a `key`. Saving a
new fact with the same key supersedes the old one, so the agent doesn't hold two
contradicting values, and the old value stays on file as history.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path

KINDS = ("fact", "episode", "procedure")
_STOPWORDS = frozenset("a an and are as at be but by do does for from has have how i in is it "
                       "my of on or our so that the their this to was we what when which who "
                       "why will with you your".split())


def terms(text: str) -> set[str]:
    """Lowercase words with common filler removed, used for matching."""
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS}


class MemoryStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._items: list[dict] = []
        if self.path.exists():
            with self.path.open(encoding="utf-8") as handle:
                self._items = [json.loads(line) for line in handle if line.strip()]

    def add(self, kind: str, text: str, key: str | None = None, source: str = "") -> dict:
        """Save a memory. Returns the stored item, or the existing one if it's a duplicate."""
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        text = " ".join(text.split())
        if not text:
            raise ValueError("A memory needs some text.")
        for item in self.active():
            if item["kind"] == kind and item["text"].lower() == text.lower():
                return item
        item = {"id": uuid.uuid4().hex[:12], "kind": kind, "text": text, "key": key,
                "source": source, "created": time.time(), "superseded_by": None}
        if key is not None:
            for old in self.active():
                if old["key"] == key and old["kind"] == kind:
                    old["superseded_by"] = item["id"]
        self._items.append(item)
        self._save()
        return item

    def remember(self, kind: str, text: str, key: str | None = None, source: str = "") -> tuple[str, dict]:
        """Save a memory and say what happened: "add", "update" or "skip".

        "skip" means it was already known. "update" means it replaced an older
        value with the same key. Log the decision: a store that only ever adds
        is filling with duplicates, and one that only skips is learning nothing.
        """
        before = {item["id"] for item in self.active()}
        item = self.add(kind, text, key, source)
        if item["id"] in before:
            return "skip", item
        replaced = any(old["superseded_by"] == item["id"] for old in self._items)
        return ("update" if replaced else "add"), item

    def active(self) -> list[dict]:
        """Memories that haven't been superseded."""
        return [item for item in self._items if item["superseded_by"] is None]

    def history(self, key: str) -> list[dict]:
        """Every value a key has had, oldest first."""
        return [item for item in self._items if item["key"] == key]

    def forget(self, memory_id: str) -> bool:
        before = len(self._items)
        self._items = [item for item in self._items if item["id"] != memory_id]
        if len(self._items) == before:
            return False
        for item in self._items:  # a forgotten replacement brings nothing back
            if item["superseded_by"] == memory_id:
                item["superseded_by"] = "forgotten"
        self._save()
        return True

    def search(self, query: str, kind: str | None = None, limit: int = 5) -> list[dict]:
        """Active memories that share words with the query, best match first.

        The score is the share of the query's words found in the memory. Ties go
        to the newer memory. Memories that share no words are left out, so an
        unrelated question retrieves nothing instead of something misleading.
        """
        wanted = terms(query)
        if not wanted:
            return []
        scored = []
        for position, item in enumerate(self.active()):
            if kind is not None and item["kind"] != kind:
                continue
            score = len(wanted & terms(item["text"] + " " + (item["key"] or ""))) / len(wanted)
            if score > 0:
                scored.append((score, position, item))
        scored.sort(key=lambda entry: (-entry[0], -entry[1]))
        return [dict(item, score=round(score, 3)) for score, _, item in scored[:limit]]

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            for item in self._items:
                handle.write(json.dumps(item) + "\n")
        temporary.replace(self.path)  # never leave a half-written file behind
