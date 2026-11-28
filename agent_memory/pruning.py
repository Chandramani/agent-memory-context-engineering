"""Pruning: shrink tool output that's already in the message history.

Tool results are usually the bulk of a long-running agent's context, and most
of each result stops mattering once the agent has read it. Three hooks:

- `dedupe`:   a tool result identical to an earlier one becomes a pointer to it.
- `extract`:  a long result keeps only the lines relevant to the current task.
- `truncate`: a long result keeps its first and last lines.

Each hook takes the message list and returns a new one. Only messages with
role "tool" are changed. `prune` runs hooks in order and reports the savings.
"""
from __future__ import annotations

from typing import Callable

from .memory import terms
from .tokens import Counter, estimate

Hook = Callable[[list[dict]], list[dict]]


def dedupe(messages: list[dict]) -> list[dict]:
    """Keep the first copy of each tool result. The first copy is kept, not the
    last, so the earlier part of the prompt stays unchanged and cacheable."""
    seen: dict[str, str] = {}
    result = []
    for message in messages:
        if message["role"] == "tool" and message["content"].strip():
            if message["content"] in seen:
                message = dict(message, content=(
                    f"[Same output as the earlier {seen[message['content']]} call.]"))
            else:
                seen[message["content"]] = message.get("name", "tool")
        result.append(message)
    return result


def truncate(max_tokens: int, count: Counter = estimate) -> Hook:
    """Cut long tool results to their first and last lines."""
    def hook(messages: list[dict]) -> list[dict]:
        return [_truncate(m, max_tokens, count) if m["role"] == "tool" else m for m in messages]
    return hook


def _truncate(message: dict, max_tokens: int, count: Counter) -> dict:
    if count(message["content"]) <= max_tokens:
        return message
    lines = message["content"].splitlines()
    head: list[str] = []
    tail: list[str] = []
    take_head = True
    while len(head) + len(tail) < len(lines):
        line = lines[len(head)] if take_head else lines[-1 - len(tail)]
        new_head, new_tail = (head + [line], tail) if take_head else (head, [line] + tail)
        removed = len(lines) - len(new_head) - len(new_tail)
        if count("\n".join(new_head + [f"[... {removed} lines removed]"] + new_tail)) > max_tokens:
            break
        head, tail = new_head, new_tail
        take_head = not take_head
    removed = len(lines) - len(head) - len(tail)
    return dict(message, content="\n".join(head + [f"[... {removed} lines removed]"] + tail))


def extract(query: str, min_tokens: int = 200, count: Counter = estimate) -> Hook:
    """Keep only the lines of long tool results that share words with the query.
    A result with no matching lines is left alone, since nothing can be said
    about which part of it matters."""
    wanted = terms(query)

    def hook(messages: list[dict]) -> list[dict]:
        result = []
        for message in messages:
            if message["role"] == "tool" and count(message["content"]) >= min_tokens:
                lines = message["content"].splitlines()
                kept = [line for line in lines if wanted & terms(line)]
                if kept and len(kept) < len(lines):
                    message = dict(message, content="\n".join(
                        kept + [f"[{len(lines) - len(kept)} unrelated lines removed]"]))
            result.append(message)
        return result
    return hook


def prune(messages: list[dict], hooks: list[Hook], count: Counter = estimate) -> tuple[list[dict], dict]:
    """Run the hooks in order. Returns the new messages and a before/after report."""
    before = sum(count(m["content"]) for m in messages)
    for hook in hooks:
        messages = hook(messages)
    after = sum(count(m["content"]) for m in messages)
    return messages, {"tokens_before": before, "tokens_after": after, "saved": before - after}
