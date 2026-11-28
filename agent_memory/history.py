"""Keep a long conversation inside a token budget.

Recent turns are kept word for word, because the model needs their exact
content. Older turns are replaced by one summary message. When the history
overflows again, the old summary is summarized together with the next batch,
so the cost stays bounded however long the conversation runs.

A summarizer is any function that takes a list of messages and returns text.
In practice it's a model call.
"""
from __future__ import annotations

from typing import Callable

from .tokens import Counter, estimate

Summarizer = Callable[[list[dict]], str]
SUMMARY_PREFIX = "Summary of the earlier conversation: "


def size(messages: list[dict], count: Counter = estimate) -> int:
    return sum(count(m["content"]) for m in messages)


def compact(messages: list[dict], budget: int, summarizer: Summarizer,
            keep_recent: int = 4, count: Counter = estimate) -> list[dict]:
    """Return the messages unchanged if they fit, or summary + recent turns if not."""
    if size(messages, count) <= budget or len(messages) <= keep_recent:
        return messages
    older, recent = messages[:-keep_recent], messages[-keep_recent:]
    summary = {"role": "system", "content": SUMMARY_PREFIX + summarizer(older).strip()}
    return [summary] + recent
