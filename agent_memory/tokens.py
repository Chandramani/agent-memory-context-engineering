"""Token estimates.

Budgets need a count, and exact counts need the model's own tokenizer. This
estimate (about four characters per token for English) is close enough to plan
with. Pass your model's counter wherever a `count` argument is accepted.
"""
from __future__ import annotations

from typing import Callable

Counter = Callable[[str], int]


def estimate(text: str) -> int:
    return (len(text) + 3) // 4
