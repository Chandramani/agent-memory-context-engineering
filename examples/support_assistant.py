"""Example: build the context for a support assistant's next reply.

    python -m examples.support_assistant

Runs offline. The summarizer here keeps the first sentence of each message. It
stands in for a model call so the example needs no API key.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from agent_memory import history
from agent_memory.context import ContextBuilder
from agent_memory.memory import MemoryStore

INSTRUCTIONS = ("You are a support assistant for a file-sync product. Answer from the "
                "customer's details and past issues. If you don't know, say so.")


def first_sentences(messages: list[dict]) -> str:
    """Stand-in summarizer: the first sentence of each message."""
    return " ".join(f"{m['role'].capitalize()}: {m['content'].split('. ')[0].rstrip('.')}."
                    for m in messages)


def main() -> None:
    store = MemoryStore(Path(tempfile.mkdtemp(prefix="agent-memory-")) / "memory.jsonl")

    # Earlier conversations left these behind.
    store.add("fact", "Customer plan is Team", key="plan")
    store.add("fact", "Customer plan is Enterprise", key="plan")  # supersedes Team
    store.add("fact", "Customer uses single sign-on through Okta", key="sso")
    store.add("episode", "2 March: export to CSV failed with a timeout; fixed by re-authorizing the Okta connection")
    store.add("episode", "14 January: asked how to add seats; pointed to the billing page")
    store.add("procedure", "For export failures, check the connection status page before asking for logs")
    store.add("procedure", "For refunds over $500, ask a manager first")

    conversation = [
        {"role": "user", "content": "Hi, I need help with our workspace. We have about forty people on it, mostly in the finance and operations teams, and a few contractors who come and go."},
        {"role": "assistant", "content": "Happy to help. Tell me what's going wrong and I'll look into it with you, step by step."},
        {"role": "user", "content": "Where do audit logs live? I looked under settings and under the billing page and couldn't find them anywhere."},
        {"role": "assistant", "content": "Audit logs are under Admin, then Security. They cover the last ninety days, and you can filter them by person or by action."},
        {"role": "user", "content": "Thanks. Now the real problem."},
        {"role": "assistant", "content": "Go ahead."},
    ]
    question = "Our CSV export is failing again with a timeout. What should I do?"

    print("Plan on file:", [m["text"] for m in store.history("plan")], "->",
          store.search("plan", kind="fact")[0]["text"])

    compacted = history.compact(conversation, budget=60, summarizer=first_sentences, keep_recent=2)
    print(f"History: {len(conversation)} messages ({history.size(conversation)} tokens) -> "
          f"{len(compacted)} messages ({history.size(compacted)} tokens)")

    def lines(items):
        return "\n".join(f"- {m['text']}" for m in items)

    def build(budget: int):
        return (ContextBuilder(budget)
                .add("Instructions", INSTRUCTIONS, priority=0, required=True)
                .add("How to handle this", lines(store.search(question, kind="procedure", limit=2)), priority=2)
                .add("Customer facts", lines(store.search(question + " plan sso", kind="fact")), priority=3)
                .add("Related past issues", lines(store.search(question, kind="episode", limit=2)), priority=4)
                .add("Conversation so far", "\n".join(f"{m['role']}: {m['content']}" for m in compacted),
                     priority=5, trim="start")
                .add("Question", question, priority=1, required=True)
                .build())

    for budget in (400, 150):
        context = build(budget)
        print(f"\nBudget {budget} tokens, used {context.tokens}:")
        for row in context.report:
            print(f"  {row['status']:<9}{row['tokens']:>4}  {row['name']}")
    print("\n--- Context at the smaller budget ---\n" + context.text)


if __name__ == "__main__":
    main()
