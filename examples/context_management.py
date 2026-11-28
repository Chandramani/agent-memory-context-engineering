"""Example: keep a tool-heavy agent's context small.

    python -m examples.context_management

Runs offline on made-up tool output. It shows search picking documents, the
registry picking tools, pruning shrinking the history, and the scratchpad
holding a long result outside the context.
"""
from __future__ import annotations

import tempfile

from agent_memory import pruning, search
from agent_memory.scratchpad import Scratchpad
from agent_memory.tool_registry import ToolRegistry

TASK = "Why did the nightly CSV export fail?"


def main() -> None:
    # 1. Search: pull in the right documents, and measure it.
    index = search.LexicalIndex()
    index.add("runbook-export", "CSV export fails with a timeout when the connection token has expired.",
              {"type": "runbook"})
    index.add("runbook-sso", "Single sign-on errors are usually a clock mismatch.", {"type": "runbook"})
    index.add("blog-export", "Our new CSV export is faster than ever.", {"type": "marketing"})
    hits = index.search(TASK, limit=2, where={"type": "runbook"})
    print("Search (runbooks only):", [h["id"] for h in hits])
    cases = [{"query": TASK, "relevant": ["runbook-export"]},
             {"query": "sign-on error", "relevant": ["runbook-sso"]}]
    for name, where in (("all documents", None), ("runbooks only", {"type": "runbook"})):
        scores = search.evaluate(lambda q: [r["id"] for r in index.search(q, 2, where)], cases)
        print(f"  {name}: precision {scores['precision']:.2f}, recall {scores['recall']:.2f}")

    # 2. Tool registry: offer only the tools this task needs.
    registry = ToolRegistry()
    registry.register("read_logs", "Read the log lines of a nightly job, such as an export", lambda: "")
    registry.register("issue_refund", "Refund a payment to a customer", lambda: "")
    registry.register("reset_password", "Send a password reset link", lambda: "")
    registry.register("check_connection", "Check whether the connection an export uses is valid or expired", lambda: "")
    registry.register("create_invoice", "Create an invoice for a customer", lambda: "")
    offered = [t["name"] for t in registry.find(TASK, limit=2)]
    print(f"Tools offered: {offered} of {len(registry)} registered")

    # 3. Pruning: shrink tool output already in the history.
    log = "\n".join([f"02:00:{n:02d} INFO heartbeat ok" for n in range(40)]
                    + ["02:00:41 ERROR export failed: timeout waiting for connection",
                       "02:00:42 INFO retry scheduled"])
    messages = [{"role": "user", "content": TASK},
                {"role": "tool", "name": "read_logs", "content": log},
                {"role": "tool", "name": "read_logs", "content": log}]
    pruned, report = pruning.prune(messages, [pruning.dedupe, pruning.extract(TASK, min_tokens=100)])
    print(f"Pruning: {report['tokens_before']} -> {report['tokens_after']} tokens")
    print("  kept from the log:", pruned[1]["content"].splitlines()[0])

    # 4. Scratchpad: keep the full log outside the context, with a pointer inside it.
    pad = Scratchpad(tempfile.mkdtemp(prefix="scratchpad-"))
    reference = pad.save("nightly-log", log, preview_lines=1)
    pad.note("finding", "Export timed out at 02:00:41 waiting for the connection")
    print("Scratchpad reference:", reference.splitlines()[0])
    print("  line 41 on demand:", pad.read("nightly-log", start_line=41, max_lines=1))
    print("  notes:", pad.notes())


if __name__ == "__main__":
    main()
