import tempfile
import unittest

from agent_memory import pruning, search
from agent_memory.memory import MemoryStore
from agent_memory.scratchpad import Scratchpad
from agent_memory.tool_registry import ToolRegistry

DOCS = {
    "refunds": "Refunds are issued to the original payment method within five days.",
    "invoices": "Download invoices from the billing page. Invoices are issued monthly.",
    "sso": "Single sign-on is configured under Admin, Security. Okta and Entra are supported.",
    "export": "CSV export can time out on large workspaces. Re-authorize the connection.",
}
GROUPS = [{"refund", "refunds", "money", "back"}, {"invoice", "invoices", "bill", "bills"},
          {"sso", "sign", "login", "okta"}, {"export", "csv", "download"}]


def toy_embed(text):
    """One dimension per word group. Stands in for a real embedding model."""
    words = set(search.tokens(text))
    return [float(len(words & group)) for group in GROUPS]


def words(text):
    return len(text.split())


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.lexical = search.LexicalIndex()
        self.semantic = search.SemanticIndex(toy_embed)
        for doc_id, text in DOCS.items():
            team = "billing" if doc_id in ("refunds", "invoices") else "product"
            self.lexical.add(doc_id, text, {"team": team})
            self.semantic.add(doc_id, text, {"team": team})

    def test_lexical_finds_exact_words(self):
        self.assertEqual(self.lexical.search("okta")[0]["id"], "sso")
        self.assertEqual(self.lexical.search("xylophone"), [])

    def test_repeated_rare_term_ranks_higher(self):
        self.assertEqual(self.lexical.search("invoices")[0]["id"], "invoices")

    def test_metadata_filter_is_applied_before_ranking(self):
        results = self.lexical.search("issued", where={"team": "billing"})
        self.assertEqual({r["id"] for r in results}, {"refunds", "invoices"})
        self.assertEqual(self.lexical.search("okta", where={"team": "billing"}), [])

    def test_semantic_finds_paraphrase_that_lexical_misses(self):
        self.assertEqual(self.lexical.search("where is my bill"), [])
        self.assertEqual(self.semantic.search("where is my bill")[0]["id"], "invoices")

    def test_hybrid_gets_both(self):
        self.assertEqual(search.hybrid_search(self.lexical, self.semantic, "okta")[0], "sso")
        self.assertEqual(search.hybrid_search(self.lexical, self.semantic, "where is my bill")[0],
                         "invoices")

    def test_fusion_rewards_agreement(self):
        self.assertEqual(search.fuse([["a", "b", "c"], ["b", "a", "d"], ["b", "c"]])[0], "b")

    def test_chunks_overlap(self):
        text = " ".join(str(n) for n in range(25))
        chunks = search.chunk(text, max_words=10, overlap=2)
        self.assertEqual(chunks[0].split()[-2:], chunks[1].split()[:2])
        self.assertEqual(chunks[-1].split()[-1], "24")
        self.assertEqual(search.chunk("short text"), ["short text"])

    def test_evaluation(self):
        cases = [{"query": "okta", "relevant": ["sso"]},
                 {"query": "where is my bill", "relevant": ["invoices"]}]
        lexical = search.evaluate(lambda q: [r["id"] for r in self.lexical.search(q, 1)], cases)
        hybrid = search.evaluate(
            lambda q: search.hybrid_search(self.lexical, self.semantic, q, 1), cases)
        self.assertEqual(lexical["recall"], 0.5)
        self.assertEqual(hybrid["recall"], 1.0)
        self.assertEqual(search.precision_recall(["a", "b"], {"a", "c", "d"}),
                         {"precision": 0.5, "recall": 1 / 3})


class ToolRegistryTests(unittest.TestCase):
    def test_returns_matching_tools_plus_always_on(self):
        registry = ToolRegistry()
        registry.register("ask_user", "Ask the person a clarifying question", lambda: "", always=True)
        registry.register("issue_refund", "Refund a payment to the customer", lambda: "")
        registry.register("get_invoice", "Fetch an invoice by number", lambda number: f"INV {number}")
        registry.register("reset_password", "Send a password reset link", lambda: "")
        names = [t["name"] for t in registry.find("customer wants a refund for a payment", limit=1)]
        self.assertEqual(names, ["ask_user", "issue_refund"])
        self.assertEqual(registry.call("get_invoice", number=7), "INV 7")
        with self.assertRaises(ValueError):
            registry.register("ask_user", "again", lambda: "")


class PruningTests(unittest.TestCase):
    def test_dedupe_keeps_first_copy(self):
        messages = [{"role": "tool", "name": "read_file", "content": "same text"},
                    {"role": "user", "content": "same text"},
                    {"role": "tool", "name": "read_file", "content": "same text"}]
        result = pruning.dedupe(messages)
        self.assertEqual(result[0]["content"], "same text")
        self.assertEqual(result[1]["content"], "same text")
        self.assertIn("earlier read_file call", result[2]["content"])
        self.assertEqual(messages[2]["content"], "same text")  # input not modified

    def test_truncate_keeps_head_and_tail_within_budget(self):
        content = "\n".join(f"line {n}" for n in range(20))
        result = pruning.truncate(14, words)([{"role": "tool", "content": content}])[0]["content"]
        self.assertTrue(result.startswith("line 0\n"))
        self.assertTrue(result.endswith("line 19"))
        self.assertIn("lines removed]", result)
        self.assertLessEqual(words(result), 14)
        kept = [l for l in result.splitlines() if l.startswith("line")]
        removed = int(result.split("[... ")[1].split()[0])
        self.assertEqual(len(kept) + removed, 20)

    def test_extract_keeps_relevant_lines_only(self):
        content = "error: export timed out\nall good here\nnothing to see\nexport retried"
        hook = pruning.extract("why did the export fail", min_tokens=1, count=words)
        result = hook([{"role": "tool", "content": content}])[0]["content"]
        self.assertEqual(result.splitlines(),
                         ["error: export timed out", "export retried", "[2 unrelated lines removed]"])
        untouched = hook([{"role": "tool", "content": "alpha\nbeta"}])[0]["content"]
        self.assertEqual(untouched, "alpha\nbeta")

    def test_prune_reports_savings(self):
        messages = [{"role": "tool", "name": "t", "content": "a b c d e f g h"},
                    {"role": "tool", "name": "t", "content": "a b c d e f g h"}]
        _, report = pruning.prune(messages, [pruning.dedupe], count=words)
        self.assertEqual(report["tokens_before"], 16)
        self.assertGreater(report["saved"], 0)


class ScratchpadTests(unittest.TestCase):
    def test_save_reference_and_read_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            pad = Scratchpad(tmp)
            text = "\n".join(f"row {n}" for n in range(1, 101))
            reference = pad.save("report", text)
            self.assertIn("100 lines", reference)
            self.assertLess(len(reference), len(text) / 4)
            self.assertEqual(pad.read("report", start_line=50, max_lines=2), "row 50\nrow 51")
            self.assertEqual(pad.read("report"), text)
            self.assertEqual(pad.names(), ["report"])
            pad.note("plan", ["read report", "summarize"])
            self.assertEqual(Scratchpad(tmp).notes(), {"plan": ["read report", "summarize"]})
            with self.assertRaises(ValueError):
                pad.save("../outside", "x")


class RememberTests(unittest.TestCase):
    def test_add_update_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = MemoryStore(tmp + "/m.jsonl")
            self.assertEqual(store.remember("fact", "Plan is Team", key="plan")[0], "add")
            self.assertEqual(store.remember("fact", "Plan is Team", key="plan")[0], "skip")
            self.assertEqual(store.remember("fact", "Plan is Enterprise", key="plan")[0], "update")
            self.assertEqual(store.remember("episode", "Export failed")[0], "add")


if __name__ == "__main__":
    unittest.main()
