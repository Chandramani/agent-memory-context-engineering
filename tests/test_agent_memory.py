import tempfile
import unittest
from pathlib import Path

from agent_memory import history
from agent_memory.context import TRIM_MARK, BudgetExceeded, ContextBuilder
from agent_memory.memory import MemoryStore


def words(text):  # one token per word keeps the budget arithmetic readable
    return len(text.split())


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "memory.jsonl"
        self.store = MemoryStore(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_same_key_supersedes_and_keeps_history(self):
        self.store.add("fact", "Plan is Team", key="plan")
        self.store.add("fact", "Plan is Enterprise", key="plan")
        self.assertEqual([m["text"] for m in self.store.active()], ["Plan is Enterprise"])
        self.assertEqual([m["text"] for m in self.store.history("plan")],
                         ["Plan is Team", "Plan is Enterprise"])

    def test_duplicates_are_not_stored_twice(self):
        first = self.store.add("fact", "Uses  Okta")
        second = self.store.add("fact", "uses okta")
        self.assertEqual(first["id"], second["id"])
        self.assertEqual(len(self.store.active()), 1)

    def test_search_ranks_by_overlap_and_skips_unrelated(self):
        self.store.add("episode", "Export to CSV failed with a timeout")
        self.store.add("episode", "Asked how to add seats")
        self.store.add("procedure", "For export failures, check the status page")
        results = self.store.search("CSV export timeout")
        self.assertEqual(results[0]["text"], "Export to CSV failed with a timeout")
        self.assertNotIn("Asked how to add seats", [r["text"] for r in results])
        self.assertEqual(len(self.store.search("export", kind="procedure")), 1)
        self.assertEqual(self.store.search("weather tomorrow"), [])
        self.assertEqual(self.store.search("the of and"), [])

    def test_newer_memory_wins_a_tie(self):
        self.store.add("episode", "Export failed in January")
        self.store.add("episode", "Export failed in March")
        self.assertEqual(self.store.search("export")[0]["text"], "Export failed in March")

    def test_survives_a_restart_and_forgets(self):
        item = self.store.add("fact", "Plan is Team", key="plan")
        self.store.add("fact", "Plan is Enterprise", key="plan")
        reopened = MemoryStore(self.path)
        self.assertEqual([m["text"] for m in reopened.active()], ["Plan is Enterprise"])
        self.assertTrue(reopened.forget(item["id"]))
        self.assertFalse(reopened.forget(item["id"]))
        self.assertEqual(len(MemoryStore(self.path).history("plan")), 1)

    def test_forgetting_a_replacement_does_not_revive_the_old_value(self):
        self.store.add("fact", "Plan is Team", key="plan")
        new = self.store.add("fact", "Plan is Enterprise", key="plan")
        self.store.forget(new["id"])
        self.assertEqual(self.store.active(), [])

    def test_rejects_unknown_kind(self):
        with self.assertRaises(ValueError):
            self.store.add("opinion", "x")


class HistoryTests(unittest.TestCase):
    MESSAGES = [{"role": "user", "content": f"message number {n}"} for n in range(6)]

    def test_short_history_is_untouched(self):
        result = history.compact(self.MESSAGES, 100, lambda m: "unused", count=words)
        self.assertIs(result, self.MESSAGES)

    def test_long_history_becomes_summary_plus_recent(self):
        seen = []
        result = history.compact(self.MESSAGES, 10, lambda m: seen.extend(m) or "earlier chat",
                                 keep_recent=2, count=words)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["content"], history.SUMMARY_PREFIX + "earlier chat")
        self.assertEqual(result[1:], self.MESSAGES[-2:])
        self.assertEqual(seen, self.MESSAGES[:4])


class ContextTests(unittest.TestCase):
    def test_everything_fits(self):
        context = ContextBuilder(100, words).add("A", "one two").add("B", "three").build()
        self.assertEqual(context.text, "## A\none two\n\n## B\nthree")
        self.assertEqual(context.tokens, 7)

    def test_low_priority_is_dropped_but_order_is_kept(self):
        context = (ContextBuilder(8, words)
                   .add("First", "a b", priority=3)
                   .add("Second", "c d e f g h", priority=9)
                   .add("Third", "i j", priority=1)
                   .build())
        self.assertEqual(context.status("Second"), "dropped")
        self.assertEqual(context.text, "## First\na b\n\n## Third\ni j")
        self.assertLessEqual(context.tokens, 8)

    def test_trim_start_keeps_newest_lines(self):
        context = (ContextBuilder(7, words)
                   .add("Log", "old line\nmid line\nnew line", trim="start").build())
        self.assertEqual(context.status("Log"), "trimmed")
        self.assertEqual(context.text, f"## Log\n{TRIM_MARK}\nmid line\nnew line")
        self.assertLessEqual(context.tokens, 7)

    def test_trim_end_keeps_first_lines(self):
        context = (ContextBuilder(5, words)
                   .add("Doc", "first line\nsecond line\nthird line", trim="end").build())
        self.assertEqual(context.text, f"## Doc\nfirst line\n{TRIM_MARK}")

    def test_trimmable_section_with_no_room_is_dropped(self):
        context = (ContextBuilder(4, words).add("Must", "a b", required=True)
                   .add("Log", "x y z\nq r s", trim="start").build())
        self.assertEqual(context.status("Log"), "dropped")

    def test_required_sections_win_over_priority_and_can_overflow(self):
        context = (ContextBuilder(6, words).add("Nice", "a b c", priority=0)
                   .add("Must", "d e f", priority=9, required=True).build())
        self.assertEqual(context.status("Must"), "included")
        self.assertEqual(context.status("Nice"), "dropped")
        with self.assertRaises(BudgetExceeded):
            ContextBuilder(3, words).add("Must", "a b c d", required=True).build()

    def test_empty_sections_are_skipped(self):
        context = ContextBuilder(10, words).add("Empty", "  ").add("A", "x").build()
        self.assertEqual([row["name"] for row in context.report], ["A"])


if __name__ == "__main__":
    unittest.main()
