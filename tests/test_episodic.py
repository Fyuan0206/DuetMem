import json
import unittest
from datetime import UTC, datetime

from duetmem import Evidence
from duetmem.memory.episodic import parse_reflection, reflection_messages
from evals.knowledge_update.runner import parse_answer


AT = datetime(2024, 5, 4, tzinfo=UTC)
FESTIVAL = Evidence("turn-1", "festival", "0", "user", "I attended the May 4th festival.", AT)
MARKET = Evidence("turn-2", "market", "0", "user", "I bought a lamp at the market.", AT)


class EpisodicReflectionTest(unittest.TestCase):
    def parse(self, value, *, allow_recall=True):
        sources = {record.id: record for record in (FESTIVAL, MARKET)}
        return parse_reflection(json.dumps(value), sources, allow_recall=allow_recall, parse_answer=parse_answer)

    def test_revision_only_uses_cited_original_evidence(self):
        revision = {"action": "revise", "answer": "The May 4th festival.",
                    "evidence_ids": ["turn-1"], "abstain": False,
                    "issue": "The candidate names the wrong festival date.",
                    "support": [{"source_id": FESTIVAL.id, "quote": FESTIVAL.text}]}
        self.assertEqual(self.parse(revision), revision)
        for evidence_ids in ([], ["outside-turn"], ["turn-1", "turn-2"], ["turn-1"] * 9):
            with self.subTest(evidence_ids=evidence_ids), self.assertRaises(ValueError):
                self.parse(dict(revision, evidence_ids=evidence_ids))
        for support in (
            [],
            [{"source_id": FESTIVAL.id, "quote": "I attended the May 5th festival."}],
            [{"source_id": FESTIVAL.id, "quote": MARKET.text}],
            [{"source_id": MARKET.id, "quote": MARKET.text}],
        ):
            with self.subTest(support=support), self.assertRaises(ValueError):
                self.parse(dict(revision, support=support))
        with self.assertRaises(ValueError):
            self.parse(dict(revision, issue=" "))
        with self.assertRaises(ValueError):
            self.parse(dict(revision, evidence_ids=[], abstain=True, support=[]))

    def test_recall_needs_one_bounded_query_and_cannot_repeat_after_search(self):
        action = {"action": "recall", "query": "  festival   attended in May ",
                  "gap": "Date of the festival"}
        self.assertEqual(self.parse(action)["query"], "festival attended in May")
        with self.assertRaises(ValueError):
            self.parse(action, allow_recall=False)
        for bad_query in ("", "date\0of event", "x" * 241):
            with self.subTest(bad_query=bad_query), self.assertRaises(ValueError):
                self.parse(dict(action, query=bad_query))
        with self.assertRaises(ValueError):
            self.parse({"action": "keep", "query": "unexpected"})

    def test_follow_up_prompt_keeps_the_gap_without_a_recall_action(self):
        messages = reflection_messages(
            "Which event did I attend first?", asked_at="2024-05-04", context="first-hand turn",
            prediction="Festival A", evidence_ids=("turn-1",), abstain=False,
            allow_recall=False, gap="Earlier date of B",
        )
        self.assertNotIn('"action":"recall"', messages[0]["content"])
        request = json.loads(messages[1]["content"])
        self.assertEqual(request["candidate"]["evidence_ids"], ["turn-1"])
        self.assertEqual(request["evidence_gap"], "Earlier date of B")


if __name__ == "__main__":
    unittest.main()
