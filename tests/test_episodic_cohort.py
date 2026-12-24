import json
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock

import duetmem
from duetmem import Evidence, Recall, render
from evals.knowledge_update import runner
from tools.cohort import predict, reflect_episodic


WHEN = datetime(2023, 5, 20, 12, tzinfo=UTC)
EVENT_QUESTION = "What did I buy at the flea market?"
INITIAL = Evidence("turn", "market", "0", "user", "I went to the flea market.", WHEN)
EXTRA = Evidence("extra", "market", "1", "user", "I bought a lamp at the flea market.", WHEN)
BASELINE = {"prediction": "A vase", "abstain": False, "cited_evidence_ids": ["turn"], "answer_path": "grounded"}


def revision(answer, source, *, quote=None):
    return {"action": "revise", "answer": answer, "abstain": False, "evidence_ids": [source.id],
            "issue": "The candidate names an item that the original turn does not support.",
            "support": [{"source_id": source.id, "quote": source.text if quote is None else quote}]}


class EpisodicCohortTests(unittest.TestCase):
    def test_supplemental_turn_can_support_final_answer_once(self):
        requests = []

        def complete(messages, stage, parse):
            content = json.loads(messages[-1]["content"])
            requests.append((stage, content))
            responses = {
                "episodic_review": {"action": "recall", "query": "purchase at the flea market",
                                    "gap": "Which item was purchased?"},
                "episodic_review_after_recall": revision("A lamp", EXTRA),
                "episodic_verify_revision": {"accept": True},
            }
            return parse(json.dumps(responses[stage]))

        recall_more = Mock(return_value=(EXTRA,))
        row = self.reflect(complete, recall_more=recall_more)
        self.assertEqual([stage for stage, _ in requests],
                         ["episodic_review", "episodic_review_after_recall", "episodic_verify_revision"])
        self.assertNotIn(EXTRA.text, requests[0][1]["memory"])
        self.assertIn(EXTRA.text, requests[1][1]["memory"])
        recall_more.assert_called_once_with("purchase at the flea market", frozenset({INITIAL.id}))
        self.assertEqual((row["prediction"], row["cited_evidence_ids"]), ("A lamp", [EXTRA.id]))
        self.assertIn(EXTRA.id, row["reflection_included_evidence_ids"])

    def test_second_recall_action_is_rejected_with_baseline_intact(self):
        def complete(messages, stage, parse):
            return parse('{"action":"recall","query":"flea market","gap":"purchase"}')

        recall_more = Mock(return_value=(EXTRA,))
        row = self.reflect(complete, recall_more=recall_more)
        recall_more.assert_called_once()
        self.assertEqual(row["prediction"], BASELINE["prediction"])
        self.assertEqual(row["episodic_reflection"]["status"], "review_failed")

    def test_episode_revision_requires_firsthand_sources(self):
        assistant = Evidence("assistant", "market", "1", "assistant", "My recommendation is a lamp.", WHEN)
        recalled = Recall((), (), (INITIAL, assistant))

        def complete(messages, stage, parse):
            response = {"accept": True} if stage == "episodic_verify_revision" else revision("A lamp", assistant)
            return parse(json.dumps(response))

        row = self.reflect(complete, recalled=recalled)
        self.assertEqual(row["prediction"], BASELINE["prediction"])
        self.assertEqual(row["episodic_reflection"]["status"], "no_firsthand_support")
        artifact = self.reflect(complete, recalled=recalled, prefer_firsthand=False,
                                question="What did you recommend at the flea market?")
        self.assertEqual(artifact["prediction"], "A lamp")

    def test_fabricated_source_quote_does_not_reach_revision_verifier(self):
        complete = Mock(side_effect=lambda messages, stage, parse: parse(json.dumps(
            revision("A lamp", EXTRA, quote="This was the only lamp I ever bought."),
        )))
        row = self.reflect(complete, recalled=Recall((), (), (INITIAL, EXTRA)))
        complete.assert_called_once()
        self.assertEqual((row["prediction"], row["cited_evidence_ids"], row["abstain"]),
                         (BASELINE["prediction"], BASELINE["cited_evidence_ids"], BASELINE["abstain"]))

    def test_verified_revision_needs_support_for_the_applicable_version(self):
        old = Evidence("older", "timeline", "0", "user", "I have tried 2 recipes so far.",
                       datetime(2023, 5, 19, tzinfo=UTC))
        new = Evidence("newer", "timeline", "1", "user", "I have tried 3 recipes so far.", WHEN)
        baseline = dict(BASELINE, prediction="3", cited_evidence_ids=[new.id])
        recalled = Recall((), (), (old, new), raw_evidence=(old, new))
        requests = []

        def complete(messages, stage, parse):
            requests.append(stage)
            if stage == "episodic_verify_revision":
                content = messages[-1]["content"]
                self.assertIn(old.text, content)
                self.assertIn(new.text, content)
                return parse('{"accept":false}')
            proposal = dict(revision("2", old), issue="The older report gives a count of 2.")
            return parse(json.dumps(proposal))

        row = self.reflect(complete, recalled=recalled, baseline=baseline,
                           question="How many recipes have I tried out?")
        self.assertEqual(requests, ["episodic_review", "episodic_verify_revision"])
        self.assertEqual((row["prediction"], row["cited_evidence_ids"]), ("3", [new.id]))
        self.assertEqual(row["episodic_reflection"]["status"], "revision_unconfirmed")

    def test_malformed_verdict_preserves_first_answer(self):
        complete = Mock(side_effect=lambda messages, stage, parse: parse(json.dumps(
            {"accept": "true"} if stage == "episodic_verify_revision" else revision("A lamp", EXTRA),
        )))
        row = self.reflect(complete, recalled=Recall((), (), (INITIAL, EXTRA)))
        self.assertEqual(complete.call_count, 2)
        self.assertEqual(row["prediction"], BASELINE["prediction"])
        self.assertEqual(row["episodic_reflection"]["status"], "revision_verification_failed")

    def test_over_budget_verification_preserves_first_answer(self):
        complete = Mock(side_effect=lambda messages, stage, parse: parse(json.dumps(revision("A lamp", EXTRA))))
        row = self.reflect(complete, recalled=Recall((), (), (INITIAL, EXTRA)),
                           count=Mock(side_effect=[1, 101]))
        complete.assert_called_once()
        self.assertEqual(row["prediction"], BASELINE["prediction"])

    def test_citation_only_change_preserves_first_answer(self):
        complete = Mock(side_effect=lambda messages, stage, parse: parse(json.dumps(
            revision(BASELINE["prediction"], EXTRA),
        )))
        row = self.reflect(complete, recalled=Recall((), (), (INITIAL, EXTRA)))
        complete.assert_called_once()
        self.assertEqual(row["cited_evidence_ids"], BASELINE["cited_evidence_ids"])
        self.assertEqual(row["episodic_reflection"]["status"], "kept")

    def test_semantic_and_disabled_paths_never_call_reflection(self):
        for question, mode in (("Where do I currently live?", "react"), (EVENT_QUESTION, "off")):
            with self.subTest(question=question, mode=mode):
                repair = Mock(side_effect=AssertionError("Unexpected reflection"))
                row = self.predict(question, mode, repair)
                repair.assert_not_called()
                self.assertEqual(row["prediction"], BASELINE["prediction"])
                self.assertNotIn("episodic_reflection", row)

    def test_eligible_event_uses_review_in_cohort(self):
        repair = Mock(side_effect=lambda protocol, qwen, request, stage, parse: parse('{"action":"keep"}'))
        row = self.predict(EVENT_QUESTION, "react", repair)
        repair.assert_called_once()
        self.assertTrue(row["episodic_eligible"])
        self.assertEqual(row["episodic_reflection"]["status"], "kept")

    def test_default_reviews_existing_memory_and_refuses_supplemental_recall(self):
        def request_recall(protocol, qwen, messages, stage, parse):
            self.assertEqual(stage, "episodic_review")
            self.assertNotIn('"action":"recall"', messages[0]["content"])
            return parse('{"action":"recall","query":"flea market","gap":"purchase"}')

        repair = Mock(side_effect=request_recall)
        row = self.predict(EVENT_QUESTION, None, repair)
        repair.assert_called_once()
        self.assertEqual(row["episodic_mode"], "review")
        self.assertEqual(row["prediction"], BASELINE["prediction"])
        self.assertEqual(row["episodic_reflection"]["status"], "review_failed")

    def reflect(self, complete, *, recall_more=None, recalled=None, prefer_firsthand=True,
                question=EVENT_QUESTION, baseline=BASELINE, count=lambda _: 1):
        return reflect_episodic(
            question, WHEN.isoformat(), baseline, recalled or Recall((), (), (INITIAL,)),
            render=render, count=count, budget=100, complete=complete,
            recall_more=recall_more, parse_answer=runner.parse_answer, prefer_firsthand=prefer_firsthand,
        )

    def predict(self, question, mode, repair):
        item = dict(question_id="test", question_date="", question=question, question_type="ignored",
                    answer="ignored", haystack_session_ids=[], haystack_sessions=[])
        recalled = Recall((), (), (INITIAL,))
        store = SimpleNamespace(get_evidence=lambda *_: ())
        memory = SimpleNamespace(recall=lambda *_, **__: recalled)
        protocol = SimpleNamespace(count_prompt=lambda _: 1, MAX_TOKENS=10, CONTEXT_LIMIT=100)
        original = SimpleNamespace(
            timestamp=lambda _: WHEN, ground_prediction=lambda *_: dict(BASELINE),
            recall_diagnostics=lambda *_: {},
        )
        options = {"episodic_mode": mode} if mode is not None else {}
        return predict(item, "bank", memory, store, SimpleNamespace(), protocol, duetmem, original,
                       runner, SimpleNamespace(repair_completion=repair), **options)
