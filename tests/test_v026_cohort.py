import json
import unittest
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import Mock, patch

import duetmem
from duetmem import Evidence, Recall
from duetmem.memory.answer_policy import OUTPUT_POLICY
from duetmem.memory.answering import REVISION_RECALL
from duetmem.memory.query import plan_query
from evals.knowledge_update import runner
from tools.cohort import SCOPED_OUTPUT_POLICY, predict, scoped_answer_messages


WHEN = datetime(2023, 5, 20, 12, tzinfo=UTC)
QUESTION = "What did I buy at the flea market?"
INITIAL = Evidence("turn", "market", "0", "user", "I went to the flea market.", WHEN)
EXTRA = Evidence("extra", "market", "1", "user", "I bought a lamp at the flea market.", WHEN)
FIRST_ANSWER = {"prediction": "A vase", "abstain": False, "cited_evidence_ids": [INITIAL.id]}


class CohortOutputTests(unittest.TestCase):
    def test_scoped_native_lookup_keeps_the_direct_hint_for_a_single_fact(self):
        row, ground_prediction = self.answer(Mock(), episodic_mode="off", scoped_output=True)
        self.assertEqual(row["output_policy"], SCOPED_OUTPUT_POLICY)
        self.assertEqual(row["output_status"], "direct_prompt")
        self.assertIn("shortest complete form", ground_prediction.call_args.args[0][0]["content"])

    def test_scoped_variants_reuse_version_and_integration_prompts(self):
        for question, mode, system, status in (
            ("What lens did I buy most recently?", "temporal", REVISION_RECALL, "version_prompt"),
            ("What are the two hobbies I started this year?", "recall", runner.INTEGRATION_SYSTEM, "integration_prompt"),
        ):
            with self.subTest(question=question):
                plan = plan_query(question, asked_at=WHEN)
                original = [{"role": "system", "content": "original prompt"},
                            {"role": "user", "content": "rendered evidence"}]
                messages, kind = scoped_answer_messages(original, question, mode=mode, plan=plan, answer=runner)
                self.assertEqual((messages[0]["content"], kind), (system, status))
                self.assertEqual(messages[1:], original[1:])

    def test_scoped_temporal_relationships_and_versions_keep_their_native_prompts(self):
        for question, mode in (
            ("What was my previous job title?", "recall"),
            ("How many days passed between my medical visits?", "temporal"),
            ("What artist did I listen to last Friday?", "temporal"),
            ("How much have I made from pottery sales this month?", "temporal"),
            ("How much earlier do I leave on Sundays compared to workdays?", "recall"),
            ("How long was I in Canada for?", "recall"),
        ):
            with self.subTest(question=question):
                plan = plan_query(question, asked_at=WHEN)
                original = [{"role": "system", "content": "native task prompt"}]
                messages, status = scoped_answer_messages(original, question, mode=mode, plan=plan, answer=runner)
                self.assertIs(messages, original)
                self.assertEqual(status, "preserved")

    def test_context_adapter_runs_for_first_answer_and_supplemental_review(self):
        requests = {}
        revised_answer = "I bought a lamp at the flea market."

        def repair(protocol, qwen, messages, stage, parse):
            self.assertNotIn("Direct answer hint", messages[0]["content"])
            requests[stage] = json.loads(messages[-1]["content"])
            responses = {
                "episodic_review": {"action": "recall", "query": "purchase", "gap": "What was purchased?"},
                "episodic_review_after_recall": {
                    "action": "revise", "answer": revised_answer, "abstain": False,
                    "evidence_ids": [EXTRA.id], "issue": "The cited turn does not establish what was bought.",
                    "support": [{"source_id": EXTRA.id, "quote": EXTRA.text}],
                },
                "episodic_verify_revision": {"accept": True},
            }
            return parse(json.dumps(responses[stage]))

        def add_direct_prompt(messages, question, *, mode):
            self.assertEqual(question, QUESTION)
            self.assertEqual(mode, "recall")
            system, *rest = messages
            return [dict(system, content=system["content"] + "\nDirect answer hint"), *rest]

        with patch("duetmem.memory.answer_policy.direct_answer_messages", side_effect=add_direct_prompt) as prompt:
            row, ground_prediction = self.answer(repair, render_context=lambda text: "Adapted context\n" + text)
        prompt.assert_called_once()
        answer_messages = ground_prediction.call_args.args[0]
        self.assertIn("Adapted context", answer_messages[-1]["content"])
        self.assertIn("Direct answer hint", answer_messages[0]["content"])
        self.assertIn("Adapted context", requests["episodic_review"]["memory"])
        self.assertIn("Adapted context", requests["episodic_review_after_recall"]["memory"])
        self.assertIn(EXTRA.text, requests["episodic_review_after_recall"]["memory"])
        self.assertEqual((row["prediction"], row["output_policy"]), (revised_answer, OUTPUT_POLICY))
        self.assertEqual(row["output_status"], "direct_prompt")
        self.assertEqual(row["cited_evidence_ids"], [EXTRA.id])

    def test_native_control_preserves_answer_without_direct_prompt(self):
        repair = Mock(side_effect=AssertionError("Unexpected request"))
        with patch("duetmem.memory.answer_policy.direct_answer_messages") as prompt:
            row, _ = self.answer(repair, episodic_mode="off", preserve_answer=True)
        prompt.assert_not_called()
        repair.assert_not_called()
        self.assertEqual((row["prediction"], row["output_policy"]), (FIRST_ANSWER["prediction"], "unmodified"))
        self.assertEqual(row["output_status"], "preserved")

    def test_unmodified_prompt_preserves_retrieval_when_direct_hint_is_over_budget(self):
        def add_hint(messages, question, *, mode):
            return [{"role": "system", "content": "Direct answer hint"}, *messages[1:]]

        def count_prompt(messages):
            return 91 if messages[0]["content"] == "Direct answer hint" else 90

        with patch("duetmem.memory.answer_policy.direct_answer_messages", side_effect=add_hint) as prompt:
            row, ground_prediction = self.answer(Mock(), count_prompt=count_prompt, episodic_mode="off")
        prompt.assert_called_once()
        self.assertNotEqual(ground_prediction.call_args.args[0][0]["content"], "Direct answer hint")
        self.assertEqual(row["memory_budget"], 24_000)
        self.assertEqual(row["output_status"], "preserved")

    def answer(self, repair, *, count_prompt=lambda _: 1, **options):
        item = {"question_id": "test", "question_date": "", "question": QUESTION,
                "question_type": "unknown", "answer": "reference is unused during answering",
                "haystack_session_ids": [], "haystack_sessions": []}
        memory = SimpleNamespace(recall=lambda *_, **__: Recall((), (), (INITIAL,)),
                                 recall_episodic_evidence=lambda *_, **__: (EXTRA,))
        store = SimpleNamespace(get_evidence=lambda *_: ())
        protocol = SimpleNamespace(count_prompt=count_prompt, MAX_TOKENS=10, CONTEXT_LIMIT=100)
        ground_prediction = Mock(return_value=dict(FIRST_ANSWER))
        original = SimpleNamespace(timestamp=lambda _: WHEN, ground_prediction=ground_prediction,
                                   recall_diagnostics=lambda *_: {})
        options.setdefault("episodic_mode", "react")
        row = predict(item, "bank", memory, store, SimpleNamespace(), protocol, duetmem, original,
                      runner, SimpleNamespace(repair_completion=repair), **options)
        return row, ground_prediction
