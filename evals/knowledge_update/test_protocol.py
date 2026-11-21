import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from .fixtures import smoke
from .protocol import (
    ARCHIVE, DATASET, fingerprint, freeze_native, freeze_question, json_ready, json_text,
    load_archive, metrics, read_jsonl, sufficient, write_jsonl,
)
from .runner import (
    SYSTEM, answer_request, load_judge, main, parse_answer, prepare, resolve_query_spec,
    validate_cached_claims,
)


def optional_archive_readable():
    try:
        return DATASET.is_file() and ARCHIVE.is_file()
    except OSError:
        return False


def example():
    item = {"question_id": "test", "question_type": "knowledge-update", "question": "What is my code?",
            "question_date": "2023/05/25 (Thu) 00:00", "answer": "gold-only",
            "haystack_dates": ["2023/05/01 (Mon) 00:00", "2023/05/02 (Tue) 00:00"],
            "haystack_session_ids": ["s1", "s2"], "haystack_sessions": [
                [{"role": "user", "content": "old", "has_answer": False},
                 {"role": "assistant", "content": "middle", "has_answer": True}],
                [{"role": "user", "content": "new", "has_answer": True}]],
            "answer_session_ids": ["s2"]}
    archived = {"question_id": "test", "question": item["question"],
                "retrieved": [{"start_turn": 1, "end_turn": 3}, {"start_turn": 0, "end_turn": 2}]}
    return item, archived


class ProtocolTests(unittest.TestCase):
    def test_personalized_request_uses_conditional_template_at_assembly(self):
        item, archived = example()
        item["question"] = archived["question"] = (
            "I've been feeling nostalgic lately. Do you think it would be a good idea "
            "to attend my high school reunion?"
        )
        item["haystack_sessions"][1][0]["content"] = "I loved the high school debate team."
        snapshot, _ = freeze_question(item, archived)
        mode, builder, arithmetic = answer_request(snapshot, "grounded")
        count = lambda messages: len(json_text(messages).encode("utf-8"))
        recalled, messages, actual = prepare(
            snapshot, {}, "raw", count, 3000, messages_for=builder,
        )
        self.assertEqual(mode, "personalize")
        self.assertIsNone(arithmetic)
        self.assertIn("form a new recommendation", messages[0]["content"])
        self.assertIn("give a conditional recommendation", messages[0]["content"])
        self.assertIn("I loved the high school debate team.", messages[1]["content"])
        self.assertIn("test:s2:0", {item.id for item in recalled.evidence})
        self.assertEqual(count(messages), actual)
        self.assertEqual(answer_request(snapshot, "legacy")[1](snapshot, "")[0]["content"], SYSTEM)

    def test_named_total_routes_to_operand_extraction(self):
        item, archived = example()
        item["question"] = archived["question"] = (
            "What is the total amount I spent on the designer handbag and high-end skincare products?"
        )
        snapshot, _ = freeze_question(item, archived)
        mode, builder, arithmetic = answer_request(snapshot, "grounded")
        self.assertEqual(mode, "arithmetic")
        self.assertIsNotNone(arithmetic)
        messages = builder(snapshot, "[test:s2:0] I bought skincare products for $500.")
        self.assertIn("[test:s2:0]", messages[-1]["content"])
        self.assertNotIn("gold-only", json_text(messages))

    def test_open_aggregate_uses_evidence_completion_instructions(self):
        item, archived = example()
        item["question"] = archived["question"] = "How many books did I read over the summer?"
        snapshot, _ = freeze_question(item, archived)
        mode, builder, arithmetic = answer_request(snapshot, "grounded")
        self.assertEqual(mode, "integrate")
        self.assertIsNone(arithmetic)
        self.assertIn("subtotal", builder(snapshot, "")[0]["content"])

    def test_run_computes_total_after_one_operand_extraction(self):
        item, archived = example()
        item["question"] = archived["question"] = (
            "What is the total amount I spent on the designer handbag and high-end skincare products?"
        )
        first = "I spent $800 on a designer handbag."
        second = "I paid $500 for high-end skincare products."
        item["haystack_sessions"][0][0]["content"] = first
        item["haystack_sessions"][1][0]["content"] = second
        snapshot, _ = freeze_question(item, archived)
        payload = {"operands": [
            {"source_id": "test:s1:0", "quote": first, "item": "designer handbag",
             "amount": "$800", "slot": 0, "group": None},
            {"source_id": "test:s2:0", "quote": second, "item": "high-end skincare products",
             "amount": "$500", "slot": 1, "group": None},
        ]}
        client = Mock()
        client.complete.side_effect = lambda messages, qid, phase, parse: parse(json.dumps(payload))
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            write_jsonl(root / "inputs.jsonl", [snapshot])
            with (
                patch("evals.knowledge_update.runner.Client", return_value=client),
                patch("evals.knowledge_update.runner.tokenizer_counter", return_value=lambda m: len(json_text(m))),
                patch("evals.knowledge_update.runner.model_manifest", return_value={}),
            ):
                main(["run", "--inputs", str(root), "--output", str(root / "run"), "--arm", "raw",
                      "--tokenizer", str(root)])
            row, = read_jsonl(root / "run/predictions.jsonl")
        self.assertEqual(client.complete.call_count, 1)
        self.assertEqual(client.complete.call_args.args[2], "extract_operands")
        self.assertEqual(row["arithmetic_result"]["value"], "1300")
        self.assertEqual(row["arithmetic_result"]["status"], "complete")
        self.assertEqual(row["cited_evidence_ids"], ["test:s1:0", "test:s2:0"])
        self.assertFalse(row["abstain"])

    def test_native_frozen_input_retains_only_verified_anchor_ids(self):
        item, archived = example()
        frozen, _ = freeze_question(item, archived)
        native = {
            "question_id": item["question_id"], "question": item["question"],
            "candidates": frozen["candidates"],
            "trace": {"anchors": [{"merged_ids": ["test:s1:1"]}, {"merged_ids": ["test:s2:0"]}]},
        }
        snapshot, _ = freeze_native(item, native)
        self.assertEqual(snapshot["anchor_groups"], [["test:s1:1"], ["test:s2:0"]])
        native["trace"]["anchors"][1]["merged_ids"] = ["outside-history"]
        with self.assertRaisesRegex(ValueError, "outside the frozen pool"):
            freeze_native(item, native)

    def test_eight_selector_fixtures(self):
        self.assertEqual(smoke()["passed"], 8)

    def test_exclusive_end_cross_session_dedup_and_label_isolation(self):
        snapshot, labels = freeze_question(*example())
        self.assertEqual([entry["text"] for entry in snapshot["candidates"]], ["middle", "new", "old"])
        text = json.dumps(snapshot)
        for hidden in ("reference", "gold-only", "answer_session_ids", "has_answer"):
            self.assertNotIn(hidden, text)
        self.assertEqual(labels["reference"], "gold-only")

    def test_out_of_bounds_rejected(self):
        item, archived = example()
        archived["retrieved"][0]["end_turn"] = 4
        with self.assertRaises(ValueError):
            freeze_question(item, archived)

    def test_query_mismatch_rejected(self):
        item, archived = example()
        archived["question"] = "different question"
        with self.assertRaises(ValueError):
            freeze_question(item, archived)
        item, archived = example()
        item["question_id"] = archived["question_id"] = "../unsafe"
        with self.assertRaises(ValueError):
            freeze_question(item, archived)

    @unittest.skipUnless(optional_archive_readable(), "Optional local benchmark files are absent or inaccessible")
    def test_actual_archive_has_78_and_valid_ranges(self):
        self.assertEqual(len(load_archive()), 78)

    def test_no_accuracy_without_model_predictions(self):
        snapshot, labels = freeze_question(*example())
        row = {"arm": "raw", "question_id": "test", "included_evidence_ids": []}
        result = metrics([row], [labels])["arms"]["raw"]
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["graded"], 0)

    def test_cognitive_summary_groups_overlapping_ops_and_measures_two_stages(self):
        snapshot, labels = freeze_question(*example())
        labels["answer_session_ids"] = ["s1", "s2"]
        row = {
            "arm": "raw", "question_id": "test", "question": snapshot["question"], "correct": 1,
            "candidate_evidence_ids": ["test:s1:1", "test:s2:0"],
            "candidate_session_ids": ["s1", "s2"],
            "included_evidence_ids": ["test:s2:0"], "included_session_ids": ["s2"],
        }
        cognitive = {
            "question_id": "test", "question": snapshot["question"], "question_type": labels["question_type"],
            "primary": "event", "operations": ["time_order", "integrate"],
            "is_abstention": False, "needs_review": True,
        }
        raw = metrics([row], [labels])["arms"]["raw"]
        self.assertNotIn("by_cognitive_primary", raw)
        other = {**cognitive, "question_id": "unused"}
        report = metrics([row], [labels], cognitive_labels=[cognitive, other])["arms"]["raw"]
        events = report["by_cognitive_primary"]["event"]
        self.assertEqual(report["by_cognitive_operation"], {"time_order": events, "integrate": events})
        self.assertEqual((events["graded"], events["accuracy"], events["needs_review"]), (1, 1.0, 1))
        for unit in ("turns", "sessions"):
            self.assertEqual(events["annotated_evidence"][f"candidate_{unit}"],
                             {"measured": 1, "mean_coverage": 1.0, "complete_rate": 1.0})
            self.assertEqual(events["annotated_evidence"][f"included_{unit}"],
                             {"measured": 1, "mean_coverage": 0.5, "complete_rate": 0.0})
        del row["candidate_evidence_ids"]
        report = metrics([row], [labels], cognitive_labels=[cognitive])["arms"]["raw"]
        self.assertEqual(report["by_cognitive_primary"]["event"]["annotated_evidence"]["candidate_turns"],
                         {"measured": 0, "mean_coverage": None, "complete_rate": None})

    def test_cognitive_summary_rejects_mismatched_ambiguous_sidecar(self):
        snapshot, labels = freeze_question(*example())
        row = {"arm": "raw", "question_id": "test", "question": snapshot["question"],
               "included_evidence_ids": []}
        cognitive = {"question_id": "test", "question": snapshot["question"], "primary": "personal_fact",
                     "question_type": labels["question_type"], "operations": ["version_select"],
                     "is_abstention": False, "needs_review": False}
        for bad in ([], [cognitive, cognitive], [{**cognitive, "question_id": "../test"}],
                    [{**cognitive, "question": "Different question"}],
                    [{**cognitive, "question_type": "temporal-reasoning"}],
                    [{**cognitive, "is_abstention": True}],
                    [{**cognitive, "primary": "episodic"}],
                    [{**cognitive, "operations": ["recall", "aggregate"]}],
                    [{**cognitive, "operations": ["aggregate", "aggregate"]}]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                metrics([row], [labels], cognitive_labels=bad)

    def test_complete_request_budget_and_citation_validation(self):
        snapshot, _ = freeze_question(*example())
        count = lambda messages: len(json.dumps(messages))
        recalled, messages, actual = prepare(snapshot, {}, "raw", count, 2000)
        self.assertEqual(actual, count(messages))
        self.assertLessEqual(actual, 2000)
        with self.assertRaises(ValueError):
            parse_answer('{"answer":"a","evidence_ids":["missing"],"abstain":false}', set())

    def test_protocol_identity_and_strict_judge(self):
        judge = load_judge()
        self.assertEqual(judge.parse_judgement('{"correct":1}'), 1)
        with self.assertRaises(ValueError):
            judge.parse_judgement('{"correct":true}')

    def test_alternative_sufficient_sets(self):
        labels = {"sufficient_evidence_sets": [["a", "b"], ["c"]]}
        self.assertFalse(sufficient(["a"], labels))
        self.assertTrue(sufficient(["c"], labels))
        self.assertIsNone(sufficient(["c"], {**labels, "is_abstention": True}))

    def test_native_snapshot_requires_exact_original_evidence(self):
        item, archived = example()
        raw, _ = freeze_question(item, archived)
        native = {"question_id": "test", "question": item["question"], "candidates": raw["candidates"][:1]}
        snapshot, labels = freeze_native(item, native)
        self.assertEqual(snapshot["candidate_source"], "native")
        self.assertEqual(snapshot["query_hash"], raw["query_hash"])
        self.assertNotEqual(snapshot["candidate_hash"], raw["candidate_hash"])
        native["candidates"][0] = {**native["candidates"][0], "text": "fabricated"}
        with self.assertRaises(ValueError):
            freeze_native(item, native)

    def test_day_end_visibility_is_explicit_and_checked(self):
        item, archived = example()
        item["question_date"] = "2023/05/02 (Tue) 00:00"
        item["haystack_dates"][1] = "2023/05/02 (Tue) 12:00"
        exact, _ = freeze_question(item, archived)
        late, _ = freeze_question(item, archived, visibility="day-end")
        self.assertEqual(len(exact["candidates"]), 2)
        self.assertEqual(len(late["candidates"]), 3)
        native = {"question_id": "test", "question": item["question"], "candidates": late["candidates"]}
        with self.assertRaises(ValueError):
            freeze_native(item, native)
        self.assertEqual(len(freeze_native(item, native, visibility="day-end")[0]["candidates"]), 3)

    def test_cohort_selection_and_four_offline_cells(self):
        item, archived = example()
        item["question_type"] = "temporal-reasoning"
        with patch("evals.knowledge_update.protocol.Path.read_text", return_value=json_text([item])), \
             patch("evals.knowledge_update.protocol.read_jsonl", return_value=[archived]):
            raw, labels = load_archive(expected=None, question_types=["temporal-reasoning"],
                                       question_ids=["test"])[0]
            with self.assertRaises(ValueError):
                load_archive()  # Default remains exactly 78 knowledge-update questions.
        native, _ = freeze_native(item, {"question_id": "test", "question": item["question"],
                                        "candidates": raw["candidates"][:1]})
        rows = []
        count = lambda messages: len(json_text(messages).encode("utf-8"))
        for snapshot in (raw, native):
            source = snapshot["candidate_source"]
            shared = {"question_id": "test", "candidate_source": source,
                      "candidate_hash": snapshot["candidate_hash"], "claims": [], "versions": []}
            validate_cached_claims(snapshot, shared)
            for arm in ("raw", "duetmem"):
                recalled, messages, _ = prepare(snapshot, shared, arm, count, 5000, query_plan="automatic")
                plan = resolve_query_spec(snapshot, mode="automatic")[2]
                rows.append({"question_id": "test", "arm": arm, "candidate_source": source,
                             "candidate_hash": snapshot["candidate_hash"], "query_hash": snapshot["query_hash"],
                             "selection_plan_hash": fingerprint(plan), "answer_protocol_hash": "one-protocol",
                             "claims_hash": fingerprint(shared), "prediction": None, "messages": messages,
                             "included_evidence_ids": [e.id for e in recalled.evidence],
                             "candidate_evidence_ids": [e["id"] for e in snapshot["candidates"]]})
        report = metrics(rows, [labels])
        self.assertEqual(len(report["arms"]), 4)
        self.assertEqual(len(report["paired"]), 4)
        self.assertTrue(all(value["accuracy"] is None for value in report["arms"].values()))
        self.assertTrue(all("answer_marked_evidence_ids" not in json_text(row["messages"]) for row in rows))
        rows[1]["candidate_hash"] = "different-same-source"
        with self.assertRaises(ValueError):
            metrics(rows, [labels])

    def test_strict_cache_identity_and_safe_plan_serialization(self):
        snapshot, _ = freeze_question(*example())
        shared = {"candidate_hash": snapshot["candidate_hash"], "candidate_source": "native"}
        with self.assertRaises(ValueError):
            validate_cached_claims(snapshot, shared)
        shared["candidate_source"] = "raw_archive"
        validate_cached_claims(snapshot, shared)
        shared["candidate_hash"] = "wrong"
        with self.assertRaises(ValueError):
            validate_cached_claims(snapshot, shared)
        now = datetime(2023, 5, 1, tzinfo=timezone.utc)
        self.assertEqual(json_ready({"range": (now, now)})["range"], [now.isoformat(), now.isoformat()])
        with self.assertRaises(TypeError):
            json_ready(object())

    def test_manual_target_is_independent_of_labels_and_keeps_question_date(self):
        snapshot, _ = freeze_question(*example())
        fact = {"subject": "user", "attribute": "code", "kind": "state", "value": "new",
                "valid_from": "2023-05-02T00:00:00+00:00", "evidence_ids": ["test:s2:0"]}
        count = lambda messages: len(json.dumps(messages))
        recalled, messages, _ = prepare(snapshot, {"versions": [fact]}, "duetmem", count, 3000,
                                       {"target_at": "2023-05-01T00:00:00+00:00",
                                        "provenance": {"kind": "manual", "note": "selector diagnostic"}})
        self.assertFalse(recalled.facts)
        self.assertIn("Question date: 2023-05-25", messages[1]["content"])
        with self.assertRaises(ValueError):
            prepare(snapshot, {}, "raw", count, 3000, {"reference": "gold-only"})


if __name__ == "__main__":
    unittest.main()
