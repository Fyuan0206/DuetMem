import json
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from duetmem.memory.answering import ENTITY_RECALL, ORDINARY_RECALL, REVISION_RECALL
from duetmem.memory.arithmetic import ArithmeticOperand, ArithmeticResult

from .fixtures import smoke
from .protocol import (
    ARCHIVE, DATASET, fingerprint, freeze_native, freeze_question, json_ready, json_text,
    load_archive, metrics, read_jsonl, sufficient, write_jsonl,
)
from .runner import (
    SYSTEM, answer_request, load_judge, main, parse_answer, prepare, resolve_query_spec,
    retry_grounded_arithmetic, structured_answer, validate_cached_claims,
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
    def test_structured_policy_routes_time_lookup_and_duration_without_changing_baselines(self):
        snapshot = {"question": "Which novel did I finish a week ago?",
                    "as_of": "2023-04-18T12:00:00+00:00"}
        mode, builder, spec = answer_request(snapshot, "structured")
        self.assertEqual(mode, "time_lookup")
        self.assertIsNone(spec)
        self.assertIn("event-time constraint", builder(snapshot, "original turns")[0]["content"])
        self.assertIn("2023-04-10 to 2023-04-16", builder(snapshot, "")[1]["content"])

        snapshot["question"] = "How long did I take to finish 'The Test' and 'The Example' combined?"
        mode, _, spec = answer_request(snapshot, "structured")
        self.assertEqual(mode, "integration_compute")
        self.assertEqual(spec.operation, "duration_sum")
        # Combined durations are numerical even without the structured planner,
        # so the plain verified baseline now uses the integration prompt.
        self.assertEqual(answer_request(snapshot, "verified")[0], "integrate")

    def test_structured_repair_preserves_missing_operand_and_revalidates(self):
        messages = [{"role": "user", "content": "[taxi] I was told the taxi costs about $60."}]
        missing = ArithmeticResult(
            "difference", "insufficient", None, None, "No verified bus price.", (), (), ("bus price",),
        )
        complete = Mock(side_effect=[missing, None])
        result = structured_answer("arithmetic", (messages, "bind_arithmetic_operands", json.loads),
                                   complete=complete, count=lambda prompt: len(json_text(prompt)), budget=4096)
        self.assertEqual(result["prediction"], "No verified bus price.")
        self.assertEqual(result["cited_evidence_ids"], [])
        self.assertTrue(result["abstain"])
        self.assertEqual(result["verification_status"], "insufficient")
        self.assertEqual(result["repair_status"], "invalid_extraction")
        first, second = complete.call_args_list
        self.assertEqual(first.args[0], messages)
        self.assertIn(messages[0]["content"], second.args[0][-1]["content"])
        self.assertIn("bus price", second.args[0][-1]["content"])
        self.assertEqual(second.args[1], "bind_arithmetic_operands_repair")
        self.assertIs(second.args[2], first.args[2])

    def test_structured_repair_preserves_already_verified_value(self):
        initial_operand = ArithmeticOperand("taxi", "$60 taxi", "taxi", "60", "$", 1, None)
        changed_operand = ArithmeticOperand("taxi-other", "$120 taxi", "taxi", "120", "$", 1, None)
        bus = ArithmeticOperand("bus", "$20 bus", "bus", "20", "$", 0, None)
        initial = ArithmeticResult("difference", "insufficient", None, None, "No verified bus price.",
                                   ("taxi",), (initial_operand,))
        changed = ArithmeticResult("difference", "complete", "100", "$", "$100",
                                   ("taxi-other", "bus"), (changed_operand, bus))
        complete = Mock(side_effect=[initial, changed])
        result = structured_answer(
            "arithmetic", ([{"role": "user", "content": "Taxi and bus turns."}], "bind", json.loads),
            complete=complete, count=lambda prompt: len(json_text(prompt)), budget=4096,
        )
        self.assertEqual(result["repair_status"], "changed_verified_operands")
        self.assertEqual(result["verification_status"], "insufficient")
        self.assertIn("$60", result["prediction"])
        self.assertEqual(result["cited_evidence_ids"], ["taxi"])
        self.assertTrue(result["abstain"])

    def test_structured_repair_can_complete_with_verified_evidence_within_budget(self):
        messages = [{"role": "user", "content": "Date candidates and evidence."}]
        valid = ArithmeticResult("sum", "complete", "1300", "USD", "Total: $1300.", ("actual",), ())
        complete = Mock(side_effect=[None, valid])
        result = structured_answer("arithmetic", (messages, "bind_arithmetic_operands", json.loads),
                                   complete=complete, count=lambda prompt: len(json_text(prompt)), budget=4096)
        self.assertEqual(result["initial_verification_status"], "invalid_extraction")
        self.assertEqual(result["repair_status"], "complete")
        self.assertFalse(result["abstain"])
        self.assertEqual(result["cited_evidence_ids"], ["actual"])

        not_called = Mock()
        result = structured_answer("arithmetic", (messages, "bind_arithmetic_operands", json.loads),
                                   complete=not_called, count=lambda prompt: 4097, budget=4096)
        not_called.assert_not_called()
        self.assertEqual(result["verification_status"], "prompt_over_budget")
        self.assertTrue(result["abstain"])

    def test_personalized_request_uses_conditional_template_at_assembly(self):
        item, archived = example()
        item["question"] = archived["question"] = (
            "I miss competing in debates. Do you think it would be a good idea to join my school's "
            "alumni debate night?"
        )
        item["haystack_sessions"][1][0]["content"] = "I loved the high school debate team."
        snapshot, _ = freeze_question(item, archived)
        mode, builder, arithmetic = answer_request(snapshot, "grounded")
        def count(messages):
            return len(json_text(messages).encode("utf-8"))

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
            "What is the total amount I spent on the leather satchel and high-end drawing products?"
        )
        snapshot, _ = freeze_question(item, archived)
        mode, builder, arithmetic = answer_request(snapshot, "grounded")
        self.assertEqual(mode, "arithmetic")
        self.assertIsNotNone(arithmetic)
        messages = builder(snapshot, "[test:s2:0] I bought drawing products for $500.")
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

    def test_temporal_answer_anchors_relative_dates_to_their_own_reference(self):
        item, archived = example()
        item["question"] = archived["question"] = "Who did I meet at the lunch seminar last Tuesday?"
        item["question_date"] = "2023/04/18 (Tue) 12:00"
        item["haystack_dates"] = ["2023/04/10 (Mon) 12:00", "2023/04/11 (Tue) 12:00"]
        item["haystack_sessions"][1][0]["content"] = "I caught up with Clara over lunch today."
        snapshot, _ = freeze_question(item, archived)

        mode, builder, arithmetic = answer_request(snapshot, "grounded")
        def count(messages):
            return len(json_text(messages).encode("utf-8"))

        _, messages, actual = prepare(snapshot, {}, "raw", count, 3000, messages_for=builder)

        self.assertEqual(mode, "temporal")
        self.assertIsNone(arithmetic)
        self.assertIn("against that turn's session date", messages[0]["content"])
        self.assertIn("Calendar hint from the question: 2023-04-11", messages[1]["content"])
        self.assertIn("I caught up with Clara over lunch today.", messages[1]["content"])
        self.assertEqual(actual, count(messages))

    def test_temporal_order_checks_dates_without_inventing_a_window(self):
        snapshot = {"question": "Which device did I set up first, the thermostat or the router?",
                    "as_of": "2023-03-01T00:00:00+00:00"}

        mode, builder, arithmetic = answer_request(snapshot, "grounded")
        messages = builder(snapshot, "The router was set up January 15. The thermostat February 10.")

        self.assertEqual(mode, "temporal")
        self.assertIsNone(arithmetic)
        self.assertIn("check the ordering or interval", messages[0]["content"])
        self.assertNotIn("Calendar hint", messages[1]["content"])

    def test_grounded_lookup_prioritizes_the_requested_detail(self):
        snapshot = {"question": "What type of bulb did I put in my desk light?",
                    "as_of": "2023-03-01T00:00:00+00:00"}
        _, grounded, _ = answer_request(snapshot, "grounded")
        _, legacy, _ = answer_request(snapshot, "legacy")

        prompt = grounded(snapshot, "I have been using a Philips LED bulb in my desk light.")[0]["content"]

        self.assertIn("Answer the exact question", prompt)
        self.assertIn("details the question did not request", prompt)
        self.assertEqual(legacy(snapshot, "")[0]["content"], SYSTEM)

    def test_grounded_retry_routes_recall_by_answer_requirement(self):
        at = "2023-03-01T00:00:00+00:00"
        where = {"question": "Where did I redeem a $3 voucher for art supplies?", "as_of": at}
        sequence = {"question": "Can you remind me of the shift rotation for Sunday?", "as_of": at}
        version = {"question": "Is my cousin using the same study routine as me now?", "as_of": at}
        relocation = {"question": "Where did Mira move after her recent relocation for work?", "as_of": at}
        stock = {"question": "How many collectible items do I own in total?", "as_of": at}
        _, direct, _ = answer_request(where, "grounded_retry")
        _, generic, _ = answer_request(sequence, "grounded_retry")
        _, revised, _ = answer_request(version, "grounded_retry")
        _, moved, _ = answer_request(relocation, "grounded_retry")
        self.assertEqual(direct(where, "")[0]["content"], ENTITY_RECALL)
        self.assertEqual(generic(sequence, "")[0]["content"], ORDINARY_RECALL)
        self.assertEqual(revised(version, "")[0]["content"], REVISION_RECALL)
        self.assertEqual(moved(relocation, "")[0]["content"], REVISION_RECALL)
        mode, grounded, calculation = answer_request(stock, "grounded_retry")
        self.assertEqual((mode, calculation), ("recall", None))
        self.assertEqual(grounded(stock, "")[0]["content"], REVISION_RECALL)

    def test_grounded_retry_uses_supported_calculations(self):
        at = "2023-03-01T00:00:00+00:00"
        count = {"question": "How many rare items did I find at the market?", "as_of": at}
        total = {"question": "How much have I spent on presents for my aunt?", "as_of": at}
        interval = {"question": "How many days before the team meeting did I attend the workshop?", "as_of": at}
        mode, _, calculation = answer_request(count, "grounded_retry")
        self.assertEqual(
            (mode, calculation.operation, calculation.counted), ("arithmetic", "count", "rare items"),
        )
        mode, _, calculation = answer_request(total, "grounded_retry")
        self.assertEqual((mode, calculation.operation), ("arithmetic", "sum_all"))
        mode, _, calculation = answer_request(interval, "grounded_retry")
        self.assertEqual((mode, calculation.operation), ("temporal_compute", "days_before"))
        # The grounded control keeps its prompt-only behavior.
        self.assertEqual(answer_request(count, "grounded")[0], "integrate")
        self.assertEqual(answer_request(total, "grounded")[0], "integrate")

    def test_run_computes_total_after_one_operand_extraction(self):
        item, archived = example()
        item["question"] = archived["question"] = (
            "What is the total amount I spent on the leather satchel and high-end drawing products?"
        )
        first = "I spent $800 on a leather satchel."
        second = "I paid $500 for high-end drawing products."
        item["haystack_sessions"][0][0]["content"] = first
        item["haystack_sessions"][1][0]["content"] = second
        snapshot, _ = freeze_question(item, archived)
        payload = {"operands": [
            {"source_id": "test:s1:0", "quote": first, "item": "leather satchel",
             "amount": "$800", "slot": 0, "group": None},
            {"source_id": "test:s2:0", "quote": second, "item": "high-end drawing products",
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
                      "--tokenizer", str(root), "--answer-policy", "grounded"])
            row, = read_jsonl(root / "run/predictions.jsonl")
        self.assertEqual(client.complete.call_count, 1)
        self.assertEqual(client.complete.call_args.args[2], "extract_operands")
        self.assertEqual(row["arithmetic_result"]["value"], "1300")
        self.assertEqual(row["arithmetic_result"]["status"], "complete")
        self.assertEqual(row["cited_evidence_ids"], ["test:s1:0", "test:s2:0"])
        self.assertFalse(row["abstain"])

    def test_verified_arithmetic_runs_program_result_and_records_evidence(self):
        item, archived = example()
        item["question"] = archived["question"] = (
            "What is the total amount I spent on the leather satchel and high-end drawing products?"
        )
        item["haystack_sessions"][0][0]["content"] = "I spent $800 on a leather satchel."
        item["haystack_sessions"][1][0]["content"] = "I paid $500 for high-end drawing products."
        snapshot, _ = freeze_question(item, archived)
        client = Mock()

        def complete(messages, qid, phase, parse):
            self.assertEqual(phase, "bind_arithmetic_operands")
            choices = json.loads(messages[-1]["content"].split("\n\nMemory:\n", 1)[0])["mentions"]
            ids = {mention["amount"]: mention["id"] for mention in choices}
            return parse(json.dumps({"bindings": [
                {"mention_id": ids["$800"], "slot": 0}, {"mention_id": ids["$500"], "slot": 1},
            ]}))

        client.complete.side_effect = complete
        with (
            TemporaryDirectory() as scratch,
            patch("evals.knowledge_update.runner.Client", return_value=client),
            patch("evals.knowledge_update.runner.tokenizer_counter", return_value=lambda m: len(json_text(m))),
            patch("evals.knowledge_update.runner.model_manifest", return_value={}),
        ):
            root = Path(scratch)
            write_jsonl(root / "inputs.jsonl", [snapshot])
            main(["run", "--inputs", str(root), "--output", str(root / "run"), "--arm", "raw",
                  "--tokenizer", str(root), "--answer-policy", "verified"])
            row, = read_jsonl(root / "run/predictions.jsonl")
        self.assertEqual(row["answer_policy"], "verified")
        self.assertEqual(row["answer_path"], "verified")
        self.assertEqual(row["verification_status"], "complete")
        self.assertEqual(row["arithmetic_result"]["value"], "1300")
        self.assertIn("$1300", row["prediction"].replace(",", ""))
        self.assertEqual(client.complete.call_count, 1)
        self.assertEqual(row["cited_evidence_ids"], ["test:s1:0", "test:s2:0"])

    def test_verified_time_computes_or_falls_back_once_to_the_same_evidence(self):
        item, archived = example()
        item["question"] = archived["question"] = "How many days ago did I meet Clara?"
        item["haystack_sessions"][1][0]["content"] = "I caught up with Clara over lunch today."
        snapshot, _ = freeze_question(item, archived)
        client = Mock()
        operand = {"slot": 0, "source_id": "test:s2:0", "quote": "I caught up with Clara over lunch today",
                   "event": "I caught up with Clara", "time": "today"}

        def complete(messages, qid, phase, parse):
            if phase == "extract_temporal_operands":
                return parse(payload)
            self.assertEqual(phase, "answer_fallback")
            return parse(json.dumps({"answer": "23 days ago", "evidence_ids": ["test:s2:0"], "abstain": False}))

        client.complete.side_effect = complete
        for payload, path, status, calls in (
            (json.dumps({"operands": [operand]}), "verified", "complete", 1),
            ("invalid JSON", "evidence_fallback", "invalid_extraction", 2),
        ):
            client.reset_mock()
            with (
                self.subTest(path=path), TemporaryDirectory() as scratch,
                patch("evals.knowledge_update.runner.Client", return_value=client),
                patch("evals.knowledge_update.runner.tokenizer_counter", return_value=lambda m: len(json_text(m))),
                patch("evals.knowledge_update.runner.model_manifest", return_value={}),
            ):
                root = Path(scratch)
                write_jsonl(root / "inputs.jsonl", [snapshot])
                main(["run", "--inputs", str(root), "--output", str(root / "run"), "--arm", "raw",
                      "--tokenizer", str(root), "--answer-policy", "verified"])
                row, = read_jsonl(root / "run/predictions.jsonl")
                self.assertEqual(client.complete.call_count, calls)
                self.assertEqual(row["answer_mode"], "temporal_compute")
                self.assertEqual(row["answer_path"], path)
                self.assertEqual(row["verification_status"], status)
                self.assertEqual(row["prediction"], "23 days ago")
                fields = ("messages", "fallback_messages") if calls == 2 else ("messages",)
                for field in fields:
                    self.assertIn("I caught up with Clara over lunch today.", row[field][-1]["content"])

    def test_default_policy_retries_only_incomplete_grounded_arithmetic(self):
        item, archived = example()
        item["question"] = archived["question"] = "What is the total amount I spent on coffee and tea?"
        item["haystack_sessions"][0][0]["content"] = "I spent $8 on coffee."
        item["haystack_sessions"][1][0]["content"] = "I paid $5 for tea."
        snapshot, _ = freeze_question(item, archived)
        client = Mock()

        def complete(messages, qid, phase, parse, **options):
            if phase == "extract_operands":
                return parse('{"operands":[]}')
            self.assertEqual(phase, "retry_arithmetic_binding")
            self.assertEqual(options, {"max_attempts": 1, "json_object": True})
            choices = json.loads(messages[-1]["content"])["mentions"]
            return parse(json.dumps({"bindings": [
                {"mention_id": mention["id"], "slot": {"$8": 0, "$5": 1}[mention["amount"]]}
                for mention in choices
            ]}))

        client.complete.side_effect = complete
        with (
            TemporaryDirectory() as scratch,
            patch("evals.knowledge_update.runner.Client", return_value=client),
            patch("evals.knowledge_update.runner.tokenizer_counter", return_value=lambda m: len(json_text(m))),
            patch("evals.knowledge_update.runner.model_manifest", return_value={}),
        ):
            root = Path(scratch)
            write_jsonl(root / "inputs.jsonl", [snapshot])
            main(["run", "--inputs", str(root), "--output", str(root / "run"), "--arm", "raw",
                  "--tokenizer", str(root)])
            row, = read_jsonl(root / "run/predictions.jsonl")
        self.assertEqual(client.complete.call_count, 2)
        self.assertEqual(row["answer_policy"], "grounded_retry")
        self.assertEqual(row["answer_path"], "verified_arithmetic_retry")
        self.assertEqual(row["arithmetic_result"]["value"], "13")
        self.assertEqual(row["initial_verification_status"], "insufficient")
        self.assertEqual(row["cited_evidence_ids"], ["test:s1:0", "test:s2:0"])

    def test_retry_budget_and_invalid_response_keep_grounded_result(self):
        baseline = ArithmeticResult("sum", "partial", "8", "$", "Confirmed subtotal: $8.", ("source",), ())
        retry = ([{"role": "user", "content": "original spans"}], json.loads)
        for size, expected in ((21, "prompt_over_budget"), (20, "invalid_response")):
            with self.subTest(size=size), patch("evals.knowledge_update.runner.arithmetic_binding_retry", return_value=retry):
                complete = Mock(side_effect=ValueError("truncated"))
                result, diagnostics = retry_grounded_arithmetic(
                    Mock(), {"question": "A total?"}, Mock(), baseline,
                    complete=complete, count=lambda _: size, budget=20,
                )
                self.assertIs(result, baseline)
                self.assertEqual(diagnostics["repair_status"], expected)
                self.assertEqual(complete.call_count, int(size <= 20))

    def test_fixed_policy_summary_requires_equal_evidence_and_controls(self):
        from .protocol import FINAL_TURN_SOURCE

        label = {"question_id": "sample", "question_type": "temporal-reasoning", "answer_session_ids": []}
        baseline = {
            "question_id": "sample", "candidate_source": FINAL_TURN_SOURCE, "arm": "raw",
            "candidate_hash": "candidate", "query_hash": "query", "selection_plan_hash": "plan",
            "evidence_context_sha256": "context", "answer_controls_hash": "controls",
            "answer_policy": "grounded", "answer_protocol_hash": "baseline", "correct": 0,
            "prediction": "1 day", "included_evidence_ids": [],
        }
        verified = dict(baseline, answer_policy="verified", answer_protocol_hash="new", correct=1,
                        prediction="9 days", verification_status="complete", answer_path="verified")
        combined = metrics([baseline, verified], [label])
        contrast, = combined["paired"].values()
        self.assertEqual(contrast["contrast"], "answer_policy")
        self.assertEqual(contrast["right_only_correct"], 1)
        self.assertEqual(combined["arms"][f"{FINAL_TURN_SOURCE}/raw/verified"]["fallback_rate"], 0)
        with self.assertRaisesRegex(ValueError, "different rendered evidence"):
            metrics([baseline, dict(verified, evidence_context_sha256="different")], [label])
        with self.assertRaisesRegex(ValueError, "different answering"):
            metrics([baseline, dict(verified, answer_controls_hash="different")], [label])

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
        def count(messages):
            return len(json.dumps(messages))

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
        def count(messages):
            return len(json_text(messages).encode("utf-8"))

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
        def count(messages):
            return len(json.dumps(messages))

        recalled, messages, _ = prepare(snapshot, {"versions": [fact]}, "duetmem", count, 3000,
                                       {"target_at": "2023-05-01T00:00:00+00:00",
                                        "provenance": {"kind": "manual", "note": "selector diagnostic"}})
        self.assertFalse(recalled.facts)
        self.assertIn("Question date: 2023-05-25", messages[1]["content"])
        with self.assertRaises(ValueError):
            prepare(snapshot, {}, "raw", count, 3000, {"reference": "gold-only"})


if __name__ == "__main__":
    unittest.main()
