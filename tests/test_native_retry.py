import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evals.knowledge_update import native_retry
from evals.knowledge_update.native_retry import predict_row, repair_completion, replay_row, summarize


class NativeRetryTests(unittest.TestCase):
    def test_cli_uses_bundled_client_and_verifies_both_inputs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            archive, data, output = root / "baseline.jsonl", root / "data.json", root / "replay"
            data.write_text('[{"question_id": "q1"}]', encoding="utf-8")
            archive.write_text('{"question_id": "q1"}\n', encoding="utf-8")
            argv = ["--dataset", str(data), "--archive", str(archive), "--output", str(output)]
            replayed = {"baseline_correct": 1, "correct": 1, "prediction": "2",
                        "baseline_prediction": "2", "judge_reused": True}
            with self.assertRaisesRegex(ValueError, "archive and matching dataset"):
                native_retry.main(argv)
            with patch.object(native_retry, "ARCHIVE_SHA", native_retry.file_hash(archive)):
                with self.assertRaisesRegex(ValueError, "archive and matching dataset"):
                    native_retry.main(argv)
                self.assertFalse(output.exists())
                with (
                    patch.object(native_retry, "DATA_SHA", native_retry.file_hash(data)),
                    patch.dict(os.environ, DUETMEM_EVAL_KEY="example-only"),
                    patch.object(native_retry.model_client, "ModelClient") as client,
                    patch.object(native_retry, "replay_row", return_value=replayed) as replay,
                    patch("builtins.print"),
                ):
                    client.return_value.journal = output / "api-usage.jsonl"
                    native_retry.main(argv)
                    self.assertIs(replay.call_args.kwargs["qwen"], client.return_value)
                    self.assertIs(replay.call_args.kwargs["protocol"], client.return_value)
                    self.assertEqual(client.call_args.kwargs["api_key"], "example-only")
                    manifest = (output / "manifest.json").read_text(encoding="utf-8")
                    self.assertNotIn("example-only", manifest)
                    self.assertEqual(json.loads(manifest)["model"], "Qwen3.5-9B-FP8")

    def test_cli_rejects_remote_or_credentialed_endpoints_before_reading_inputs(self):
        for url in ("https://example.org/v1", "http://user@localhost/v1", "http://localhost/v1?key=test"):
            with self.subTest(url=url), self.assertRaisesRegex(ValueError, "loopback"):
                native_retry.main(["--dataset", "data", "--archive", "archive", "--output", "out",
                                   "--base-url", url])

    def test_preserves_untouched_native_answer_and_grade(self):
        archived = {
            "question_id": "q1", "question_type": "temporal-reasoning", "question": "When?",
            "reference": "June", "prediction": "June", "abstain": False, "cited_evidence_ids": ["q1:s:0"],
            "question_attempt": "1", "memory_sha256": "a" * 64, "answer_mode": "temporal", "correct": 1,
            "judge_response": '{"correct":1}', "judge_protocol": "unified-v1",
            "judge_response_model": "Qwen3.5-9B-FP8", "judge_attempts": 1,
        }
        row = predict_row({}, archived, protocol=None, qwen=None)
        self.assertTrue(row["judge_reused"])
        self.assertEqual(row["prediction"], archived["prediction"])
        self.assertEqual(row["judge_response"], archived["judge_response"])
        self.assertEqual(row["cited_evidence_ids"], archived["cited_evidence_ids"])

    def test_resume_after_judge_failure_uses_saved_prediction(self):
        baseline = {"question_id": "q", "prediction": "Partial"}
        repaired = {**baseline, "prediction": "7", "judge_reused": True}
        protocol = SimpleNamespace(grade=Mock(side_effect=[OSError("service interrupted"), {**repaired, "correct": 1}]))
        with TemporaryDirectory() as directory, patch(
            "evals.knowledge_update.native_retry.predict_row", return_value=repaired,
        ) as predict:
            path = Path(directory)
            with self.assertRaises(OSError):
                replay_row({}, baseline, path, protocol=protocol, qwen=None, judge=None)
            row = replay_row({}, baseline, path, protocol=protocol, qwen=None, judge=None)
            self.assertFalse(row["judge_reused"])
            self.assertEqual(row["correct"], 1)
            self.assertEqual(replay_row({}, baseline, path, protocol=None, qwen=None, judge=None), row)
            predict.assert_called_once()
            self.assertEqual(protocol.grade.call_count, 2)
            protocol.grade.assert_called_with(repaired, None)

    def test_truncated_request_keeps_usage_and_makes_only_one_call(self):
        with TemporaryDirectory() as directory:
            journal = Path(directory) / "api-usage.jsonl"
            qwen = SimpleNamespace(context={"question_id": "q", "phase": "answer"}, journal=journal)
            post = Mock(return_value={"model": "m", "usage": {"total_tokens": 98}, "choices": [
                {"finish_reason": "length", "message": {"content": "incomplete"}}
            ]})
            protocol = SimpleNamespace(MODEL="m", CONTEXT_LIMIT=100, MAX_TOKENS=10, post=post)
            self.assertIsNone(repair_completion(protocol, qwen, [], "repair", json.loads))
            post.assert_called_once()
            report = summarize([{"baseline_correct": 0, "correct": 0, "prediction": "unknown",
                                 "baseline_prediction": "unknown", "judge_reused": True}], journal)
            self.assertEqual(report["additional_calls_by_phase"], {"answer": 1})
            self.assertEqual(report["additional_total_tokens"], 98)
            self.assertEqual(report["rejudged"], 0)

    def test_model_mismatch_fails_run_and_invalid_content_preserves_usage(self):
        with TemporaryDirectory() as directory:
            journal = Path(directory) / "api-usage.jsonl"
            qwen = SimpleNamespace(context={"question_id": "q", "phase": "answer"}, journal=journal)
            reply = {"model": "other", "usage": {"total_tokens": 3},
                     "choices": [{"finish_reason": "stop", "message": {"content": None}}]}
            protocol = SimpleNamespace(MODEL="m", CONTEXT_LIMIT=100, MAX_TOKENS=10, post=Mock(return_value=reply))
            with self.assertRaisesRegex(RuntimeError, "Unexpected response model"):
                repair_completion(protocol, qwen, [], "repair", json.loads)
            reply["model"] = "m"
            self.assertIsNone(repair_completion(protocol, qwen, [], "repair", json.loads))
            events = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(events[0]["response_model"], "other")
            self.assertEqual(events[1]["status"], "invalid_content")
