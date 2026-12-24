import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request

from evals.knowledge_update import native_retry, unified_judge
from tools.model_client import ModelClient


def response(text, *, finish="stop", model="test", tokens=20):
    return {
        "model": model, "usage": {"total_tokens": tokens},
        "choices": [{"finish_reason": finish, "message": {"content": text}}],
    }


class ModelClientTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.client = ModelClient("http://localhost:8080/proxy/v1/", "test", self.directory, api_key="example")
        self.calls = []

    def serve(self, *replies):
        replies = iter(replies)

        def open_request(request, timeout):
            self.calls.append((request.full_url, json.loads(request.data)))
            self.assertEqual(request.get_header("Authorization"), "Bearer example")
            reply = next(replies)
            return io.BytesIO(json.dumps(reply).encode())

        return patch.object(self.client._opener, "open", open_request)

    def test_rejects_invalid_endpoint_or_redirect(self):
        with self.assertRaisesRegex(ValueError, "printable ASCII"):
            ModelClient("https://localhost/v1", "test", self.directory, api_key="example\n")
        for url in ("file:///v1", "http://user@localhost/v1", "http://localhost/v1?key=a",
                    "http://localhost/v1#secret", "https://localhost"):
            with self.subTest(url=url), self.assertRaises(ValueError):
                ModelClient(url, "test", self.directory)
        with self.assertRaisesRegex(HTTPError, "Redirects are disabled"):
            self.client._opener.error(
                "http", Request("http://localhost:8080/tokenize", data=b"{}"),
                io.BytesIO(), 307, "Temporary Redirect", {"location": "http://localhost:8081/"},
            )

    def test_raw_tokenizer_and_extraction_keep_requests_out_of_journal(self):
        with self.serve({"count": 3}, {"count": 12}, response(" {} ")):
            self.assertEqual(self.client.count_tokens("text"), 3)
            self.assertEqual(self.client.extract("private prompt"), "{}")
        url, raw = self.calls[0]
        self.assertEqual(url, "http://localhost:8080/proxy/tokenize")
        self.assertEqual(raw, {"model": "test", "prompt": "text"})
        url, generation = self.calls[2]
        self.assertEqual(url, "http://localhost:8080/proxy/v1/chat/completions")
        self.assertEqual(generation["messages"], self.calls[1][1]["messages"])
        self.assertFalse(generation["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(generation["response_format"], {"type": "json_object"})
        journal = self.client.journal.read_text(encoding="utf-8")
        self.assertNotIn("example", journal)
        self.assertNotIn("private prompt", journal)
        self.assertEqual(json.loads(journal)["operation"], "extract")

    def test_budget_and_invalid_token_count_prevent_generation(self):
        for count in (30769, True, None, -1):
            with self.subTest(count=count), self.serve({"count": count}), self.assertRaises(ValueError):
                self.client.extract("hello")
        self.assertFalse(self.client.journal.exists())

    def test_retries_invalid_model_truncation_and_over_budget(self):
        with self.serve({"count": 3}, response("{}", model="other"),
                        {"count": 10}, response("{}", finish="length"),
                        {"count": 10}, response("{}", tokens=40000),
                        {"count": 40000}, response("{}")):
            self.assertEqual(self.client.extract("original"), "{}")
        self.assertIn("compact", self.calls[3][1]["messages"][0]["content"])
        self.assertEqual(self.calls[-1][1]["messages"][0]["content"], "original")
        self.assertEqual(len(self.client.journal.read_text().splitlines()), 4)

    def test_malformed_responses_fail_after_four_attempts(self):
        count = {"count": 1}
        with self.serve(count, {}, count, {"choices": []}, count, response(""), count, response("invalid")):
            with self.assertRaisesRegex(RuntimeError, "four attempts"):
                self.client.extract("hello")

    def test_repair_is_a_single_generation(self):
        with self.serve(response("{}", finish="length")):
            result = native_retry.repair_completion(self.client, self.client, [], "repair", json.loads)
        self.assertIsNone(result)
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(json.loads(self.client.journal.read_bytes())["status"], "truncated")

    def test_judge_switches_to_schema_on_last_attempt_without_changing_prompt(self):
        row = {"dataset": "longmemeval", "question_type": "single-session-user", "question": "How many?",
               "question_id": "q1", "question_attempt": "a1", "reference": 3, "prediction": "three"}
        with self.serve({"count": 5}, response("1"), response("{}"), response("yes"), response('{"correct":1}')):
            result = self.client.grade(row, unified_judge)
        self.assertEqual((result["correct"], result["judge_attempts"]), (1, 4))
        self.assertEqual(self.calls[1][1]["messages"], self.calls[4][1]["messages"])
        self.assertEqual(self.calls[4][1]["response_format"]["type"], "json_schema")
        self.assertNotIn("correct", row)
