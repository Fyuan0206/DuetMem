"""Exercise the public CLI without downloading models or using benchmark data."""

import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo

from tools import benchmark
from tools.model_client import ModelClient


def sample():
    return {
        "question_id": "q1", "question_type": "single-session-user",
        "question": "What color is my suitcase?", "answer": "blue [reference only]",
        "question_date": "2026/03/06 (Fri) 12:00",
        "haystack_dates": ["2026/03/05 (Thu) 12:00"], "haystack_session_ids": ["s1"],
        "haystack_sessions": [[{"role": "user", "content": "My suitcase is blue.", "has_answer": True}]],
    }


def conversation():
    return {
        "sample_id": "pair", "conversation": {
            "session_1_date_time": "12:00 pm on 5 March, 2026",
            "session_1": [{"dia_id": "D1:1", "speaker": "Lee", "text": "My suitcase is blue."}],
        },
        "qa": [{"question": "What color is Lee's suitcase?", "category": 1, "answer": "blue"}],
    }


def model_response(client, route, payload, timeout):
    if route == "/tokenize":
        return {"count": 200}
    if client.context["phase"] == "judge":
        content = {"correct": 1}
    else:
        assert "reference only" not in json.dumps(payload)
        assert "has_answer" not in json.dumps(payload)
        if client.context["phase"] == "build":
            content = {"events": [], "claims": [], "procedures": []}
        else:
            sources = payload["response_format"]["json_schema"]["schema"]["properties"]["evidence_ids"]
            content = {"answer": "blue", "evidence_ids": sources["items"]["enum"], "abstain": False}
    return {
        "model": client.MODEL, "usage": {"total_tokens": 250},
        "choices": [{"message": {"content": json.dumps(content)}, "finish_reason": "stop"}],
    }


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.data = self.root / "input.json"
        self.data.write_text(json.dumps([sample()]), encoding="utf-8")

    def test_future_sessions_and_unsafe_ids_are_rejected(self):
        for field, value in (("haystack_dates", ["2026/03/07 (Sat) 12:00"]), ("question_id", "../out")):
            self.data.write_text(json.dumps([{**sample(), field: value}]), encoding="utf-8")
            with self.assertRaises(ValueError):
                list(benchmark.longmemeval(self.data))

    def test_validate_never_calls_the_database_or_model(self):
        with (patch("tools.benchmark.database") as db, patch("tools.benchmark.ModelClient") as client,
              patch("sys.stdout", new_callable=io.StringIO) as capture):
            benchmark.main(["validate", "longmemeval", "--data", str(self.data)])
            self.assertEqual(json.loads(capture.getvalue())["turns"], 1)
            db.assert_not_called()
            client.assert_not_called()

    def test_bank_mismatch_is_rejected(self):
        (self.root / "banks.json").write_text(
            json.dumps({"dataset": "locomo", "dataset_sha256": "old", "banks": {}}), encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "dataset do not match"):
            benchmark.read_banks(self.root, {"dataset": "locomo", "dataset_sha256": "new"}, [])

    def test_read_only_dsn_preserves_the_search_path(self):
        with patch("duetmem.PostgresStore") as store:
            benchmark.database("dbname=synthetic options='-c search_path=private,public'", read_only=True)
        dsn = store.call_args.args[0]
        self.assertIn("search_path=private,public", dsn)
        self.assertIn("default_transaction_read_only=on", dsn)

    @unittest.skipUnless(os.getenv("DUETMEM_TEST_DSN"), "Set DUETMEM_TEST_DSN for a real pgvector run")
    def test_build_answer_resume_and_replay(self):
        dsn = os.environ["DUETMEM_TEST_DSN"]
        schema = "benchmark_test_" + uuid4().hex
        identifier = sql.Identifier(schema)
        with psycopg.connect(dsn) as connection:
            connection.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))

        def drop_schema():
            with psycopg.connect(dsn) as connection:
                connection.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(identifier))

        self.addCleanup(drop_schema)
        test_dsn = make_conninfo(dsn, options=f"-c search_path={schema},public")
        with (patch.dict(os.environ, {"DUETMEM_EVAL_DSN": test_dsn}),
              patch.object(ModelClient, "post", model_response),
              patch.object(benchmark.providers, "embedder", return_value=lambda _: [1.0] * 384),
              patch.object(benchmark.providers, "reranker", return_value=lambda q, texts: [1.0] * len(texts))):
            for dataset, record in (("longmemeval", sample()), ("locomo", conversation())):
                self.data.write_text(json.dumps([record]), encoding="utf-8")
                banks = self.root / (dataset + "-banks")
                output = self.root / (dataset + "-answers")
                inputs = [dataset, "--data", str(self.data), "--episodic-mode", "off"]
                benchmark.main(["build", *inputs, "--output", str(banks)])
                args = ["answer", *inputs, "--banks", str(banks), "--output", str(output)]
                benchmark.main(args)
                summary = json.loads((output / "summary.json").read_bytes())["overall"]
                self.assertEqual(summary["accuracy" if dataset == "longmemeval" else "f1"], 1)
                with patch.object(ModelClient, "post", side_effect=AssertionError("repeated inference")):
                    benchmark.main([*args, "--resume"])
                if dataset == "longmemeval":
                    replay = self.root / "replay"
                    with patch("tools.benchmark.database", side_effect=AssertionError("read a live bank")):
                        benchmark.main(["replay", *inputs, "--archive", str(output / "final-results.jsonl"),
                                        "--output", str(replay)])
                    self.assertEqual(json.loads((replay / "summary.json").read_bytes())["overall"], summary)
