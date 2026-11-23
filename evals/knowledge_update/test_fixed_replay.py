from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .fixed_replay import CANDIDATE_SOURCE, fixed_evidence, freeze_final_turns, main
from .protocol import read_jsonl, write_jsonl


def question(qid, question_type, mode):
    item = {
        "question_id": qid, "question_type": question_type, "question": "How long did it take?",
        "answer": "An offline reference", "question_date": "2024/03/20 (Wed) 09:00",
        "haystack_session_ids": ["s1", "s2"], "answer_session_ids": ["s1"],
        "haystack_dates": ["2024/03/18 (Mon) 12:30", "2024/03/20 (Wed) 20:55"],
        "haystack_sessions": [
            [{"role": "user", "content": "The event was yesterday.\n第二行", "has_answer": True}],
            [{"role": "user", "content": "A turn outside the archived view", "has_answer": False},
             {"role": "assistant", "content": "It arrived today.", "has_answer": False}],
        ],
    }
    archive = {
        **{key: item[key] for key in ("question_id", "question_type", "question")},
        "reference": item["answer"], "prediction": "Historical prediction", "correct": 0,
        "answer_mode": mode, "memory_sha256": "a" * 64, "retrieved_count": 2,
        "recall_trace": {"asked_at": "2024-03-20T23:59:59.999999+00:00",
                         "included_evidence_ids": [f"{qid}:s2:1", f"{qid}:s1:0"]},
    }
    return item, archive


class FixedReplayTests(unittest.TestCase):
    def test_frozen_view_preserves_order_text_role_and_day_end_dates(self):
        item, archived = question("test", "temporal-reasoning", "temporal")
        snapshot, labels = freeze_final_turns(item, archived)
        evidence, block = fixed_evidence(snapshot)
        self.assertEqual(snapshot["candidate_source"], CANDIDATE_SOURCE)
        self.assertEqual(snapshot["asked_at"], "2024-03-20T09:00:00+00:00")
        self.assertEqual(snapshot["knowledge_cutoff"], archived["recall_trace"]["asked_at"])
        self.assertEqual([turn.id for turn in evidence], ["test:s2:1", "test:s1:0"])
        self.assertEqual(block, "Original conversation turns:\n"
                         "- [test:s2:1] session s2 turn 1, 2024-03-20T20:55+00:00, assistant: It arrived today.\n"
                         "- [test:s1:0] session s1 turn 0, 2024-03-18T12:30+00:00, user: The event was yesterday.\n第二行")
        self.assertEqual(snapshot["evidence_block_sha256"], sha256(block.encode("utf-8")).hexdigest())
        self.assertEqual(snapshot["archived_memory_sha256"], archived["memory_sha256"])
        self.assertNotEqual(snapshot["evidence_block_sha256"], snapshot["archived_memory_sha256"])
        self.assertEqual(labels["answer_marked_evidence_ids"], ["test:s1:0"])
        self.assertEqual(labels["reference"], item["answer"])
        view = json.dumps(snapshot)
        for hidden in ("reference", "has_answer", "answer_session_ids", "answer_mode", "Historical prediction"):
            self.assertNotIn(hidden, view)

    def test_invalid_trace_and_changed_snapshot_are_rejected(self):
        item, archived = question("test", "temporal-reasoning", "temporal")
        for ids, message in (
            (["test:s1:0", "test:s1:0"], "Invalid final evidence IDs"),
            (["test:s1:0", "test:s9:0"], "absent from the visible original turns"),
            (["test:s1:0"], "Invalid final evidence IDs"),
        ):
            with self.subTest(ids=ids):
                invalid = deepcopy(archived)
                invalid["recall_trace"]["included_evidence_ids"] = ids
                with self.assertRaisesRegex(ValueError, message):
                    freeze_final_turns(item, invalid)
        future = deepcopy(item)
        future["haystack_dates"][1] = "2024/03/21 (Thu) 00:02"
        with self.assertRaisesRegex(ValueError, "absent from the visible original turns"):
            freeze_final_turns(future, archived)
        snapshot, _ = freeze_final_turns(item, archived)
        snapshot["candidates"].reverse()
        with self.assertRaisesRegex(ValueError, "Fixed evidence block changed"):
            fixed_evidence(snapshot)

    def test_cli_filters_by_archived_mode_operation_or_ids(self):
        arithmetic = question("add", "multi-session", "arithmetic")
        temporal = question("interval", "temporal-reasoning", "temporal")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            dataset, archive, cognitive, ids = [root / name for name in (
                "dataset.json", "archive.jsonl", "cognitive.jsonl", "ids.json",
            )]
            dataset.write_text(json.dumps([arithmetic[0], temporal[0]]), encoding="utf-8")
            write_jsonl(archive, [temporal[1], arithmetic[1]])
            write_jsonl(cognitive, [{
                "question_id": "interval", "question": temporal[0]["question"],
                "question_type": temporal[0]["question_type"], "primary": "event",
                "operations": ["time_interval"], "is_abstention": False, "needs_review": False,
            }])
            ids.write_text('["interval", "add"]', encoding="utf-8")
            for name, options, expected in (
                ("arithmetic", ["--answer-mode", "arithmetic"], ["add"]),
                ("temporal", ["--question-type", "temporal-reasoning", "--operation", "time_interval",
                              "--cognitive-labels", str(cognitive)], ["interval"]),
                ("ids", ["--question-ids", str(ids)], ["add", "interval"]),
            ):
                with self.subTest(name=name):
                    output = root / name
                    main(["--dataset", str(dataset), "--archive", str(archive), "--output", str(output), *options])
                    for filename in ("inputs.jsonl", "labels.jsonl"):
                        self.assertEqual([row["question_id"] for row in read_jsonl(output / filename)], expected)
                    manifest = json.loads((output / "manifest.json").read_bytes())
                    self.assertEqual(manifest["question_ids"], expected)
                    self.assertEqual(manifest["inputs_sha256"], sha256((output / "inputs.jsonl").read_bytes()).hexdigest())
