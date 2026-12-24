import json
import math
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from duetmem import Evidence
from tools.run_locomo import load, score, source_calendar


class LoCoMoTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sample.json"
        self.sample = {
            "sample_id": "demo",
            "conversation": {
                "session_1_date_time": "1:30 pm on 6 May, 2024",
                "session_1": [{"dia_id": "D1:1", "speaker": "Pat", "text": "I finished two."}],
                "session_2_date_time": "9:15 am on 5 May, 2024",
                "session_2": [{"dia_id": "D2:1", "speaker": "Alex", "text": "Look!",
                               "blip_caption": "red kites"}],
                "session_3_date_time": "9:15 am on 7 May, 2024",
            },
            "qa": [
                {"category": 5, "question": "Out of scope"},
                {"category": 1, "question": "How many?", "answer": 2, "evidence": ["D1:1"]},
            ],
        }

    def read(self, *samples):
        self.path.write_text(json.dumps(samples), encoding="utf-8")
        return list(load(self.path))

    def test_shared_bank_orders_turns_and_retains_original_qa_indices(self):
        (sample_id, sessions, questions), = self.read(self.sample)
        self.assertEqual(sample_id, "demo")
        self.assertEqual(sessions, [
            [Evidence("D2:1", "2", "0", "user", "Alex: Look! (image description: red kites)",
                      datetime(2024, 5, 5, 9, 15, tzinfo=UTC))],
            [Evidence("D1:1", "1", "0", "user", "Pat: I finished two.",
                      datetime(2024, 5, 6, 13, 30, tzinfo=UTC))],
        ])
        self.assertEqual(questions, [{
            "question_id": "demo_qa_0001", "question_type": 1, "question": "How many?",
            "answer": "2", "question_date": "2024/05/06 (Mon) 13:30",
            "haystack_session_ids": [], "haystack_sessions": [],
        }])

    def test_duplicate_ids_rejected(self):
        with self.assertRaisesRegex(ValueError, "sample ID"):
            self.read(self.sample, self.sample)
        self.sample["conversation"]["session_2"][0]["dia_id"] = "D1:1"
        with self.assertRaisesRegex(ValueError, "dialogue ID"):
            self.read(self.sample)

    def test_invalid_category_is_not_silently_excluded(self):
        self.sample["qa"][1]["category"] = "1"
        with self.assertRaisesRegex(ValueError, "category"):
            self.read(self.sample)

    def test_calendar_converts_metadata_only(self):
        local = "2024-05-06T01:00+08:00"
        utc = "2024-05-05T17:00+00:00"
        lines = [
            f"- [D1:1] session 1 turn 0, {local} (about {local}), user: read this",
            f"- [session/e2] noted {local} Pat: kites",
            f"- Selected version: Pat | hobby (fact): kites (since {local} until {local}; sources: D1:1)",
        ]
        context = "\n".join(lines)
        self.assertEqual(source_calendar(context + "\n" + local), context.replace(local, utc) + "\n" + local)

    def test_lexical_metrics_clip_repeated_tokens_and_apply_brevity(self):
        self.assertEqual(score("The kite—KITE!", "a kite"), {"em": 0.0, "f1": 2 / 3, "bleu1": 0.5})
        self.assertEqual(score("red", "red kite"), {"em": 0.0, "f1": 2 / 3, "bleu1": math.exp(-1)})
        self.assertEqual(score("the", "?!"), {"em": 1.0, "f1": 1.0, "bleu1": 0.0})
        self.assertEqual(score("", "kite"), {"em": 0.0, "f1": 0.0, "bleu1": 0.0})
