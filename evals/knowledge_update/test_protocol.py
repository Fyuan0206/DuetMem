import json
import unittest

from .fixtures import smoke
from .protocol import ARCHIVE, DATASET, freeze_question, load_archive, metrics, sufficient
from .runner import load_judge, parse_answer, prepare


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

    @unittest.skipUnless(DATASET.exists() and ARCHIVE.exists(), "Optional local benchmark files are absent")
    def test_actual_archive_has_78_and_valid_ranges(self):
        self.assertEqual(len(load_archive()), 78)

    def test_no_accuracy_without_model_predictions(self):
        snapshot, labels = freeze_question(*example())
        row = {"arm": "raw", "question_id": "test", "included_evidence_ids": []}
        result = metrics([row], [labels])["arms"]["raw"]
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["graded"], 0)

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


if __name__ == "__main__":
    unittest.main()
