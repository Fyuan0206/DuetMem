from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .audit import collect_audit, export_audit, numeric_equivalent
from .protocol import read_jsonl, write_jsonl


QUESTION = "For my daily commute, how much more expensive was the taxi ride compared to the train fare?"
PREDICTION = "The taxi ride was $6.00 more expensive than the train fare."


class NumericAuditTests(unittest.TestCase):
    def test_exact_numbers_preserve_units(self):
        self.assertTrue(numeric_equivalent("How many fish are there?", 17, "17."))
        self.assertTrue(numeric_equivalent("How much was the total?", "$1,300", "**$1300.00**"))
        self.assertIsNone(numeric_equivalent("How much was the total?", "$1,300", "€1300.00"))
        self.assertIsNone(numeric_equivalent("How many fish are there?", 17, "17 fish or 16"))

    def test_price_difference_keeps_direction_and_scope(self):
        self.assertTrue(numeric_equivalent(QUESTION, "$6", PREDICTION))
        self.assertTrue(numeric_equivalent(QUESTION, "$6", PREDICTION.replace("$6.00", "**$6**")))
        for prediction in (
            "The train fare was $6 more expensive than the taxi ride.",
            "The taxi ride was $6 less expensive than the train fare.",
            "The taxi ride was $6 more expensive than the bus fare.",
            "The taxi ride was €6 more expensive than the train fare.",
            PREDICTION + " It was actually $5.",
        ):
            with self.subTest(prediction=prediction):
                self.assertIsNone(numeric_equivalent(QUESTION, "$6", prediction))


class BlindAuditTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.original = root / "original.jsonl"
        self.other = root / "other.jsonl"
        self.labels = root / "labels.jsonl"
        self.packets = root / "audit-packets"
        self.reviews = root / "reviews.jsonl"
        self.report = root / "audit-report.jsonl"
        self.price = {
            "question_id": "price", "question_type": "multi-session", "question": QUESTION,
            "reference": "$6", "prediction": PREDICTION, "correct": 0, "arm": "method-a",
            "judge_response": "private preliminary reason",
        }
        self.preference = {
            "question_id": "room", "question_type": "single-session-preference",
            "question": "Could it be my living room?", "reference": "Consider cat Luna and the recent clean.",
            "prediction": "Your shedding cat could contribute.", "correct": 0, "arm": "method-a",
        }

    def test_packets_are_blind_and_review_preserves_original_scores(self):
        write_jsonl(self.original, [self.price, self.preference])
        alternative = {**self.preference, "arm": "method-b", "correct": 1,
                       "prediction": "In your living room, shedding is worth checking."}
        write_jsonl(self.other, [alternative])
        before = self.original.read_bytes()
        export_audit([self.original, self.other], self.packets)
        packets = read_jsonl(self.packets / "review-packets.jsonl")

        self.assertEqual(len(packets), 3)
        self.assertEqual(len({row["audit_id"] for row in packets}), 3)
        for packet in packets:
            self.assertEqual(set(packet), {
                "audit_id", "question", "question_type", "reference", "prediction", "guideline",
            })

        price = next(row for row in packets if row["question"] == QUESTION)
        write_jsonl(self.reviews, [{"audit_id": price["audit_id"], "correct": 1,
                                   "reason": "Same monetary difference and direction.", "quote": "$6.00"}])
        collect_audit(self.packets, self.reviews, self.report)
        rows = read_jsonl(self.report)
        self.assertEqual(len(rows), 3)
        reviewed = next(row for row in rows if row["question_id"] == "price")
        self.assertTrue(reviewed["numeric_equivalent"])
        self.assertEqual(reviewed["original_correct"], 0)
        self.assertEqual(reviewed["review_correct"], 1)
        self.assertIsNone(next(row for row in rows if row["question_id"] == "room")["review_correct"])
        self.assertEqual(self.original.read_bytes(), before)
        with self.assertRaises(FileExistsError):
            collect_audit(self.packets, self.reviews, self.original)

    def test_fabricated_quote_rejected_without_writing_report(self):
        write_jsonl(self.original, [self.preference])
        export_audit([self.original], self.packets)
        record, = read_jsonl(self.packets / "review-packets.jsonl")
        self.assertIn("only some rubric details", record["guideline"])
        write_jsonl(self.reviews, [{"audit_id": record["audit_id"], "correct": 1,
                                   "reason": "Mentions Luna", "quote": "Luna"}])
        with self.assertRaisesRegex(ValueError, "absent from the answer"):
            collect_audit(self.packets, self.reviews, self.report)
        self.assertFalse(self.report.exists())

    def test_replay_reference_can_come_from_labels(self):
        row = {key: value for key, value in self.price.items() if key != "reference"}
        write_jsonl(self.original, [row])
        write_jsonl(self.labels, [{"question_id": "price", "question_type": "multi-session", "reference": "$6"}])
        export_audit([self.original], self.packets, labels_path=self.labels, question_ids=["price"])
        record, = read_jsonl(self.packets / "review-packets.jsonl")
        self.assertEqual(record["reference"], "$6")
