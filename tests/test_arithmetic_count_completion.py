import unittest
from datetime import UTC, datetime

from duetmem.memory.arithmetic import arithmetic_spec, evaluate_arithmetic
from duetmem.memory.models import Evidence


class CountCompletionTests(unittest.TestCase):
    def check_unresolved_count(self, question, turns, entries, reason):
        evidence = tuple(
            Evidence(f"turn-{index}", session, str(index), "user", text, datetime(2023, 5, index + 1, tzinfo=UTC))
            for index, (session, text) in enumerate(turns)
        )
        operands = [
            {"source_id": evidence[index].id, "quote": evidence[index].text, "item": item, "amount": amount}
            for index, item, amount in entries
        ]
        plan = arithmetic_spec(question, intent="aggregate", extended=True)
        result = evaluate_arithmetic(plan, question, evidence, {"operands": operands})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("insufficient", None, ()))
        self.assertTrue(any(reason in gap for gap in result.gaps), result.gaps)

    def test_two_cumulative_counts_cannot_be_certified_as_additive(self):
        self.check_unresolved_count(
            "How many MCU films have I watched?",
            [("s1", "I have watched 4 MCU films."), ("s2", "I have watched 5 MCU films.")],
            [(0, "MCU films", "4"), (1, "MCU films", "5")],
            "overlapping snapshots",
        )

    def test_inventory_total_cannot_be_added_to_the_inventory_details(self):
        self.check_unresolved_count(
            "How many guitars do I own?",
            [("s1", "I own four guitars."), ("s1", "Among my guitars are my acoustic guitar and my electric guitar.")],
            [(0, "guitars", "four"), (1, "acoustic guitar", None), (1, "electric guitar", None)],
            "overlap the detailed entries",
        )

    def test_rejected_newer_operands_cannot_certify_a_stale_count(self):
        self.check_unresolved_count(
            "How many species have I seen?",
            [("s1", "I have seen 27 species so far."), ("s2", "This brings my total species count to 32.")],
            [(0, "species", "27"), (1, "species", "32")],
            "Rejected unsupported operand",
        )

    def test_conflict_cannot_certify_an_earlier_count(self):
        self.check_unresolved_count(
            "How many stars do I need?",
            [("s1", "I need 125 stars."), ("s2", "I need 120 stars."), ("s2", "I need 100 stars.")],
            [(0, "stars", "125"), (1, "stars", "120"), (2, "stars", "100")],
            "Conflicting values",
        )
