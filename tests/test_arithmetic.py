import unittest
from dataclasses import replace
from datetime import UTC, datetime

from duetmem.memory.arithmetic import (
    arithmetic_messages, arithmetic_spec, evaluate_arithmetic, rank_operand_sources,
)
from duetmem.memory.models import Evidence


WHEN = datetime(2023, 5, 29, tzinfo=UTC)


def source(identifier, text, role="user"):
    return Evidence(identifier, identifier, "0", role, text, WHEN)


def operand(source_id, quote, item, amount, *, slot=None, group=None):
    return dict(source_id=source_id, quote=quote, item=item, amount=amount, slot=slot, group=group)


class ArithmeticTests(unittest.TestCase):
    def test_rank_prefers_the_amount_with_the_matching_item_in_its_clause(self):
        question = "How much more expensive was the taxi ride than the train fare?"
        plan = arithmetic_spec(
            question, intent="quantity_compare", subqueries=("the taxi ride", "the train fare"),
        )
        taxi = source("taxi", "I missed my train by five minutes and had to take a taxi, which cost me $12.")
        train = source("train", "My daily train fare is actually $6.")
        talk = source("talk", "I have been thinking about train fare and other train fare options.")
        self.assertEqual(rank_operand_sources(plan, "the train fare", (talk, taxi, train)), (train, taxi, talk))

    def test_two_purchases_need_both_amounts_to_be_a_total(self):
        question = "What is the total amount I spent on the designer handbag and high-end skincare products?"
        plan = arithmetic_spec(question, intent="aggregate")
        purse_quote = "a Coach handbag, which costed $800"
        skin_quote = "I've recently invested $500 in some high-end products"
        purse = source("purse", "By the way, I recently treated myself to " + purse_quote + ".")
        skin = source("skin", "I'm looking for advice on skincare routines. " + skin_quote + ".")
        purse_op = operand("purse", purse_quote, "Coach handbag", "$800", slot=0)
        skin_op = operand("skin", skin_quote, "high-end products", "$500", slot=1)
        result = evaluate_arithmetic(plan, question, [purse, skin], {"operands": [purse_op, skin_op, purse_op]})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("complete", "1300", ("purse", "skin")))
        self.assertIn("$1300", result.answer)

        result = evaluate_arithmetic(plan, question, [purse], {"operands": [purse_op, skin_op]})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("partial", "800", ("purse",)))
        self.assertIn("subtotal", result.answer)
        self.assertIn("No verified value for high-end skincare", result.answer)

        fake_value = dict(skin_op, amount="$50")
        result = evaluate_arithmetic(plan, question, [purse, skin], {"operands": [purse_op, fake_value]})
        self.assertEqual((result.status, result.value), ("partial", "800"))

        conflict = source("other", "A Coach handbag cost $900.")
        conflicting_op = operand("other", conflict.text, "Coach handbag", "$900", slot=0)
        result = evaluate_arithmetic(
            plan, question, [purse, skin, conflict], {"operands": [purse_op, skin_op, conflicting_op]},
        )
        self.assertEqual((result.status, result.value), ("partial", "500"))
        self.assertTrue(any("Conflicting" in gap for gap in result.gaps))

    def test_inventory_sum_checks_both_groups_and_all_list_members(self):
        question = "How many fish are there in total in both of my aquariums?"
        plan = arithmetic_spec(question, intent="aggregate")
        large = source(
            "large",
            "The 20-gallon tank currently has 10 neon tetras, 5 golden honey gouramis, and a small pleco catfish.",
        )
        small = source("small", "I upgraded my 10-gallon tank, which has my betta fish, Bubbles.")
        turns = [large, small]
        rows = [
            operand("large", "10 neon tetras", "neon tetras", "10", group="20-gallon tank"),
            operand("large", "5 golden honey gouramis", "golden honey gouramis", "5", group="20-gallon tank"),
            operand("large", "a small pleco catfish", "small pleco catfish", None, group="20-gallon tank"),
            operand("small", "my betta fish, Bubbles", "betta fish, Bubbles", None, group="10-gallon tank"),
        ]
        result = evaluate_arithmetic(plan, question, turns, {"operands": rows})
        self.assertEqual((result.status, result.value), ("complete", "17"))
        incomplete = evaluate_arithmetic(plan, question, turns, {"operands": rows[1:]})
        self.assertEqual((incomplete.status, incomplete.value), ("partial", "7"))
        incomplete = evaluate_arithmetic(plan, question, [large], {"operands": rows})
        self.assertEqual((incomplete.status, incomplete.value), ("partial", "16"))

    def test_count_excludes_thesis_and_qualifies_open_scope(self):
        question = "How many projects have I been working on simultaneously, excluding my thesis?"
        plan = arithmetic_spec(question, intent="aggregate")
        thesis = source("thesis", "I am working on a thesis project.")
        mining = source("mining", "My Data Mining course has a group project that's keeping me pretty busy.")
        database = source(
            "database", "I've also been working on a group project for my Database Systems course, "
            "so I'm juggling multiple projects at the moment.",
        )
        rows = [
            operand("thesis", thesis.text, "thesis project", None),
            operand("mining", mining.text, "Data Mining", None),
            operand("database", database.text, "Database Systems", None),
        ]
        result = evaluate_arithmetic(plan, question, [thesis, mining, database], {"operands": rows})
        self.assertEqual((result.status, result.value), ("partial", "2"))
        self.assertEqual(result.evidence_ids, ("mining", "database"))
        self.assertIn("complete count is not established", result.answer)
        self.assertNotIn("thesis project", result.answer)

    def test_fare_difference_is_ordered_and_requires_both_sides(self):
        question = "For my daily commute, how much more expensive was the taxi ride compared to the train fare?"
        plan = arithmetic_spec(question, intent="quantity_compare", subqueries=("the taxi ride", "the train fare"))
        taxi = source("taxi", "I had to take a taxi, which cost me $12.")
        train = source("train", "My daily train fare is actually $6.")
        taxi_op = operand("taxi", taxi.text, "taxi", "$12", slot=0)
        train_op = operand("train", train.text, "train fare", "$6", slot=1)
        result = evaluate_arithmetic(plan, question, [taxi, train], {"operands": [train_op, taxi_op]})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("complete", "6", ("taxi", "train")))
        self.assertIn("$6 more than the train fare", result.answer)

        question = "How much will I save by taking the bus from the airport to my hotel instead of a taxi?"
        plan = arithmetic_spec(question, intent="quantity_compare")
        from_airport = source("taxi", "A taxi would cost around $60 from the airport.")
        missing = evaluate_arithmetic(plan, question, [from_airport], {"operands": [
            operand("taxi", from_airport.text, "taxi", "$60", slot=1),
        ]})
        self.assertEqual((missing.status, missing.value), ("insufficient", None))
        self.assertIn("bus", missing.answer)

    def test_price_mention_cannot_be_reassigned_across_a_conjunction(self):
        question = "What is the total amount I spent on camera and handbag?"
        plan = arithmetic_spec(question, intent="aggregate")
        quote = "I bought a $500 camera and a handbag"
        store = source("store", quote + ".")
        rows = [
            operand("store", quote, "camera", "$500", slot=0),
            operand("store", quote, "handbag", "$500", slot=1),
        ]
        result = evaluate_arithmetic(plan, question, [store], {"operands": rows})
        self.assertNotEqual(result.status, "complete")
        self.assertIn("No verified value for handbag", result.answer)

        repudiated = source("repudiated", "I never spent $500 on a handbag.")
        result = evaluate_arithmetic(plan, question, [repudiated], {"operands": [
            operand("repudiated", "spent $500 on a handbag", "handbag", "$500", slot=1),
        ]})
        self.assertEqual((result.status, result.value), ("insufficient", None))

    def test_numeric_claims_need_firsthand_evidence_and_literal_support(self):
        question = "What is the total amount I spent on coffee and tea?"
        plan = arithmetic_spec(question, intent="aggregate")
        coffee = source("coffee", "Coffee cost $10.")
        first = operand("coffee", coffee.text, "Coffee", "$10", slot=0)
        wrong_slot = dict(first, slot=1)
        wrong_amount = dict(first, amount="$1")
        turn_keys = [first, wrong_slot, wrong_amount]
        from_assistant = evaluate_arithmetic(
            plan, question, [replace(coffee, role="assistant")], {"operands": turn_keys},
        )
        self.assertEqual((from_assistant.status, from_assistant.value), ("insufficient", None))
        partial = evaluate_arithmetic(plan, question, [coffee], {"operands": turn_keys})
        self.assertEqual((partial.status, partial.value), ("partial", "10"))
        with self.assertRaises(ValueError):
            evaluate_arithmetic(plan, question, [coffee], {"operands": [dict(first, amount=10)]})

    def test_does_not_route_temporal_quantities_and_arbitrary_calculations(self):
        self.assertIsNone(arithmetic_spec("How many days since the reunion?", intent="temporal_relation"))
        self.assertIsNone(arithmetic_spec("What percent more did I pay for coffee than tea?", intent="quantity_compare"))
        self.assertIsNone(arithmetic_spec("What is the total number of meetings?", intent="aggregate"))
        self.assertIsNone(arithmetic_spec("What is the total I spent on coffee and tea in January?", intent="aggregate"))
        question = "What is the total amount I spent on coffee and tea?"
        plan = arithmetic_spec(question, intent="aggregate")
        messages = arithmetic_messages(plan, question, "[source-id] A traceable turn.", asked_at="2023-05-29")
        self.assertIn('"required_items": ["coffee", "tea"]', messages[1]["content"])
        self.assertIn("[source-id]", messages[1]["content"])
