import json
import unittest
from dataclasses import replace
from datetime import UTC, datetime, timedelta

from duetmem.memory.integration import integration_binding_messages, integration_spec, evaluate_integration
from duetmem.memory.models import Evidence
from duetmem.memory.query import plan_query


ASKED_AT = datetime(2023, 5, 30, tzinfo=UTC)


def source(identifier, text, role="user"):
    return Evidence(identifier, identifier, "0", role, text, ASKED_AT)


def plan(question):
    query = plan_query(question, asked_at=ASKED_AT)
    return integration_spec(question, intent=query.intent, subqueries=query.subqueries, asked_at=ASKED_AT)


def choices(spec, question, turns):
    messages = integration_binding_messages(spec, question, turns, asked_at=ASKED_AT.isoformat())
    return json.loads(messages[1]["content"])["mentions"]


class IntegrationTests(unittest.TestCase):
    def test_sum_durations_from_original_named_slots(self):
        question = "How long did I take to finish 'The Long Journey' and 'The Fair' combined?"
        turns = [
            source("fair", 'I finished "The Fair" yesterday, which took me three weeks to finish.'),
            source("journey", 'I just finished "The Long Journey", which took me two and a half weeks to finish.'),
            source("comment", 'The Long Journey took me four weeks to read.', role="assistant"),
        ]
        spec = plan(question)
        self.assertEqual(spec.items, ("The Long Journey", "The Fair"))
        mentions = choices(spec, question, turns)
        self.assertEqual([m["source_id"] for m in mentions], ["fair", "journey"])
        self.assertEqual(mentions[0]["text"], turns[0].text[mentions[0]["start"]:mentions[0]["end"]])
        rows = [{"mention_id": "m1", "slot": 1}, {"mention_id": "m2", "slot": 0}]
        result = evaluate_integration(spec, question, turns, {"bindings": [*rows, rows[0]]})
        self.assertEqual((result.status, result.value, result.unit), ("complete", "5.5", "week"))
        self.assertEqual(result.evidence_ids, ("journey", "fair"))
        self.assertIn("5.5 weeks combined", result.answer)

        result = evaluate_integration(spec, question, turns, {"bindings": [
            {"mention_id": "m1", "slot": 0}, rows[0], {"mention_id": "m3", "slot": 0},
        ]})
        self.assertEqual((result.status, result.value), ("partial", "3"))
        self.assertIn("wrong_slot", result.gaps)
        self.assertIn("missing_duration:0", result.gaps)

    def test_duration_rejects_unlinked_approximate_and_conflicting_values(self):
        question = "How long did it take me to read 'First Book' and 'Second Book' in total?"
        turns = [
            source("wrong_relation", "First Book took me by surprise and I read something else two weeks later."),
            source("approx", "It took me around two weeks to read First Book."),
            source("range", "It took me 2-3 weeks to read First Book."),
            source("first", "It took me two weeks to read First Book."),
            source("conflict", "It took me three weeks to read First Book."),
            source("second", "I read Second Book in a week."),
        ]
        spec = plan(question)
        mentions = choices(spec, question, turns)
        self.assertEqual([m["source_id"] for m in mentions], ["first", "conflict", "second"])
        result = evaluate_integration(spec, question, turns, {"bindings": [
            {"mention_id": "m1", "slot": 0}, {"mention_id": "m2", "slot": 0}, {"mention_id": "m3", "slot": 1},
        ]})
        self.assertEqual((result.status, result.value), ("partial", "1"))
        self.assertIn("conflicting_duration:0", result.gaps)
        self.assertIn("1 week for Second Book", result.answer)

    def test_count_pending_clothing_deduplicates_and_excludes_done_items(self):
        question = "How many pieces of clothing do I still need to collect or return from the store?"
        turns = [
            source("blazer", "After lunch, I'll take a break and pick up my navy blue blazer."),
            source("old", "I need to return some boots to the store."),
            source("new", "I exchanged a pair of boots and I still need to pick up the new pair."),
            source("retelling", "I still need to return the boots."),
            source("done", "I picked up the shirt yesterday."),
            source("negated", "I don't need to return the jacket."),
            source("unrelated", "I need to return a book."),
            source("multiple", "I need to return three hats."),
        ]
        spec = plan(question)
        names = {"blazer": "navy blue blazer", "old": "boots", "new": "the new pair", "retelling": "the boots",
                 "done": "shirt", "negated": "jacket", "unrelated": "book", "multiple": "hats"}
        mentions = choices(spec, question, turns)
        self.assertTrue({"done", "negated"}.isdisjoint(m["source_id"] for m in mentions))
        result = evaluate_integration(spec, question, turns, {"bindings": [
            {"mention_id": m["id"], "item": names[m["source_id"]]} for m in mentions
        ]})
        self.assertEqual((result.status, result.value), ("partial", "3"))
        self.assertEqual(result.evidence_ids, ("blazer", "old", "new"))
        self.assertIn("open_count_scope", result.gaps)
        self.assertIn("3 distinct items", result.answer)

    def test_count_family_antiques_uses_item_to_relative_relationship(self):
        question = "How many antiques did I receive or inherit from my relatives?"
        turns = [
            source("legacy", "Could you help me catalog my aunt's vintage silver pendant? I inherited it last "
                             "month with other heirlooms, including an antique clock from my uncle and a set of "
                             "painted bowls from my dad."),
            source("owned", "I have an antique tea set from my cousin and a vintage typewriter that belonged to my dad."),
            source("mall", "I bought an antique chair from a store and an antique vase from my aunt."),
        ]
        spec = plan(question)
        mentions = choices(spec, question, turns)
        by_id = {m["source_id"]: m["id"] for m in mentions if m["source_id"] != "legacy"}
        legacy = next(m["id"] for m in mentions if "silver pendant" in m["text"])
        result = evaluate_integration(spec, question, turns, {"bindings": [
            {"mention_id": legacy, "item": item} for item in
            ("vintage silver pendant", "antique clock", "set of painted bowls")
        ] + [
            {"mention_id": by_id["owned"], "item": "antique tea set"},
            {"mention_id": by_id["owned"], "item": "vintage typewriter"},
            {"mention_id": by_id["mall"], "item": "antique chair"},
        ]})
        self.assertEqual((result.status, result.value), ("partial", "5"))
        self.assertEqual(result.evidence_ids, ("legacy", "owned"))
        self.assertIn("unverified_item", result.gaps)

    def test_open_count_without_grounded_items_cannot_claim_zero(self):
        question = "How many heirlooms did I inherit from my family?"
        result = evaluate_integration(plan(question), question, [], {"bindings": []})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("insufficient", None, ()))

    def test_paraphrase_joint_actions_aliases_and_later_completion(self):
        question = "How many distinct things do I still have to collect and return?"
        turns = [
            source("pending", "I have to collect my navy coat and return my lawnmower."),
            replace(source("completion", "I just collected the navy coat."),
                    recorded_at=ASKED_AT + timedelta(days=1)),
            replace(source("retrospective", "Last month I returned the lawnmower."),
                    recorded_at=ASKED_AT + timedelta(days=1)),
        ]
        spec = plan(question)
        first, second = choices(spec, question, turns)
        result = evaluate_integration(spec, question, turns, {"bindings": [
            {"mention_id": first["id"], "item": "navy coat"},
            {"mention_id": second["id"], "item": "my lawnmower"},
            {"mention_id": second["id"], "item": "lawnmower"},
        ]})
        self.assertEqual((result.status, result.value), ("partial", "1"))
        self.assertIn("item_already_completed", result.gaps)
        self.assertEqual([operand.item for operand in result.operands], ["my lawnmower"])

    def test_dense_history_preserves_slots_under_candidate_bound(self):
        question = "How long did I take to finish 'The First Story' and 'The Second Story' combined?"
        turns = [source(str(index), "The First Story took me a week.") for index in range(100)]
        turns.append(source("second", "I read The Second Story in two weeks."))
        mentions = choices(plan(question), question, turns)
        self.assertLessEqual(len(mentions), 48)
        self.assertIn("second", {m["source_id"] for m in mentions})

    def test_unsupported_question_shapes_keep_existing_routes(self):
        for question in (
            "How many kittens were adopted by neighbors and relatives in the last few months?",
            "How long did I take to finish the first book?",
            "How many fish are swimming across both of my aquariums in total?",
        ):
            self.assertIsNone(plan(question))
