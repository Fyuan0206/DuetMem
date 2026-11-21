import unittest
from contextlib import nullcontext
from datetime import UTC, datetime, timedelta

from duetmem import DuetMem, Evidence, FactWrite, render
from duetmem.memory.assemble import assemble


ASKED_AT = datetime(2024, 3, 20, tzinfo=UTC)
KNOWN_AT = ASKED_AT - timedelta(days=1)


class Store:
    def __init__(self, hits, neighbors=(), *, firsthand=None):
        self.hits = hits
        self.firsthand = firsthand or {}
        self.neighbors = neighbors
        self.neighbor_query = None

    def read_snapshot(self):
        return nullcontext(self)

    def search_events(self, *args, **kwargs):
        return ()

    def search_evidence(self, bank_id, query, embedding, limit, *, as_of, roles=None):
        if roles is not None:
            return tuple(item for item in self.firsthand.get(query, ()) if item.role in roles)[:limit]
        return self.hits.get(query, ())[:limit]

    def nearby_user_evidence(self, bank_id, seed_ids, *, as_of):
        self.neighbor_query = (bank_id, seed_ids, as_of)
        return self.neighbors

    def fact_versions(self, bank_id):
        return ()

    def get_evidence(self, bank_id, ids):
        return ()


class RetrievalV02Tests(unittest.TestCase):
    def test_named_amounts_each_get_a_slot_in_native_recall(self):
        question = "What is the total amount I spent on the handbag and skincare?"
        handbag = Evidence("bag", "purchase:1", "0", "user", "I paid $800 for the handbag.", KNOWN_AT)
        skincare = Evidence("skin", "purchase:2", "0", "user", "I paid $500 for the skincare.", KNOWN_AT)
        distraction = Evidence("noise", "purchase:3", "0", "user", "I shopped for both.", KNOWN_AT)
        memory = DuetMem(Store({"the handbag": (handbag,), "skincare": (skincare,), question: (distraction,)}))
        trace = {}
        recall = memory.recall("bank", question, as_of=ASKED_AT, evidence_limit=2, trace=trace)
        self.assertEqual(recall.raw_evidence, (handbag, skincare))
        self.assertEqual(
            [item["included_ids"] for item in trace["anchors"]],
            [(handbag.id,), (skincare.id,)],
        )

    def test_named_amounts_prefer_firsthand_even_when_long_assistant_turn_ranks_first(self):
        question = "What is the total amount I spent on the handbag and skincare?"
        handbag = Evidence("bag", "a", "0", "user", "I paid $800 for the handbag.", KNOWN_AT)
        skincare = Evidence("skin", "b", "0", "user", "I paid $500 for the skincare.", KNOWN_AT)
        guide = Evidence("guide", "a", "1", "assistant", "Here are handbag and skincare tips. " * 250, KNOWN_AT)
        store = Store(
            {"the handbag": (guide,), "skincare": (guide,), question: (guide,)},
            firsthand={"handbag": (handbag,), "skincare": (skincare,)},
        )
        memory = DuetMem(store)
        budget = memory.count_tokens(render(assemble((), (handbag, skincare))))
        trace = {}
        result = memory.recall("bank", question, as_of=ASKED_AT, evidence_limit=2, token_budget=budget, trace=trace)
        self.assertEqual(result.raw_evidence, (handbag, skincare))
        self.assertEqual([row["merged_ids"] for row in trace["anchors"]], [("bag",), ("skin",)])
        self.assertEqual([row["query"] for row in trace["retrieval"] if row["route"] == "firsthand"], [
            "handbag", "skincare",
        ])

    def test_personal_request_prefers_firsthand_without_changing_generic_fallback(self):
        question = "Can you recommend some ideas for my high school reunion?"
        firsthand = Evidence("debate", "a", "0", "user", "I liked the high school debate team.", KNOWN_AT)
        guide = Evidence("guide", "a", "1", "assistant", "Many reunion planning ideas. " * 250, KNOWN_AT)
        store = Store(
            {question: (guide,)}, firsthand={"high school reunion": (firsthand,)},
        )
        memory = DuetMem(store)
        budget = memory.count_tokens(render(assemble((), (firsthand,))))
        result = memory.recall("bank", question, as_of=ASKED_AT, evidence_limit=2, token_budget=budget)
        self.assertEqual(result.raw_evidence, (firsthand,))
        unbounded = memory.recall("bank", question, as_of=ASKED_AT, evidence_limit=2)
        self.assertEqual(unbounded.raw_evidence, (firsthand, guide))

    def test_frozen_groups_survive_tight_budget_and_apply_cutoff(self):
        question = "What is the total amount I spent on the tickets and the hotel?"
        noise = Evidence("background", "a", "0", "user", "An unrelated long entry. " * 9, KNOWN_AT)
        tickets = Evidence("tickets", "a", "2", "user", "The tickets cost $90.", KNOWN_AT)
        hotel = Evidence("hotel", "b", "0", "user", "The hotel cost $120.", KNOWN_AT)
        future = Evidence("later", "b", "2", "user", "Later I refunded the hotel.", ASKED_AT + timedelta(days=1))
        memory = DuetMem(None)
        budget = memory.count_tokens(render(assemble((), (tickets, hotel))))
        result = memory.recall_from_candidates(
            "bank", question, (noise, tickets, hotel, future), as_of=ASKED_AT,
            knowledge_cutoff=ASKED_AT, token_budget=budget,
            anchor_groups=((tickets.id,), (future.id, hotel.id)),
        )
        self.assertEqual(result.raw_evidence, (tickets, hotel))
        with self.assertRaisesRegex(ValueError, "IDs from the candidate pool"):
            memory.recall_from_candidates(
                "bank", question, (noise, tickets, hotel), as_of=ASKED_AT,
                anchor_groups=((tickets.id,), ("outside",)),
            )

    def test_personalization_can_recall_nonmatching_nearby_user_context(self):
        question = "Can you recommend interesting cultural events around me this weekend?"
        seed = Evidence("event", "language", "2", "user", "I volunteered at a cultural festival for language exchange.", KNOWN_AT)
        language = Evidence("goal", "language", "4", "user", "I want more conversation practice in both French and Spanish languages.", KNOWN_AT)
        unrelated = Evidence("unrelated", "language", "1", "user", "My new baking pan is lightweight.", KNOWN_AT)
        assistant = Evidence("assistant", "language", "3", "assistant", "You're looking for language practice.", KNOWN_AT)
        other_session = Evidence("other", "travel", "3", "user", "I value language practice.", KNOWN_AT)
        store = Store({question: (seed,)}, (unrelated, assistant, other_session, language))
        trace = {}
        result = DuetMem(store).recall("bank", question, as_of=ASKED_AT, evidence_limit=2, trace=trace)
        self.assertEqual(result.raw_evidence, (seed, language))
        self.assertEqual(store.neighbor_query, ("bank", [seed.id], ASKED_AT))
        self.assertEqual(trace["retrieval"][-1]["route"], "personal_context")
        self.assertEqual(trace["retrieval"][-1]["selected"], (language.id,))
        preference = FactWrite("user", "preferred languages", "French and Spanish", KNOWN_AT, (language.id,), kind="preference")
        replayed = DuetMem(None).recall_from_candidates(
            "bank", question, result.raw_evidence, (preference,), as_of=ASKED_AT,
        )
        self.assertEqual(replayed.bundles[0].current.evidence_ids, (language.id,))


if __name__ == "__main__":
    unittest.main()
