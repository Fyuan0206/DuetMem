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
        self.search_calls = []

    def read_snapshot(self):
        return nullcontext(self)

    def search_events(self, *args, **kwargs):
        return ()

    def search_evidence(self, bank_id, query, embedding, limit, *, as_of, roles=None):
        self.search_calls.append((bank_id, query, embedding, limit, as_of))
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
    def test_episodic_supplement_excludes_seen_and_future_turns_and_caps_results(self):
        query = "when I bought the bicycle"
        seen = Evidence("seen", "trip", "0", "user", "I had been looking for a bicycle.", KNOWN_AT)
        future = Evidence("future", "trip", "2", "user", "I sold it.", ASKED_AT + timedelta(seconds=1))
        useful = Evidence("useful", "trip", "1", "user", "I bought the bicycle on Monday.", ASKED_AT)
        other = tuple(Evidence(f"e{i}", "shop", str(i), "assistant", f"Bicycle detail {i}.", KNOWN_AT)
                      for i in range(5))
        store = Store({query: (seen, future, other[0], useful, useful, *other[1:])})
        memory = DuetMem(store, embed=lambda _query: (1.0,))
        added = memory.recall_episodic_evidence("bank", query, asked_at=ASKED_AT, exclude_ids={seen.id})
        self.assertEqual(store.search_calls, [("bank", query, (1.0,), 16, ASKED_AT)])
        self.assertEqual(added, (useful, *other[:3]))
        self.assertEqual(memory.recall_episodic_evidence(
            "bank", query, asked_at=ASKED_AT, exclude_ids={seen.id}, prefer_firsthand=False,
        ), (other[0], useful, *other[1:3]))

    def test_episodic_supplement_skips_oversize_turns_without_truncating(self):
        query = "recipe you gave me"
        long = Evidence("long", "recipe", "0", "assistant", "A long recipe. " * 100, KNOWN_AT)
        short = Evidence("short", "recipe", "1", "assistant", "Use two eggs.", KNOWN_AT)
        store = Store({query: (short, long)})
        def rerank(search, passages):
            self.assertEqual((search, passages), (query, [short.text, long.text]))
            return (0.0, 1.0)

        memory = DuetMem(store, rerank=rerank, count_tokens=len)
        budget = len(render(assemble((), (short,))))
        self.assertEqual(memory.recall_episodic_evidence(
            "bank", query, asked_at=ASKED_AT, token_budget=budget,
        ), (short,))
        self.assertEqual(memory.recall_episodic_evidence(
            "bank", query, asked_at=ASKED_AT, token_budget=0,
        ), ())
        self.assertEqual(len(store.search_calls), 1)

    def test_named_amounts_each_get_a_slot_in_native_recall(self):
        question = "What is the total amount I spent on the handbag and skincare?"
        handbag = Evidence("bag", "purchase:1", "0", "user", "I paid $800 for the handbag.", KNOWN_AT)
        skincare = Evidence("skin", "purchase:2", "0", "user", "I paid $500 for the skincare.", KNOWN_AT)
        distraction = Evidence("noise", "purchase:3", "0", "user", "I shopped for both.", KNOWN_AT)
        memory = DuetMem(Store({"the handbag": (handbag,), "skincare": (skincare,), question: (distraction,)}))
        trace = {}
        recall = memory.recall(
            "bank", question, as_of=ASKED_AT, evidence_limit=2, trace=trace, group_evidence=True,
        )
        self.assertEqual(recall.raw_evidence, (handbag, skincare))
        self.assertEqual(
            [item["included_ids"] for item in trace["anchors"]],
            [(handbag.id,), (skincare.id,)],
        )
        self.assertEqual(
            [(group.anchor, group.source_ids) for group in recall.evidence_groups],
            [("the handbag", ("bag",)), ("skincare", ("skin",))],
        )
        self.assertEqual(render(recall).count(handbag.text), 1)

    def test_grouped_replay_only_references_turns_that_fit(self):
        question = "What is the total amount I spent on the tickets and the hotel?"
        tickets = Evidence("tickets", "a", "0", "user", "I paid $90 for tickets.", KNOWN_AT)
        hotel = Evidence("hotel", "b", "0", "user", "I paid $120 for the hotel. " * 200, KNOWN_AT)
        args = dict(as_of=ASKED_AT, anchor_groups=(("tickets",), ("hotel",)), group_evidence=True)
        memory = DuetMem(None, count_tokens=len)
        budget = 300
        replay = memory.recall_from_candidates("bank", question, (tickets, hotel), token_budget=budget, **args)
        self.assertEqual([group.source_ids for group in replay.evidence_groups], [("tickets",), ()])
        self.assertIn("the hotel: no retained candidate", render(replay))
        self.assertEqual(replay.evidence, (tickets,))
        self.assertLessEqual(len(render(replay)), budget)
        empty = memory.recall_from_candidates("bank", question, (tickets, hotel), token_budget=0, **args)
        self.assertEqual(render(empty), "")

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
