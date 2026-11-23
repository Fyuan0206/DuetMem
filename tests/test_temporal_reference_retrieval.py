import unittest
from contextlib import nullcontext
from datetime import UTC, datetime
from unittest.mock import Mock

from duetmem import DuetMem, Evidence
from duetmem.memory.query import plan_query


ASKED_AT = datetime(2023, 4, 10, 23, 59, tzinfo=UTC)


class TemporalReferenceRetrievalTests(unittest.TestCase):
    def test_first_issue_after_named_event_keeps_both_source_turns(self):
        question = "What was the first issue I had with my new car after its first service?"
        issue = Evidence("issue", "problems", "2", "user", "My car's GPS stopped working on March 22.", ASKED_AT)
        service = Evidence("service", "maintenance", "0", "user", "I serviced the car for the first time on March 15.", ASKED_AT)
        distraction = Evidence("other", "maintenance", "1", "assistant", "Here are some car maintenance tips.", ASKED_AT)
        hits = {
            "issue I had with my new car": (issue,),
            "its first service": (service,),
            question: (service, distraction),
        }
        store = Mock()
        store.read_snapshot.return_value = nullcontext(store)
        store.search_events.return_value = ()
        store.search_evidence.side_effect = lambda bank, query, vector, limit, **kwargs: hits[query][:limit]
        store.fact_versions.return_value = ()
        store.get_evidence.return_value = ()

        trace = {}
        recalled = DuetMem(store).recall("bank", question, asked_at=ASKED_AT, evidence_limit=3, trace=trace)

        self.assertEqual(recalled.raw_evidence, (issue, service, distraction))
        self.assertEqual([row["route"] for row in trace["retrieval"]], ["anchor", "anchor", "query"])

    def test_ordinal_before_named_event_uses_only_question_spans(self):
        plan = plan_query("Which was the last workshop before my certification exam?", asked_at=ASKED_AT)
        self.assertEqual(plan.intent, "temporal_order")
        self.assertEqual(plan.subqueries, ("workshop", "my certification exam"))
        self.assertIsNone(plan.target_at)
        self.assertIsNone(plan.time_range)

    def test_ambiguous_and_undated_references_do_not_become_anchors(self):
        for question in (
            "What was the first issue I had after the inspection or the software update?",
            "What was the first issue I had after the inspection after the move?",
            "Which was the last workshop before 2023-04-03?",
        ):
            with self.subTest(question=question):
                self.assertEqual(plan_query(question, asked_at=ASKED_AT).subqueries, ())
