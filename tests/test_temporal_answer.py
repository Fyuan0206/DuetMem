import json
import unittest
from datetime import UTC, datetime, timedelta, timezone

from duetmem.memory.models import Evidence
from duetmem.memory.query import plan_query
from duetmem.memory.temporal import (
    TemporalSpec,
    evaluate_bound_temporal,
    evaluate_temporal,
    temporal_binding_messages,
    temporal_lookup_spec,
    temporal_messages,
    temporal_spec,
)


def turn(source_id, text, at, *, role="user"):
    return Evidence(source_id, source_id, "0", role, text, at)


def operand(source_id, quote, event, time, *, slot=0):
    return dict(slot=slot, source_id=source_id, quote=quote, event=event, time=time)


class TemporalAnswerTests(unittest.TestCase):
    def plan(self, question, asked_at):
        plan = plan_query(question, asked_at=asked_at)
        return temporal_spec(question, intent=plan.intent, subqueries=plan.subqueries, asked_at=asked_at)

    def test_elapsed_days_use_question_date_and_turn_local_today(self):
        question = "How many days ago did I meet Clara?"
        asked_at = datetime(2023, 4, 20, 9, 29, tzinfo=UTC)
        recorded_at = datetime(2023, 4, 11, 6, 6, tzinfo=UTC)
        quote = "I catch up with Clara, a freelance writer, over lunch today"
        source = turn("clara", "Do you have any suggestions? By the way, " + quote + ".", recorded_at)
        row = operand("clara", quote, "I catch up with Clara", "today")
        for shift in (timedelta(0), timedelta(days=17)):
            with self.subTest(shift=shift):
                spec = self.plan(question, asked_at + shift)
                result = evaluate_temporal(spec, question, [turn("clara", source.text, recorded_at + shift)],
                                           {"operands": [row]})
                self.assertEqual((result.status, result.answer, result.evidence_ids),
                                 ("complete", "9 days ago", ("clara",)))
        later = self.plan(question, asked_at + timedelta(days=1))
        result = evaluate_temporal(later, question, [source], {"operands": [row]})
        self.assertEqual(result.answer, "10 days ago")
        messages = temporal_messages(later, question, quote, asked_at=later.asked_at)
        metadata, memory = messages[1]["content"].split("\n\nMemory:\n", 1)
        self.assertEqual(json.loads(metadata)["required_events"], [{"slot": 0, "event": "I meet Clara"}])
        self.assertEqual(memory, quote)

    def test_two_events_use_meeting_date_instead_of_question_date(self):
        question = "How many days before the planning meeting I had scheduled did I attend the workshop on Introductory Ceramics?"
        asked_at = datetime(2023, 1, 13, 19, 39, tzinfo=UTC)
        workshop = "I recently attended a workshop on Introductory Ceramics on January 10th"
        meeting = "I'm preparing for my upcoming planning meeting on January 17th"
        evidence = [turn("workshop", workshop, asked_at), turn("meeting", meeting, asked_at)]
        rows = [operand("meeting", meeting, "my upcoming planning meeting", "January 17th", slot=1),
                operand("workshop", workshop, "I recently attended a workshop on Introductory Ceramics", "January 10th")]
        spec = self.plan(question, asked_at)
        result = evaluate_temporal(spec, question, evidence, {"operands": rows})
        self.assertEqual((result.status, result.answer, result.evidence_ids), ("complete", "7 days", ("workshop", "meeting")))
        self.assertTrue(result.operands[1].scheduled)

        reversed_question = question.replace("days before", "days after")
        reversed_spec = self.plan(reversed_question, asked_at)
        reversed_result = evaluate_temporal(reversed_spec, reversed_question, evidence, {"operands": rows})
        self.assertEqual((reversed_result.status, reversed_result.reason), ("ambiguous", "direction_mismatch"))

    def test_discovery_and_same_turn_antecedent_anchor_numeric_dates(self):
        question = "How many days did it take to find a cottage I loved after I started working with Nadia?"
        asked_at = datetime(2022, 3, 2, 11, 2, tzinfo=UTC)
        spec = self.plan(question, asked_at)
        first = "I should ask Nadia about cottages near the lake. "
        started = "Since I started working with her on "
        seen = "I recently saw a cottage that I really love on "
        for start, finish in (("2/15", "3/1"), ("15/2", "1/3")):
            start_quote, finish_quote = started + start, seen + finish
            rows = [operand("cottage", finish_quote, "I recently saw a cottage that I really love", finish),
                    operand("work", start_quote, "I started working with her", start, slot=1)]
            evidence = [turn("cottage", "The lake district is lovely. " + finish_quote
                             + ", and I'm considering making an offer.", asked_at),
                        turn("work", first + start_quote
                             + ", I have narrowed down my choices.", asked_at)]
            with self.subTest(start=start, finish=finish):
                result = evaluate_temporal(spec, question, evidence, {"operands": rows})
                self.assertEqual((result.status, result.answer, result.evidence_ids), ("complete", "14 days", ("cottage", "work")))

        competing = turn("work", first.replace("Nadia", "Nadia and Sam") + start_quote, asked_at)
        result = evaluate_temporal(spec, question, [evidence[0], competing], {"operands": rows})
        self.assertEqual(result.status, "missing")
        # A date convention cannot be borrowed from a citation that failed
        # event validation, and noticing a photograph is a different action.
        self.assertFalse(result.operands)
        photo = finish_quote.replace("a cottage", "a photo of a cottage")
        result = evaluate_temporal(spec, question, [turn("cottage", photo, asked_at), evidence[1]], {
            "operands": [operand("cottage", photo, photo.removesuffix(" on " + finish), finish), rows[1]],
        })
        self.assertEqual((result.status, result.evidence_ids), ("missing", ("work",)))

    def test_ambiguous_slash_date_requires_an_independent_convention(self):
        question = "How many days ago did I meet Clara?"
        at = datetime(2023, 4, 20, tzinfo=UTC)
        spec = self.plan(question, at)
        quote = "I met Clara on 3/1"
        result = evaluate_temporal(spec, question, [turn("clara", quote, at)], {
            "operands": [operand("clara", quote, "I met Clara", "3/1")],
        })
        self.assertEqual((result.status, result.evidence_ids), ("missing", ()))

    def test_relative_month_can_establish_order_but_not_an_exact_delta(self):
        question = "Which event did I attend first, the Time Management workshop or the Python webinar?"
        asked_at = datetime(2023, 5, 28, 10, tzinfo=UTC)
        workshop = "I attended the Time Management workshop last Saturday"
        webinar = "I attended the Python webinar two months ago"
        evidence = [turn("workshop", workshop, asked_at), turn("webinar", webinar, asked_at)]
        rows = [operand("workshop", workshop, "I attended the Time Management workshop", "last Saturday"),
                operand("webinar", webinar, "I attended the Python webinar", "two months ago", slot=1)]
        spec = self.plan(question, asked_at)
        result = evaluate_temporal(spec, question, list(reversed(evidence)), {"operands": list(reversed(rows))})
        self.assertEqual((result.status, result.answer), ("complete", "the Python webinar"))
        self.assertEqual((result.operands[1].earliest, result.operands[1].latest), ("2023-03-01", "2023-03-31"))
        delta_question = "How many days passed between the Time Management workshop and the Python webinar?"
        delta = evaluate_temporal(self.plan(delta_question, asked_at), delta_question, evidence, {"operands": rows})
        self.assertEqual((delta.status, delta.reason), ("ambiguous", "inexact_date"))

    def test_time_expression_and_event_need_valid_literal_source(self):
        question = "How many days ago did I meet Clara?"
        at = datetime(2023, 4, 20, tzinfo=UTC)
        spec = self.plan(question, at)
        for text, quote, event, time, role in (
            ("I met Clara today", "I met Clara yesterday", "I met Clara", "yesterday", "user"),
            ("I met Clara and I called Nora today", "I met Clara and I called Nora today", "I met Clara", "today", "user"),
            ("I called Clara today", "I called Clara today", "I called Clara", "today", "user"),
            ("I didn't meet Clara today", "meet Clara today", "meet Clara", "today", "user"),
            ("I plan to meet Clara today", "meet Clara today", "meet Clara", "today", "user"),
            ("I met Clara about 3 days ago", "I met Clara about 3 days ago", "I met Clara", "3 days ago", "user"),
            ("I met Clara before April 18th", "I met Clara before April 18th", "I met Clara", "April 18th", "user"),
            ("I met Clara on April 18th or April 19th", "I met Clara on April 18th", "I met Clara", "April 18th", "user"),
            ("I met Clara on April 18th, 2022", "I met Clara on April 18th", "I met Clara", "April 18th", "user"),
            ("I met Clara today", "I met Clara today", "I met Clara", "today", "assistant"),
        ):
            with self.subTest(text=text, role=role):
                result = evaluate_temporal(spec, question, [turn("t1", text, at, role=role)],
                                           {"operands": [operand("t1", quote, event, time)]})
                self.assertEqual((result.status, result.reason, result.evidence_ids),
                                 ("missing", "missing_event_date", ()))
        unknown = operand("missing", "I met Clara today", "I met Clara", "today")
        result = evaluate_temporal(spec, question, [], {"operands": [unknown]})
        self.assertEqual(result.reason, "missing_event_date")

    def test_ambiguous_dates_and_unanswerable_events_abstain(self):
        at = datetime(2023, 5, 6, tzinfo=UTC)
        question = "Which event happened first, the Apple workshop or the Orange festival?"
        a = "I attended the Apple workshop on May 1st"
        b = "I visited the Orange festival on May 1st"
        c = "I attended the Apple workshop on May 2nd"
        a_row = operand("a", a, "I attended the Apple workshop", "May 1st")
        b_row = operand("b", b, "I visited the Orange festival", "May 1st", slot=1)
        c_row = operand("c", c, "I attended the Apple workshop", "May 2nd")
        spec = self.plan(question, at)
        evidence = [turn("a", a, at), turn("b", b, at), turn("c", c, at)]
        for rows, reason in (([a_row], "missing_event_date"), ([a_row, b_row], "overlapping_dates"),
                             ([a_row, b_row, c_row], "conflicting_event_dates")):
            with self.subTest(reason=reason):
                result = evaluate_temporal(spec, question, evidence, {"operands": rows})
                self.assertEqual(result.reason, reason)

    def test_unbounded_or_non_day_query_keeps_existing_answer_path(self):
        at = datetime(2023, 5, 6, tzinfo=UTC)
        weeks = self.plan("How many weeks ago did I attend the workshop?", at)
        self.assertEqual((weeks.operation, weeks.events), ("days_ago", ("I attend the workshop",)))
        for question in (
            "What was the first issue I noticed with my scooter after its first service?",
            "What is the order of the five gardens I toured from earliest to latest?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(self.plan(question, at))

    def test_bound_race_dates_use_original_offsets_and_compute_interval(self):
        question = "How many days before the 'Harbor Fair' did I participate in the 'Lake Sprint' event?"
        at = datetime(2023, 6, 28, tzinfo=UTC)
        spec = self.plan(question, at)
        evidence = [turn("race", "I just participated in the 'Lake Sprint' event on June 14th.", at),
                    turn("fest", "I just got back from the 'Harbor Fair' on June 18th.", at),
                    turn("assistant", "The events were on June 14th and June 18th.", at, role="assistant")]
        messages = temporal_binding_messages(spec, question, evidence, asked_at=at, context="original memory")
        metadata, context = messages[1]["content"].split("\n\nMemory:\n", 1)
        self.assertEqual(context, "original memory")
        indexed = json.loads(metadata)["date_mentions"]
        originals = {source.id: source.text for source in evidence}
        self.assertEqual([(m["mention_id"], m["source_id"]) for m in indexed], [("d1", "race"), ("d2", "fest")])
        for mention in indexed:
            self.assertEqual(originals[mention["source_id"]][mention["start"]:mention["end"]], mention["time"])
        result = evaluate_bound_temporal(spec, question, evidence, {"operands": [
            {"slot": 0, "mention_id": "d1", "event": "I just participated in the 'Lake Sprint' event"},
            {"slot": 1, "mention_id": "d2", "event": "I just got back from the 'Harbor Fair'"},
        ]})
        self.assertEqual((result.status, result.answer, result.evidence_ids), ("complete", "4 days", ("race", "fest")))
        self.assertEqual([d.accepted_operands for d in result.diagnostics], [1, 1])

    def test_bound_temporal_limits_date_mentions_to_visible_slot_sources(self):
        at = datetime(2023, 5, 6, tzinfo=UTC)
        question = "How many days passed between the Apple workshop and the Orange festival?"
        spec = self.plan(question, at)
        extra = turn("extra", "I attended the Apple workshop on May 2nd.", at)
        apple = turn("apple", "I attended the Apple workshop on May 1st.", at)
        orange = turn("orange", "I visited the Orange festival on May 4th.", at)
        missing = turn("unseen", "I visited the Orange festival on May 5th.", at)
        evidence = (extra, apple, orange)
        groups = ((apple,), (orange, missing))
        messages = temporal_binding_messages(spec, question, evidence, asked_at=at, context="original memory",
                                             source_groups=groups)
        request = json.loads(messages[1]["content"].split("\n\nMemory:\n", 1)[0])
        self.assertEqual([item["candidate_date_mentions"] for item in request["required_events"]], [["d2"], ["d3"]])
        self.assertEqual([item["source_id"] for item in request["date_mentions"]], ["apple", "orange"])
        apple_row = {"slot": 0, "mention_id": "d2", "event": "I attended the Apple workshop"}
        orange_row = {"slot": 1, "mention_id": "d3", "event": "I visited the Orange festival"}
        result = evaluate_bound_temporal(spec, question, evidence, {"operands": [apple_row, orange_row]},
                                         source_groups=groups)
        self.assertEqual((result.status, result.answer, result.evidence_ids), ("complete", "3 days", ("apple", "orange")))
        another_apple = dict(apple_row, mention_id="d1")
        result = evaluate_bound_temporal(spec, question, evidence, {"operands": [another_apple]},
                                         source_groups=((apple,), (missing,)))
        self.assertEqual((result.status, result.evidence_ids), ("missing", ()))
        self.assertEqual([item.rejections for item in result.diagnostics], [("outside_event_group",), ("no_date_candidates",)])

    def test_bound_relative_dates_use_question_calendar_across_offsets(self):
        at = datetime(2023, 6, 20, 12, 29, tzinfo=UTC)
        question = "How many days ago did I meet Clara?"
        spec = self.plan(question, at)
        session = datetime(2023, 6, 18, 6, 28, tzinfo=timezone(timedelta(hours=8)))
        source = turn("clara", "I met Clara today.", session)
        result = evaluate_bound_temporal(spec, question, [source], {
            "operands": [{"slot": 0, "mention_id": "d1", "event": "I met Clara"}],
        }, source_groups=((source,),))
        self.assertEqual((result.status, result.answer), ("complete", "3 days ago"))
        self.assertEqual(result.operands[0].earliest, "2023-06-17")

    def test_bound_receipt_uses_unique_same_turn_antecedent(self):
        question = "Which device did I get first, the Northstar Comet X3 or the Ridgebook Air 14?"
        at = datetime(2023, 3, 15, tzinfo=UTC)
        spec = self.plan(question, at)
        phone = turn("phone", "I got a new Northstar Comet X3 on February 20th.", at)
        introduction = "Can you help with my new laptop, Ridgebook Air 14, and my smartphone, Northstar Comet X3? "
        order = "I pre-ordered the laptop on January 28th, but "
        arrival = "it finally arrived on February 25th instead of the predicted date of February 11th."
        evidence = [phone, turn("laptop", introduction + order + arrival, at)]
        phone_row = {"slot": 0, "mention_id": "d1", "event": "I got a new Northstar Comet X3"}
        arrival_row = {"slot": 1, "mention_id": "d3", "event": "it finally arrived"}
        result = evaluate_bound_temporal(spec, question, evidence, {"operands": [phone_row, arrival_row]})
        self.assertEqual((result.status, result.answer), ("complete", "the Northstar Comet X3"))
        self.assertEqual(result.operands[1].earliest, "2023-02-25")

        wrong_dates = (("d2", "I pre-ordered the laptop", "purchase_is_not_receipt"),
                       ("d4", "it finally arrived", "intervening_date"))
        for mention_id, event, rejection in wrong_dates:
            with self.subTest(mention_id=mention_id):
                result = evaluate_bound_temporal(spec, question, evidence, {"operands": [
                    phone_row, {"slot": 1, "mention_id": mention_id, "event": event},
                ]})
                self.assertEqual(result.status, "missing")
                self.assertEqual(result.diagnostics[1].rejections, (rejection,))

        for order in ("I pre-ordered the laptop and the smartphone on January 28th. ",
                      "I pre-ordered the laptop along with a second laptop on January 28th, and "):
            with self.subTest(order=order):
                mixed = [phone, turn("laptop", introduction + order + arrival, at)]
                result = evaluate_bound_temporal(spec, question, mixed, {"operands": [phone_row, arrival_row]})
                self.assertEqual(result.diagnostics[1].rejections, ("ambiguous_antecedent",))

    def test_bound_missing_slots_distinguish_unknown_id_and_no_proposal(self):
        question = "How many days passed between the workshop and the music festival?"
        at = datetime(2023, 4, 20, tzinfo=UTC)
        spec = self.plan(question, at)
        evidence = [turn("wk", "I attended the workshop yesterday.", at)]
        row = {"slot": 0, "mention_id": "unknown", "event": "I attended the workshop"}
        result = evaluate_bound_temporal(spec, question, evidence, {"operands": [row]})
        self.assertEqual((result.status, result.evidence_ids), ("missing", ()))
        self.assertEqual([d.rejections for d in result.diagnostics], [("unknown_date_mention",), ("not_proposed",)])
        undated = [turn("wk", "I attended the workshop.", at)]
        missing = evaluate_bound_temporal(spec, question, undated, {"operands": []})
        self.assertTrue(all(d.rejections == ("no_date_candidates",) for d in missing.diagnostics))

    def test_bound_date_lookup_preserves_range_and_uses_original_time(self):
        question = "When did I submit the report?"
        at = datetime(2023, 4, 20, tzinfo=UTC)
        spec = temporal_lookup_spec(question, asked_at=at)
        self.assertIsNone(temporal_lookup_spec("When did I submit the report and speak to my manager?", asked_at=at))
        row = {"slot": 0, "mention_id": "d1", "event": "I submitted the report"}
        for expression, expected in (("on the 15th of April", "2023-04-15"),
                                     ("last week", "2023-04-10 to 2023-04-16")):
            with self.subTest(expression=expression):
                evidence = [turn("report", "I submitted the report " + expression + ".", at)]
                result = evaluate_bound_temporal(spec, question, evidence, {"operands": [row]})
                self.assertEqual((result.status, result.answer, result.evidence_ids), ("complete", expected, ("report",)))
        uncertain = [turn("report", "I submitted the report around April 15th.", at)]
        result = evaluate_bound_temporal(spec, question, uncertain, {"operands": [row]})
        self.assertEqual(result.diagnostics[0].rejections, ("qualified_date",))

    def test_long_state_duration_uses_two_events_and_days_between(self):
        at = datetime(2023, 6, 28, tzinfo=UTC)
        spec = self.plan(
            "How long had I been a member of 'Westside Chess' when I attended the tournament?", at,
        )
        self.assertEqual(spec.operation, "days_between")
        self.assertEqual(spec.events, ("had I been a member of 'Westside Chess'", "I attended the tournament"))

    def test_weeks_and_months_ago_resolve_as_elapsed_time(self):
        at = datetime(2023, 6, 28, tzinfo=UTC)
        weeks = self.plan("How many weeks ago did I attend the workshop?", at)
        self.assertEqual((weeks.operation, weeks.events), ("days_ago", ("I attend the workshop",)))
        months = self.plan("How many months ago did I book the ferry to Victoria?", at)
        self.assertEqual((months.operation, months.events), ("days_ago", ("I book the ferry to Victoria",)))

    def test_paraphrased_event_labels_use_a_term_window(self):
        at = datetime(2023, 3, 20, tzinfo=UTC)
        spec = TemporalSpec("days_between", ("the 'Walk for Literacy' event", "the 'Riverbank Restoration' event"), at)
        walk = turn("walk", 'I participated in the "Walk for Literacy" 5K walk on February 21st.', at)
        cleanup = turn("cleanup", "Since I volunteered at the Riverbank Restoration event on March 7th.", at)
        payload = {"operands": [
            {"slot": 0, "source_id": "walk", "quote": walk.text,
             "event": "the 'Walk for Literacy' event", "time": "February 21st"},
            {"slot": 1, "source_id": "cleanup", "quote": cleanup.text,
             "event": "the 'Riverbank Restoration' event", "time": "March 7th"},
        ]}
        result = evaluate_temporal(spec, spec.events[0], [walk, cleanup], payload)
        self.assertEqual((result.status, result.answer), ("complete", "14 days"))

    def test_holiday_relative_expressions_resolve_deterministically(self):
        at = datetime(2022, 11, 30, tzinfo=UTC)
        spec = TemporalSpec("days_between", ("attended the Holiday Market", "bought the iPhone 13 Pro"), at)
        market = turn("market", "I attended the Holiday Market a week before Black Friday.", at)
        phone = turn("phone", "I bought the iPhone 13 Pro on Black Friday.", at)
        payload = {"operands": [
            {"slot": 0, "source_id": "market", "quote": market.text,
             "event": "attended the Holiday Market", "time": "a week before Black Friday"},
            {"slot": 1, "source_id": "phone", "quote": phone.text,
             "event": "bought the iPhone 13 Pro", "time": "on Black Friday"},
        ]}
        result = evaluate_temporal(spec, spec.events[0], [market, phone], payload)
        self.assertEqual((result.status, result.answer), ("complete", "7 days"))

    def test_relative_holiday_gap_uses_a_resolved_iso_date(self):
        at = datetime(2022, 11, 30, tzinfo=UTC)
        spec = temporal_spec(
            "How many days passed between attending the Holiday Market and buying the iPhone 13 Pro?",
            intent="temporal_relation",
            subqueries=("attended the Holiday Market", "bought the iPhone 13 Pro"),
            asked_at=at,
        )
        market = turn("market", "I attended the Holiday Market a week before Black Friday.", at)
        phone = turn("phone", "I bought the iPhone 13 Pro on Black Friday.", at)
        payload = {"operands": [
            {"slot": 0, "source_id": "market", "quote": market.text,
             "event": "attended the Holiday Market", "time": "a week before Black Friday",
             "resolved_date": "2022-11-18"},
            {"slot": 1, "source_id": "phone", "quote": phone.text,
             "event": "bought the iPhone 13 Pro", "time": "on Black Friday",
             "resolved_date": "2022-11-25"},
        ]}
        result = evaluate_temporal(spec, spec.events[0], [market, phone], payload)
        self.assertEqual((result.status, result.answer), ("complete", "7 days"))

    def test_since_when_pairs_become_day_intervals(self):
        at = datetime(2023, 6, 28, tzinfo=UTC)
        spec = self.plan(
            "How many weeks had passed since I joined the orchestra when I played my first concert?", at,
        )
        self.assertEqual(spec.operation, "days_between")
        self.assertEqual(len(spec.events), 2)
