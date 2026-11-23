import json
import unittest
from datetime import UTC, datetime, timedelta

from duetmem.memory.models import Evidence
from duetmem.memory.query import plan_query
from duetmem.memory.temporal import evaluate_temporal, temporal_messages, temporal_spec


def turn(source_id, text, at, *, role="user"):
    return Evidence(source_id, source_id, "0", role, text, at)


def operand(source_id, quote, event, time, *, slot=0):
    return dict(slot=slot, source_id=source_id, quote=quote, event=event, time=time)


class TemporalAnswerTests(unittest.TestCase):
    def plan(self, question, asked_at):
        plan = plan_query(question, asked_at=asked_at)
        return temporal_spec(question, intent=plan.intent, subqueries=plan.subqueries, asked_at=asked_at)

    def test_elapsed_days_use_question_date_and_turn_local_today(self):
        question = "How many days ago did I meet Emma?"
        asked_at = datetime(2023, 4, 20, 9, 29, tzinfo=UTC)
        recorded_at = datetime(2023, 4, 11, 6, 6, tzinfo=UTC)
        quote = "I catch up with Emma, a freelance writer, over lunch today"
        source = turn("emma", "Do you have any suggestions? By the way, " + quote + ".", recorded_at)
        row = operand("emma", quote, "I catch up with Emma", "today")
        for shift in (timedelta(0), timedelta(days=17)):
            with self.subTest(shift=shift):
                spec = self.plan(question, asked_at + shift)
                result = evaluate_temporal(spec, question, [turn("emma", source.text, recorded_at + shift)],
                                           {"operands": [row]})
                self.assertEqual((result.status, result.answer, result.evidence_ids),
                                 ("complete", "9 days ago", ("emma",)))
        later = self.plan(question, asked_at + timedelta(days=1))
        result = evaluate_temporal(later, question, [source], {"operands": [row]})
        self.assertEqual(result.answer, "10 days ago")
        messages = temporal_messages(later, question, quote, asked_at=later.asked_at)
        metadata, memory = messages[1]["content"].split("\n\nMemory:\n", 1)
        self.assertEqual(json.loads(metadata)["required_events"], [{"slot": 0, "event": "I meet Emma"}])
        self.assertEqual(memory, quote)

    def test_two_events_use_meeting_date_instead_of_question_date(self):
        question = "How many days before the team meeting I was preparing for did I attend the workshop on Effective Communication?"
        asked_at = datetime(2023, 1, 13, 19, 39, tzinfo=UTC)
        workshop = "I recently attended a workshop on Effective Communication on January 10th"
        meeting = "I'm preparing for my upcoming team meeting on January 17th"
        evidence = [turn("workshop", workshop, asked_at), turn("meeting", meeting, asked_at)]
        rows = [operand("meeting", meeting, "my upcoming team meeting", "January 17th", slot=1),
                operand("workshop", workshop, "I recently attended a workshop on Effective Communication", "January 10th")]
        spec = self.plan(question, asked_at)
        result = evaluate_temporal(spec, question, evidence, {"operands": rows})
        self.assertEqual((result.status, result.answer, result.evidence_ids), ("complete", "7 days", ("workshop", "meeting")))
        self.assertTrue(result.operands[1].scheduled)

        reversed_question = question.replace("days before", "days after")
        reversed_spec = self.plan(reversed_question, asked_at)
        reversed_result = evaluate_temporal(reversed_spec, reversed_question, evidence, {"operands": rows})
        self.assertEqual((reversed_result.status, reversed_result.reason), ("ambiguous", "direction_mismatch"))

    def test_discovery_and_same_turn_antecedent_anchor_numeric_dates(self):
        question = "How many days did it take for me to find a house I loved after starting to work with Rachel?"
        asked_at = datetime(2022, 3, 2, 11, 2, tzinfo=UTC)
        spec = self.plan(question, asked_at)
        first = "I'd like to ask Rachel about the new construction listings in these areas. "
        started = "Since I started working with her on "
        seen = "I recently saw a house that I really love on "
        for start, finish in (("2/15", "3/1"), ("15/2", "1/3")):
            start_quote, finish_quote = started + start, seen + finish
            rows = [operand("house", finish_quote, "I recently saw a house that I really love", finish),
                    operand("work", start_quote, "I started working with her", start, slot=1)]
            evidence = [turn("house", "I'm looking to get some advice on homebuying. " + finish_quote
                             + ", and I'm considering making an offer.", asked_at),
                        turn("work", first + start_quote
                             + ", I'm hoping she can give me a better sense of what's available in my budget.", asked_at)]
            with self.subTest(start=start, finish=finish):
                result = evaluate_temporal(spec, question, evidence, {"operands": rows})
                self.assertEqual((result.status, result.answer, result.evidence_ids), ("complete", "14 days", ("house", "work")))

        competing = turn("work", first.replace("Rachel", "Rachel and Sam") + start_quote, asked_at)
        result = evaluate_temporal(spec, question, [evidence[0], competing], {"operands": rows})
        self.assertEqual(result.status, "missing")
        # A date convention cannot be borrowed from a citation that failed
        # event validation, and noticing a photograph is a different action.
        self.assertFalse(result.operands)
        photo = finish_quote.replace("a house", "a photo of a house")
        result = evaluate_temporal(spec, question, [turn("house", photo, asked_at), evidence[1]], {
            "operands": [operand("house", photo, photo.removesuffix(" on " + finish), finish), rows[1]],
        })
        self.assertEqual((result.status, result.evidence_ids), ("missing", ("work",)))

    def test_ambiguous_slash_date_requires_an_independent_convention(self):
        question = "How many days ago did I meet Emma?"
        at = datetime(2023, 4, 20, tzinfo=UTC)
        spec = self.plan(question, at)
        quote = "I met Emma on 3/1"
        result = evaluate_temporal(spec, question, [turn("emma", quote, at)], {
            "operands": [operand("emma", quote, "I met Emma", "3/1")],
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
        question = "How many days ago did I meet Emma?"
        at = datetime(2023, 4, 20, tzinfo=UTC)
        spec = self.plan(question, at)
        for text, quote, event, time, role in (
            ("I met Emma today", "I met Emma yesterday", "I met Emma", "yesterday", "user"),
            ("I met Emma and I called Nora today", "I met Emma and I called Nora today", "I met Emma", "today", "user"),
            ("I called Emma today", "I called Emma today", "I called Emma", "today", "user"),
            ("I didn't meet Emma today", "meet Emma today", "meet Emma", "today", "user"),
            ("I plan to meet Emma today", "meet Emma today", "meet Emma", "today", "user"),
            ("I met Emma about 3 days ago", "I met Emma about 3 days ago", "I met Emma", "3 days ago", "user"),
            ("I met Emma before April 18th", "I met Emma before April 18th", "I met Emma", "April 18th", "user"),
            ("I met Emma on April 18th or April 19th", "I met Emma on April 18th", "I met Emma", "April 18th", "user"),
            ("I met Emma on April 18th, 2022", "I met Emma on April 18th", "I met Emma", "April 18th", "user"),
            ("I met Emma today", "I met Emma today", "I met Emma", "today", "assistant"),
        ):
            with self.subTest(text=text, role=role):
                result = evaluate_temporal(spec, question, [turn("t1", text, at, role=role)],
                                           {"operands": [operand("t1", quote, event, time)]})
                self.assertEqual((result.status, result.reason, result.evidence_ids),
                                 ("missing", "missing_event_date", ()))
        unknown = operand("missing", "I met Emma today", "I met Emma", "today")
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
        for question in (
            "How many weeks ago did I attend the workshop?",
            "What was the first issue I had with my new car after its first service?",
            "What is the order of the six museums I visited from earliest to latest?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(self.plan(question, at))


if __name__ == "__main__":
    unittest.main()
