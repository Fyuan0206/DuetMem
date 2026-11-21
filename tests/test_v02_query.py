import unittest
from datetime import datetime, timedelta, timezone

from duetmem.memory.models import FactVersion
from duetmem.memory.query import plan_query
from duetmem.memory.select import select_knowledge


UTC = timezone.utc
ASKED = datetime(2024, 3, 20, 12, tzinfo=UTC)
OLD = datetime(2023, 5, 25, tzinfo=UTC)
NEW = datetime(2023, 5, 27, tzinfo=UTC)


class QueryPlanTests(unittest.TestCase):
    def test_conversation_references_are_not_prior_values(self):
        for question in (
            "What book did you previously recommend?",
            "Which book did you recommend previously?",
            "In our previous chat, what color was the dinosaur?",
            "Can you repeat the options from our prior conversation?",
        ):
            with self.subTest(question=question):
                plan = plan_query(question, asked_at=ASKED)
                self.assertEqual(plan.intent, "recall")
                self.assertIsNone(plan.target_at)

    def test_previous_company_does_not_override_current_employer(self):
        plan = plan_query(
            "What company is Rachel, an old colleague from my previous company, currently working at?",
            asked_at=ASKED,
        )
        self.assertEqual(plan.intent, "current")

    def test_previous_property_and_comparison_are_distinct(self):
        self.assertEqual(plan_query("What was my previous 5K time?", asked_at=ASKED).intent, "previous")
        self.assertEqual(plan_query("How often did I play previously? How often do I play now?", asked_at=ASKED).intent, "compare")
        self.assertEqual(plan_query("How much faster was my run compared to my previous year's time?", asked_at=ASKED).intent, "compare")

    def test_explicit_current_quantity_is_a_state_not_an_event_count(self):
        self.assertEqual(plan_query("How many bikes do I currently own?", asked_at=ASKED).intent, "current")
        self.assertEqual(plan_query("How many followers do I have now?", asked_at=ASKED).intent, "current")
        self.assertEqual(plan_query("How many coins do I have in my collection?", asked_at=ASKED).intent, "current")
        self.assertEqual(plan_query("How many items do I need to pick up or return?", asked_at=ASKED).intent, "aggregate")
        self.assertEqual(plan_query("Did I increase the limit on the number of cups of coffee?", asked_at=ASKED).intent, "current")
        self.assertEqual(plan_query("How many engineers did I lead when I just started? How many do I lead now?", asked_at=ASKED).intent, "compare")

    def test_two_event_anchors_are_verbatim_and_not_previous_values(self):
        question = "How many days passed between the day I repotted the previous spider plant and the day I gave my neighbor cuttings?"
        plan = plan_query(question, asked_at=ASKED)
        self.assertEqual(plan.intent, "temporal_relation")
        self.assertEqual(plan.subqueries, (
            "the day I repotted the previous spider plant",
            "the day I gave my neighbor cuttings",
        ))
        for subquery in plan.subqueries:
            self.assertIn(subquery, question)
        self.assertIsNone(plan.target_at)

    def test_before_event_relation_has_two_grounded_anchors(self):
        question = "How many days before the team meeting did I attend the workshop?"
        plan = plan_query(question, asked_at=ASKED)
        self.assertEqual(plan.intent, "temporal_relation")
        self.assertEqual(plan.subqueries, ("the team meeting", "I attend the workshop"))

    def test_temporal_order_preserves_two_explicit_choices(self):
        for question, expected in (
            ("Which event did I attend first, the 'Intro to Design' workshop or the 'Python Basics' webinar?",
             ("the 'Intro to Design' workshop", "the 'Python Basics' webinar")),
            ("Which vehicle did I repair first in February, the bike or the car?", ("the bike", "the car")),
            ("Did Friday's picnic or Saturday's concert happen first?", ("Friday's picnic", "Saturday's concert")),
            ("Who started first, Alice or Bob?", ("Alice", "Bob")),
        ):
            with self.subTest(question=question):
                plan = plan_query(question, asked_at=ASKED)
                self.assertEqual(plan.intent, "temporal_order")
                self.assertEqual(plan.subqueries, expected)
                self.assertIsNone(plan.target_at)

    def test_event_order_with_three_choices_preserves_original_query(self):
        plan = plan_query("Which opened first, the library or the garden or the museum?", asked_at=ASKED)
        self.assertEqual(plan.intent, "temporal_order")
        self.assertFalse(plan.subqueries)
        self.assertEqual(plan_query("What is my first name?", asked_at=ASKED).intent, "current")

    def test_elapsed_question_keeps_relative_anchor_or_asks_from_present(self):
        both = plan_query("How many days had passed since I bought the camera when I took the first photo?", asked_at=ASKED)
        self.assertEqual(both.intent, "temporal_relation")
        self.assertEqual(both.subqueries, ("I bought the camera", "I took the first photo"))
        elapsed = plan_query("How many days ago did I book the flight?", asked_at=ASKED)
        self.assertEqual(elapsed.intent, "temporal_relation")
        self.assertIsNone(elapsed.time_range)
        unresolved = plan_query("How many days did it take for the package to arrive after I ordered it?", asked_at=ASKED)
        self.assertEqual(unresolved.intent, "temporal_relation")
        self.assertFalse(unresolved.subqueries)

    def test_quantity_compare_and_aggregate_are_separate_operations(self):
        for question, intent in (
            ("How much more did I spend on the workshop than on the webinar?", "quantity_compare"),
            ("What is the difference in price between the two cameras?", "quantity_compare"),
            ("What percentage of my appointments did I attend?", "quantity_compare"),
            ("How much total money have I spent on bike repairs since the start of the year?", "aggregate"),
            ("What is the combined cost of the parts?", "aggregate"),
            ("How many bikes do I own?", "current"),
        ):
            with self.subTest(question=question):
                self.assertEqual(plan_query(question, asked_at=ASKED).intent, intent)
        pair = plan_query("How much more expensive was the taxi ride than the train fare?", asked_at=ASKED)
        self.assertEqual(pair.subqueries, ("the taxi ride", "the train fare"))

    def test_combined_explicit_operands_use_separate_verbatim_anchors(self):
        for question, expected in (
            ("What is the total amount I spent on the designer handbag and high-end skincare products?",
             ("the designer handbag", "high-end skincare products")),
            ("What is the combined cost of the tickets and the hotel?", ("the tickets", "the hotel")),
            ("How much did I spend in total on food and lodging?", ("food", "lodging")),
        ):
            with self.subTest(question=question):
                plan = plan_query(question, asked_at=ASKED)
                self.assertEqual(plan.intent, "aggregate")
                self.assertEqual(plan.subqueries, expected)
        for question in (
            "How many fish are there in total in both of my aquariums?",
            "How many projects have I been working on simultaneously, excluding my thesis?",
            "What is the total amount I spent on food and lodging and flights?",
            "What is the total amount I spent on food and lodging or tickets?",
            "What is the sum of these and those?",
        ):
            with self.subTest(question=question):
                plan = plan_query(question, asked_at=ASKED)
                self.assertEqual(plan.intent, "aggregate")
                self.assertFalse(plan.subqueries)

    def test_savings_anchors_put_the_proposed_option_before_the_baseline(self):
        plan = plan_query(
            "How much will I save by taking the bus from the airport to my hotel instead of a taxi?",
            asked_at=ASKED,
        )
        self.assertEqual(plan.intent, "quantity_compare")
        self.assertEqual(plan.subqueries, ("the bus from the airport to my hotel", "a taxi"))

    def test_recommendation_request_differs_from_recall(self):
        for question, intent in (
            ("Can you suggest accessories for my camera?", "personalize"),
            ("My kitchen is messy again. Any tips?", "personalize"),
            ("What should I serve with my homegrown herbs?", "personalize"),
            ("I've been sneezing quite a bit lately. Do you think it might be my living room?", "personalize"),
            ("What camera did you previously suggest for me?", "recall"),
            ("Can you repeat the tips you recommended for me last month?", "historical"),
            ("Can you recommend a camera?", "current"),
        ):
            with self.subTest(question=question):
                self.assertEqual(plan_query(question, asked_at=ASKED).intent, intent)

    def test_relative_date_window_is_a_hint_not_a_fact_cutoff(self):
        thursday = plan_query("Which workshop did I attend last Thursday?", asked_at=ASKED)
        self.assertEqual(thursday.intent, "historical")
        self.assertIsNone(thursday.target_at)
        self.assertEqual(thursday.time_range, (
            datetime(2024, 3, 14, tzinfo=UTC), datetime(2024, 3, 15, tzinfo=UTC) - timedelta(microseconds=1),
        ))
        weeks = plan_query("Which film did I see two weeks ago?", asked_at=ASKED)
        self.assertEqual(weeks.intent, "historical")
        self.assertEqual(weeks.time_range, (
            datetime(2024, 3, 4, tzinfo=UTC), datetime(2024, 3, 11, tzinfo=UTC) - timedelta(microseconds=1),
        ))
        rolling = plan_query("How many workshops did I attend in the past three months?", asked_at=ASKED)
        self.assertEqual(rolling.intent, "aggregate")
        self.assertEqual(rolling.time_range, (datetime(2023, 12, 20, 12, tzinfo=UTC), ASKED))
        month = plan_query("Which workshops did I attend in December?", asked_at=ASKED)
        self.assertEqual(month.intent, "historical")
        self.assertEqual(month.time_range, (
            datetime(2023, 12, 1, tzinfo=UTC), datetime(2024, 1, 1, tzinfo=UTC) - timedelta(microseconds=1),
        ))
        upcoming = plan_query("Which workshop will I attend in December?", asked_at=ASKED)
        self.assertIsNone(upcoming.time_range)

    def test_ambiguous_multi_anchor_lists_are_not_split(self):
        plan = plan_query("How many days between visiting Alice and Bob and returning home?", asked_at=ASKED)
        self.assertEqual(plan.intent, "temporal_relation")
        self.assertFalse(plan.subqueries)

    def test_calendar_month_and_week_use_calendar_boundaries(self):
        month = plan_query("How many plants did I acquire last month?", asked_at=ASKED)
        self.assertEqual(month.intent, "aggregate")
        self.assertIsNone(month.target_at)
        self.assertEqual(month.time_range, (
            datetime(2024, 2, 1, tzinfo=UTC), datetime(2024, 3, 1, tzinfo=UTC) - timedelta(microseconds=1),
        ))
        week = plan_query("Which shoes did I clean last week?", asked_at=ASKED)
        self.assertEqual(week.time_range, (
            datetime(2024, 3, 11, tzinfo=UTC), datetime(2024, 3, 18, tzinfo=UTC) - timedelta(microseconds=1),
        ))

    def test_numbered_rolling_period_preserves_the_question_time(self):
        plan = plan_query("How many films did I watch in the last 3 months?", asked_at=ASKED)
        self.assertEqual(plan.time_range, (datetime(2023, 12, 20, 12, tzinfo=UTC), ASKED))
        clamped = plan_query("How many trips in the past 1 month?", asked_at=datetime(2024, 3, 31, 12, tzinfo=UTC))
        self.assertEqual(clamped.time_range[0], datetime(2024, 2, 29, 12, tzinfo=UTC))

    def test_iso_date_and_strict_before_have_different_boundaries(self):
        on = plan_query("Which editor did I use on 2023-05-25?", asked_at=ASKED)
        before = plan_query("Which editor did I use before 2023-05-25?", asked_at=ASKED)
        self.assertEqual(on.target_at, OLD + timedelta(days=1) - timedelta(microseconds=1))
        self.assertEqual(before.target_at, OLD - timedelta(microseconds=1))
        self.assertEqual(on.intent, "historical")
        self.assertIsNone(before.time_range)

    def test_yesterday_uses_supplied_timezone(self):
        zone = timezone(timedelta(hours=8))
        asked = ASKED.replace(tzinfo=zone)
        plan = plan_query("What was my status yesterday?", asked_at=asked)
        self.assertEqual(plan.time_range[0], datetime(2024, 3, 19, tzinfo=zone))
        self.assertEqual(plan.target_at.utcoffset(), timedelta(hours=8))

    def test_unresolved_dates_and_scope_are_not_invented(self):
        for question in (
            "How many babies were born in the last few months?",
            "What was my score on 2023-02-30?",
            "What happened between 2023-05-01 and 2023-05-30?",
            "Which editor do I use at work?",
            "How often do I play table tennis?",
        ):
            with self.subTest(question=question):
                plan = plan_query(question, asked_at=ASKED)
                self.assertIsNone(plan.target_at)
                self.assertIsNone(plan.time_range)
                self.assertIsNone(plan.context)
                self.assertIsNone(plan.query_object)

    def test_naive_question_time_is_rejected(self):
        with self.assertRaises(ValueError):
            plan_query("What is my status?", asked_at=ASKED.replace(tzinfo=None))

    def test_date_in_comparison_or_current_question_is_not_a_scalar_target(self):
        for question in (
            "Compare my current best time to my best on 2023-05-25.",
            "Where does Rachel, whom I met on 2023-05-25, currently work?",
        ):
            with self.subTest(question=question):
                self.assertIsNone(plan_query(question, asked_at=ASKED).target_at)


class SelectionV02Tests(unittest.TestCase):
    def select(self, facts, question, **options):
        defaults = {
            "as_of": ASKED, "context": {},
            "leads": {source: n for n, fact in enumerate(facts) for source in fact.evidence_ids},
        }
        defaults.update(options)
        return select_knowledge(facts, question, **defaults)

    def test_previously_recommended_keeps_single_supported_fact(self):
        fact = FactVersion("assistant", "book recommendation", "Book A", OLD, ("book-source",))
        result = self.select([fact], "What book did you previously recommend?")
        self.assertEqual(result.pairs, ((fact, None),))
        self.assertFalse(result.unsupported)

    def test_previous_company_question_keeps_current_employer(self):
        fact = FactVersion("Rachel", "employer", "CurrentCo", OLD, ("rachel-source",))
        result = self.select([fact], "What company is Rachel, an old colleague from my previous company, currently working at?")
        self.assertEqual(result.pairs, ((fact, None),))
        self.assertFalse(result.unsupported)

    def test_true_previous_5k_still_uses_old_value_and_its_sources(self):
        old = FactVersion("user", "5K personal best", "27:12", OLD, ("old-source",), valid_to=NEW)
        new = FactVersion("user", "5K personal best", "25:50", NEW, ("new-source",))
        result = self.select([old, new], "What was my previous 5K time?")
        self.assertEqual(result.pairs, ((old, None),))
        self.assertEqual(result.pairs[0][0].evidence_ids, ("old-source",))

    def test_explicit_as_of_is_not_overwritten_from_question(self):
        old = FactVersion("user", "editor", "A", OLD, ("a",), valid_to=NEW)
        new = FactVersion("user", "editor", "B", NEW, ("b",))
        result = self.select([old, new], "Which editor on 2024-01-01?", as_of=OLD)
        self.assertEqual(result.pairs, ((old, None),))

    def test_event_count_and_interval_keep_historical_sources_without_false_warning(self):
        old = FactVersion("user", "plants acquired", "one", OLD, ("first",), valid_to=NEW)
        new = FactVersion("user", "plants acquired", "two", NEW, ("second",))
        for question in (
            "How many plants did I acquire last month?",
            "How many days between buying the previous plant and buying the next plant?",
        ):
            with self.subTest(question=question):
                result = self.select([old, new], question)
                self.assertFalse(result.pairs)
                self.assertFalse(result.unsupported)
                self.assertEqual(set(result.evidence_ids), {"first", "second"})

    def test_period_query_does_not_assert_todays_value_for_the_whole_period(self):
        old = FactVersion("user", "shoes cleaned", "red pair", OLD, ("red",), valid_to=NEW)
        new = FactVersion("user", "shoes cleaned", "blue pair", NEW, ("blue",))
        result = self.select([old, new], "Which shoes did I clean last month?")
        self.assertFalse(result.pairs)
        self.assertFalse(result.unsupported)
        self.assertEqual(set(result.evidence_ids), {"red", "blue"})

    def test_unanchored_before_keeps_sources_instead_of_selecting_current(self):
        old = FactVersion("user", "editor", "A", OLD, ("a",), valid_to=NEW)
        new = FactVersion("user", "editor", "B", NEW, ("b",))
        result = self.select([old, new], "Which editor did I use before college?")
        self.assertFalse(result.pairs)
        self.assertFalse(result.unsupported)
        self.assertEqual(set(result.evidence_ids), {"a", "b"})

    def test_comparison_of_independent_objects_does_not_require_a_previous_version(self):
        fact = FactVersion("laptop", "weight", "1 kg", OLD, ("weight",))
        result = self.select([fact], "Compare laptop and tablet weights")
        self.assertEqual(result.pairs, ((fact, None),))
        self.assertFalse(result.unsupported)

    def test_distinct_sports_mismatch_in_both_directions_keeps_citations(self):
        for stored, requested in (("table tennis", "tennis"), ("tennis", "table tennis")):
            with self.subTest(stored=stored, requested=requested):
                fact = FactVersion("user", f"{stored} ranking", "champion", OLD, ("sport-source",))
                result = self.select([fact], f"What is my {requested} ranking?", query_object=requested)
                self.assertFalse(result.pairs)
                self.assertEqual(result.evidence_ids, ("sport-source",))
                self.assertTrue(result.unsupported)
                self.assertNotIn("false", " ".join(result.unsupported).lower())
                self.assertNotIn("do not play", " ".join(result.unsupported).lower())

    def test_independent_tennis_mention_and_punctuation_are_supported(self):
        for stored, requested in (("table-tennis ranking", "table tennis"), ("tennis and table tennis ranking", "tennis")):
            with self.subTest(stored=stored):
                fact = FactVersion("user", stored, "regional champion", OLD, ("sport-source",))
                result = self.select([fact], "What is my ranking?", query_object=requested)
                self.assertEqual(result.pairs, ((fact, None),))


if __name__ == "__main__":
    unittest.main()
