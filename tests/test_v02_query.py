import unittest
from datetime import datetime, timedelta, timezone

from duetmem.memory.models import FactVersion
from duetmem.memory.query import is_episodic_query, is_past_artifact_query, plan_query
from duetmem.memory.select import select_knowledge


UTC = timezone.utc
ASKED = datetime(2024, 3, 20, 12, tzinfo=UTC)
OLD = datetime(2023, 5, 25, tzinfo=UTC)
NEW = datetime(2023, 5, 27, tzinfo=UTC)


class QueryPlanTests(unittest.TestCase):
    def test_episodic_queries_require_a_personal_event_or_prior_artifact(self):
        for question, artifact in (
            ("Which workshop did I attend last Thursday?", False),
            ("How many times did I visit the library last month?", False),
            ("How many days passed between my weekend trip and my graduation ceremony?", False),
            ("Which did I buy first, the rice cooker or the coffee maker?", False),
            ("What was the first problem before my weekend trip?", False),
            ("Can you repeat the options from our prior conversation?", True),
            ("What book did you recommend for my upcoming trip?", True),
            ("What was the last entry on the list you generated for me?", True),
            ("我上周参加了哪场研讨会？", False),
            ("你上次推荐的电影是哪一部？", True),
        ):
            with self.subTest(question=question):
                self.assertTrue(is_episodic_query(question, plan=plan_query(question, asked_at=ASKED)))
                self.assertEqual(is_past_artifact_query(question), artifact)

    def test_episodic_gate_excludes_semantic_history_and_procedure_requests(self):
        for question in (
            "Where does Rachel, whom I met last year, currently work?",
            "Where did Mira move after her recent relocation for work?",
            "How old was I when my cousin Leo was born?",
            "What was my previous personal best for the lakeside swim?",
            "How many pages have I read so far?",
            "What day of the week did I meet with my previous tutor?",
            "How many hours have I spent on my painting?",
            "Where did I complete my degree in marine ecology?",
            "What should I buy now, after the router you recommended?",
            "What is the current price of the camera you recommended?",
            "Which of the laptops you recommended would work best for my new job?",
            "How much does the router you recommended cost?",
            "What steps did you recommend to fix the cabinet?",
            "Which sealant did you recommend for the vase?",
            "Which war happened first, World War I or the Korean War?",
            "Which workshop will I attend in December?",
            "How many bicycles do I currently own?",
            "我现在有几辆自行车？",
            "你上次推荐的操作步骤是什么？",
        ):
            with self.subTest(question=question):
                self.assertFalse(is_episodic_query(question, plan=plan_query(question, asked_at=ASKED)))
                self.assertFalse(is_past_artifact_query(question))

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
            "Which company is Rachel, my mentor at my previous company, currently working for?",
            asked_at=ASKED,
        )
        self.assertEqual(plan.intent, "current")

    def test_previous_property_and_comparison_are_distinct(self):
        self.assertEqual(plan_query("What was my previous 5K time?", asked_at=ASKED).intent, "previous")
        self.assertEqual(plan_query("How often did I play previously? How often do I play now?", asked_at=ASKED).intent, "compare")
        self.assertEqual(plan_query("How much faster was my run compared to my previous year's time?", asked_at=ASKED).intent, "compare")

    def test_quantity_snapshots_take_precedence_over_generic_counting(self):
        # Inventory counts are counted by the calculation path, so they are not
        # left on the plain recall prompt just because they mention the present.
        self.assertEqual(plan_query("How many guitars do I currently own?", asked_at=ASKED).intent, "current")
        self.assertEqual(plan_query("How many followers do I have now?", asked_at=ASKED).intent, "current")
        self.assertEqual(plan_query("How many coins do I have in my collection?", asked_at=ASKED).intent, "current")
        self.assertEqual(plan_query("How many pages have I read so far?", asked_at=ASKED).intent, "current")
        self.assertEqual(plan_query("How many coins did I own as of 2023-05-25?", asked_at=ASKED).intent,
                         "historical")
        self.assertEqual(plan_query("How many fish are currently in both aquariums?", asked_at=ASKED).intent,
                         "aggregate")
        self.assertEqual(plan_query("How many items do I need to pick up or return?", asked_at=ASKED).intent, "aggregate")
        self.assertEqual(plan_query("Did I increase the limit on the number of cups of coffee?", asked_at=ASKED).intent, "current")
        self.assertEqual(plan_query("How many engineers did I lead when I just started? How many do I lead now?", asked_at=ASKED).intent, "compare")

    def test_amount_duration_and_clock_questions_use_their_computation_paths(self):
        for question, intent in (
            ("How much have I spent on presents for my aunt?", "aggregate"),
            ("What is the approximate increase in newsletter subscribers I gained in three weeks?", "quantity_compare"),
            ("What is the average age of my nephews, my nieces, and me?", "aggregate"),
            ("How long have I been working at my current studio?", "temporal_relation"),
            ("How long had I been a member of 'Westside Chess' when I attended the tournament?", "temporal_relation"),
            ("How long did it take me to finish 'The Nightingale' and 'Sapiens' combined?", "aggregate"),
            ("What time did I reach the station on Friday?", "historical"),
        ):
            with self.subTest(question=question):
                self.assertEqual(plan_query(question, asked_at=ASKED).intent, intent)
        # A static property asked with "how long is" is not an event interval.
        self.assertEqual(plan_query("How long is my commute?", asked_at=ASKED).intent, "current")

    def test_two_event_anchors_are_verbatim_and_not_previous_values(self):
        question = "How many days passed between the day I boxed the previous exhibit and the day I shipped the frames?"
        plan = plan_query(question, asked_at=ASKED)
        self.assertEqual(plan.intent, "temporal_relation")
        self.assertEqual(plan.subqueries, (
            "the day I boxed the previous exhibit",
            "the day I shipped the frames",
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
            ("How many guitars do I own?", "current"),
        ):
            with self.subTest(question=question):
                self.assertEqual(plan_query(question, asked_at=ASKED).intent, intent)
        pair = plan_query("How much more expensive was the taxi ride than the train fare?", asked_at=ASKED)
        self.assertEqual(pair.subqueries, ("the taxi ride", "the train fare"))

    def test_combined_explicit_operands_use_separate_verbatim_anchors(self):
        for question, expected in (
            ("What is the total amount I spent on the leather satchel and high-end drawing products?",
             ("the leather satchel", "high-end drawing products")),
            ("What is the combined cost of the tickets and the hotel?", ("the tickets", "the hotel")),
            ("How much did I spend in total on food and lodging?", ("food", "lodging")),
        ):
            with self.subTest(question=question):
                plan = plan_query(question, asked_at=ASKED)
                self.assertEqual(plan.intent, "aggregate")
                self.assertEqual(plan.subqueries, expected)
        for question in (
            "How many fish are swimming across both of my aquariums in total?",
            "How many projects do I manage concurrently, other than my thesis?",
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
            "How much could I save by using the bus from the pier to the station rather than a taxi?",
            asked_at=ASKED,
        )
        self.assertEqual(plan.intent, "quantity_compare")
        self.assertEqual(plan.subqueries, ("the bus from the pier to the station", "a taxi"))

    def test_recommendation_request_differs_from_recall(self):
        for question, intent in (
            ("Can you suggest accessories for my camera?", "personalize"),
            ("My kitchen is messy again. Any tips?", "personalize"),
            ("What should I serve with my homegrown herbs?", "personalize"),
            ("My seedlings have been wilting lately. Do you think it could be the heat on my windowsill?", "personalize"),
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
        this_year = plan_query("How many recitals did I attend this year?", asked_at=ASKED)
        self.assertEqual(this_year.intent, "aggregate")
        self.assertEqual(this_year.time_range, (datetime(2024, 1, 1, tzinfo=UTC), ASKED))
        past_month = plan_query("How many outdoor concerts did I see in the past month?", asked_at=ASKED)
        self.assertEqual(past_month.intent, "aggregate")
        self.assertEqual(past_month.time_range, (
            datetime(2024, 2, 1, tzinfo=UTC), datetime(2024, 3, 1, tzinfo=UTC) - timedelta(microseconds=1),
        ))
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
        plan = plan_query("How many lectures did I attend in the last 3 months?", asked_at=ASKED)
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

    def test_structured_temporal_lookup_preserves_existing_calendar_bounds(self):
        date_question = "When did I submit my proposal for the winter exhibit?"
        self.assertEqual(plan_query(date_question, asked_at=ASKED).intent, "current")
        date_plan = plan_query(date_question, asked_at=ASKED, structured=True)
        self.assertEqual(date_plan.intent, "time_lookup")
        self.assertIsNone(date_plan.target_at)

        event_question = "Which novel did I finish a week ago?"
        historical = plan_query(event_question, asked_at=ASKED)
        event_plan = plan_query(event_question, asked_at=ASKED, structured=True)
        self.assertEqual(event_plan.intent, "time_lookup")
        self.assertEqual(event_plan.time_range, historical.time_range)
        self.assertEqual(event_plan.target_at, historical.target_at)

        state = plan_query("What was my status yesterday?", asked_at=ASKED, structured=True)
        self.assertEqual(state.intent, "historical")
        self.assertEqual(state.target_at.date(), (ASKED - timedelta(days=1)).date())

    def test_structured_combined_duration_preserves_two_titles(self):
        question = "How long did I take to finish 'The Last Ferry to Northport' and 'Brass Lanterns' combined?"
        self.assertEqual(plan_query(question, asked_at=ASKED).intent, "aggregate")
        plan = plan_query(question, asked_at=ASKED, structured=True)
        self.assertEqual(plan.intent, "aggregate")
        self.assertEqual(plan.subqueries, ("The Last Ferry to Northport", "Brass Lanterns"))

        ambiguous = "How long did I take to finish 'Book A' and 'Book B' and 'Book C' combined?"
        self.assertFalse(plan_query(ambiguous, asked_at=ASKED, structured=True).subqueries)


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
        result = self.select([fact], "Which company is Rachel, my mentor at my previous company, currently working for?")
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
