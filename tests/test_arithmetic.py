import json
import unittest
from dataclasses import replace
from datetime import UTC, datetime

from duetmem.memory.arithmetic import (
    arithmetic_binding_messages, arithmetic_binding_retry, arithmetic_messages, arithmetic_spec, evaluate_arithmetic,
    evaluate_bound_arithmetic, rank_operand_sources,
)
from duetmem.memory.models import Evidence


WHEN = datetime(2023, 5, 29, tzinfo=UTC)


def source(identifier, text, role="user"):
    return Evidence(identifier, identifier, "0", role, text, WHEN)


def operand(source_id, quote, item, amount, *, slot=None, group=None):
    return dict(source_id=source_id, quote=quote, item=item, amount=amount, slot=slot, group=group)


def bind(plan, question, turns, slots):
    request = json.loads(arithmetic_binding_messages(plan, question, turns)[1]["content"])
    bindings = [{"mention_id": mention["id"], "slot": slots[mention["source_id"]]}
                for mention in request["mentions"] if mention["source_id"] in slots]
    return evaluate_bound_arithmetic(plan, question, turns, {"bindings": bindings})


class ArithmeticTests(unittest.TestCase):
    def test_retry_requires_visible_firsthand_support_for_each_price(self):
        question = "What is the total amount I spent on pencils and paper?"
        plan = arithmetic_spec(question, intent="aggregate")
        pencils = source("p", "I bought pencils for $4.")
        paper = source("q", "I paid $7 for paper.")
        pencils_op = operand("p", pencils.text, "pencils", "$4", slot=0)
        baseline = evaluate_arithmetic(plan, question, [pencils], {"operands": [pencils_op]})
        for other in [replace(paper, role="assistant"), source("other", "My notebook cost $7.")]:
            self.assertIsNone(arithmetic_binding_retry(plan, question, [pencils, other], baseline))
        messages, parse = arithmetic_binding_retry(plan, question, [pencils, paper], baseline)
        choices = json.loads(messages[1]["content"])["mentions"]
        bindings = [{"mention_id": mention["id"], "slot": slot} for slot, mention in enumerate(choices)]
        complete = parse(json.dumps({"bindings": bindings}))
        self.assertEqual((complete.value, complete.evidence_ids), ("11", ("p", "q")))
        self.assertIsNone(arithmetic_binding_retry(plan, question, [pencils, paper], complete))
        self.assertIsNone(parse("malformed"))
        self.assertIsNone(parse(json.dumps({"bindings": bindings[:1]})))
        duplicate = dict(bindings[0], slot=1)
        self.assertIsNone(parse(json.dumps({"bindings": bindings + [duplicate]})))

    def test_retry_cannot_replace_an_existing_amount_or_mix_currencies(self):
        question = "What is the total amount I spent on pencils and paper?"
        plan = arithmetic_spec(question, intent="aggregate")
        pencils = source("p", "I spent $4 on pencils.")
        other = source("earlier", "I paid $9 for pencils.")
        paper = source("q", "I paid $7 for paper.")
        baseline = evaluate_arithmetic(plan, question, [pencils], {"operands": [
            operand("p", pencils.text, "pencils", "$4", slot=0),
        ]})
        for sources in ([other, paper], [pencils, replace(paper, text="I paid 7 EUR for paper.")]):
            self.assertIsNone(arithmetic_binding_retry(plan, question, sources, baseline))
        # Even an empty first extraction cannot let a later selector choose
        # one of two different visible prices for the same operand.
        empty = evaluate_arithmetic(plan, question, [pencils, other, paper], {"operands": []})
        self.assertIsNone(arithmetic_binding_retry(plan, question, [pencils, other, paper], empty))

    def test_retry_sum_requires_the_users_own_transaction(self):
        question = "What is the total amount I spent on pencils and paper?"
        plan = arithmetic_spec(question, intent="aggregate")
        paper = source("paper", "I paid $7 for paper.")
        base = evaluate_arithmetic(plan, question, [paper], {"operands": []})
        for statement in ["My sister paid $4 for pencils.", "I didn't pay $4 for pencils.",
                          "I got a refund of $4 for pencils.", "The store advertised pencils priced at $4.",
                          "I saved $4 on pencils I bought.", "My uncle says I paid $4 for pencils."]:
            with self.subTest(statement=statement):
                turns = [source("pencils", statement), paper]
                self.assertIsNone(arithmetic_binding_retry(plan, question, turns, base))
        # The model may select an ineligible span even with another source
        # proving the same amount. The answer must cite a qualifying source.
        turns = [source("actual", "I bought pencils for $4."), paper, source("other", "My sister paid $4 for pencils.")]
        _, parse = arithmetic_binding_retry(plan, question, turns, base)
        self.assertIsNone(parse(json.dumps({"bindings": [
            {"mention_id": "m3", "slot": 0}, {"mention_id": "m2", "slot": 1},
        ]})))

    def test_retry_requires_the_requested_occasion_and_past_event(self):
        question = "On my evening commute, how much more expensive was the taxi ride than the train fare?"
        plan = arithmetic_spec(question, intent="quantity_compare", subqueries=("the taxi ride", "the train fare"))
        train = source("train", "On my evening commute my train fare cost $10.")
        base = evaluate_arithmetic(plan, question, [train], {"operands": []})
        for statement in ["My airport taxi ride cost $30.", "On my evening commute my taxi ride next week will cost $30."]:
            self.assertIsNone(arithmetic_binding_retry(plan, question, [source("taxi", statement), train], base))
        taxi = source("taxi", "On my evening commute my taxi ride cost $30.")
        self.assertIsNotNone(arithmetic_binding_retry(plan, question, [taxi, train], base))

    def test_retry_only_promotes_full_group_inventory(self):
        question = "How many pens are there in total in both of my cases?"
        plan = arithmetic_spec(question, intent="aggregate")
        first = source("first", "My first case holds two black pens and a blue pen.")
        second = source("second", "My second case holds three red pens.")
        baseline = evaluate_arithmetic(plan, question, [first], {"operands": []})
        self.assertIsNone(arithmetic_binding_retry(plan, question, [first], baseline))
        messages, parse = arithmetic_binding_retry(plan, question, [first, second], baseline)
        mentions = json.loads(messages[1]["content"])["mentions"]
        bindings = [{"mention_id": mention["id"], "slot": None} for mention in mentions]
        self.assertIsNone(parse(json.dumps({"bindings": bindings[1:]})))
        self.assertEqual(parse(json.dumps({"bindings": bindings})).value, "6")
        partial = evaluate_arithmetic(plan, question, [second], {"operands": [
            operand("second", "three red pens", "red pens", "three", group="second case"),
        ]})
        for mixed in ["My first case holds two black pens and a yellow highlighter.",
                      "My first case holds two pen holders and a blue pen."]:
            self.assertIsNone(arithmetic_binding_retry(plan, question, [replace(first, text=mixed), second], partial))
            self.assertEqual((partial.status, partial.value), ("partial", "3"))
        open_question = "How many projects have I been working on simultaneously?"
        open_plan = arithmetic_spec(open_question, intent="aggregate")
        self.assertIsNone(arithmetic_binding_retry(open_plan, open_question, [first, second], baseline))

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
        question = "What is the total amount I spent on the leather satchel and high-end drawing products?"
        plan = arithmetic_spec(question, intent="aggregate")
        purse_quote = "a Brook satchel, which costed $800"
        skin_quote = "I invested $500 in high-end products"
        purse = source("purse", "For my course, I picked out " + purse_quote + ".")
        skin = source("skin", "What should I use for my drawing class? " + skin_quote + ".")
        purse_op = operand("purse", purse_quote, "Brook satchel", "$800", slot=0)
        skin_op = operand("skin", skin_quote, "high-end products", "$500", slot=1)
        result = evaluate_arithmetic(plan, question, [purse, skin], {"operands": [purse_op, skin_op, purse_op]})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("complete", "1300", ("purse", "skin")))
        self.assertIn("$1300", result.answer)

        result = evaluate_arithmetic(plan, question, [purse], {"operands": [purse_op, skin_op]})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("partial", "800", ("purse",)))
        self.assertIn("subtotal", result.answer)
        self.assertIn("No verified value for high-end drawing", result.answer)

        fake_value = dict(skin_op, amount="$50")
        result = evaluate_arithmetic(plan, question, [purse, skin], {"operands": [purse_op, fake_value]})
        self.assertEqual((result.status, result.value), ("partial", "800"))

        conflict = source("other", "A Brook satchel cost $900.")
        conflicting_op = operand("other", conflict.text, "Brook satchel", "$900", slot=0)
        result = evaluate_arithmetic(
            plan, question, [purse, skin, conflict], {"operands": [purse_op, skin_op, conflicting_op]},
        )
        self.assertEqual((result.status, result.value), ("partial", "500"))
        self.assertTrue(any("Conflicting" in gap for gap in result.gaps))

    def test_inventory_sum_checks_both_groups_and_all_list_members(self):
        question = "How many fish are swimming across both of my aquariums in total?"
        plan = arithmetic_spec(question, intent="aggregate")
        large = source(
            "large",
            "The 20-gallon tank currently has 10 ruby barbs, 5 silver rasboras, and a small spotted loach.",
        )
        small = source("small", "I cleaned the 10-gallon tank, which has my betta fish, Scout.")
        turns = [large, small]
        rows = [
            operand("large", "10 ruby barbs", "ruby barbs", "10", group="20-gallon tank"),
            operand("large", "5 silver rasboras", "silver rasboras", "5", group="20-gallon tank"),
            operand("large", "a small spotted loach", "small spotted loach", None, group="20-gallon tank"),
            operand("small", "my betta fish, Scout", "betta fish, Scout", None, group="10-gallon tank"),
        ]
        result = evaluate_arithmetic(plan, question, turns, {"operands": rows})
        self.assertEqual((result.status, result.value), ("complete", "17"))
        incomplete = evaluate_arithmetic(plan, question, turns, {"operands": rows[1:]})
        self.assertEqual((incomplete.status, incomplete.value), ("partial", "7"))
        incomplete = evaluate_arithmetic(plan, question, [large], {"operands": rows})
        self.assertEqual((incomplete.status, incomplete.value), ("partial", "16"))

    def test_count_excludes_thesis_and_qualifies_open_scope(self):
        question = "How many projects do I manage concurrently, other than my thesis?"
        plan = arithmetic_spec(question, intent="aggregate")
        thesis = source("thesis", "I am working on a thesis project.")
        mining = source("mining", "My Data Mining project is keeping me busy.")
        database = source(
            "database", "I am also juggling a group project in Database Systems.",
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
        question = "On my evening commute, how much more expensive was the taxi ride than the train fare?"
        plan = arithmetic_spec(question, intent="quantity_compare", subqueries=("the taxi ride", "the train fare"))
        taxi = source("taxi", "I had to take a taxi, which cost me $12.")
        train = source("train", "My daily train fare is actually $6.")
        taxi_op = operand("taxi", taxi.text, "taxi", "$12", slot=0)
        train_op = operand("train", train.text, "train fare", "$6", slot=1)
        result = evaluate_arithmetic(plan, question, [taxi, train], {"operands": [train_op, taxi_op]})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("complete", "6", ("taxi", "train")))
        self.assertIn("$6 more than the train fare", result.answer)

        question = "How much could I save by using the bus from the pier to the station rather than a taxi?"
        plan = arithmetic_spec(question, intent="quantity_compare")
        from_pier = source("taxi", "A taxi would cost around $60 from the pier.")
        missing = evaluate_arithmetic(plan, question, [from_pier], {"operands": [
            operand("taxi", from_pier.text, "taxi", "$60", slot=1),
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
        # A JSON number is normalized to text, but it still has to match the
        # currency-marked amount in the quote, so this row is skipped rather
        # than failing the whole extraction.
        numeric_amount = evaluate_arithmetic(plan, question, [coffee], {"operands": [dict(first, amount=10)]})
        self.assertEqual((numeric_amount.status, numeric_amount.value), ("insufficient", None))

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

    def test_bound_amounts_use_original_spans_for_sum_and_commute_difference(self):
        satchel = source("satchel", "I recently treated myself to a Brook satchel, which costed $800.")
        drawing = source("drawing", "Can you help me plan my drawing lessons? "
                         "I invested $500 in high-end products.")
        question = "What is the total amount I spent on the leather satchel and high-end drawing products?"
        plan = arithmetic_spec(question, intent="aggregate")
        result = bind(plan, question, [satchel, drawing], {"satchel": 0, "drawing": 1})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("complete", "1300", ("satchel", "drawing")))
        original = "[Original] exact turn block"
        prompt = arithmetic_binding_messages(plan, question, [satchel, drawing], context=original)
        self.assertTrue(prompt[1]["content"].endswith("\n\nMemory:\n" + original))

        taxi = source("taxi", "I missed my train by five minutes and had to take a taxi, which cost me $12.")
        train = source("train", "I checked my receipts. My evening train fare is $6. Would walking instead make "
                                "a difference to my budget?")
        question = "On my evening commute, how much more expensive was the taxi ride than the train fare?"
        plan = arithmetic_spec(question, intent="quantity_compare", subqueries=("the taxi ride", "the train fare"))
        result = bind(plan, question, [taxi, train], {"taxi": 0, "train": 1})
        self.assertEqual((result.status, result.value), ("complete", "6"))

    def test_bound_inventory_preserves_names_and_requires_each_group(self):
        question = "How many fish are swimming across both of my aquariums in total?"
        plan = arithmetic_spec(question, intent="aggregate")
        large = source("large", "My new 20-gallon tank currently has 10 ruby barbs, "
                       "5 silver rasboras, and a small spotted loach.")
        small = source("small", "My older 10-gallon tank has my betta fish, Scout.")
        turns = [large, small]
        result = bind(plan, question, turns, {"large": None, "small": None})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("complete", "17", ("large", "small")))
        partial = bind(plan, question, turns, {"large": None})
        self.assertEqual((partial.status, partial.value), ("partial", "16"))
        request = json.loads(arithmetic_binding_messages(plan, question, turns)[1]["content"])
        by_id = {turn.id: turn for turn in turns}
        for mention in request["mentions"]:
            self.assertEqual(by_id[mention["source_id"]].text[mention["start"]:mention["end"]], mention["text"])

    def test_bound_mortgage_limit_requires_confirmed_preapproval(self):
        question = "How much more was the pre-approval amount compared to the final sale price of the condo?"
        plan = arithmetic_spec(question, intent="quantity_compare",
                               subqueries=("the pre-approval amount", "the final sale price of the condo"))
        approved = source("approved", "I was pre-approved yesterday and the bank confirmed "
                          "I can borrow up to $350,000.")
        sale = source("sale", "For this condo, the final sale price was $325,000.")
        result = bind(plan, question, [approved, sale], {"approved": 0, "sale": 1})
        self.assertEqual((result.status, result.value), ("complete", "25000"))
        self.assertIn("$25000 higher", result.answer)
        request = replace(approved, text="If I got pre-approved for a mortgage, I could borrow up to $350,000.")
        insufficient = bind(plan, question, [request, sale], {"approved": 0, "sale": 1})
        self.assertEqual((insufficient.status, insufficient.value), ("insufficient", None))
        fee = replace(approved, text="The pre-approval fee costs $350.")
        insufficient = bind(plan, question, [fee, sale], {"approved": 0, "sale": 1})
        self.assertEqual(insufficient.evidence_ids, ("sale",))

    def test_bound_fare_preserves_approximation_and_does_not_invent_bus_price(self):
        taxi = source("taxi", "I was told that taking a taxi from the pier to the station would cost around $60.")
        train = source("train", "About taking the train from the pier to the station, my cousin said it is "
                                "roughly $10.")
        question = "How much could I save by using the train from the pier to the station rather than a taxi?"
        plan = arithmetic_spec(question, intent="quantity_compare")
        result = bind(plan, question, [train, taxi], {"train": 0, "taxi": 1})
        self.assertEqual((result.status, result.value), ("complete", "50"))
        self.assertIn("about $50", result.answer)
        reversed_trip = replace(taxi, text="My taxi from the station to the pier costs $60.")
        result = bind(plan, question, [train, reversed_trip], {"train": 0, "taxi": 1})
        self.assertEqual((result.status, result.value), ("insufficient", None))
        self.assertTrue(any("requested route" in gap for gap in result.gaps))
        baggage = replace(train, text="About taking the train from the pier to the station, I asked about the "
                                      "luggage fee, my cousin said it is roughly $10.")
        result = bind(plan, question, [baggage, taxi], {"train": 0, "taxi": 1})
        self.assertEqual((result.status, result.value), ("insufficient", None))

        question = question.replace("train", "bus")
        plan = arithmetic_spec(question, intent="quantity_compare")
        bus = source("bus", "The Harbor Bus costs $10.", role="assistant")
        result = bind(plan, question, [train, taxi, bus], {"train": 0, "taxi": 1, "bus": 0})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("insufficient", None, ("taxi",)))
        self.assertIn("No verified value for the bus", result.answer)

    def test_bound_mentions_reject_unknown_id_wrong_slot_and_unrelated_amount(self):
        question = "What is the total amount I spent on camera and handbag?"
        plan = arithmetic_spec(question, intent="aggregate")
        store = source("store", "I bought a $500 camera and a handbag.")
        bindings = [{"mention_id": "m999", "slot": 0}, {"mention_id": "m1", "slot": 7},
                    {"mention_id": "m1", "slot": 1}, {"mention_id": "m1", "slot": 0}]
        result = evaluate_bound_arithmetic(plan, question, [store], {"bindings": bindings})
        self.assertEqual((result.status, result.value), ("partial", "500"))
        self.assertTrue(any("unknown mention" in gap for gap in result.gaps))
        self.assertTrue(any("slot 7 is invalid" in gap for gap in result.gaps))
        self.assertTrue(any("amount is not bound" in gap for gap in result.gaps))
        jointly_priced = replace(store, text="I bought a camera and a handbag for $500.")
        result = bind(plan, question, [jointly_priced], {"store": 1})
        self.assertEqual((result.status, result.value), ("insufficient", None))

    def test_plain_count_adds_distinct_enumerated_inventory_entries(self):
        question = "How many collectible items do I own in total?"
        plan = arithmetic_spec(question, intent="aggregate", extended=True)
        self.assertEqual((plan.operation, plan.counted), ("count", "collectible items"))
        turns = [
            source("records", "I have 57 collectible records."),
            source("figurines", "I have 12 collectible figurines."),
            source("coins", "I have 25 collectible coins."),
            source("books", "I have 5 collectible books."),
        ]
        rows = [
            operand("records", turns[0].text, "collectible records", "57"),
            operand("figurines", turns[1].text, "collectible figurines", "12"),
            operand("coins", turns[2].text, "collectible coins", "25"),
            operand("books", turns[3].text, "collectible books", "5"),
        ]
        result = evaluate_arithmetic(plan, question, turns, {"operands": rows})
        self.assertEqual((result.status, result.value, result.unit), ("complete", "99", "count"))
        self.assertEqual(result.evidence_ids, ("records", "figurines", "coins", "books"))

    def test_sum_all_adds_repeated_purchases_of_one_requested_subject(self):
        question = "How much have I spent on presents for my aunt?"
        plan = arithmetic_spec(question, intent="aggregate", extended=True)
        self.assertEqual((plan.operation, plan.items), ("sum_all", ("presents for my aunt",)))
        turns = [
            source("necklace", "I bought a necklace for my aunt's birthday for $100."),
            source("bracelet", "I paid $200 for a bracelet for my aunt."),
        ]
        rows = [
            operand("necklace", turns[0].text, "necklace", "$100"),
            operand("bracelet", turns[1].text, "bracelet", "$200"),
        ]
        result = evaluate_arithmetic(plan, question, turns, {"operands": rows})
        self.assertEqual((result.status, result.value, result.unit), ("complete", "300", "$"))
        self.assertEqual(result.evidence_ids, ("necklace", "bracelet"))

    def test_sum_all_does_not_activate_when_each_unit_is_requested(self):
        self.assertIsNone(arithmetic_spec("How much did I spend on each coffee mug?", intent="aggregate", extended=True))

    def test_sum_all_without_verified_amounts_is_insufficient(self):
        question = "How much have I spent on presents for my aunt?"
        plan = arithmetic_spec(question, intent="aggregate", extended=True)
        result = evaluate_arithmetic(plan, question, [], {"operands": []})
        self.assertEqual((result.status, result.value, result.operands), ("insufficient", None, ()))

    def test_sum_all_uses_session_topic_when_the_quote_is_a_detail(self):
        question = "How much total money have I spent on bike repairs since the start of the year?"
        period = (datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 5, 29, tzinfo=UTC))
        plan = arithmetic_spec(question, intent="aggregate", extended=True, time_range=period)
        context = Evidence("ctx", "s1", "0", "user", "My bike has needed a lot of repairs.", datetime(2023, 1, 5, tzinfo=UTC))
        detail = Evidence("detail", "s1", "1", "user", "I paid $45 for a chain replacement.", datetime(2023, 2, 1, tzinfo=UTC))
        result = evaluate_arithmetic(plan, question, [context, detail], {"operands": [
            operand("detail", detail.text, "chain replacement", "$45"),
        ]})
        self.assertEqual((result.status, result.value), ("complete", "45"))

    def test_period_scoped_count_filters_turns_outside_the_named_window(self):
        question = "How many recitals did I attend this year?"
        period = (datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 5, 29, tzinfo=UTC))
        plan = arithmetic_spec(question, intent="aggregate", extended=True, time_range=period)
        self.assertEqual((plan.operation, plan.period), ("count", period))
        inside = Evidence("inside", "inside", "0", "user", "I attended a recital in February.", datetime(2023, 2, 10, tzinfo=UTC))
        outside = Evidence("outside", "outside", "0", "user", "I attended a recital in December.", datetime(2022, 12, 10, tzinfo=UTC))
        result = evaluate_arithmetic(plan, question, [inside, outside], {"operands": [
            operand("inside", inside.text, "recital", None),
            operand("outside", outside.text, "recital", None),
        ]})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("complete", "1", ("inside",)))

    def test_event_relative_aggregation_requires_event_bounds(self):
        questions = [
            "How many concert posters did I buy in the first two months of collecting?",
            "How many properties did I view before making an offer?",
            "How many sketches have I finished since I started taking lessons?",
            "How much did I spend on repairs after the move?",
        ]
        for question in questions:
            with self.subTest(question=question):
                self.assertIsNone(arithmetic_spec(question, intent="aggregate", extended=True))

        # A resolved calendar window doesn't also establish the event bound.
        period = (datetime(2023, 4, 1, tzinfo=UTC), datetime(2023, 4, 30, tzinfo=UTC))
        question = "How many charity events did I attend last month before the marathon?"
        self.assertIsNone(arithmetic_spec(question, intent="aggregate", extended=True, time_range=period))

    def test_plain_count_ignores_slots_set_by_the_extraction(self):
        question = "How many tanks do I currently have?"
        plan = arithmetic_spec(question, intent="aggregate", extended=True)
        first = source("a", "I have a 20-gallon community tank.")
        second = source("b", "I set up a small 1-gallon tank for a friend's kid.")
        rows = [
            operand("a", first.text, "tank", "1", slot=0),
            operand("b", second.text, "tank", "1", slot=1),
        ]
        result = evaluate_arithmetic(plan, question, [first, second], {"operands": rows})
        self.assertEqual((result.status, result.value), ("complete", "2"))

    def test_missing_optional_operand_keys_are_filled_before_validation(self):
        question = "How much have I spent on presents for my aunt?"
        plan = arithmetic_spec(question, intent="aggregate", extended=True)
        first = source("a", "I bought a necklace for my aunt's birthday for $100.")
        second = source("b", "I paid $200 for a bracelet for my aunt.")
        rows = [
            {"source_id": "a", "quote": first.text, "item": "necklace", "amount": "$100"},
            {"source_id": "b", "quote": second.text, "item": "bracelet", "amount": "$200"},
        ]
        result = evaluate_arithmetic(plan, question, [first, second], {"operands": rows})
        self.assertEqual((result.status, result.value), ("complete", "300"))

    def test_period_scoped_sum_ignores_occurrences_before_the_window(self):
        question = "How much total money have I spent on bike repairs since the start of the year?"
        period = (datetime(2023, 1, 1, tzinfo=UTC), datetime(2023, 5, 29, tzinfo=UTC))
        plan = arithmetic_spec(question, intent="aggregate", extended=True, time_range=period)
        self.assertEqual((plan.operation, plan.items), ("sum_all", ("bike repairs",)))
        inside = Evidence("inside", "inside", "0", "user", "I spent $120 on bike repairs in March.", datetime(2023, 3, 2, tzinfo=UTC))
        outside = Evidence("outside", "outside", "0", "user", "I spent $80 on bike repairs last year.", datetime(2022, 8, 2, tzinfo=UTC))
        result = evaluate_arithmetic(plan, question, [inside, outside], {"operands": [
            operand("inside", inside.text, "bike repairs", "$120"),
            operand("outside", outside.text, "bike repairs", "$80"),
        ]})
        self.assertEqual((result.status, result.value, result.evidence_ids), ("complete", "120", ("inside",)))
