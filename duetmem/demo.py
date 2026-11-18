import os
from datetime import datetime, timezone
from uuid import uuid4

from . import (
    DuetMem,
    Event,
    Evidence,
    FactRequirement,
    FactWrite,
    Observation,
    Outcome,
    Policy,
    PostgresStore,
    render,
)
from .providers import chat


def main() -> None:
    dsn = os.environ.get("DUETMEM_DSN")
    if not dsn:
        raise SystemExit(
            "Set DUETMEM_DSN to a PostgreSQL database with pgvector available."
        )

    store = PostgresStore(dsn)
    store.initialize()
    memory = DuetMem(store)
    bank = f"demo-{uuid4().hex}"
    may_25 = datetime(2023, 5, 25, 12, tzinfo=timezone.utc)
    may_27 = datetime(2023, 5, 27, 12, tzinfo=timezone.utc)
    may_28 = datetime(2023, 5, 28, 12, tzinfo=timezone.utc)
    may_29 = datetime(2023, 5, 29, 12, tzinfo=timezone.utc)
    may_30 = datetime(2023, 5, 30, 12, tzinfo=timezone.utc)

    for event_id, when, value in (
        ("run-1", may_25, "27:12"),
        ("run-2", may_27, "25:50"),
    ):
        evidence = Evidence(
            event_id, event_id, "1", "user", f"My 5K best is {value}.", when
        )
        claim = FactWrite("user", "5K best", value, when, (evidence.id,))
        memory.observe(
            bank,
            Observation(evidence.id, event_id, claim, source="explicit"),
            evidence=(evidence,),
        )
        race = Event(
            event_id,
            "user",
            f"Finished a charity 5K in {value}.",
            when,
            (evidence.id,),
            occurred_at=when,
            entities=("charity 5K",),
        )
        memory.retain(bank, events=(race,))

    memory.retain(
        bank,
        evidence=(
            Evidence(
                "preference", "editing", "1", "user", "I use Premiere Pro.", may_27
            ),
            Evidence(
                "recommendation",
                "editing",
                "2",
                "assistant",
                "Try the advanced Lumetri Color tutorials.",
                may_27,
            ),
            Evidence(
                "feedback",
                "editing",
                "3",
                "feedback",
                "Those tutorials fit my needs.",
                may_28,
            ),
        ),
        facts=(
            FactWrite(
                "user",
                "editing tool",
                "Premiere Pro",
                may_27,
                ("preference",),
                kind="preference",
            ),
        ),
        policies=(
            Policy(
                id="recommend-premiere",
                goal="editing resources",
                steps=("Rank advanced Premiere Pro tutorials first.",),
                evidence_ids=("preference", "recommendation", "feedback"),
                conditions={"audience": "self"},
                effects={"tool": "Premiere Pro"},
                requires_fact=FactRequirement("user", "editing tool", "Premiere Pro"),
                validated_by="feedback",
            ),
        ),
    )

    work_observations = (
        (
            "export-1",
            "work-edit-1",
            "1",
            "The work export used DaVinci Resolve.",
            may_29,
        ),
        (
            "export-1-example",
            "work-edit-1",
            "2",
            "The same work export ran in Resolve.",
            may_29,
        ),
        (
            "export-2",
            "work-edit-2",
            "1",
            "The next work edit also used DaVinci Resolve.",
            may_30,
        ),
    )
    print(f"Demo bank {bank}")
    for evidence_id, event_id, turn_id, text, when in work_observations:
        evidence = Evidence(evidence_id, event_id, turn_id, "tool", text, when)
        claim = FactWrite(
            "user",
            "editing tool",
            "DaVinci Resolve",
            when,
            (evidence_id,),
            scope={"project": "work"},
            kind="preference",
        )
        decision = memory.observe(
            bank, Observation(evidence_id, event_id, claim), evidence=(evidence,)
        )
        print(
            f"Editing observation {evidence_id}: {decision.status}, support {decision.support}"
        )

    previous = memory.recall(
        bank, "5K best", as_of=may_25, subject="user", attribute="5K best"
    )
    current = memory.recall(
        bank, "5K best", as_of=may_28, subject="user", attribute="5K best"
    )
    self_request = memory.recall(
        bank,
        "video editing",
        as_of=may_30,
        goal="editing resources",
        context={"audience": "self"},
        subject="user",
        attribute="editing tool",
    )
    work_request = memory.recall(
        bank,
        "video editing",
        as_of=may_30,
        goal="editing resources",
        context={"audience": "self", "project": "work"},
        subject="user",
        attribute="editing tool",
    )
    davinci_request = memory.recall(
        bank,
        "video editing",
        as_of=may_30,
        goal="editing resources",
        context={"audience": "self"},
        constraints={"audience": "colleague", "tool": "DaVinci Resolve"},
    )

    print(f"Historical 5K best {previous.facts[0].value}")
    print(f"Current 5K best {current.facts[0].value}")
    print(f"Default editing preference {self_request.facts[0].value}")
    print(
        "Editing advice for self", [policy.steps[0] for policy in self_request.policies]
    )
    print(f"Work editing preference {work_request.facts[0].value}")
    print("Policies matching the work preference", len(work_request.policies))
    print("Policies matching the colleague's request", len(davinci_request.policies))

    for number, when in enumerate((may_29, may_30), 1):
        complaint = Evidence(
            f"complaint-{number}",
            "editing",
            str(3 + number),
            "feedback",
            "Those tutorials were too basic.",
            when,
        )
        memory.record_outcome(
            bank,
            Outcome(complaint.id, "recommend-premiere", False, complaint.id),
            evidence=(complaint,),
        )
    after_failures = memory.recall(
        bank,
        "video editing",
        as_of=may_30,
        goal="editing resources",
        context={"audience": "self"},
    )
    print("Editing advice after two failed uses", len(after_failures.policies))

    races = memory.recall(bank, "charity 5K", as_of=may_28, token_budget=120)
    print("Working memory for a question about the charity 5K")
    print(render(races))
    print("Records left out by the token budget", races.dropped)

    url, model = os.environ.get("DUETMEM_LLM_URL"), os.environ.get("DUETMEM_LLM_MODEL")
    if not (url and model):
        print("Set DUETMEM_LLM_URL and DUETMEM_LLM_MODEL to also read a conversation.")
        return
    reader = DuetMem(
        store, complete=chat(url, model, os.environ.get("DUETMEM_LLM_KEY", ""))
    )
    talk = [
        Evidence(f"talk-{number}", "talk", str(number), role, text, may_30)
        for number, (role, text) in enumerate(
            (
                ("user", "I just ran the charity 5K in 25:50, my best so far."),
                ("assistant", "Congratulations. What is your next target?"),
                ("user", "I want to get under 25 minutes by autumn."),
            ),
            1,
        )
    ]
    report = reader.ingest(f"{bank}-talk", talk)
    print("Update decisions", [decision.status for decision in report.decisions])
    print("Refused records", list(report.refused))
    print(render(reader.recall(f"{bank}-talk", "5K time", as_of=may_30)))


if __name__ == "__main__":
    main()
