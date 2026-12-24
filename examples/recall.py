"""Run two queries over the same facts without a database, tokens or an API."""

from datetime import UTC, datetime

from duetmem import DuetMem, Evidence, FactWrite, render


def main():
    first = datetime(2026, 5, 1, tzinfo=UTC)
    second = datetime(2026, 5, 10, tzinfo=UTC)
    turns = [
        Evidence("r1", "run1", "0", "user", "My 5K best is 27:12.", first),
        Evidence("r2", "run2", "0", "user", "My 5K best is now 25:50.", second),
    ]
    facts = [
        FactWrite("user", "5K best", "27:12", first, ("r1",), kind="state"),
        FactWrite("user", "5K best", "25:50", second, ("r2",), kind="state"),
    ]
    memory = DuetMem(None)
    for question in ("What is my 5K best?", "What was my previous 5K best?"):
        result = memory.recall_from_candidates(
            "runner", question, turns, facts, as_of=second, token_budget=300,
        )
        print(question, result.facts[0].value)
        print(render(result), end="\n\n")


if __name__ == "__main__":
    main()
