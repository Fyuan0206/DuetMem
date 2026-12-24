"""Eight CPU-only selector fixtures; these are not benchmark answers."""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
import argparse

from duetmem import DuetMem, Evidence, FactWrite, render
from .protocol import write_json


def cases():
    def day(n):
        return datetime(2023, 5, n, tzinfo=timezone.utc)

    evidence = (
        Evidence("old", "run-1", "0", "user", "My achieved 5K best is 27:12.", day(1)),
        Evidence("new", "run-2", "0", "user", "My achieved 5K best is now 25:50.", day(10)),
        Evidence("goal", "run-3", "0", "user", "My future 5K target is 23:00.", day(15)),
    )
    old = FactWrite("user", "5K best", "27:12", day(1), ("old",), kind="state")
    new = FactWrite("user", "5K best", "25:50", day(10), ("new",), kind="state")
    goal = FactWrite("user", "5K best", "23:00", day(15), ("goal",), kind="goal")
    standard = {"sources": evidence, "facts": (old, new), "as_of": day(20),
                "query": "What is my 5K best?", "expected": {"raw": [], "latest": ["25:50"], "duetmem": ["25:50"]}}
    default = FactWrite("user", "editor", "Premiere", day(1), ("old",), kind="preference")
    work = FactWrite("user", "editor", "DaVinci", day(10), ("new",), scope={"project": "work"}, kind="preference")
    return [
        {**standard, "name": "current_value"},
        {**standard, "name": "historical_date", "as_of": day(5),
         "expected": {"raw": [], "latest": ["27:12"], "duetmem": ["27:12"]}},
        {**standard, "name": "previous_different", "query": "What was my previous 5K best?",
         "expected": {"raw": [], "latest": ["25:50"], "duetmem": ["27:12"]}},
        {**standard, "name": "achieved_not_goal", "facts": (old, new, goal),
         "expected": {"raw": [], "latest": ["23:00"], "duetmem": ["25:50"]}},
        {**standard, "name": "default_not_work_branch", "facts": (default, work), "query": "Which editor?",
         "expected": {"raw": [], "latest": ["DaVinci"], "duetmem": ["Premiere"]}},
        {**standard, "name": "work_branch", "facts": (default, work), "query": "Which editor?",
         "options": {"context": {"project": "work"}},
         "expected": {"raw": [], "latest": ["DaVinci"], "duetmem": ["DaVinci"]}},
        {**standard, "name": "equal_time_conflict", "facts": (new, replace(new, value="24:00", evidence_ids=("old",))),
         "expected": {"raw": [], "latest": [], "duetmem": []}},
        {**standard, "name": "unsupported_object", "options": {"query_object": "swimming"},
         "expected": {"raw": [], "latest": ["25:50"], "duetmem": []}},
    ]


def smoke():
    result = []
    memory = DuetMem(None, count_tokens=len)
    for case in cases():
        outcomes = {}
        for arm in ("raw", "latest", "duetmem"):
            recalled = memory.recall_from_candidates(
                "fixture", case["query"], case["sources"], case["facts"], as_of=case["as_of"],
                token_budget=10000, arm=arm, **case.get("options", {}),
            )
            values = [fact.value for fact in recalled.facts]
            assert values == case["expected"][arm], (case["name"], arm, values)
            sources = {item.id for item in recalled.evidence}
            assert all(set(fact.evidence_ids) <= sources for fact in recalled.facts)
            assert len(render(recalled)) <= 10000
            outcomes[arm] = {"values": values, "source_ids": sorted(sources),
                             "unsupported": list(recalled.unsupported)}
        result.append({"fixture": case["name"], "passed": True, "arms": outcomes})
    return {"kind": "deterministic CPU engineering fixtures", "fixtures": len(result),
            "passed": len(result), "model_calls": 0, "database_calls": 0,
            "answer_accuracy": None, "results": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = smoke()
    if args.output:
        write_json(args.output, report)
    print(f"{report['passed']}/{report['fixtures']} CPU fixtures passed; no benchmark accuracy computed")
