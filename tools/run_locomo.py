"""Read LoCoMo conversations and score categories 1–4 using unified-v1."""

from collections import Counter
from collections.abc import Iterator
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import unicodedata

from duetmem import Evidence


_ARTICLES = re.compile(r"\b(?:a|an|the)\b", re.IGNORECASE)
STAMP = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}[+-]\d{2}:\d{2}"
TURN_TIME = re.compile(
    rf"(?m)^(?P<prefix>- \[D\d+:\d+\] session \d+ turn \d+, )"
    rf"(?P<time>{STAMP})(?: \(about (?P<other>{STAMP})\))?(?=, \w+: )"
)
EVENT_TIME = re.compile(rf"(?m)^(?P<prefix>- \[[^\]\n]+/e\d+\] (?:noted )?)(?P<time>{STAMP})(?= )")
FACT_TIME = re.compile(
    rf"(?m)^(?P<prefix>- (?!\[)(?:Selected version: |Earlier version: )?[^|\n]+ \| [^\n]+? \(since )"
    rf"(?P<time>{STAMP})(?: until (?P<other>{STAMP}))?(?=; sources: [^)\n]+\)$)"
)


def source_calendar(context):
    """Restore the source calendar for structured timestamps stored as UTC instants."""
    def stamp(raw):
        return datetime.fromisoformat(raw).astimezone(timezone.utc).isoformat(timespec="minutes")

    def turn(match):
        about = match["other"]
        return match["prefix"] + stamp(match["time"]) + (f" (about {stamp(about)})" if about else "")

    def fact(match):
        until = match["other"]
        return match["prefix"] + stamp(match["time"]) + (f" until {stamp(until)}" if until else "")

    context = FACT_TIME.sub(fact, context)
    context = EVENT_TIME.sub(lambda match: match["prefix"] + stamp(match["time"]), context)
    return TURN_TIME.sub(turn, context)


def _sessions(conversation: dict) -> list[list[Evidence]]:
    numbers = sorted(
        int(key.removeprefix("session_")) for key in conversation if re.fullmatch(r"session_\d+", key)
    )
    if not numbers:
        raise ValueError("LoCoMo conversation has no numbered sessions")
    sessions = []
    seen = set()
    for number in numbers:
        key = f"session_{number}"
        when = datetime.strptime(conversation[f"{key}_date_time"], "%I:%M %p on %d %B, %Y")
        when = when.replace(tzinfo=timezone.utc)
        dialogue = []
        for index, turn in enumerate(conversation[key]):
            identifier = turn["dia_id"]
            if identifier in seen:
                raise ValueError("Duplicate dialogue ID in LoCoMo conversation")
            seen.add(identifier)
            if not isinstance(turn["text"], str) or not isinstance(turn["speaker"], str):
                raise ValueError(f"Invalid LoCoMo turn {index} in session {number}")
            text = f"{turn['speaker']}: {turn['text']}"
            if caption := turn.get("blip_caption"):
                text += f" (image description: {caption})"
            # Both speakers are firsthand sources. Preserve the name in the text.
            dialogue.append(Evidence(identifier, str(number), str(index), "user", text, when))
        if not dialogue:
            raise ValueError(f"Empty LoCoMo session {number}")
        sessions.append(dialogue)
    return sorted(sessions, key=lambda session: session[0].recorded_at)


def load(path: str | Path) -> Iterator[tuple[str, list[list[Evidence]], list[dict]]]:
    """Yield one bank per conversation, retaining the original unfiltered QA indices."""
    samples = json.loads(Path(path).read_bytes())
    if not isinstance(samples, list) or not samples:
        raise ValueError("Expected a nonempty list of LoCoMo samples")
    seen = set()
    for sample in samples:
        sample_id = sample["sample_id"]
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in seen:
            raise ValueError("Duplicate or invalid LoCoMo sample ID")
        seen.add(sample_id)
        sessions = _sessions(sample["conversation"])
        when = sessions[-1][0].recorded_at.strftime("%Y/%m/%d (%a) %H:%M")
        questions = []
        for index, row in enumerate(sample["qa"]):
            category = row["category"]
            if type(category) is not int or category not in range(1, 6):
                raise ValueError(f"Invalid category at QA index {index}")
            if category == 5:
                continue
            if not isinstance(row["question"], str) or not row["question"].strip():
                raise ValueError(f"Invalid question at QA index {index}")
            if type(row["answer"]) not in (str, int):
                raise ValueError(f"Invalid reference at QA index {index}")
            questions.append({
                "question_id": f"{sample_id}_qa_{index:04d}",
                "question": row["question"],
                "question_type": category,
                "question_date": when,
                "haystack_session_ids": [],
                "haystack_sessions": [],
                "answer": str(row["answer"]),
            })
        yield sample_id, sessions, questions


def _tokens(text: str) -> list[str]:
    if not isinstance(text, str):
        raise TypeError("Scoring requires string answers")
    words = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text.lower())
    return _ARTICLES.sub(" ", words).split()


def score(prediction: str, reference: str) -> dict[str, float]:
    """Return normalized exact match, multiset token F1 and unsmoothed BLEU-1."""
    pred, gold = _tokens(prediction), _tokens(reference)
    exact = float(pred == gold)
    if not pred or not gold:
        return {"em": exact, "f1": exact, "bleu1": 0.0}
    matches = sum((Counter(pred) & Counter(gold)).values())
    brevity = math.exp(min(0.0, 1 - len(gold) / len(pred)))
    return {
        "em": exact,
        "f1": 2 * matches / (len(pred) + len(gold)),
        "bleu1": matches / len(pred) * brevity,
    }
