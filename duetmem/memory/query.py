"""Conservative query plans made only from the question and its date.

No entity aliases, attribute names, or scope keys are inferred here. A missing
time is a retrieval hint to preserve evidence, not a claim that none exists.
"""

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from .models import require_timestamp


@dataclass(frozen=True)
class QueryPlan:
    intent: str
    target_at: datetime | None = None
    time_range: tuple[datetime, datetime] | None = None
    subqueries: tuple[str, ...] = ()
    context: dict[str, str] | None = None
    query_object: str | None = None


def query_intent(question: str) -> str:
    """Identify the operation requested, rather than any temporal word."""
    if not isinstance(question, str) or "\0" in question:
        raise ValueError("question must be text without null bytes")
    if re.search(r"\b(compared? to|compare|comparison)\b|前后变化|对比|相比", question, re.I):
        return "compare"
    if (
        re.search(r"\b(previously|before|earlier)\b", question, re.I)
        and re.search(r"\b(now|than|more frequently|less frequently)\b", question, re.I)
    ):
        return "compare"
    if re.search(r"\bwhen I (?:just )?started\b", question, re.I) and re.search(r"\bnow\b", question, re.I):
        return "compare"
    if re.search(r"\bhow (?:many (?:days?|weeks?|months?|years?|hours?)|long)\b", question, re.I):
        if re.search(r"\b(between|before|after|since|until)\b", question, re.I):
            return "temporal_relation"
    if re.search(r"\b(currently|now)\b|现在|目前", question, re.I) and not re.search(
        r"\b(since|between|before|last|past|during)\b", question, re.I
    ):
        return "current"
    # A count can be a single state. Only treat clear present-state predicates
    # as lookups here; questions about accumulated actions use the aggregate path.
    if re.search(
        r"^\s*how many\b.*\b(?:do I have\b(?!\s+to\b)|do I lead\b|do I need to reach\b|can I redeem\b)",
        question, re.I,
    ) and not re.search(r"\b(total|combined|since|between|before|last|past|during)\b", question, re.I):
        return "current"
    if re.search(r"^\s*(?:how many|what (?:is|was) (?:the )?(?:total|number)|list all)\b|一共|总共|多少次|列出所有", question, re.I):
        return "aggregate"
    # References to our conversation or something the assistant said are not
    # requests for a changed property value, even when phrased as "previous".
    if re.search(r"\b(?:previous|prior|earlier|last)\s+(?:chat|conversation|discussion|session|message)\b", question, re.I):
        return "recall"
    if re.search(r"\bpreviously\b", question, re.I) and re.search(
        r"\b(recommend\w*|suggest\w*|mention\w*|discuss\w*|explain\w*|told|said)\b", question, re.I
    ):
        return "recall"
    # A temporal adjective modifying the requested value is stronger than one
    # embedded in a description such as "a colleague from my previous company".
    if re.search(r"^\s*(?:what|which)\s+(?:(?:was|were|is|are)\s+)?(?:my|our|your|the)\s+(?:previous|prior|former)\s+", question, re.I):
        return "previous"
    if re.search(r"上一次|上一个|上一版", question):
        return "previous"
    if re.search(r"\bcurrently\b|现在|目前", question, re.I):
        return "current"
    if re.search(r"\b(changed|changes|change from)\b", question, re.I):
        return "compare"
    if re.search(r"\bhow often\b.*\bpreviously\s*[?.!]*$", question, re.I):
        return "previous"
    if re.search(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b|\b(?:last|past)\s+(?:(?:\d+|few)\s+)?(?:days?|weeks?|months?|years?)\b|\byesterday\b|昨天|上周|上个月|去年", question, re.I):
        return "historical"
    if re.search(r"\b(before|after|between|previous|previously|prior|last)\b|之前|以前", question, re.I):
        return "recall"
    return "current"


def _day(moment: datetime) -> tuple[datetime, datetime]:
    start = moment.replace(hour=0, minute=0, second=0, microsecond=0)
    return start, start + timedelta(days=1) - timedelta(microseconds=1)


def _months_before(moment: datetime, count: int) -> datetime:
    month = moment.year * 12 + moment.month - 1 - count
    year, index = divmod(month, 12)
    day = min(moment.day, calendar.monthrange(year, index + 1)[1])
    return moment.replace(year=year, month=index + 1, day=day)


def _time(question: str, asked_at: datetime) -> tuple[datetime | None, tuple[datetime, datetime] | None]:
    dates = list(re.finditer(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b", question))
    if len(dates) == 1:
        match = dates[0]
        try:
            when = datetime.strptime(match.group().replace("/", "-"), "%Y-%m-%d").replace(tzinfo=asked_at.tzinfo)
        except ValueError:
            return None, None
        before = question[:match.start()]
        if re.search(r"\b(?:before|prior to)\s*$|之前\s*$", before, re.I):
            return when - timedelta(microseconds=1), None
        if re.search(r"\b(?:on|as of|at)\s*$|(?:在|于|截至)\s*$", before, re.I):
            start, end = _day(when)
            return end, (start, end)
    # Bare calendar periods have a range, not a single effective instant.
    today, _ = _day(asked_at)
    if re.search(r"\byesterday\b|昨天", question, re.I):
        start, end = _day(today - timedelta(days=1))
        return end, (start, end)
    if re.search(r"\blast week\b|上周", question, re.I):
        end = today - timedelta(days=today.weekday())
        return None, (end - timedelta(days=7), end - timedelta(microseconds=1))
    if re.search(r"\blast month\b|上个月", question, re.I):
        end = today.replace(day=1)
        return None, (_months_before(end, 1), end - timedelta(microseconds=1))
    if re.search(r"\blast year\b|去年", question, re.I):
        end = today.replace(month=1, day=1)
        return None, (end.replace(year=end.year - 1), end - timedelta(microseconds=1))
    rolling = re.search(r"\b(?:past|last)\s+(\d+)\s+(days?|weeks?|months?)\b", question, re.I)
    if rolling:
        count = int(rolling[1])
        if not 1 <= count <= 120:
            return None, None
        unit = rolling[2].lower()
        start = (
            _months_before(asked_at, count) if unit.startswith("month")
            else asked_at - timedelta(days=count * (7 if unit.startswith("week") else 1))
        )
        return None, (start, asked_at)
    return None, None


def _anchors(question: str, intent: str) -> tuple[str, ...]:
    if intent != "temporal_relation":
        return ()
    match = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)[?!.]*$", question, re.I)
    if match and not re.search(r"\band\b", match[1] + " " + match[2], re.I):
        anchors = (match[1], match[2])
    else:
        # Both anchors are verbatim question spans. Do not generate inferred
        # event names from unresolved dates or an unbounded multi-item list.
        match = re.search(
            r"\b(?:days?|weeks?|months?|years?|hours?)\s+(?:before|after)\s+(.+?)\s+(?:did|had)\s+(.+?)[?!.]*$",
            question, re.I,
        )
        if not match:
            return ()
        anchors = (match[1], match[2])
    anchors = tuple(value.strip(" \t\r\n?!.") for value in anchors)
    if any(len(value.split()) < 2 for value in anchors) or anchors[0].casefold() == anchors[1].casefold():
        return ()
    return anchors


def plan_query(question: str, *, asked_at: datetime) -> QueryPlan:
    """Plan obvious dates and two event anchors without outside information.

    ``last week/month/year`` denotes the preceding calendar period; numbered
    ``last/past N`` periods are rolling. Missing or ambiguous dates stay None.
    A caller's explicit target time takes precedence over this optional plan.
    """
    require_timestamp(asked_at, "asked_at")
    intent = query_intent(question)
    target, interval = _time(question, asked_at)
    if intent in {"compare", "temporal_relation"}:
        # A date in a comparison denotes one side, not a replacement for now.
        target = None
    elif intent == "current" and re.search(r"\b(currently|now)\b|现在|目前", question, re.I):
        target = None
    if target is not None and intent in {"current", "recall"}:
        intent = "historical"
    return QueryPlan(intent, target, interval, _anchors(question, intent))
