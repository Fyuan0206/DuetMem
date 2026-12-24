"""Conservative query plans made only from the question and its date.

No entity aliases, attribute names, or scope keys are inferred here. A missing
time is a retrieval hint to preserve evidence, not a claim that none exists.
"""

import calendar
import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from .models import require_timestamp


_TIME_UNIT = r"(?:days?|weeks?|months?|years?|hours?)"
_ORDER_WORD = r"(?:first|last|earliest|latest|earlier|later|most recent(?:ly)?)"
_ORDERED_EVENT_REFERENCE = re.compile(
    r"\s*(?:what|which)\s+(?:was|were|is|are)\s+"
    r"(?:(?:the|my|our|your)\s+)?(?:first|last|earliest|latest)\s+"
    r"([^,;:?!]+?)\s+(?:before|after)\s+"
    r"((?:the|my|our|your|its|his|her|their)\s+[^,;:?!]+?)[?!.]*\s*$",
    re.I,
)
_SMALL_NUMBERS = {word: number for number, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split()
)} | {"a": 1, "an": 1}
_PERIOD_COUNT = r"(?:\d{1,3}|" + "|".join(_SMALL_NUMBERS) + ")"
_WEEKDAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
_MONTHS = "january february march april may june july august september october november december".split()
_LAST_WEEKDAY = r"\blast (" + "|".join(_WEEKDAYS) + r")\b"
_NAMED_MONTH = r"\b(?:in|during) (" + "|".join(_MONTHS) + r")\b(?:\s+(\d{4})\b)?"
_AGO = rf"\b({_PERIOD_COUNT})\s+(days?|weeks?|months?)\s+ago\b"
_SINCE_START = r"\bsince the (?:start|beginning) of (?:the|this) (year|month|week)\b"
_PERIOD_REFERENCE = (
    rf"\b(?:last|past)\s+(?:(?:{_PERIOD_COUNT}|few)\s+)?(?:days?|weeks?|months?|years?)\b"
    rf"|{_AGO}|{_LAST_WEEKDAY}|{_SINCE_START}|上周|上个月|去年"
)
_WHEN_LOOKUP = re.compile(
    r"^\s*(?:when|(?:on\s+)?what\s+(?:date|day|time))\s+(?:did|was|were|have|has)\b",
    re.I,
)
_PAST_ACTION = re.compile(
    r"\b(?:did\s+(?:I|we|you)\s+(?:finish|read|see|watch|submit|clean|visit|attend|"
    r"receive|buy|meet|go|mention|start|take|do)|received|submitted|finished|started|"
    r"bought|visited|attended|mentioned|happened|occurred)\b",
    re.I,
)
_QUOTED_TITLE = r"""(?:'[^'\n]+'|"[^"\n]+"|‘[^’\n]+’|“[^”\n]+”)"""
_COMBINED_DURATION = re.compile(
    rf"""^\s*how (?:long|many {_TIME_UNIT})\b[^?!'"‘’“”]*?"""
    rf"({_QUOTED_TITLE})\s+and\s+({_QUOTED_TITLE})\s+combined[?!.]*\s*$",
    re.I,
)
_PAST_ARTIFACT = re.compile(
    r"\b(?:did you (?:previously |last )?(?:recommend|suggest|write|create|generate|list|rank|pick)"
    r"|you (?:previously |last )?(?:recommended|suggested|wrote|created|generated|listed|ranked|picked)"
    r"|we (?:talked about|discussed) last time)\b"
    r"|\b(?:repeat|retrieve|show me again)\b[^?!]*\b(?:previous|prior|earlier|last) "
    r"(?:chat|conversation|discussion|session|message)\b"
    r"|\b(?:previous|prior|earlier|last) (?:chat|conversation|discussion|message)\b"
    r"[^.?!]{0,100}\b(?:list|sheet|schedule|table|song|poem|story|draft)\b"
    r"|(?:你|您)(?:上次|之前|先前)(?:推荐|生成|编写|写|列出)的",
    re.I,
)
_INSTRUCTION_FOCUS = re.compile(
    r"\b(?:how (?:can|do|should) (?:I|we)|(?:what|which) (?:(?:are|were|is|was) )?(?:the )?"
    r"(?:steps|instructions|methods?|techniques?|recipe|materials?|settings?|tools?|adhesive|sealant))\b"
    r"|(?:操作步骤|操作方法|配置方法|怎么做)",
    re.I,
)
_NON_EPISODIC_FOCUS = re.compile(
    r"^\s*(?:how (?:often|old|can|should|do)\b|what (?:should|would) (?:I|we)\b"
    r"|how much (?:does|do|will)\b|what (?:is|are) (?:the |its |my |their )?(?:current|latest)\b"
    r"|where (?:is|are)\b[^.?!]*\b(?:now|currently)\b"
    r"|(?:what|which)\b[^.?!]*\b(?:should (?:I|we)|would (?:work|serve|be))\b"
    r"|how long (?:have|had|has)\b|what day of the week\b"
    r"|how many (?:hours?|days?|weeks?|months?)\s+have (?:I|we) spent on (?:my|our)\b"
    r"|where did (?:I|we) (?:attend|complete|go|study)\b[^?!]*\b(?:degree|study abroad|program|school)\b)",
    re.I,
)
_NON_EPISODIC_CUE = re.compile(
    r"\b(?:currently|typically|usually|regularly|in a typical|upcoming|planned to|intend to|"
    r"plan to|will (?:I|we|you)|prefer|preference|personal best|pre-approved|so far|to date)\b"
    r"|(?:目前|现在|平时|通常|计划|打算|偏好|最喜欢)",
    re.I,
)
_EPISODIC_ACTION = (
    r"(?:attend(?:ed)?|visit(?:ed)?|meet|met|travel(?:led|ed)?|go|went|fly|flew|"
    r"watch(?:ed)?|read|finish(?:ed)?|complet(?:e|ed)|submit(?:ted)?|volunteer(?:ed)?|"
    r"repair(?:ed)?|fix(?:ed)?|replac(?:e|ed)|participat(?:e|ed)|celebrat(?:e|ed)|"
    r"book(?:ed)?|buy|bought|purchas(?:e|ed)|order(?:ed)?|receiv(?:e|ed)|set up|reach(?:ed)?|"
    r"spend|spent|pay|paid|earn(?:ed)?|redeem(?:ed)?|sell|sold|"
    r"view(?:ed)?|tr(?:y|ied)|plant(?:ed)?|cancel(?:led|ed)?|learn(?:ed|t)?|"
    r"(?:acquire|recover|invest|start|take)\w*|took)"
)
_EPISODIC_ACTION_REQUEST = re.compile(
    rf"^\s*(?:(?:what|which|who|where|when|how (?:many|much|long))\b[^.?!]*?)?"
    rf"\b(?:did|have|had)\s+(?:I|we)\s+{_EPISODIC_ACTION}\b",
    re.I,
)
_EPISODIC_ACTION_ZH = re.compile(
    r"(?:我|我们)[^。！？]{0,25}(?:参加|拜访|购买|买|修理|提交|完成|收到)了"
)
_EVENT_REFERENT = re.compile(
    r"\b(?:I|we|my|our|the narrator)\b",
    re.I,
)
_EVENT_ANCHOR = re.compile(
    rf"\b(?:{_EPISODIC_ACTION}|events?|trips?|workshops?|ceremon(?:y|ies)|"
    r"festivals?|meetings?|concerts?|weddings?|visit|arrival|departure|completion|submission|"
    r"gradua(?:tion|ted)|purchase|delivery|appointment)\b",
    re.I,
)


@dataclass(frozen=True)
class QueryPlan:
    intent: str
    target_at: datetime | None = None
    time_range: tuple[datetime, datetime] | None = None
    subqueries: tuple[str, ...] = ()
    context: dict[str, str] | None = None
    query_object: str | None = None


def is_episodic_query(question: str, *, plan: QueryPlan) -> bool:
    """Select explicit past events and artifacts of prior conversations."""
    if plan.intent in {"personalize", "previous"}:
        return False
    # An upcoming visit may motivate a request for a past recommendation.
    # Check that artifact before excluding questions focused on future plans.
    if is_past_artifact_query(question):
        return True
    if (_NON_EPISODIC_FOCUS.search(question) or _NON_EPISODIC_CUE.search(question)
            or _INSTRUCTION_FOCUS.search(question)):
        return False
    if _EPISODIC_ACTION_REQUEST.search(question) or _EPISODIC_ACTION_ZH.search(question):
        return True
    return (
        plan.intent in {"temporal_order", "temporal_relation"}
        and bool(_EVENT_REFERENT.search(question) and _EVENT_ANCHOR.search(question))
    )


def is_past_artifact_query(question: str) -> bool:
    """Identify requests that refer to a specific earlier conversation artifact."""
    return bool(_PAST_ARTIFACT.search(question) and not (
        _NON_EPISODIC_FOCUS.search(question) or _INSTRUCTION_FOCUS.search(question)
    ))


def _event_order(question: str) -> bool:
    return bool(_ORDERED_EVENT_REFERENCE.match(question) or re.search(
        rf"\b(?:what (?:is|was) the order of|happened in (?:what|the) order|"
        rf"from (?:earliest|first) to (?:latest|last))\b"
        rf"|^\s*(?:what|which|who|where|when|did)\b.*\b{_ORDER_WORD}\b\s*[,?:!.]"
        rf"|^\s*(?:what|which|who|where|when)\b.*\b(?:did|had|happened|occurred)\b.*\b(?:first|earliest|latest|most recent(?:ly)?)\b",
        question, re.I,
    ))


def _personalized_request(question: str) -> bool:
    if not re.search(r"\b(?:I|me|my|we|us|our)\b", question, re.I):
        return False
    if re.search(r"\byou (?:previously |last )?(?:recommended|suggested|advised)\b", question, re.I):
        return False
    return bool(re.search(
        r"\b(?:can|could|would|will) you (?:please )?(?:recommend|suggest|advise|help (?:me|us) (?:decide|choose|pick))\b"
        r"|\b(?:any|some) (?:\w+ )?(?:tips|ideas|advice|suggestions?|recommendations?)\b"
        r"|^\s*what should (?:I|we) (?:do|serve|choose|buy|try|watch|read|visit|use|pack|start)\b"
        r"|\b(?:would be a good idea|what do you think)\b"
        r"|\bdo you think (?:it|this|that|they) (?:might|could|would) (?:be|help|work)\b",
        question, re.I,
    ))


def period_reference(question: str) -> bool:
    """Recognize relative windows which do not establish a scalar fact time."""
    return bool(re.search(_PERIOD_REFERENCE, question, re.I) or _named_past_month(question))


def count_request(question: str) -> bool:
    """Ask for the number of entities, not a date interval or a frequency."""
    match = re.match(r"^\s*how many\b(.+)", question, re.I)
    if not match:
        return False
    rest = match[1].lstrip()
    if re.match(rf"{_TIME_UNIT}\b", rest, re.I) or re.match(r"times?\b", rest, re.I):
        return False
    return True


def quantity_state_intent(question: str) -> str | None:
    """Recognize a requested stock, threshold, or cumulative snapshot."""
    if not count_request(question) or re.search(
        r"\b(?:combined|altogether|both|each|excluding|except|simultaneously)\b", question, re.I,
    ):
        return None
    if re.search(r"\bas of\b", question, re.I):
        return "historical"
    if period_reference(question) or re.search(r"\b(?:since|between|before|after|during|when)\b", question, re.I):
        return None
    if re.search(
        r"\b(?:currently|now|so far|to date)\b"
        r"|\bdo (?:I|we) (?:have\b(?!\s+to\b)|own\b|lead\b|need to reach\b)"
        r"|\bcan (?:I|we) redeem\b",
        question, re.I,
    ):
        return "current"
    return None


def sum_request(question: str) -> bool:
    """Ask for a total over several amounts rather than one remembered value."""
    return bool(
        re.match(r"^\s*how much\b", question, re.I)
        and re.search(r"\b(?:spend|spent|pay|paid|earn|earned|save|saved)\b", question, re.I)
    )


def average_request(question: str) -> bool:
    return bool(re.search(r"\b(?:average|mean)\b", question, re.I))


def duration_request(question: str) -> bool:
    """Ask how long a state or activity lasted, rather than asking its value."""
    return bool(re.match(
        r"^\s*how long\s+(?:have|had|has|did|was|were|does|do|will)\b", question, re.I,
    ))


def change_request(question: str) -> bool:
    return bool(re.match(
        r"^\s*what (?:is|was) the (?:approximate |overall )?(?:increase|decrease|change|difference)\b",
        question, re.I,
    ))


def clock_lookup(question: str) -> bool:
    return bool(re.match(r"^\s*what (?:time|day|date) did\b", question, re.I))


def _named_past_month(question: str) -> re.Match[str] | None:
    month = re.search(_NAMED_MONTH, question, re.I)
    if month and (month[2] or re.search(r"\b(?:did|had|have|was|were)\b", question, re.I)):
        return month
    return None


def query_intent(question: str) -> str:
    """Identify the operation requested, rather than any temporal word."""
    if not isinstance(question, str) or "\0" in question:
        raise ValueError("question must be text without null bytes")
    if (
        re.search(r"\b(previously|before|earlier|previous)\b", question, re.I)
        and re.search(r"\b(now|than|more frequently|less frequently|compared? to)\b", question, re.I)
    ):
        return "compare"
    if re.search(r"\bwhen I (?:just )?started\b", question, re.I) and re.search(r"\bnow\b", question, re.I):
        return "compare"
    if (
        re.search(rf"^\s*how (?:many {_TIME_UNIT}|long)\b", question, re.I)
        and re.search(
            r"\b(?:ago|between|before|after|since|until|did it take|(?:have|had) passed)\b"
            r"|\b(?:had I been|have I been) .+?\bwhen\b",
            question, re.I,
        )
        and not _COMBINED_DURATION.match(question)
    ):
        return "temporal_relation"
    if re.search(
        r"^\s*(?:what (?:percentage|proportion|fraction)|what (?:is|was) the (?:difference|ratio|increase|decrease))\b"
        r"|\bhow (?:much|many)\b.*\b(?:more|less|higher|lower|older|younger|faster|slower|expensive|cheaper|save|saved|exceed)\b"
        r"|\b(?:higher|lower) (?:percentage|ratio|proportion)\b",
        question, re.I,
    ):
        return "quantity_compare"
    if _event_order(question):
        return "temporal_order"
    if re.search(r"\b(compared? to|compare|comparison)\b|前后变化|对比|相比", question, re.I):
        return "compare"
    if _personalized_request(question):
        return "personalize"
    if duration_request(question):
        return "aggregate" if _COMBINED_DURATION.match(question) else "temporal_relation"
    state_intent = quantity_state_intent(question)
    if state_intent is not None:
        return state_intent
    if average_request(question) or sum_request(question) or count_request(question):
        return "aggregate"
    if change_request(question):
        return "quantity_compare"
    if clock_lookup(question):
        return "historical"
    if re.search(r"\b(currently|now)\b|现在|目前", question, re.I) and not re.search(
        r"\b(since|between|before|last|past|during)\b", question, re.I
    ):
        return "current"
    if re.search(
        r"^\s*(?:how many|what (?:is|was) (?:the )?(?:total|number|sum|combined (?:cost|amount|weight|distance))|list all)\b"
        r"|^\s*how much\b.*\b(?:total|combined|altogether)\b|一共|总共|多少次|列出所有",
        question, re.I,
    ):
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
    if period_reference(question) or re.search(r"\b\d{4}[-/]\d{2}[-/]\d{2}\b|\byesterday\b|昨天", question, re.I):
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


def _period_count(value: str) -> int:
    return int(value) if value.isdecimal() else _SMALL_NUMBERS[value.casefold()]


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
    if re.search(r"\b(?:last|the past|past) week\b|上周", question, re.I):
        end = today - timedelta(days=today.weekday())
        return None, (end - timedelta(days=7), end - timedelta(microseconds=1))
    if re.search(r"\b(?:last|the past|past) month\b|上个月", question, re.I):
        end = today.replace(day=1)
        return None, (_months_before(end, 1), end - timedelta(microseconds=1))
    if re.search(r"\b(?:last|the past|past) year\b|去年", question, re.I):
        end = today.replace(month=1, day=1)
        return None, (end.replace(year=end.year - 1), end - timedelta(microseconds=1))
    if re.search(r"\bthis year\b|今年", question, re.I):
        return None, (today.replace(month=1, day=1), asked_at)
    if re.search(r"\bthis month\b|本月", question, re.I):
        return None, (today.replace(day=1), asked_at)
    if re.search(r"\bthis week\b|本周", question, re.I):
        return None, (today - timedelta(days=today.weekday()), asked_at)
    since_start = re.search(_SINCE_START, question, re.I)
    if since_start:
        unit = since_start[1].lower()
        if unit == "year":
            start = today.replace(month=1, day=1)
        elif unit == "month":
            start = today.replace(day=1)
        else:
            start = today - timedelta(days=today.weekday())
        return None, (start, asked_at)
    rolling = re.search(rf"\b(?:past|last)\s+({_PERIOD_COUNT})\s+(days?|weeks?|months?)\b", question, re.I)
    if rolling:
        count = _period_count(rolling[1])
        if not 1 <= count <= 120:
            return None, None
        unit = rolling[2].lower()
        start = (
            _months_before(asked_at, count) if unit.startswith("month")
            else asked_at - timedelta(days=count * (7 if unit.startswith("week") else 1))
        )
        return None, (start, asked_at)
    ago = re.search(_AGO, question, re.I)
    if ago:
        count = _period_count(ago[1])
        if 1 <= count <= 120:
            unit = ago[2].lower()
            if unit.startswith("month"):
                start = _months_before(today.replace(day=1), count)
                return None, (start, _months_before(start, -1) - timedelta(microseconds=1))
            if unit.startswith("week"):
                start = today - timedelta(days=today.weekday() + 7 * count)
                return None, (start, start + timedelta(days=7) - timedelta(microseconds=1))
            return None, _day(today - timedelta(days=count))
    weekday = re.search(_LAST_WEEKDAY, question, re.I)
    if weekday:
        index = _WEEKDAYS.index(weekday[1].lower())
        offset = (today.weekday() - index) % 7 or 7
        return None, _day(today - timedelta(days=offset))
    month = _named_past_month(question)
    if month:
        number = _MONTHS.index(month[1].lower()) + 1
        year = int(month[2]) if month[2] else today.year - (number > today.month)
        if 1 <= year <= today.year:
            start = today.replace(year=year, month=number, day=1)
            if start <= asked_at:
                last_day = calendar.monthrange(year, number)[1]
                _, end = _day(start.replace(day=last_day))
                return None, (start, min(end, asked_at))
    return None, None


def _anchors(question: str, intent: str) -> tuple[str, ...]:
    if intent == "temporal_order":
        reference = _ORDERED_EVENT_REFERENCE.match(question)
        if reference:
            # The query asks for an event and names a separate reference event.
            # Only split when each side is a single, unambiguous search span.
            if any(re.search(r"\b(?:and|or|before|after)\b", span, re.I) for span in reference.groups()):
                return ()
            match = reference
        else:
            match = re.search(rf"\b{_ORDER_WORD}\b[^,:]*[:,]\s*(.+?)\s+or\s+(.+?)[?!.]*$", question, re.I)
        if not match:
            match = re.search(rf"\b{_ORDER_WORD}\b\s+(.+?)\s+or\s+(.+?)[?!.]*$", question, re.I)
        if not match:
            match = re.search(
                rf"^\s*did\s+(.+?)\s+or\s+(.+?)\s+(?:come|happen|occur|start|finish|arrive)\s+{_ORDER_WORD}\s*[?!.]*$",
                question, re.I,
            )
        if not match or re.search(r"\bor\b", match[1] + " " + match[2], re.I):
            return ()
    elif intent == "aggregate":
        # Split explicitly coordinated operands of a combined quantity. Leave
        # open inventories, competing alternatives, and lists intact.
        match = re.search(
            r"\b(?:spent|spend|paid|pay)\s+(?:in total\s+)?(?:on|for)\s+([^,;]+?)\s+and\s+([^,;]+?)[?!.]*$"
            r"|\b(?:sum|total|combined (?:cost|amount|weight|distance))\s+of\s+([^,;]+?)\s+and\s+([^,;]+?)[?!.]*$",
            question, re.I,
        )
    elif intent in {"temporal_relation", "quantity_compare"}:
        match = re.search(r"\bbetween\s+(.+?)\s+and\s+(.+?)[?!.]*$", question, re.I)
        if match and re.search(r"\band\b", match[1] + " " + match[2], re.I):
            return ()
        if not match and intent == "quantity_compare":
            match = re.search(
                r"\bhow much (?:more|less)(?: (?:expensive|costly))? (?:is|are|was|were) "
                r"(.+?)\s+(?:than|compared to)\s+(.+?)[?!.]*$"
                r"|\bhow much (?:will|would|could|did) (?:I|we|you) save by "
                r"(?:taking|using|choosing|booking|buying|purchasing)\s+"
                r"(.+?)\s+(?:instead of|rather than)\s+(.+?)[?!.]*$",
                question, re.I,
            )
        elif not match:
            match = re.search(
                rf"\b{_TIME_UNIT}\s+(?:before|after)\s+(.+?)\s+(?:did|had)\s+(.+?)[?!.]*$"
                r"|\bsince\s+(.+?)\s+when\s+(.+?)[?!.]*$"
                rf"|\bhow many {_TIME_UNIT}\s+((?:have|had) I been .+?)\s+when\s+(.+?)[?!.]*$"
                r"|\b(?:how long|did it take)\s+(.+?)\s+(?:when|before|after)\s+(.+?)[?!.]*$",
                question, re.I,
            )
    else:
        return ()
    if not match:
        return ()
    # Both anchors are verbatim question spans. Reject empty or identical
    # choices before making an independent search for each span.
    anchors = tuple(value.strip(" \t\r\n?!.") for value in match.groups() if value is not None)
    if intent == "aggregate" and any(
        re.search(r"\b(?:and|or|except|excluding|versus|whereas)\b", value, re.I)
        or re.fullmatch(r"(?:(?:the|my|our)\s+)?(?:it|them|this|that|these|those|both)(?:\s+ones?)?", value, re.I)
        for value in anchors
    ):
        return ()
    if intent == "temporal_relation" and any(
        len(value.split()) < 2 or re.fullmatch(r"(?:I|we|you|they|he|she) \w+ (?:it|them|that)", value, re.I)
        for value in anchors
    ):
        return ()
    if any(not re.search(r"\w", value) for value in anchors) or anchors[0].casefold() == anchors[1].casefold():
        return ()
    return anchors


def plan_query(question: str, *, asked_at: datetime, structured: bool = False) -> QueryPlan:
    """Plan retrieval from the question and its date.

    ``last week/month/year`` denotes the preceding calendar period; numbered
    ``last/past N`` periods are rolling. Relative dates such as ``two weeks
    ago`` are hints to the matching calendar day, week or month. A caller's
    explicit target time takes precedence over an inferred time. Structured
    plans recognize event-date lookups and explicit combined durations.
    """
    require_timestamp(asked_at, "asked_at")
    intent = query_intent(question)
    if intent == "personalize":
        return QueryPlan(intent)
    target, interval = _time(question, asked_at)
    if structured and (titles := _COMBINED_DURATION.match(question)):
        return QueryPlan("aggregate", target, interval, tuple(title[1:-1] for title in titles.groups()))
    if intent in {"compare", "quantity_compare", "temporal_order", "temporal_relation"}:
        # A date in a comparison denotes one side, not a replacement for now.
        target = None
    elif intent == "current" and re.search(r"\b(currently|now)\b|现在|目前", question, re.I):
        target, interval = None, None
    elif (target is not None or interval is not None) and intent in {"current", "recall"}:
        intent = "historical"
    if structured and intent in {"current", "recall", "historical"} and (
        _WHEN_LOOKUP.match(question) or interval is not None and _PAST_ACTION.search(question)
    ):
        intent = "time_lookup"
    return QueryPlan(intent, target, interval, _anchors(question, intent))
