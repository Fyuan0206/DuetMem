"""Blind review of archived answers with an independent exact-number check."""

import argparse
from decimal import Decimal
import json
from pathlib import Path
import re
from secrets import SystemRandom, token_hex

from .protocol import file_hash, index_unique, json_text, read_jsonl, write_json, write_jsonl


_WHOLE = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)"
_MONEY = re.compile(rf"([$€£])\s*({_WHOLE}(?:\.[0-9]+)?)")
_NUMERIC_QUESTION = re.compile(r"(?:^|,\s*)(?:how (?:many|much)|what (?:is|was))\s", re.I)
_ENTITY = r"[\w][\w '&-]*"
_DIRECTION_QUESTION = re.compile(
    rf"(?:[^,?!\n]+,\s*)?how much (more|less) expensive (?:was|is) "
    rf"({_ENTITY}?) (?:compared to|than) ({_ENTITY})\?",
    re.I,
)
_DIRECTION_ANSWER = re.compile(
    rf"({_ENTITY}?) (?:was|is) (\*\*)?([$€£]\s*{_WHOLE}(?:\.[0-9]+)?)(?(2)\*\*) "
    rf"(more|less) expensive than ({_ENTITY})\.?",
    re.I,
)
_PREFERENCE_RUBRIC = (
    "Check whether the answer accurately uses relevant personal information to support useful "
    "advice. It can use only some rubric details. Credit details only when the answer actually "
    "expresses them, and assess the advice rather than mere repetition."
)
_GENERAL_RUBRIC = (
    "Check the answer against the question and reference. For numeric answers, consider "
    "equivalent formatting while preserving units, direction and scope. Flag uncertainty in "
    "your reason."
)


def _number(value):
    if type(value) not in (int, str):
        return None
    value = str(value).strip().removesuffix(".")
    if value.startswith("**") and value.endswith("**"):
        value = value[2:-2].strip()
    money = _MONEY.fullmatch(value)
    if money:
        return money[1], Decimal(money[2].replace(",", ""))
    if re.fullmatch(_WHOLE, value):
        return None, Decimal(value.replace(",", ""))
    return None


def _entity(value):
    return re.sub(r"^(?:a|an|the|my|your)\s+", "", " ".join(value.casefold().split()))


def numeric_equivalent(question, reference, prediction):
    """Return True for narrow, complete numeric equivalence, or None for review."""
    if not _NUMERIC_QUESTION.search(question.strip()):
        return None
    expected = _number(reference)
    if expected is None:
        return None
    if _number(prediction) == expected:
        return True
    # The one narrow prose form keeps the quantity, named sides and direction
    # explicit. Full matches leave explanations and multiple values to review.
    prompt = _DIRECTION_QUESTION.fullmatch(question.strip())
    answer = _DIRECTION_ANSWER.fullmatch(prediction.strip())
    if prompt and answer and (
        prompt[1].casefold() == answer[4].casefold()
        and _entity(prompt[2]) == _entity(answer[1])
        and _entity(prompt[3]) == _entity(answer[5])
        and _number(answer[3]) == expected
    ):
        return True
    return None


def _review_inputs(row, labels):
    qid = row["question_id"]
    label = labels.get(qid, {})
    question, prediction = row.get("question"), row.get("prediction")
    question_type = row.get("question_type", label.get("question_type"))
    reference = row.get("reference", label.get("reference"))
    if not all(isinstance(value, str) and value.strip() for value in (question, question_type, prediction)):
        raise ValueError(f"Audit requires a question, question type and nonempty prediction: {qid}")
    if reference is None:
        raise ValueError(f"Missing reference for {qid}; provide --labels for replay results")
    for key, value in (("question", question), ("question_type", question_type), ("reference", reference)):
        if key in label and label[key] != value:
            raise ValueError(f"Audit label mismatch for {key}: {qid}")
    score = row.get("correct")
    if score is not None and (type(score) is not int or score not in (0, 1)):
        raise ValueError(f"Invalid original score for {qid}")
    return question, question_type, reference, prediction, score


def export_audit(result_paths, output, *, labels_path=None, question_ids=()):
    """Create reviewer packets and a separate, locally held identity map."""
    paths = [Path(path).resolve() for path in result_paths]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate result files")
    labels = index_unique(read_jsonl(labels_path)) if labels_path else {}
    selected = set(question_ids)
    packets, sources, private, seen = [], [], {}, {}
    for source_number, path in enumerate(paths):
        sources.append({"path": str(path), "sha256": file_hash(path)})
        for qid, row in index_unique(read_jsonl(path)).items():
            if selected and qid not in selected:
                continue
            question, kind, reference, prediction, score = _review_inputs(row, labels)
            if seen.setdefault(qid, (question, kind, reference)) != (question, kind, reference):
                raise ValueError(f"Question, type or reference differs between audit sources: {qid}")
            audit_id = token_hex(16)
            packets.append({
                "audit_id": audit_id, "question": question, "question_type": kind,
                "reference": reference, "prediction": prediction,
                "guideline": _PREFERENCE_RUBRIC if kind == "single-session-preference" else _GENERAL_RUBRIC,
            })
            private[audit_id] = {
                "question_id": qid, "source": source_number, "original_correct": score,
                "numeric_equivalent": (
                    None if qid.endswith("_abs") or kind == "single-session-preference"
                    else numeric_equivalent(question, reference, prediction)
                ),
            }
    if unknown := selected - seen.keys():
        raise ValueError(f"Questions absent from audit results: {sorted(unknown)}")
    if not packets:
        raise ValueError("No audit items")
    SystemRandom().shuffle(packets)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    packet_path = output / "review-packets.jsonl"
    write_jsonl(packet_path, packets)
    write_json(output / "private-map.json", {
        "packet_sha256": file_hash(packet_path), "sources": sources, "items": private,
    })


def collect_audit(packets_dir, reviews_path, output):
    """Join independent reviews by blind ID and retain every original score."""
    packets_dir = Path(packets_dir)
    packet_path = packets_dir / "review-packets.jsonl"
    manifest = json.loads((packets_dir / "private-map.json").read_text(encoding="utf-8"))
    if file_hash(packet_path) != manifest["packet_sha256"]:
        raise ValueError("Review packets do not match the private map")
    packets = index_unique(read_jsonl(packet_path), key="audit_id")
    items = manifest["items"]
    if packets.keys() != items.keys():
        raise ValueError("Review packet IDs do not match the private map")
    reviews = index_unique(read_jsonl(reviews_path), key="audit_id")
    if unknown := reviews.keys() - packets.keys():
        raise ValueError(f"Unknown audit IDs: {sorted(unknown)}")
    for audit_id, review in reviews.items():
        score, reason, quote = review.get("correct"), review.get("reason"), review.get("quote")
        if type(score) is not int or score not in (0, 1) or not isinstance(reason, str) or not reason.strip():
            raise ValueError(f"Audit review requires integer correct 0/1 and a reason: {audit_id}")
        if quote is not None and (
            not isinstance(quote, str) or not quote.strip() or quote not in packets[audit_id]["prediction"]
        ):
            raise ValueError(f"Review quote is absent from the answer: {audit_id}")
    with Path(output).open("x", encoding="utf-8") as destination:
        for audit_id, item in items.items():
            review = reviews.get(audit_id, {})
            source = manifest["sources"][item["source"]]
            result = {
                "audit_id": audit_id, "question_id": item["question_id"],
                "source_path": source["path"], "source_sha256": source["sha256"],
                "original_correct": item["original_correct"],
                "numeric_equivalent": item["numeric_equivalent"],
                "review_correct": review.get("correct"), "review_reason": review.get("reason"),
                "review_quote": review.get("quote"),
            }
            destination.write(json_text(result) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="Write a new blind review packet directory")
    export.add_argument("--results", type=Path, nargs="+", required=True)
    export.add_argument("--labels", type=Path)
    export.add_argument("--question-id", nargs="+", default=())
    export.add_argument("--output", type=Path, required=True)
    collect = commands.add_parser("collect", help="Join returned reviews into a new JSONL file")
    collect.add_argument("--packets-dir", type=Path, required=True)
    collect.add_argument("--reviews", type=Path, required=True)
    collect.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "export":
        export_audit(args.results, args.output, labels_path=args.labels, question_ids=args.question_id)
    else:
        collect_audit(args.packets_dir, args.reviews, args.output)


if __name__ == "__main__":
    main()
