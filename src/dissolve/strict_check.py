"""The check of /literature strict: a model call decides whether the retrieved passages answer the question."""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping, Sequence


# --- /literature strict: the paper's strict verifier ---------------------------------------------------------------
#: A model call checks that the top 5 passages establish every element of the question, then the top 20; the search
#: returns the first set it finds SUPPORTED, or no passages (fresh confirmation set: 97.2% of answerable questions
#: answered, every unanswerable one declined). Same prompt and rule as the paper's I4 verifier.
STRICT_DEPTHS = (5, 20)
STRICT_ATTEMPTS = 3
STRICT_VERIFIER_PROMPT = (
    "You check whether retrieved passages contain everything needed to answer a question, before any answer is "
    "written.\n\n"
    "1. List every element the question requests: each value, fact or relationship, for the material, property and "
    "conditions the question names. Split compound requests into separate elements.\n"
    "2. For each element, give the ids of the passages that state it for exactly that material and those conditions, "
    "or an empty list if no passage does. A passage about the right material but a different property, condition or "
    "value does not state the element. Topically similar text does not count.\n"
    "Judge only from the passage text; use no outside knowledge and no tools.\n\n"
    "Reply with only this JSON object: {{\"elements\": [{{\"element\": \"short phrase\", \"passage_ids\": [\"P2\"]}}]}}\n\n"
    "QUESTION:\n{question}\n\nPASSAGES:\n{passages}\n"
)
STRICT_INSUFFICIENT = (
    "The verifier found that the retrieved passages do not establish every requested element. Tell the user the "
    "corpus does not support an answer."
)


def strict_verdict(elements: Any, count: int) -> str | None:
    """SUPPORTED when every element cites one of P1..P<count>, UNSUPPORTED when none does, PARTIAL otherwise; None for
    a reply that is not a list of elements with passage-id lists."""
    if not isinstance(elements, list) or not elements:
        return None
    supported = []
    for element in elements:
        ids = element.get("passage_ids") if isinstance(element, dict) else None
        if not isinstance(ids, list):
            return None
        supported.append(any(
            isinstance(x, str) and x.startswith("P") and x[1:].isdigit() and 1 <= int(x[1:]) <= count for x in ids
        ))
    return "SUPPORTED" if all(supported) else "UNSUPPORTED" if not any(supported) else "PARTIAL"


def _strict_check(index: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], question: str,
                  verifier: Callable[[str], str]) -> tuple[str, int]:
    """(verdict, calls) for one passage set. A reply that is not the requested JSON is asked again, up to
    STRICT_ATTEMPTS times, and then counts as UNSUPPORTED."""
    full = {chunk["chunk_id"]: chunk for chunk in index.get("chunks") or []}
    passages = "\n\n".join(
        f"[P{n}] ({row.get('title') or '?'}, page {row.get('page')})\n"
        f"{full.get(row['chunk_id'], {}).get('text') or row.get('excerpt') or ''}"
        for n, row in enumerate(rows, 1)
    )
    prompt = STRICT_VERIFIER_PROMPT.format(question=question, passages=passages)
    for attempt in range(1, STRICT_ATTEMPTS + 1):
        reply = re.sub(r"^```(?:json)?\s*|\s*```$", "", str(verifier(prompt) or "").strip())
        try:
            data = json.loads(reply[reply.find("{"):reply.rfind("}") + 1])
        except (ValueError, json.JSONDecodeError):
            continue
        verdict = strict_verdict(data.get("elements") if isinstance(data, dict) else None, len(rows))
        if verdict is not None:
            return verdict, attempt
    return "UNSUPPORTED", STRICT_ATTEMPTS


def _strictly_verified(index: Mapping[str, Any], ranked: list[dict[str, Any]], question: str,
                       verifier: Callable[[str], str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    for depth in STRICT_DEPTHS:
        rows = ranked[:depth]
        if not rows:
            break
        verdict, calls = _strict_check(index, rows, question, verifier)
        checks.append({"depth": depth, "passages": len(rows), "verdict": verdict, "calls": calls})
        if verdict == "SUPPORTED":
            return rows, {"verification": {"rule": "strict", "verdict": verdict, "depth_used": depth, "checks": checks}}
        if len(ranked) <= depth:  # a deeper check would read the same passages
            break
    verdict = checks[-1]["verdict"] if checks else "UNSUPPORTED"
    return [], {"reason": "verified_insufficient", "message": STRICT_INSUFFICIENT,
                "verification": {"rule": "strict", "verdict": verdict, "depth_used": None, "checks": checks}}
