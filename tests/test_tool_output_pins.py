"""Whole answers of the solubility, separation, safety and contaminant tools, each held as a hash.

The other tests look at chosen fields, so a note, a warning, the key order or a display table could change unseen. Each
case of the fixture is one call: tool, solvent scope, arguments, the hash of the text that came back, and a short hash
of each of its parts, so that a failure names what moved. The cases include values exactly on a limit, ties, refusals
and empty results.

`python tests/test_tool_output_pins.py` rewrites the hashes from the code on PYTHONPATH. Do that only for a change that
is meant to alter an answer; the diff of the fixture then lists the calls and the parts it altered."""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import pytest
from guards import block_network, block_processes

from dissolve import agent
from dissolve.session import bind_tool_session, new_session

FIXTURE = Path(__file__).parent / "fixtures" / "tool_output_pins.v1.json"
CASES = json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]


def _answer(case: dict) -> str:
    session = new_session()
    session["solvent_scope"] = {"scope": case["scope"]}
    with bind_tool_session(session):
        raw = agent.BY_NAME[case["tool"]].fn(**case["args"])
    return _ties_in_fixed_order(raw) if case.get("ties_in_any_order") else raw


def _ties_in_fixed_order(raw: str) -> str:
    """The database returns the rows of a one-solvent screen in no fixed order, and rows with the same verdict and logP
    keep it. Those are put in name order here; every other row must stand where the tool put it."""
    answer = json.loads(raw)
    groups = itertools.groupby(
        answer["data"]["rows"], key=lambda row: (row["leaching_verdict"], row["logp_solvent_over_polymer"]))
    answer["data"]["rows"] = [
        row for _key, tied in groups for row in sorted(tied, key=lambda row: row["inchikey"])]
    answer["display"] = "\n".join(sorted(answer["display"].splitlines()))
    return json.dumps(answer, ensure_ascii=False)


def _sha(value: object) -> str:
    return hashlib.sha256((value if isinstance(value, str) else json.dumps(value)).encode("utf-8")).hexdigest()


def _parts(raw: str) -> dict[str, str]:
    answer = json.loads(raw)
    return {"display": _sha(answer["display"])[:8], **{key: _sha(value)[:8] for key, value in answer["data"].items()}}


@pytest.fixture(autouse=True)
def _nothing_live(monkeypatch):
    """These tools answer from the files they ship with: no process and no network, not even unnoticed."""
    commands, hosts = block_processes(monkeypatch), block_network(monkeypatch)
    yield
    assert commands == [] and hosts == []


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_the_whole_answer_is_the_pinned_one(case):
    raw = _answer(case)
    parts, pinned = _parts(raw), case["parts"]
    moved = sorted(key for key in {*parts, *pinned} if parts.get(key) != pinned.get(key))
    assert not moved, f"these parts of the answer changed: {moved}"
    assert _sha(raw) == case["sha256"], "every part is the same, but not their order or the spacing"


def _rewrite() -> None:
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for case in fixture["cases"]:
        raw = _answer(case)
        case.update(sha256=_sha(raw), parts=_parts(raw))
    lines = ",\n".join(json.dumps(case, ensure_ascii=False) for case in fixture["cases"])
    FIXTURE.write_text(f'{{"cases": [\n{lines}\n]}}\n', encoding="utf-8")


if __name__ == "__main__":
    _rewrite()
