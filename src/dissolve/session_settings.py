"""The settings a session keeps for the planner and the literature tools: how they are typed, shown and picked."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from dissolve import thermodynamics
from dissolve.agent import LITERATURE_MODE_SURFACE
from dissolve.terminal_picker import _PickerFn

_PLANNER_STAGE_CAP = 50
_PICKER_BREADTH_PRESETS = (1, 3, 5, 10)
_PICKER_BREADTH_BOUND = 20


def _mark_current(
    rows: Sequence[tuple[Any, str]], current: Any, note: str = "(current)",
) -> tuple[list[tuple[Any, str]], int]:
    """The picker's rows, numbered, with a note after the one now in force, and that row's index (0 when none is)."""
    options = [
        (value, f"{number}. {label}" + (f"      {note}" if note and value == current else ""))
        for number, (value, label) in enumerate(rows, 1)
    ]
    selected = next((i for i, (value, _label) in enumerate(rows) if value == current), 0)
    return options, selected


@dataclass(frozen=True)
class _ChoiceSetting:
    """A session setting that is one word from a short list, as /solvents and /literature are."""

    key: str  # where the session keeps it, and the name printed before its value
    field: str
    choices: tuple[str, ...]
    default: str
    usage: str
    picker_title: str
    picker_options: Callable[[str], tuple[list[tuple[str, str]], int]]

    def parse(self, tokens: Sequence[str]) -> dict[str, Any] | None:
        """The setting the words name; None without words. Raises ValueError on anything else."""
        if not tokens:
            return None
        word = str(tokens[0]).strip().casefold()
        if len(tokens) != 1 or word not in self.choices:
            raise ValueError(self.usage)
        return {self.field: word}

    def _chosen(self, stored: Any) -> str | None:
        word = stored.get(self.field) if isinstance(stored, dict) else None
        return word if word in self.choices else None

    def line(self, stored: Any) -> str:
        word = self._chosen(stored)
        return f"{self.key}={word or self.default}  ({'session' if word else 'built-in'})"

    def pick(self, stored: Any, picker: _PickerFn) -> dict[str, Any] | None:
        options, selected = self.picker_options(self._chosen(stored) or self.default)
        word = picker(title=self.picker_title, options=options, selected=selected)
        return {self.field: word} if word in self.choices else None


def _solvents_picker_options(current_scope: str) -> tuple[list[tuple[str, str]], int]:
    return _mark_current((
        ("common", f"common   {len(thermodynamics.COMMON_INTERP_KEYS)} curated solvents"),
        ("all", f"all      {len(thermodynamics._available_solvents())} grid solvents"),
    ), current_scope)


def _literature_picker_options(current_mode: str) -> tuple[list[tuple[str, str]], int]:
    return _mark_current((
        ("off", "off         no literature tools offered"),
        ("corpus", "corpus      local pinned index, offline"),
        ("strict", "strict      corpus, answered only when a model check confirms the passages"),
        ("scholarly", "scholarly   corpus plus arXiv / Scholar / WoS / patents"),
    ), current_mode)


SOLVENTS = _ChoiceSetting(
    "solvent_scope", "scope", ("common", "all"), "all", "usage: /solvents [common | all]",
    "Select solvent scope", _solvents_picker_options,
)
LITERATURE = _ChoiceSetting(
    "literature_mode", "mode", tuple(LITERATURE_MODE_SURFACE), "off",
    f"usage: /literature [{' | '.join(LITERATURE_MODE_SURFACE)}]",
    "Select literature mode", _literature_picker_options,
)


def _breadth_picker_options(stored: dict[str, Any] | None) -> tuple[list[tuple[Any, str]], int]:
    rows: list[tuple[Any, str]] = [(preset, str(preset)) for preset in _PICKER_BREADTH_PRESETS]
    rows[0] = (1, "1     one solvent per stage (today's behaviour)")
    rows += [
        ("all", f"all   every qualifying candidate, cap {_PLANNER_STAGE_CAP}"),
        ("window", "window..."),
        ("custom", f"custom...   enter 1–{_PICKER_BREADTH_BOUND}"),
    ]
    if not isinstance(stored, dict) or not stored:
        return _mark_current(rows, 1)
    if (stored.get("branch_rule") or "count") == "window":
        return _mark_current(rows, "window", f"(current: {stored.get('selectivity_window_pct')})")
    breadth = stored.get("breadth")
    if breadth == "all" or breadth in _PICKER_BREADTH_PRESETS:
        return _mark_current(rows, breadth)
    return _mark_current(rows, "custom", "" if breadth is None else f"(current: {breadth})")


def _parse_picker_custom_breadth(raw: str) -> dict[str, Any]:
    try:
        count = int(raw)
    except ValueError:
        count = 0
    if count < 1:
        raise ValueError(f"picker custom must be an integer 1–{_PICKER_BREADTH_BOUND}")
    if count > _PICKER_BREADTH_BOUND:
        raise ValueError(
            f"picker custom bound is {_PICKER_BREADTH_BOUND}; "
            f"/breadth still accepts 1–{_PLANNER_STAGE_CAP}"
        )
    return {"branch_rule": "count", "breadth": count}


def _breadth_line(stored: Any) -> str:
    if not isinstance(stored, dict) or not stored:
        return "breadth=1  branch_rule=count  (built-in)"
    if (stored.get("branch_rule") or "count") == "window":
        return f"branch_rule=window  selectivity_window_pct={stored.get('selectivity_window_pct')}  (session)"
    return f"breadth={stored.get('breadth')}  branch_rule=count  (session)"


def _parse_breadth_slash(tokens: Sequence[str]) -> dict[str, Any] | None:
    """None is the no-argument path. Raises ValueError on a bad token."""
    if not tokens:
        return None
    head = str(tokens[0]).strip().casefold()
    if head == "all" and len(tokens) == 1:
        return {"branch_rule": "count", "breadth": "all"}
    if head == "window":
        if len(tokens) != 2:
            raise ValueError("usage: /breadth window <positive number>")
        try:
            window = float(tokens[1])
        except ValueError:
            window = 0.0
        if not math.isfinite(window) or window <= 0:
            raise ValueError("selectivity_window_pct must be a positive number")
        return {"branch_rule": "window", "selectivity_window_pct": window}
    usage = f"usage: /breadth [1–{_PLANNER_STAGE_CAP} | all | window <positive number>]"
    if len(tokens) != 1:
        raise ValueError(usage)
    try:
        count = int(head)
    except ValueError:
        raise ValueError(usage) from None
    if count < 1 or count > _PLANNER_STAGE_CAP:
        raise ValueError(f"breadth must be an integer 1–{_PLANNER_STAGE_CAP} or all")
    return {"branch_rule": "count", "breadth": count}
