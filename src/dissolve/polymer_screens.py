"""Which solvents dissolve a polymer, alone or away from the rest of a feed."""

from __future__ import annotations

import math
from collections import Counter
from itertools import repeat
from typing import Any, Literal, NamedTuple, Optional, Sequence

from .contracts import tool_success
from .safety import attach_lower_hazard_disclosure, condition_operability, merge_condition_operability
from .thermodynamics import (
    FITTED_TEMP_MAX_C,
    FITTED_TEMP_MIN_C,
    SOLUBILITY_MODEL_BASIS,
    _atmospheric_exclusion_applies,
    _atmospheric_exclusion_counts,
    _atmospheric_filter_policy_name,
    _solubility_values,
    _temperature_grid,
    canonical_solvent_name,
    expand_polymer_identity,
    get_available_polymers,
    get_available_solvents,
    get_boiling_point,
    get_solvent_catalog_provenance,
    get_solvent_hazard_framing,
    pressure_basis,
    resolve_solvent,
    solvent_scope_stamp,
)
from .tool_inputs import (
    _answers_refusals,
    _grid_polymers,
    _grid_solvents,
    _InputError,
    _require_solvents_in_scope,
    _retained_limit,
    _table,
    _temperature_scope,
    _top_k,
    _unique_names,
    _unknown_solvents,
    _with_solvent_scope,
    normalize_feed_composition,
)

_STRONG_OVERLAP_RATIO = 0.70
MATERIAL_UNDER_COVERAGE_RATIO = 0.90

# The engine's insolubility level: a retained polymer at or below it counts as intact (the precipitation threshold).
_INTACT_LIMIT_PCT = 1.0


def _single_polymer_catalog_provenance(
    screened_count: int,
) -> dict[str, object]:
    """Qualify catalog size with the count evaluated for one polymer."""
    provenance = dict(get_solvent_catalog_provenance())
    count = int(screened_count)
    assert 0 <= count <= int(provenance["fitted_solvent_count"])
    provenance["fitted_solvents_for_polymer"] = count
    return provenance


def _screened_solvent_counts(
    polymers: Sequence[str], temperature_c: float,
) -> dict[str, int]:
    """Count catalog solvents with a stored value for each polymer at one grid node."""
    solvents = get_available_solvents()
    return {
        polymer: int((_solubility_values(polymer, solvents, [temperature_c]) > 0).sum())
        for polymer in polymers
    }


def _screen_catalog_provenance(
    polymers: Sequence[str], temperature_c: float,
) -> dict[str, object]:
    """Disclose only material per-polymer gaps on a multi-polymer screen."""
    counts = _screened_solvent_counts(polymers, temperature_c)
    if len(counts) == 1:
        return _single_polymer_catalog_provenance(next(iter(counts.values())))
    provenance = dict(get_solvent_catalog_provenance())
    catalog_count = int(solvent_scope_stamp()["solvent_scope_n"])
    under_covered = {
        polymer: count for polymer, count in counts.items()
        if count < MATERIAL_UNDER_COVERAGE_RATIO * catalog_count
    }
    if under_covered:
        provenance["under_covered_polymers"] = under_covered
    return provenance


def _first_best_column(allowed: Any, *keys: Any) -> Any:
    """For each row, the first allowed column with the highest first key, ties going to the next key."""
    import numpy as np

    for key in keys:
        key = np.where(allowed, key, -np.inf)
        allowed = allowed & (key == key.max(axis=1, keepdims=True))
    return allowed.argmax(axis=1)


class _DirectionGrid:
    """One polymer to dissolve against the polymers that must stay, for every solvent at every temperature.

    The temperatures are stored grid nodes. The comparison is done in arrays (a row per solvent, a column per
    temperature); the published row of a solvent is built only when it is asked for.
    """

    def __init__(
        self,
        target: str,
        retained: list[str],
        temperatures: list[float],
        require_atmospheric: Optional[bool],
        ranking_mode: str = "target_dissolution",
        solubility_threshold_pct: float = 5.0,
        max_retained_pct: Optional[float] = None,
        candidate_solvents: Optional[set[str]] = None,
    ) -> None:
        import numpy as np

        self.temperatures = temperatures
        self.ranking_mode = ranking_mode
        self.solubility_threshold_pct = solubility_threshold_pct
        self.max_retained_pct = max_retained_pct
        self.absolute = absolute = ranking_mode == "absolute_solubility"
        self.others = [] if absolute else retained
        solvents = sorted(get_available_solvents())
        if candidate_solvents is not None:
            # An absolute screen matches a solvent by its published name, and a few of those do not resolve back to it.
            solvents = [
                solvent for solvent in solvents
                if (resolve_solvent(canonical_solvent_name(solvent)) if absolute else solvent) in candidate_solvents
            ]
        self.solvents = solvents
        self.target_values = target_values = _solubility_values(target, solvents, temperatures)
        self.off_target_values = [_solubility_values(polymer, solvents, temperatures) for polymer in self.others]

        target_stored = stored = target_values > 0  # False for NaN: no usable value there
        for values in self.off_target_values:
            stored = stored & ~np.isnan(values)
        self.screened_conditions = int(stored.sum())
        boiling_points = np.array([[math.nan if (value := get_boiling_point(solvent)) is None else value]
                                   for solvent in solvents]).reshape(-1, 1)
        self.exclusions = _atmospheric_exclusion_counts()
        self.exclusions["excluded_for_missing_retained_value"] = int((target_stored & ~stored).sum())
        allowed = stored
        for reason, excluded in (
            ("excluded_for_missing_boiling_point", np.isnan(boiling_points)),
            ("excluded_for_boiling_point", np.array(temperatures) >= boiling_points),
        ):
            if _atmospheric_exclusion_applies(reason, require_atmospheric):
                self.exclusions[reason] += int((stored & excluded).sum())
                allowed = allowed & ~excluded
        self.allowed = allowed

        meets_limits = True  # without a retained limit the threshold is on the score itself, so the best score decides
        if absolute:
            self.scores = target_values
        elif ranking_mode == "separation_gap":
            self.scores = np.min([abs(target_values - values) for values in self.off_target_values], axis=0)
        else:
            highest = np.max(self.off_target_values, axis=0) if self.off_target_values else 0.0
            self.scores = target_values - highest
            if max_retained_pct is not None and self.off_target_values:
                meets_limits = (target_values >= solubility_threshold_pct) & (highest <= max_retained_pct)
        # A solvent's best temperature is one that meets the screen's rule if any does: under a retained limit
        # the widest gap can be at a temperature where a retained polymer dissolves past it.
        self.best_column = _first_best_column(allowed, meets_limits, self.scores, target_values).tolist()
        solvents_left = np.flatnonzero(allowed.any(axis=1)).tolist()
        self.best = dict(zip(solvents_left, self.rows(solvents_left, [self.best_column[i] for i in solvents_left])))

    def rows(self, indices: list[int], columns: list[int]) -> list[dict[str, Any]]:
        """The published rows of these solvents, each at the temperature in its own column."""
        others, absolute, by_gap = self.others, self.absolute, self.ranking_mode == "separation_gap"
        # With max_retained_pct, whether the retained polymers stay intact is part of the qualifying test.
        limited = self.max_retained_pct is not None and self.ranking_mode == "target_dissolution" and others
        intact_limit = _INTACT_LIMIT_PCT if self.max_retained_pct is None else self.max_retained_pct
        off_target_rows = (
            zip(*(values[indices, columns].tolist() for values in self.off_target_values)) if others else repeat(())
        )
        rows = []
        for index, column, target_value, score, off_target_row in zip(
            indices, columns, self.target_values[indices, columns].tolist(), self.scores[indices, columns].tolist(),
            off_target_rows,
        ):
            solvent, temperature = self.solvents[index], self.temperatures[column]
            name, boiling_point = canonical_solvent_name(solvent), get_boiling_point(solvent)
            off_targets = dict(zip(others, off_target_row))
            highest = max(off_target_row, default=0.0)
            if by_gap:
                limiting = min(others, key=lambda polymer: (abs(target_value - off_targets[polymer]), polymer))
            else:
                limiting = max(others, key=off_targets.get) if others else None
            row = {
                "solvent": name,
                "temperature_c": temperature,
                "ranking_score": score,
                "selectivity_pct": None if absolute else score,
                "target_solubility_pct": target_value,
                "max_off_target_solubility_pct": None if absolute else highest,
                "limiting_off_target_polymer": limiting,
                "off_target_solubilities_pct": off_targets,
                "boiling_point_c": boiling_point,
                "boiling_point_margin_c": None if boiling_point is None else boiling_point - temperature,
                "atmospheric_feasible": None if boiling_point is None else temperature < boiling_point,
                "meets_selectivity_threshold": None if absolute else score >= 5.0,
                "meets_solubility_threshold": target_value >= self.solubility_threshold_pct,
                "is_clipped": target_value >= 100.0,
                "clip_limit_wt_percent": 100.0,
                "retained_intact": highest <= intact_limit if others else None,
                **get_solvent_hazard_framing(solvent),
            }
            if limited:
                row["meets_intact_limits"] = row["meets_solubility_threshold"] and row["retained_intact"]
            if by_gap:
                deltas = [target_value - value for value in off_target_row]
                row.update({
                    "minimum_target_off_target_gap_pct": score,
                    "signed_target_minus_limiting_off_target_pct": target_value - off_targets[limiting],
                    "closest_off_target_solubility_pct": off_targets[limiting],
                    "target_solubility_direction": (
                        "target_lower_than_all_off_targets" if all(delta < 0 for delta in deltas)
                        else "target_higher_than_all_off_targets" if all(delta > 0 for delta in deltas)
                        else "mixed"
                    ),
                })
            if not absolute and solvent.casefold() != name.casefold():
                row["source_solvent"] = solvent
            rows.append(row)
        return rows

    def best_rows(self) -> list[dict[str, Any]]:
        """Each allowed solvent at its best temperature."""
        return list(self.best.values())

    def rows_at(self, column: int) -> list[dict[str, Any]]:
        """Every allowed solvent's row at one temperature; a solvent whose best temperature it is keeps its best row."""
        indices = self.allowed[:, column].nonzero()[0].tolist()
        elsewhere = [index for index in indices if self.best_column[index] != column]
        rows = self.best | dict(zip(elsewhere, self.rows(elsewhere, [column] * len(elsewhere))))
        return [rows[index] for index in indices]

    def counts_by_temperature(self) -> tuple[list[int], list[int]]:
        """How many allowed solvents reach the threshold at each temperature, and how many the 100 wt% ceiling."""
        return tuple(
            (self.allowed & (self.target_values >= level)).sum(axis=0).tolist()
            for level in (self.solubility_threshold_pct, 100.0)
        )


def _meets_screen(item: dict) -> bool:
    """Whether a row meets its screen's threshold: the intact limits when asked for, else the selectivity or the
    solubility threshold."""
    if "meets_intact_limits" in item:
        return bool(item["meets_intact_limits"])
    selective = item.get("meets_selectivity_threshold")
    return bool(item.get("meets_solubility_threshold") if selective is None else selective)


def _screen_order(item: dict) -> tuple:
    """Rows that meet the screen's threshold first (under the intact limits that is not the score order), then by
    score. A saturated 100 wt% cell keeps its place: the planner's steps and TEA design points rely on it."""
    return (not _meets_screen(item), -item["ranking_score"], -item["target_solubility_pct"], item["solvent"])


def _assign_clipped_ceiling_ranks(
    rows: list[dict],
    *,
    rank_key: str = "rank",
) -> None:
    """Assign competition ranks while treating clipped ceilings as one tie."""
    clipped_rank = next((
        ordinal for ordinal, row in enumerate(rows, 1)
        if row.get("is_clipped") is True
    ), None)
    clipped_count = sum(
        row.get("is_clipped") is True for row in rows
    )
    for ordinal, row in enumerate(rows, 1):
        if row.get("is_clipped") is True and clipped_count > 1:
            row[rank_key] = clipped_rank
            row["rank_tie_basis"] = "clipped_model_ceiling"
        else:
            row[rank_key] = ordinal


def _rank_screen_candidates(
    candidates: list[dict],
    limit: int,
    ranking_mode: Literal[
        "target_dissolution", "separation_gap", "absolute_solubility",
    ],
    *,
    default_shortlist: bool = False,
) -> tuple[list[dict], list[dict]]:
    """Sort and annotate one candidate population without changing its scope (order: _screen_order). 100 wt%
    ceilings keep their places, and as many of the next resolved rows that meet the threshold follow them, so that the
    answer has a resolved value to lead with (the prompt shows a capped option after the resolved ones)."""
    ranked_all = sorted(candidates, key=_screen_order)
    ranked = ranked_all[:limit]
    ceilings = sum(1 for item in ranked if item.get("is_clipped") is True)
    if ceilings and default_shortlist:     # a top_k the caller chose is kept exactly
        ranked += [item for item in ranked_all[limit:]
                   if item.get("is_clipped") is not True and _meets_screen(item)][:ceilings]
    for item in ranked:
        merge_condition_operability(
            item,
            condition_operability(item["solvent"], item["temperature_c"]),
        )
    if ranking_mode in ("absolute_solubility", "target_dissolution"):
        _assign_clipped_ceiling_ranks(ranked)
    else:
        for rank, item in enumerate(ranked, 1):
            item["rank"] = rank
    return ranked, ranked_all


class _ScreenKind(NamedTuple):
    """How the answer names and measures one kind of screen."""

    analysis_type: str
    screen_mode: str
    ranking_metric: str
    selectivity_definition: Optional[str] = None
    selectivity_unit: Optional[str] = None
    selectivity_is_absolute: Optional[bool] = None
    selectivity_threshold_pct: Optional[float] = None
    strong_overlap_ratio_threshold: Optional[float] = None
    strong_overlap_definition: Optional[str] = None


_ABSOLUTE = _ScreenKind(
    analysis_type="polymer_dissolution_screen", screen_mode="absolute_dissolution",
    ranking_metric="target_solubility_pct",
)
_SELECTIVITY = _ScreenKind(
    analysis_type="polymer_separation_screen", screen_mode="selectivity", ranking_metric="selectivity_pct",
    selectivity_definition="dissolved_polymer_solubility_pct - retained_polymer_solubility_pct",
    selectivity_unit="percentage_points", selectivity_is_absolute=False, selectivity_threshold_pct=5.0,
    strong_overlap_ratio_threshold=_STRONG_OVERLAP_RATIO,
    strong_overlap_definition="max_off_target_solubility_pct / target_solubility_pct at least threshold",
)
_GAP = _ScreenKind(
    analysis_type="polymer_separation_screen", screen_mode="separation_gap",
    ranking_metric="minimum_absolute_target_off_target_gap_pct",
    selectivity_definition="minimum absolute target/off-target modeled solution-concentration difference",
    selectivity_unit="percentage_points", selectivity_is_absolute=True, selectivity_threshold_pct=5.0,
)


class ScreenRequest(NamedTuple):
    """What a screen was asked, checked and with its defaults filled in."""

    names: list[str]
    targets: list[str]
    ranking_mode: str
    composition: Optional[dict[str, float]]
    temperature_min_c: float
    temperature_max_c: float
    bounds_supplied: tuple[bool, bool]
    strict_maximum: bool
    temperature_step_c: float
    temperatures: list[float]
    require_atmospheric: Optional[bool]
    solvents: Optional[list[str]]
    solubility_threshold: float
    max_retained_pct: Optional[float]
    qualifying_count: Optional[int]
    shortlist_requested: Optional[int]

    @property
    def kind(self) -> _ScreenKind:
        """One polymer has no gap to another, so it is screened on its own solubility whatever ranks it."""
        if len(self.names) == 1 or self.ranking_mode == "absolute_solubility":
            return _ABSOLUTE
        return _GAP if self.ranking_mode == "separation_gap" else _SELECTIVITY

    @property
    def retained_limit(self) -> Optional[float]:
        """max_retained_pct where it decides which solvents qualify."""
        return self.max_retained_pct if self.kind is _SELECTIVITY else None

    @property
    def shortlist_limit(self) -> int:
        if self.shortlist_requested is not None:
            return self.shortlist_requested
        return 5 if len(self.names) == 1 else 3

    @property
    def qualifying_field(self) -> str:
        """The field of a row that says whether it qualifies."""
        if self.kind is _ABSOLUTE:
            return "meets_solubility_threshold"
        return "meets_selectivity_threshold" if self.retained_limit is None else "meets_intact_limits"


def _screen_targets(target_polymers: object, names: list[str]) -> list[str]:
    """The feed polymers to dissolve: the ones named, a family standing for its members, or all of them."""
    if target_polymers is None:
        return list(names)
    if not isinstance(target_polymers, (list, tuple)):
        raise _InputError("invalid_target_polymers", "target_polymers must be a list.")
    targets: dict[str, None] = {}
    for label in _unique_names(target_polymers):
        members = expand_polymer_identity(label)
        if not members or any(member not in names for member in members):
            raise _InputError(
                "target_not_in_feed", "Every target must be in feed_polymers.", unknown_target_polymers=[label],
            )
        targets.update(dict.fromkeys(members))
    if not targets:
        raise _InputError("missing_target_polymers", "target_polymers cannot be empty.")
    return list(targets)


def _screen_solvents(solvents: object) -> Optional[list[str]]:
    """The solvents the screen is limited to; None screens the whole catalog."""
    if solvents is None:
        return None
    if not isinstance(solvents, (list, tuple)) or not solvents:
        raise _InputError("invalid_solvents", "solvents must contain at least one name when supplied.")
    resolved, unsupported = _grid_solvents(_unique_names(solvents))
    if unsupported:
        raise _unknown_solvents(unsupported)
    _require_solvents_in_scope(resolved)
    return resolved


def _qualifying_count(value: object, names: list[str]) -> Optional[int]:
    if value is None:
        return None
    if (
        isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value))
        or float(value) < 1 or not float(value).is_integer()
    ):
        raise _InputError(
            "invalid_qualifying_solvent_count", "minimum_qualifying_solvent_count must be a positive integer.",
        )
    if len(names) > 1:
        raise _InputError(
            "threshold_count_requires_single_polymer",
            "A common-temperature solvent count requires exactly one feed polymer.",
        )
    return int(value)


def read_screen_request(
    feed_polymers: list[str],
    temperature_min_c: Optional[float] = None,
    temperature_max_c: Optional[float] = None,
    target_polymers: Optional[list[str]] = None,
    solvents: Optional[list[str]] = None,
    ranking_mode: str = "target_dissolution",
    strict_maximum: bool = False,
    temperature_step_c: float = 5.0,
    require_atmospheric: Optional[bool] = None,
    feed_mass_fractions: Optional[dict[str, float]] = None,
    top_k: Optional[int] = None,
    min_solubility_pct: float = 5.0,
    minimum_qualifying_solvent_count: Optional[int] = None,
    max_retained_pct: Optional[float] = None,
) -> ScreenRequest:
    """Check the arguments of screen_polymer_separation; raises _InputError for the first one it refuses."""
    if not isinstance(feed_polymers, (list, tuple)) or not (requested := _unique_names(feed_polymers)):
        raise _InputError("invalid_feed_polymers", "feed_polymers must contain at least one name.")
    names, unsupported = _grid_polymers(requested)
    if unsupported:
        raise _InputError(
            "unknown_polymer", "Unsupported feed polymer(s): " + ", ".join(unsupported),
            unsupported_polymers=unsupported, available_polymers=sorted(get_available_polymers()),
        )
    if ranking_mode not in {"target_dissolution", "separation_gap", "absolute_solubility"}:
        raise _InputError(
            "invalid_ranking_mode",
            "ranking_mode must be target_dissolution, separation_gap, or absolute_solubility.",
        )
    if ranking_mode == "separation_gap" and len(names) < 2:
        raise _InputError(
            "separation_gap_requires_multiple_polymers", "separation_gap requires at least two feed polymers.",
        )
    composition = normalize_feed_composition(feed_mass_fractions, names)
    start = FITTED_TEMP_MIN_C if temperature_min_c is None else float(temperature_min_c)
    end = FITTED_TEMP_MAX_C if temperature_max_c is None else float(temperature_max_c)
    try:
        step = float(temperature_step_c)
    except (TypeError, ValueError):
        step = 0.0
    if not all(math.isfinite(value) for value in (start, end, step)) or step <= 0 or end < start:
        raise _InputError("invalid_temperature_range", "Invalid finite temperature range or step.")
    targets = _screen_targets(target_polymers, names)
    constrained_solvents = _screen_solvents(solvents)
    retained_limit = _retained_limit(max_retained_pct)
    temperatures = _temperature_grid(start, end, step, bool(strict_maximum))
    if not temperatures:
        raise _InputError("empty_temperature_grid", "No temperatures remain after applying bounds.")
    try:
        solubility_threshold = max(0.0, float(min_solubility_pct))
    except (TypeError, ValueError):
        solubility_threshold = math.nan
    if not math.isfinite(solubility_threshold):
        raise _InputError("invalid_solubility_threshold", "min_solubility_pct must be finite.")
    qualifying_count = _qualifying_count(minimum_qualifying_solvent_count, names)
    return ScreenRequest(
        names=names, targets=targets,
        # Counting the solvents that reach a level is a question about solubility alone, whatever ranks the others.
        ranking_mode=ranking_mode if qualifying_count is None else "absolute_solubility",
        composition=composition,
        temperature_min_c=start, temperature_max_c=end,
        bounds_supplied=(temperature_min_c is not None, temperature_max_c is not None),
        strict_maximum=bool(strict_maximum), temperature_step_c=step, temperatures=temperatures,
        require_atmospheric=require_atmospheric, solvents=constrained_solvents,
        solubility_threshold=solubility_threshold, max_retained_pct=retained_limit,
        qualifying_count=qualifying_count, shortlist_requested=None if top_k is None else _top_k(top_k),
    )


class TargetScreen(NamedTuple):
    """The screen of one polymer to dissolve."""

    target: str
    retained: list[str]
    shortlist: list[dict[str, Any]]
    every_solvent: list[dict[str, Any]]
    screened_conditions: int
    exclusions: dict[str, int]
    common_temperature: dict[str, Any]

    @property
    def best(self) -> Optional[dict[str, Any]]:
        return self.shortlist[0] if self.shortlist else None


def _common_temperature_shortlist(
    grid: _DirectionGrid, request: ScreenRequest,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """The solvents that qualify at the lowest temperature where enough of them do, ranked, with the counts at every
    temperature."""
    qualifying, clipped = grid.counts_by_temperature()
    column = next((column for column, count in enumerate(qualifying) if count >= request.qualifying_count), None)
    shortlist, population = [], []
    if column is not None:
        population = [row for row in grid.rows_at(column) if row["meets_solubility_threshold"]]
        shortlist, population = _rank_screen_candidates(
            population,
            min(len(population), 50) if request.shortlist_requested is None else request.shortlist_requested,
            request.ranking_mode, default_shortlist=request.shortlist_requested is None,
        )
    return shortlist, population, {
        "minimum_qualifying_solvent_count": request.qualifying_count,
        "common_temperature_threshold_counts": {
            f"{temperature:g}": count for temperature, count in zip(request.temperatures, qualifying)
        },
        "common_temperature_clipped_counts": {
            f"{temperature:g}": count for temperature, count in zip(request.temperatures, clipped) if count
        },
        "common_temperature_extrapolated_threshold_counts": {},  # only stored grid nodes are screened
        "threshold_count_candidate_scope": "all_eligible_candidates_before_top_k_at_each_temperature",
        "threshold_count_excludes_clipped": False,
        "threshold_count_excludes_extrapolated": True,
        "ranked_candidate_population": (
            "none_meet_common_temperature_threshold" if column is None
            else "qualifying_stored_grid_candidates_at_lowest_common_temperature"
        ),
        "ranked_candidate_temperature_c": None if column is None else request.temperatures[column],
        "ranked_candidate_population_count": None if column is None else len(population),
        "ranked_candidate_population_complete": None if column is None else len(shortlist) == len(population),
        "lowest_common_temperature_meeting_threshold_c": None if column is None else request.temperatures[column],
        "qualifying_solvent_count_at_lowest_common_temperature": None if column is None else qualifying[column],
    }


def screen_target(request: ScreenRequest, target: str) -> TargetScreen:
    """Rank the solvents that dissolve one of the request's targets."""
    absolute = request.ranking_mode == "absolute_solubility"
    retained = [] if absolute else [polymer for polymer in request.names if polymer != target]
    grid = _DirectionGrid(
        target, retained, request.temperatures, request.require_atmospheric, request.ranking_mode,
        request.solubility_threshold, request.retained_limit,
        None if request.solvents is None else set(request.solvents),
    )
    shortlist, every_solvent = _rank_screen_candidates(
        grid.best_rows(), request.shortlist_limit, request.ranking_mode,
        default_shortlist=request.shortlist_requested is None,
    )
    common_temperature: dict[str, Any] = {}
    if request.qualifying_count is not None:
        shortlist, every_solvent, common_temperature = _common_temperature_shortlist(grid, request)
    for candidate in shortlist:
        candidate["dissolved_polymer"] = target
        candidate["retained_polymers"] = retained
    if shortlist:
        value_key = (
            "target_solubility_pct" if absolute
            else "minimum_target_off_target_gap_pct" if request.ranking_mode == "separation_gap"
            else "selectivity_pct"
        )
        attach_lower_hazard_disclosure(
            shortlist[0], every_solvent, top_k=request.shortlist_limit, value_key=value_key,
            unit="wt_pct_solution_concentration" if absolute else "percentage_points",
        )
    return TargetScreen(
        target, retained, shortlist, every_solvent, grid.screened_conditions, grid.exclusions, common_temperature,
    )


def _target_recommendation(request: ScreenRequest, screen: TargetScreen) -> Optional[dict[str, Any]]:
    """The best solvent for one target, and whether it is predicted to work."""
    best = screen.best
    if best is None:
        return None
    viable = bool(best[request.qualifying_field])
    return {
        "predicted_viable": viable,
        "strong_off_target_overlap": bool(
            request.kind is _SELECTIVITY and viable and best["target_solubility_pct"] > 0
            and best["max_off_target_solubility_pct"] / best["target_solubility_pct"] >= _STRONG_OVERLAP_RATIO
        ),
        **{key: best.get(key) for key in (
            "solvent", "temperature_c", "target_solubility_pct",
            "max_off_target_solubility_pct", "limiting_off_target_polymer",
            "selectivity_pct", "minimum_target_off_target_gap_pct",
            "signed_target_minus_limiting_off_target_pct",
            "closest_off_target_solubility_pct", "target_solubility_direction",
            "meets_solubility_threshold",
            "boiling_point_margin_c",
            "ghs_signal_word", "typed_safety_evidence",
            "lower_hazard_search_scope", "lower_hazard_alternative_count",
            "lower_hazard_alternatives",
            "lower_hazard_alternatives_truncated", "ghs_danger_unavoidable",
        )},
    }


def _screened_direction(request: ScreenRequest, screen: TargetScreen) -> dict[str, Any]:
    """One target's part of the answer."""
    field = request.qualifying_field
    viable = bool(screen.best and screen.best[field])
    qualifying = [row for row in screen.every_solvent if row[field]]
    gap_directions = {}
    if request.kind is _GAP:
        # This screen ranks the gap whatever its sign, so its total mixes solvents that dissolve the target more than
        # the others with solvents that dissolve another polymer more; read alone it is taken for the first kind.
        count = Counter(row["target_solubility_direction"] for row in qualifying)
        gap_directions = {"qualifying_by_gap_direction": {
            "target_more_soluble_than_all_others": count["target_higher_than_all_off_targets"],
            "target_less_soluble_than_all_others": count["target_lower_than_all_off_targets"],
            "mixed": count["mixed"],
        }}
    return {
        "dissolved_polymer": screen.target,
        "retained_polymers": screen.retained,
        "predicted_viable": viable,
        "qualifying_total": len(qualifying),
        **gap_directions,
        "shortlist_size": len(screen.shortlist),
        "best_candidate": screen.best,
        "failure_reason": None if viable else {
            "meets_solubility_threshold": "no_candidate_met_solubility_threshold",
            "meets_intact_limits": "no_candidate_met_intact_limits",
            "meets_selectivity_threshold": "no_candidate_met_selectivity_threshold",
        }[field],
    }


def _screen_warnings(
    request: ScreenRequest, directions: list[dict[str, Any]], rows: list[dict[str, Any]],
) -> list[str]:
    warnings = []
    if request.qualifying_count is not None:
        warnings.append(
            "Common-temperature threshold counts use all eligible candidates "
            "at each shared grid setpoint and include saturated 100 wt% values. "
            "The shortlist contains only qualifying "
            "stored-grid candidates at the reported shared temperature.",
        )
    elif request.kind is _ABSOLUTE:
        warnings.append(
            "Each solvent is reported at its own best modeled temperature; this is not a common-temperature ranking.",
        )
    for direction in directions if request.kind is _GAP else ():
        target, counts = direction["dissolved_polymer"], direction["qualifying_by_gap_direction"]
        others = counts["target_less_soluble_than_all_others"] + counts["mixed"]
        if others:
            warnings.append(
                f"separation_gap counts a gap in either direction: of the {direction['qualifying_total']} qualifying "
                f"solvents for {target}, {counts['target_more_soluble_than_all_others']} dissolve "
                f"{target} more than every other polymer and {others} do not. To dissolve {target} away "
                "from the others, rank with target_dissolution (its selectivity is signed).")
    warnings.append("Predicted solubility is modeled wt% solution concentration, not feed recovery.")
    if request.kind is not _ABSOLUTE:
        warnings.append("A low off-target prediction does not prove complete retention or residue purity.")
    warnings += [
        "Normal-boiling-point margin addresses phase-state operability only.",
        "Candidates are model-screened and require experimental validation.",
    ]
    if request.kind is _GAP:
        warnings += [
            "Separation gap is the minimum absolute target/off-target modeled-solubility difference; read its direction separately.",
            "A separation gap does not by itself establish which phase to recover, a precipitation cut, or feed recovery.",
        ]
    elif request.kind is _SELECTIVITY:
        warnings.append("Selectivity is a signed percentage-point difference, not a percent or absolute value.")
    if any(row["is_clipped"] for row in rows):
        warnings.append(
            "A 100 wt% value marks the stored saturation ceiling; tied values "
            "are not ordered beyond that ceiling."
        )
    if not request.require_atmospheric and any(row["atmospheric_feasible"] is False for row in rows):
        warnings.append(
            "Candidates at or above their normal boiling point remain in this thermodynamic "
            "ranking but are not atmospheric liquid-phase conditions."
        )
    if not request.require_atmospheric and any(row["atmospheric_feasible"] is None for row in rows):
        warnings.append(
            "Candidates without a recorded normal boiling point remain in this "
            "thermodynamic ranking; their atmospheric feasibility is unknown."
        )
    return warnings


def _screen_table(request: ScreenRequest, rows: list[dict[str, Any]]) -> str:
    if request.ranking_mode == "separation_gap":
        column = "Gap, target minus closest other"
        values = [f"{row['signed_target_minus_limiting_off_target_pct']:+.6g}" for row in rows]
    elif request.ranking_mode == "absolute_solubility":
        column = f"Meets {request.solubility_threshold:g} wt%"
        values = ["yes" if row["meets_solubility_threshold"] else "no" for row in rows]
    else:
        column = "Selectivity"
        values = [f"{row['selectivity_pct']:.6g}" for row in rows]
    return _table(("Rank", "Target", "Solvent", "T (C)", "Target wt%", column), [
        (
            row["overall_rank"], row["dissolved_polymer"], row["solvent"],
            row["temperature_c"], f"{row['target_solubility_pct']:.6g}", value,
        )
        for row, value in zip(rows, values)
    ])


def _screen_temperature_basis(request: ScreenRequest) -> str:
    """Which temperature each row stands at. With no temperature in the question every solvent is at its own best grid
    point, so a question placed nowhere can come back as a 140 °C recipe; the answer must say so."""
    if len(request.temperatures) == 1:
        return f"stated: {request.temperature_min_c:g} °C"
    return (
        ("range" if any(request.bounds_supplied) else "not stated")
        + f": each solvent at its own best grid temperature between {min(request.temperatures):g} and "
        f"{max(request.temperatures):g} °C"
    )


def _qualifying_rule(request: ScreenRequest) -> str:
    if request.kind is _ABSOLUTE:
        return f"target >= {request.solubility_threshold:g} wt%"
    if request.kind is _GAP:
        return "minimum gap >= 5 points in either direction (see qualifying_by_gap_direction_by_target)"
    if request.max_retained_pct is None:
        return "selectivity >= 5 points (retained polymers may still dissolve; see retained_intact_total_by_target)"
    return (
        f"target >= {request.solubility_threshold:g} wt% and every retained polymer <= "
        f"{request.max_retained_pct:g} wt%"
    )


@_with_solvent_scope
@_answers_refusals
def screen_polymer_separation(
    feed_polymers: list[str],
    temperature_min_c: Optional[float] = None,
    temperature_max_c: Optional[float] = None,
    target_polymers: Optional[list[str]] = None,
    solvents: Optional[list[str]] = None,
    ranking_mode: Literal[
        "target_dissolution", "separation_gap", "absolute_solubility",
    ] = "target_dissolution",
    strict_maximum: bool = False,
    temperature_step_c: float = 5.0,
    require_atmospheric: Optional[bool] = None,
    feed_mass_fractions: Optional[dict[str, float]] = None,
    top_k: Optional[int] = None,
    min_solubility_pct: float = 5.0,
    minimum_qualifying_solvent_count: Optional[int] = None,
    max_retained_pct: Optional[float] = None,
) -> str:
    """Adaptively screen absolute dissolution or target/off-target separation.

    Use this directly when a user asks whether several named feed polymers can
    be distinguished by solubility and which solvents work for each target;
    choose ``target_dissolution`` for that independent target screen.  This
    tool does not calculate cooling or precipitation order.

    Choose this for broad solvent discovery, or for one/many-polymer
    dissolution selectivity over a temperature range.  Omit ``top_k`` to keep
    the default shortlist (5 solvents for one polymer, 3 per target
    otherwise).  An explicit value is honoured in the raw payload; the compact
    may show fewer and then sets ``ranked_candidates_truncated`` and
    ``ranked_candidates_total``.

    Multi-polymer catalog provenance names only polymers whose actual
    pair-screen count at the highest screened temperature is below 90% of the
    stored-grid solvent catalog.  A one-polymer screen reports its exact count.

    For a lowest-temperature question about how many solvents clear a modeled
    solubility threshold, pass one feed polymer, the requested
    ``min_solubility_pct``, and ``minimum_qualifying_solvent_count``.  The
    result then reports full-candidate counts at each common grid setpoint;
    never infer that answer from the per-solvent best-temperature shortlist.
    Saturated 100 wt% ceilings qualify through 100 and share a ceiling rank.

    ``max_retained_pct`` is the "keep the others intact" limit: with it, a solvent qualifies when the target reaches
    ``min_solubility_pct`` and every retained polymer stays at or below this wt% (the engine's insolubility level is
    1); selectivity only orders them. Without it, target dissolution qualifies on a selectivity of at least 5 points,
    which does not keep a retained polymer intact: ``retained_intact_total_by_target`` counts the solvents that do.

    ``require_atmospheric`` is tri-state: ``None`` keeps solvents with missing
    boiling-point data but excludes conditions at or above a recorded boiling
    point; ``True`` excludes both causes; ``False`` excludes neither.
    """
    request = read_screen_request(
        feed_polymers, temperature_min_c, temperature_max_c, target_polymers, solvents, ranking_mode, strict_maximum,
        temperature_step_c, require_atmospheric, feed_mass_fractions, top_k, min_solubility_pct,
        minimum_qualifying_solvent_count, max_retained_pct,
    )
    kind = request.kind
    screens = [screen_target(request, target) for target in request.targets]
    recommendations = {screen.target: _target_recommendation(request, screen) for screen in screens}
    directions = [_screened_direction(request, screen) for screen in screens]
    exclusions = _atmospheric_exclusion_counts()
    for screen in screens:
        for reason, count in screen.exclusions.items():
            exclusions[reason] += count

    ranked = sorted((row for screen in screens for row in screen.shortlist), key=_screen_order)
    if kind is _ABSOLUTE:
        _assign_clipped_ceiling_ranks(ranked, rank_key="overall_rank")
    else:
        for rank, row in enumerate(ranked, 1):
            row["overall_rank"] = rank
    for row in ranked:
        row.pop("ranking_score", None)
    recommended = ranked[0] if ranked else None
    threshold_margin = (
        None if kind is _ABSOLUTE or recommended is None else float(recommended["selectivity_pct"]) - 5.0
    )
    weak = (
        recommended is None or not recommended["meets_solubility_threshold"]
        or (kind is not _ABSOLUTE and recommended["selectivity_pct"] < 5.0)
    )
    return tool_success(
        "screen_polymer_separation",
        display=_screen_table(request, ranked),
        analysis_type=kind.analysis_type,
        screen_mode=kind.screen_mode,
        ranking_mode=request.ranking_mode,
        ranking_metric=kind.ranking_metric,
        polymers=request.names,
        target_polymers=request.targets,
        solvents=[canonical_solvent_name(solvent) for solvent in request.solvents or ()],
        candidate_scope="all_supported_solvents" if request.solvents is None else "requested_solvents",
        temperature_min_c=request.temperature_min_c,
        temperature_max_c=request.temperature_max_c,
        strict_maximum=request.strict_maximum,
        temperature_step_c=request.temperature_step_c,
        temperature_scope=_temperature_scope(*request.bounds_supplied),
        require_atmospheric=require_atmospheric,
        atmospheric_filter_policy=_atmospheric_filter_policy_name(require_atmospheric),
        pressure_basis=pressure_basis(require_atmospheric),
        selectivity_definition=kind.selectivity_definition,
        selectivity_unit=kind.selectivity_unit,
        selectivity_is_absolute=kind.selectivity_is_absolute,
        selectivity_threshold_pct=kind.selectivity_threshold_pct,
        solubility_threshold_pct=request.solubility_threshold if kind is _ABSOLUTE else None,
        strong_overlap_ratio_threshold=kind.strong_overlap_ratio_threshold,
        strong_overlap_definition=kind.strong_overlap_definition,
        solubility_unit="wt_pct_solution_concentration",
        target_recommendations=recommendations,
        screened_directions=directions,
        temperature_basis=_screen_temperature_basis(request),
        # A shortlist is not the screen: how many solvents qualified for each target, against how many
        # ranked_candidates shows. The large-result view leaves screened_directions out, so the totals and the split
        # by direction are repeated here.
        qualifying_total_by_target={item["dissolved_polymer"]: item["qualifying_total"] for item in directions},
        **({
            "qualifying_by_gap_direction_by_target": {
                item["dissolved_polymer"]: item["qualifying_by_gap_direction"] for item in directions
            },
        } if kind is _GAP else {}),
        # How many of the screened solvents reach the target level and keep every retained polymer intact (at or
        # below max_retained_pct, else 1 wt%); qualifying_total_by_target counts the screen's own rule.
        retained_intact_total_by_target={
            screen.target: sum(
                1 for row in screen.every_solvent if row["meets_solubility_threshold"] and row["retained_intact"]
            ) for screen in screens
        } if kind is _SELECTIVITY else None,
        max_retained_pct=request.max_retained_pct,
        qualifying_rule=_qualifying_rule(request),
        shortlist_per_target=request.shortlist_limit,
        shortlist_is_default=top_k is None,
        ranked_candidates=ranked,
        recommended_condition=recommended,
        best_result_is_weak=weak,
        best_result_is_marginal=not weak and threshold_margin is not None and 0.0 <= threshold_margin < 0.01,
        threshold_margin_pct=threshold_margin,
        screened_conditions=sum(screen.screened_conditions for screen in screens),
        **exclusions,
        solvent_catalog_provenance=_screen_catalog_provenance(request.names, max(request.temperatures)),
        warnings=_screen_warnings(request, directions, ranked),
        model_basis=SOLUBILITY_MODEL_BASIS,
        feed_mass_fractions=request.composition,
        **({} if request.shortlist_requested is None else {"shortlist_requested": request.shortlist_requested}),
        **(screens[0].common_temperature),
        **solvent_scope_stamp(),
    )


@_with_solvent_scope
@_answers_refusals
def screen_pairwise_solubility_overlap(
    feed_polymers: list[str],
    temperature_min_c: Optional[float] = None,
    temperature_max_c: Optional[float] = None,
    solvents: Optional[list[str]] = None,
    strict_maximum: bool = False,
    temperature_step_c: float = 5.0,
    require_atmospheric: Optional[bool] = None,
    top_k: Optional[int] = None,
) -> str:
    """Rank all feed pairs by best gap; not a directional X-from-Y process screen.

    Choose this for a whole-feed polymer-pair solubility-window ranking over
    every modeled identity and inherited bound.  Reserve it for an explicit
    pair, overlap, hardest-pair, or pair-rank request.  Qualitative
    polymer-solvent RED cannot produce this thermodynamic ranking even when
    the user calls it Hansen; delegate only actual RED matrices.  Omit
    ``top_k`` to return every pair.  An explicit value still evaluates every
    pair, then keeps that many of the sorted ranking; the compact may show
    fewer and then sets ``ranked_pairs_truncated`` and ``ranked_pairs_total``.
    Its tri-state ``require_atmospheric`` policy is inherited unchanged by
    every underlying directional screen.
    """
    if not isinstance(feed_polymers, (list, tuple)):
        raise _InputError("invalid_feed_polymers", "feed_polymers must be a list.")
    names, unsupported = _grid_polymers(_unique_names(feed_polymers))
    if unsupported:
        raise _InputError("unknown_polymer", "Unsupported feed polymer(s): " + ", ".join(unsupported),
                          unsupported_polymers=unsupported)
    if len(names) < 2:
        raise _InputError("insufficient_feed_polymers", "At least two polymers are required.")

    ranked: list[dict[str, Any]] = []
    atmospheric_exclusions = _atmospheric_exclusion_counts()
    for index, first in enumerate(names[:-1]):
        for second in names[index + 1:]:
            try:
                request = read_screen_request(
                    [first, second], temperature_min_c, temperature_max_c, [first], solvents, "separation_gap",
                    strict_maximum, temperature_step_c, require_atmospheric,
                )
                screen = screen_target(request, first)
            except _InputError:
                screen = None
            if screen is None or screen.best is None:
                raise _InputError("pair_overlap_screen_failed",
                                  f"No comparable thermodynamic conditions for {first}/{second}.",
                                  failed_pair=[first, second])
            for reason, count in screen.exclusions.items():
                atmospheric_exclusions[reason] += count
            candidate = screen.best
            ranked.append({
                "polymers": [first, second],
                "maximum_absolute_gap_pct": candidate["selectivity_pct"],
                "best_discriminating_condition": {
                    "solvent": candidate["solvent"],
                    "temperature_c": candidate["temperature_c"],
                    "solubilities_wt_pct": {
                        first: candidate["target_solubility_pct"],
                        second: candidate["closest_off_target_solubility_pct"],
                    },
                    **({"ghs_signal_word": candidate["ghs_signal_word"]}
                       if "ghs_signal_word" in candidate else {}),
                },
            })
    ranked.sort(key=lambda row: (row["maximum_absolute_gap_pct"], row["polymers"]))
    for rank, row in enumerate(ranked, 1):
        row["relative_overlap_rank"] = rank
    evaluated_pair_count = len(ranked)
    extra: dict[str, Any] = {}
    if top_k is not None:
        requested = _top_k(top_k)
        extra["shortlist_requested"] = requested
        ranked = ranked[:requested]
    return tool_success(
        "screen_pairwise_solubility_overlap",
        analysis_type="pairwise_thermodynamic_separability",
        polymers=names, evaluated_pair_count=evaluated_pair_count, ranked_pairs=ranked,
        ranking_definition=("ascending maximum absolute modeled-solubility gap available to each "
                            "pair; a smaller best gap means greater relative overlap"),
        temperature_min_c=request.temperature_min_c,
        temperature_max_c=request.temperature_max_c,
        strict_maximum=bool(strict_maximum), temperature_step_c=float(temperature_step_c),
        temperature_dependent=True, require_atmospheric=require_atmospheric,
        atmospheric_filter_policy=_atmospheric_filter_policy_name(require_atmospheric),
        pressure_basis=pressure_basis(require_atmospheric),
        **atmospheric_exclusions,
        solubility_unit="wt_pct_solution_concentration", gap_unit="percentage_points",
        hansen_parameters_used=False,
        hansen_applicability=("Hansen RED is a temperature-independent polymer-solvent compatibility "
                              "screen and cannot rank thermodynamic polymer-pair overlap."),
        evidence_class="temperature_dependent_thermodynamic_screen",
        solvent_catalog_provenance=get_solvent_catalog_provenance(),
        warnings=["Pair ranks are relative; they do not prove inseparability.",
                  "Each pair is optimized independently, not as a route.",
                  "Modeled wt% solution concentration is not recovery or purity."],
        model_basis="pairwise reuse of the unified grid-first solubility screen",
        **extra,
        **solvent_scope_stamp(),
    )
