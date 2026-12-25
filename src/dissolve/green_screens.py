"""Rank solvents by a green score: for one dissolution, or to replace the worst solvent of a route."""

from __future__ import annotations

import math
from collections import defaultdict
from functools import partial
from typing import Any, Literal, Mapping, NamedTuple, Optional

from . import thermodynamics as thermo
from .chem21 import _chem21_worst
from .contracts import tool_success
from .polymer_screens import _DirectionGrid, _rank_screen_candidates
from .pubchem_readers import _number
from .safety import (
    SafetySnapshotRefuse,
    _box,
    _grid_gscore,
    _model_source_families,
    _refuse_snapshot,
    _row,
    build_safety_profile,
    score_chem21_she,
)
from .thermodynamics import (
    _atmospheric_exclusion_counts,
    _excluded_at_every_temperature,
    _lowest_qualifying,
    _temperature_grid,
)
from .tool_inputs import _answers_refusals, _grid_polymers, _InputError, _require_point_polymer, _retained_limit

_DEFAULT_MINIMUM_G_SCORE = 6.0
_UNSOURCED_G_FLOOR_WARNING = (
    "Default G-score floor 6.0 has no regulatory or literature citation "
    "on this function."
)
_CHEM21_LABELS = {"chem21_safety": "CHEM21 Safety", "chem21_worst": "CHEM21 worst of S/H/E"}


def _chem21_metric_value(payload: Mapping[str, Any], metric: str) -> Optional[int]:
    """The score that metric (chem21_safety or chem21_worst) ranks by."""
    return payload.get("chem21_safety_score") if metric == "chem21_safety" else _chem21_worst(payload)


def _chem21_ceiling_disclosure(ceiling: Optional[float]) -> dict[str, Any]:
    return {
        "maximum_chem21_score": ceiling,
        "maximum_chem21_score_source": "default" if ceiling is None else "user",
        "maximum_chem21_score_citation_status": "not_applied" if ceiling is None else "user_requested",
    }


def _screening_metric(metric: object, maximum_chem21_score: object) -> str:
    """The score a screen ranks by: g_score (the default), chem21_worst or chem21_safety. Plain "chem21" means the
    worst of Safety, Health and Environment; the Safety sub-score alone has to be asked for."""
    token = "" if metric is None else str(metric).strip()
    token = {"": "g_score", "chem21": "chem21_worst"}.get(token, token)
    if token != "g_score" and token not in _CHEM21_LABELS:
        raise _InputError(
            "invalid_metric",
            "metric must be g_score, chem21 (= chem21_worst, the default CHEM21 metric), chem21_safety, or chem21_worst.",
        )
    if token == "g_score" and maximum_chem21_score is not None:
        raise _InputError("invalid_metric_filter", "maximum_chem21_score applies only when metric is a CHEM21 score.")
    return token


_RISK_PRIORITY = {
    "not_assessed": 0, "low": 1, "moderate": 2,
    "incomplete": 3, "high": 4, "critical": 5,
}


def _safety_priority(row: dict[str, Any]) -> tuple[float, ...]:
    flags = set(row.get("heating_flags") or [])
    g_score = _number(row.get("g_score"))
    return (
        float(_RISK_PRIORITY.get(str(row.get("heating_risk_level")), 0)),
        float("at_or_above_autoignition" in flags),
        float("at_or_above_normal_boiling_point" in flags),
        float(row.get("operating_at_or_above_flash_point") is True),
        float(str(row.get("ghs_signal_word") or "").casefold() == "danger"),
        -float(g_score if g_score is not None else -math.inf),
        float(len(row.get("ghs_pictograms") or [])),
    )


def _decision_safety(row: dict[str, Any]) -> dict[str, Any]:
    row = {**row, "source_families": _model_source_families(row)}
    keys = (
        "solvent", "operating_temp_c", "heating_risk_level", "heating_flags",
        "boiling_point_c", "flash_point_c", "operating_at_or_above_flash_point",
        "autoignition_c", "g_score", "g_score_is_ml_predicted", "ghs_signal_word",
        "ghs_pictograms", "ghs_pictograms_without_retained_statement",
        "key_hazard_statements", "occupational_exposure_limits", "ld50_values",
        "data_gaps", "source_families",
    )
    return {key: row.get(key) for key in keys if row.get(key) is not None}


def _format_substitution_comparison(
    current: dict[str, Any], replacement: Optional[dict[str, Any]], retention: float,
) -> str:
    value = lambda item: "—" if item is None else f"{float(item):.2f}"
    lines = [
        "G-score is a sourced screening proxy; higher is treated as preferable.",
        f"Comparable means retaining at least {retention:.2f} of current modeled selectivity.",
        f"{'Role':<12} {'Solvent':<20} {'T C':>6} {'Sel pts':>8} {'G':>6} {'Flash C':>8} {'Heat risk':<10}",
        "─" * 78,
    ]
    for role, row in (("current", current), ("candidate", replacement)):
        if not row:
            continue
        safety = row.get("safety") or {}
        lines.append(
            f"{role:<12} {str(row.get('solvent') or '')[:20]:<20} "
            f"{value(row.get('temperature_c')):>6} {value(row.get('selectivity_pct')):>8} "
            f"{value(safety.get('g_score')):>6} {value(safety.get('flash_point_c')):>8} "
            f"{str(safety.get('heating_risk_level') or 'unknown'):<10}"
        )
    if replacement:
        lines.extend([
            "",
            f"Selectivity give-up: {value(replacement.get('selectivity_loss_points'))} percentage points",
            f"G-score change: {value(replacement.get('g_score_change'))}",
        ])
    return _box("DISSOLVE ROUTE SOLVENT SUBSTITUTION", lines)


def _g_floor_disclosure(g_floor: float, *, supplied: bool) -> dict[str, Any]:
    """Publish the G-score floor and whether the omitted default is unsourced."""
    return {
        "minimum_g_score": g_floor,
        "minimum_g_score_source": "user" if supplied else "default",
        "minimum_g_score_citation_status": (
            "user_requested" if supplied else "unsourced"
        ),
    }


def _g_floor_warnings(*, supplied: bool) -> list[str]:
    if supplied:
        return []
    return [_UNSOURCED_G_FLOOR_WARNING]


def _tie_break(row: dict[str, Any]) -> float:
    """Higher selectivity first; a one-polymer screen has none, so higher solubility of the polymer instead."""
    value = row.get("selectivity_pct")
    return float(row["target_solubility_pct"] if value is None else value)


def _tie_break_text(retained: list[str]) -> str:
    return "higher selectivity" if retained else "higher solubility of the polymer"


def _heuristics_warning(solubility_floor: float, selectivity_floor: float, retained: list[str]) -> str:
    if not retained:
        return f"The {solubility_floor:g} wt% solubility reference is a screening heuristic, not a recovery or purity criterion."
    return (f"The {solubility_floor:g} wt% target-solubility and {selectivity_floor:g}-percentage-point selectivity "
            "references are screening heuristics, not recovery or purity criteria.")


def _gap_text(row: dict[str, Any]) -> str:
    value = row.get("selectivity_pct")
    return "n/a" if value is None else f"{value:.3f}"


class _GreenRequest(NamedTuple):
    """What a green-solvent screen was asked, checked and with its defaults filled in."""

    target: str
    retained: list[str]
    temperature_min_c: float
    temperature_max_c: float
    strict_maximum: bool
    require_atmospheric: Optional[bool]
    exclude_chlorinated: bool
    metric: str
    g_floor: float
    g_floor_supplied: bool
    solubility_floor: float
    selectivity_floor: float
    limit: int
    chem21_ceiling: Optional[float]


def _green_scope_gap(
    request: _GreenRequest, feed_polymers: list[str], polymers: list[str], unsupported: list[str],
) -> str:
    """The answer when the solubility grid does not cover the whole feed, so nothing was screened."""
    return tool_success(
        "screen_green_solvent_candidates", analysis_type="green_first_solvent_scope_gap", complete=False,
        requested_polymers=list(dict.fromkeys(str(item).strip() for item in feed_polymers if str(item).strip())),
        polymers=polymers, target_polymer=request.target,
        unsupported_thermodynamic_polymers=unsupported,
        temperature_min_c=request.temperature_min_c, temperature_max_c=request.temperature_max_c,
        strict_maximum=request.strict_maximum, exclude_chlorinated=request.exclude_chlorinated,
        **_g_floor_disclosure(request.g_floor, supplied=request.g_floor_supplied),
        minimum_target_solubility_wt_pct=request.solubility_floor,
        minimum_selectivity_points=request.selectivity_floor,
        selectivity_computable=False, screen_executed=False,
        available_thermodynamic_polymers=sorted(thermo.get_available_polymers()),
        provenance={"thermodynamics": "thermodynamics.duckdb", "g_score_screen": "not executed"},
        warnings=[
            "No solvent shortlist was ranked because every feed polymer needs thermodynamic coverage for target/off-target selectivity.",
            "HSP fallback evidence is qualitative and cannot satisfy a numerical selectivity constraint.",
            *_g_floor_warnings(supplied=request.g_floor_supplied),
        ],
    )


def _score_exclusion(
    request: _GreenRequest, g_score: Optional[float], chem21: Mapping[str, Any], contains_chlorine: bool,
) -> Optional[str]:
    """Why a solvent's score or its chlorine keeps it out of the screen; None when neither does."""
    by_g_score = request.metric == "g_score"
    score = g_score if by_g_score else _chem21_metric_value(chem21, request.metric)
    if score is None:
        return "missing_g_score" if by_g_score else "missing_chem21"
    if request.exclude_chlorinated and contains_chlorine:
        return "chlorinated"
    if by_g_score:
        return "below_g_score" if score < request.g_floor else None
    return "above_chem21" if request.chem21_ceiling is not None and float(score) > request.chem21_ceiling else None


def _dissolves_selectively(
    request: _GreenRequest, solvent_key: str, temperature: float,
) -> Optional[tuple[float, dict[str, float], Optional[str], Optional[float]]]:
    """The target's solubility, the other polymers' values, the most soluble of those and the gap to it, when the
    target and the gap reach their floors at this temperature; else None. One polymer alone has no gap to reach."""
    target_value = thermo.get_solubility_result(request.target, solvent_key, temperature).get("solubility_pct")
    off_targets = {
        polymer: thermo.get_solubility_result(polymer, solvent_key, temperature).get("solubility_pct")
        for polymer in request.retained
    }
    if target_value is None or None in off_targets.values() or target_value < request.solubility_floor:
        return None
    limiting = max(off_targets, key=off_targets.get) if off_targets else None
    selectivity = None if limiting is None else float(target_value) - float(off_targets[limiting])
    if selectivity is not None and selectivity < request.selectivity_floor:
        return None
    return float(target_value), off_targets, limiting, selectivity


def _green_candidate(
    request: _GreenRequest, solvent_key: str, temperatures: list[float],
    left_out: dict[str, set[str]], atmospheric_exclusions: dict[str, int],
) -> Optional[dict[str, Any]]:
    """One solvent at the lowest temperature that qualifies, or None after noting what left it out."""
    solvent = thermo.canonical_solvent_name(solvent_key)
    gscore = _grid_gscore(solvent_key)
    g_score = _number(gscore.get("g_score"))
    chem21 = {} if request.metric == "g_score" else score_chem21_she(solvent)
    # The structure comes with the G-score. Every solvent without one that contains chlorine says so in its name.
    contains_chlorine = "Cl" in str(gscore.get("smiles") or "") or "chlor" in solvent.casefold()
    exclusion = _score_exclusion(request, g_score, chem21, contains_chlorine)
    if exclusion is not None:
        left_out[exclusion].add(solvent)
        return None
    if thermo.has_solubility_pair(request.target, solvent_key) and not all(
        thermo.has_solubility_pair(polymer, solvent_key) for polymer in request.retained
    ):
        atmospheric_exclusions["excluded_for_missing_retained_value"] += 1
        return None
    boiling = thermo.get_boiling_point(solvent_key)
    temperature = None
    excluded = _excluded_at_every_temperature(temperatures, boiling, request.require_atmospheric)
    if excluded is None:
        temperature, found, excluded = _lowest_qualifying(
            temperatures, boiling, request.require_atmospheric, partial(_dissolves_selectively, request, solvent_key),
        )
    if temperature is None:
        if excluded is None:
            left_out["no_condition"].add(solvent)
        else:
            atmospheric_exclusions[excluded] += 1
        return None
    target_value, off_targets, limiting, selectivity = found
    return {
        "solvent": solvent,
        "temperature_c": temperature,
        "target_polymer": request.target,
        "target_solubility_pct": target_value,
        "limiting_off_target_polymer": limiting,
        "max_off_target_solubility_pct": None if limiting is None else float(off_targets[limiting]),
        "off_target_solubilities_pct": off_targets,
        "selectivity_pct": selectivity,
        "boiling_point_c": boiling,
        "boiling_point_margin_c": None if boiling is None else boiling - temperature,
        "atmospheric_feasible": None if boiling is None else temperature < boiling,
        "g_score": g_score,
        "g_score_rating": None if g_score is None else "Excellent" if g_score >= 8.0 else "Good",
        "g_score_source": gscore.get("source"),
        "g_score_is_ml_predicted": bool(gscore.get("ml_predicted")),
        "g_score_uncertainty": gscore.get("uncertainty"),
        "g_score_data_quality": gscore.get("data_quality"),
        "solvent_classification": gscore.get("classification"),
        "contains_chlorine": contains_chlorine,
        **thermo.get_solvent_hazard_framing(solvent_key),
        **({
            "chem21_safety_score": chem21["chem21_safety_score"],
            "chem21_health_score": chem21["chem21_health_score"],
            "chem21_environment_score": chem21["chem21_environment_score"],
            "chem21_worst": _chem21_worst(chem21),
            "chem21_default_ranking": chem21["chem21_default_ranking"],
        } if chem21 else {}),
    }


def _green_display(
    request: _GreenRequest, headline: str, score_column: str, score_texts: list[str], ranked: list[dict[str, Any]],
) -> str:
    return _box("DISSOLVE GREEN-FIRST SOLVENT SCREEN", [
        f"Green-first filter: {'non-chlorinated; ' if request.exclude_chlorinated else ''}{headline}.",
        f"{'Rank':<5} {'Solvent':<22} {score_column:>6} {'T C':>7} {'Target wt%':>10} {'Gap pts':>9}",
        "─" * 64,
        *(
            f"{row['rank']:<5} {str(row['solvent'])[:22]:<22} {score:>6} "
            f"{row['temperature_c']:>7.1f} {row['target_solubility_pct']:>9.3f} "
            f"{_gap_text(row):>9}"
            for row, score in zip(ranked, score_texts)
        ),
    ])


@_answers_refusals
def screen_green_solvent_candidates(
    feed_polymers: list[str],
    target_polymer: Optional[str] = None,
    temperature_min_c: Optional[float] = None,
    temperature_max_c: Optional[float] = None,
    strict_maximum: bool = False,
    require_atmospheric: Optional[bool] = None,
    exclude_chlorinated: bool = True,
    minimum_g_score: Optional[float] = None,
    minimum_target_solubility_wt_pct: float = 5.0,
    minimum_selectivity_points: float = 5.0,
    limit: int = 5,
    metric: Optional[Literal["g_score", "chem21", "chem21_safety", "chem21_worst"]] = None,
    maximum_chem21_score: Optional[float] = None,
) -> str:
    """Apply sourced green/safety filters before thermodynamic tie-breaks; metric g_score (default) or chem21 = CHEM21 worst of Safety/Health/Environment, the default CHEM21 metric (chem21_safety opts into the Safety sub-score alone). One feed polymer screens greener solvents that dissolve it; several screen solvents that dissolve target_polymer selectively over the rest.

    ``require_atmospheric=None`` keeps missing boiling-point data while
    excluding known-too-low conditions; ``True`` excludes both and ``False``
    excludes neither.
    """
    if not isinstance(feed_polymers, list) or not feed_polymers:
        raise _InputError("invalid_feed", "At least one feed polymer is required.")
    if target_polymer is None:  # one polymer is its own target; several need it named
        if len(feed_polymers) > 1:
            raise _InputError(
                "invalid_input", "Name the target_polymer to dissolve when there are several feed polymers.")
        target_polymer = str(feed_polymers[0])
    polymers, unsupported = _grid_polymers([str(supplied) for supplied in feed_polymers])
    _require_point_polymer(target_polymer, "target_polymer")
    target = thermo.resolve_polymer(str(target_polymer))
    metric_token = _screening_metric(metric, maximum_chem21_score)
    try:
        request = _GreenRequest(
            target=target or str(target_polymer),
            retained=[polymer for polymer in polymers if polymer != target],
            temperature_min_c=float(thermo.FITTED_TEMP_MIN_C if temperature_min_c is None else temperature_min_c),
            temperature_max_c=float(thermo.FITTED_TEMP_MAX_C if temperature_max_c is None else temperature_max_c),
            strict_maximum=bool(strict_maximum), require_atmospheric=require_atmospheric,
            exclude_chlorinated=bool(exclude_chlorinated), metric=metric_token,
            g_floor=float(_DEFAULT_MINIMUM_G_SCORE if minimum_g_score is None else minimum_g_score),
            g_floor_supplied=minimum_g_score is not None,
            solubility_floor=float(minimum_target_solubility_wt_pct),
            selectivity_floor=float(minimum_selectivity_points),
            limit=max(1, min(int(limit), 10)),
            chem21_ceiling=None if maximum_chem21_score is None else float(maximum_chem21_score),
        )
    except (TypeError, ValueError):
        raise _InputError("invalid_numeric_input", "Bounds, thresholds, and limit must be numeric.") from None
    lower, upper = request.temperature_min_c, request.temperature_max_c
    if upper < lower or not all(math.isfinite(value) for value in (
        lower, upper, request.g_floor, request.solubility_floor, request.selectivity_floor,
        *(() if request.chem21_ceiling is None else (request.chem21_ceiling,)),
    )):
        raise _InputError("invalid_numeric_input", "Bounds and thresholds must be finite and ordered.")
    if unsupported or target not in polymers:
        return _green_scope_gap(request, feed_polymers, polymers, unsupported)
    temperatures = _temperature_grid(lower, upper, 5.0, request.strict_maximum)
    if not temperatures:
        raise _InputError("empty_temperature_grid", "No temperatures remain inside the requested bound.")

    left_out: dict[str, set[str]] = defaultdict(set)
    atmospheric_exclusions = _atmospheric_exclusion_counts()
    eligible = [
        row for solvent_key in sorted(thermo.get_available_solvents())
        if (row := _green_candidate(request, solvent_key, temperatures, left_out, atmospheric_exclusions)) is not None
    ]
    by_g_score = request.metric == "g_score"
    score_field = {"g_score": "g_score", "chem21_safety": "chem21_safety_score"}.get(request.metric, "chem21_worst")
    eligible.sort(key=lambda row: (
        -float(row[score_field]) if by_g_score else float(row[score_field]), float(row["temperature_c"]),
        -_tie_break(row), str(row["solvent"]),
    ))
    ranked = eligible[:request.limit]
    for rank, row in enumerate(ranked, 1):
        row["rank"] = rank

    heuristics = [
        _heuristics_warning(request.solubility_floor, request.selectivity_floor, request.retained),
        "Normal-boiling-point feasibility is an operability check; flash point, toxicity, and heated handling still require candidate-specific assessment.",
    ]
    g_floor = request.g_floor
    if by_g_score:
        display = _green_display(
            request, f"G-score >= {g_floor:g}", "G", [f"{row['g_score']:.3f}" for row in ranked], ranked,
        )
        order = "G-score descending"
        warnings = [
            f"G-score >= {g_floor:g} is an EHS screening cutoff, not proof of low process hazard.",
            *heuristics,
            *_g_floor_warnings(supplied=request.g_floor_supplied),
        ]
        floor_fields = {
            **_g_floor_disclosure(g_floor, supplied=request.g_floor_supplied),
            "g_score_rating_floor": "Excellent" if g_floor >= 8.0 else "Good" if g_floor >= 6.0 else "Problematic",
        }
        metric_fields = {}
    else:
        label = _CHEM21_LABELS[request.metric]
        display = _green_display(
            request, f"{label} (lower is better)", "C21", [f"{row[score_field]:.0f}" for row in ranked], ranked,
        )
        order = f"{label} ascending"
        warnings = [
            f"{label} is a published hazard score (1–10, higher = more hazardous), not a G-score.",
            *heuristics,
        ]
        floor_fields = {}
        metric_fields = {
            "metric": request.metric,
            **_chem21_ceiling_disclosure(request.chem21_ceiling),
            "excluded_missing_chem21_count": len(left_out["missing_chem21"]),
            "excluded_above_chem21_score_count": len(left_out["above_chem21"]),
        }
    return tool_success(
        "screen_green_solvent_candidates", display=display,
        analysis_type="green_first_solvent_screen", polymers=polymers,
        target_polymer=request.target, other_polymers=request.retained,
        temperature_min_c=lower, temperature_max_c=upper,
        strict_maximum=request.strict_maximum, require_atmospheric=require_atmospheric,
        pressure_basis=thermo.pressure_basis(require_atmospheric),
        exclude_chlorinated=request.exclude_chlorinated,
        **floor_fields,
        minimum_target_solubility_wt_pct=request.solubility_floor,
        minimum_selectivity_points=request.selectivity_floor,
        condition_selection=(
            "lowest screened atmospheric temperature meeting both thermodynamic references"
            if require_atmospheric is True else
            "lowest screened temperature below the recorded boiling point, while retaining "
            "solvents with no boiling point on record, meeting both thermodynamic references"
            if require_atmospheric is None else
            "lowest screened temperature meeting both thermodynamic references"
        ),
        ranking_basis=f"{order}, then lower qualifying temperature and " + _tie_break_text(request.retained),
        eligible_candidate_count=len(eligible), ranked_candidates=ranked,
        excluded_chlorinated=sorted(left_out["chlorinated"]),
        excluded_below_g_score_count=len(left_out["below_g_score"]),
        excluded_missing_g_score_count=len(left_out["missing_g_score"]),
        excluded_no_qualifying_condition_count=len(left_out["no_condition"]),
        **atmospheric_exclusions,
        best_result_is_weak=not ranked,
        provenance={
            "thermodynamics": "thermodynamics.duckdb",
            "g_score_sources": "; ".join(
                sorted({str(row["g_score_source"]) for row in eligible if row["g_score_source"]})),
        },
        solvent_catalog_provenance=thermo.get_solvent_catalog_provenance(),
        artifact={
            "kind": "green_solvent_screen", "format": "text",
            "title": "Green-first solvent screen",
        },
        warnings=warnings,
        model_basis="green-first filter over the unified grid-first solubility model and sourced solvent scores",
        **thermo.solvent_scope_stamp(),
        **metric_fields,
    )


_COMPARED_FIELDS = (
    "solvent", "temperature_c", "target_solubility_pct",
    "max_off_target_solubility_pct", "off_target_solubilities_pct",
    "limiting_off_target_polymer", "selectivity_pct",
    "boiling_point_c", "boiling_point_margin_c", "atmospheric_feasible",
)


class _GScoreRule:
    """Replace the stage with the worst safety screen by the comparable solvent of the highest G-score above its own."""

    aim = "higher sourced G-score"
    worst_stage_basis = {
        "method": "lexicographic sourced safety-screen priority",
        "priority": [
            "heating risk", "critical thermal flags", "above flash point",
            "GHS Danger", "lower G-score", "pictogram count",
        ],
    }
    warnings = (
        "G-score is a screening proxy, not a complete life-cycle or safety assessment.",
        "A higher G-score does not imply safer heated operation; compare flash point and heating risk separately.",
    )

    def scored(self, stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return stages  # a stage's safety facts already hold its G-score

    def worst(self, stages: list[dict[str, Any]]) -> dict[str, Any]:
        return max(stages, key=lambda stage: _safety_priority(stage["safety"]))

    def candidate_fields(self, solvent: str) -> Optional[dict[str, Any]]:
        return {}

    def order(self, row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            not row["higher_g_score"], -float(row["g_score_change"] or -math.inf),
            float(row["selectivity_loss_points"]), str(row.get("solvent") or ""),
        )

    def improves(self, row: dict[str, Any], worst: dict[str, Any]) -> bool:
        return row["higher_g_score"]

    def summary(self, eligible_count: int) -> dict[str, Any]:
        return {}


class _Chem21Rule:
    """Replace the stage with the highest CHEM21 score by the comparable solvent with the lowest score below its own."""

    def __init__(self, metric: str, ceiling: Optional[float]) -> None:
        self.metric, self.ceiling, label = metric, ceiling, _CHEM21_LABELS[metric]
        self.missing: set[str] = set()
        self.above_ceiling: set[str] = set()
        self.aim = f"strictly lower {label}"
        self.worst_stage_basis = {
            "method": f"max {label} among stages with a finite Safety score",
            "priority": [label],
        }
        self.warnings = (
            f"{label} is a published hazard score (1–10, higher = more hazardous), not a G-score.",
            "A lower CHEM21 score does not imply safer heated operation; compare flash point and heating risk separately.",
        )

    def scored(self, stages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        scored = []
        for stage in stages:
            payload = score_chem21_she(str(stage["solvent"]))
            scored.append({
                **stage, "chem21_payload": payload, "chem21_metric_value": _chem21_metric_value(payload, self.metric),
            })
        return scored

    def worst(self, stages: list[dict[str, Any]]) -> dict[str, Any]:
        finite = [stage for stage in stages if stage["chem21_metric_value"] is not None]
        if not finite:
            raise _InputError("missing_chem21_score", "No route stage has a finite CHEM21 Safety score.")
        return max(finite, key=lambda stage: float(stage["chem21_metric_value"]))

    def candidate_fields(self, solvent: str) -> Optional[dict[str, Any]]:
        """The solvent's scores, or None when it has none or one above the ceiling."""
        payload = score_chem21_she(solvent)
        value = _chem21_metric_value(payload, self.metric)
        if value is None:
            self.missing.add(solvent)
            return None
        if self.ceiling is not None and float(value) > self.ceiling:
            self.above_ceiling.add(solvent)
            return None
        return {
            "chem21_safety_score": payload.get("chem21_safety_score"),
            "chem21_health_score": payload.get("chem21_health_score"),
            "chem21_environment_score": payload.get("chem21_environment_score"),
            "chem21_worst": _chem21_worst(payload),
            "chem21_metric_value": value,
        }

    def order(self, row: dict[str, Any]) -> tuple[Any, ...]:
        return (
            float(row["chem21_metric_value"]), float(row["selectivity_loss_points"]), str(row.get("solvent") or ""),
        )

    def improves(self, row: dict[str, Any], worst: dict[str, Any]) -> bool:
        return float(row["chem21_metric_value"]) < float(worst["chem21_metric_value"])

    def summary(self, eligible_count: int) -> dict[str, Any]:
        return {
            "metric": self.metric,
            **_chem21_ceiling_disclosure(self.ceiling),
            "eligible_candidate_count": eligible_count,
            "excluded_missing_chem21_count": len(self.missing),
            "excluded_above_chem21_score_count": len(self.above_ceiling),
            **({"chem21_ranking_rule": "table6_band_then_max"} if self.metric == "chem21_worst" else {}),
        }


def _route_stage(
    index: int, supplied: object, remaining: list[str], include_pubchem: bool,
) -> dict[str, Any]:
    """One step of the caller's route at its own temperature: solubilities, gap and safety facts."""
    if not isinstance(supplied, dict):
        raise _InputError("invalid_route_step", "Every route step must be an object.")
    # The planner's route_steps name the polymer under "dissolves", so a plan's steps can be passed here unchanged.
    target_label = str(
        supplied.get("dissolved_polymer") or supplied.get("polymer") or supplied.get("dissolves") or ""
    )
    _require_point_polymer(target_label, f"route_steps[{index - 1}].dissolved_polymer")
    target = thermo.resolve_polymer(target_label)
    solvent_key = thermo.resolve_solvent(str(supplied.get("solvent") or ""))
    operating = _number(supplied.get("temperature_c"))
    if target not in remaining or solvent_key is None or operating is None:
        problems = [
            *(["dissolved_polymer (the polymer this stage dissolves) is missing"] if not target_label else
              [f"{target_label} is not left in the stream at this stage"] if target not in remaining else []),
            *(["solvent is missing or not recognised"] if solvent_key is None else []),
            *(["temperature_c is missing"] if operating is None else []),
        ]
        raise _InputError(
            "invalid_route_step", f"Invalid route step {index}: {'; '.join(problems)}. Each step needs "
            "dissolved_polymer, solvent and temperature_c, as in a plan's route_steps.",
        )
    retained = [polymer for polymer in remaining if polymer != target]
    solubilities = {
        polymer: thermo.get_solubility_result(polymer, solvent_key, operating).get("solubility_pct")
        for polymer in (target, *retained)
    }
    if None in solubilities.values():
        raise _InputError("missing_stage_evidence", f"Route step {index} lacks thermodynamic evidence.")
    target_value = float(solubilities[target])
    highest = max((float(solubilities[polymer]) for polymer in retained), default=0.0)
    solvent = thermo.canonical_solvent_name(solvent_key)
    return {
        "stage": index, "dissolved_polymer": target,
        "retained_polymers": retained,
        "solvent": solvent,
        "solvent_data_key": solvent_key, "temperature_c": operating,
        "target_solubility_pct": target_value,
        "max_off_target_solubility_pct": highest,
        "selectivity_pct": target_value - highest,
        "safety": _decision_safety(_row(build_safety_profile(solvent, operating, include_pubchem))),
    }


def _substitution_row(
    worst: dict[str, Any], candidate: dict[str, Any], safety: dict[str, Any], metric_fields: dict[str, Any],
) -> dict[str, Any]:
    """One replacement solvent beside the stage it would replace: what the route gives up and what it gains."""
    current = worst["safety"]
    current_g, candidate_g = _number(current.get("g_score")), _number(safety.get("g_score"))
    g_change = None if current_g is None or candidate_g is None else candidate_g - current_g
    current_flash, candidate_flash = current.get("flash_point_c"), safety.get("flash_point_c")
    flash_known = current_flash is not None and candidate_flash is not None
    current_selectivity, selectivity = float(worst["selectivity_pct"]), float(candidate["selectivity_pct"])

    def risk(row: dict[str, Any]) -> int:
        return _RISK_PRIORITY.get(str(row.get("heating_risk_level")), 0)

    return {
        **{key: candidate.get(key) for key in _COMPARED_FIELDS},
        "selectivity_loss_points": current_selectivity - selectivity,
        "selectivity_retained_fraction": selectivity / current_selectivity if current_selectivity else None,
        "g_score_change": g_change,
        "higher_g_score": g_change is not None and g_change > 0.0,
        **metric_fields,
        "heating_risk_improved": risk(safety) < risk(current),
        "flash_point_change_c": float(candidate_flash) - float(current_flash) if flash_known else None,
        "flash_point_decrease_c": float(current_flash) - float(candidate_flash) if flash_known else None,
        "safety": safety,
    }


def _route_with_substitution(
    stages: list[dict[str, Any]], worst: dict[str, Any], replacement: dict[str, Any], residue: list[str],
) -> dict[str, Any]:
    """The route's steps with one stage's solvent and temperature replaced."""
    steps = []
    for stage in stages:
        selected = replacement if stage["stage"] == worst["stage"] else stage
        steps.append({
            "dissolved_polymer": stage["dissolved_polymer"],
            "solvent": selected["solvent"],
            "temperature_c": selected["temperature_c"],
        })
    final_residue = residue[0] if len(residue) == 1 else None
    return {
        "complete": final_residue is not None,
        "best_sequence": [step["dissolved_polymer"] for step in steps] + ([final_residue] if final_residue else []),
        "steps": steps, "final_residue": final_residue,
        "unresolved_polymers": [] if final_residue else residue,
    }


@_answers_refusals
def screen_route_solvent_substitutions(
    feed_polymers: list[str],
    route_steps: list[dict[str, Any]],
    temperature_min_c: Optional[float] = None,
    temperature_max_c: Optional[float] = None,
    strict_maximum: bool = False,
    require_atmospheric: Optional[bool] = None,
    min_selectivity_retention_fraction: float = 0.8,
    include_pubchem: bool = True,
    metric: Optional[Literal["g_score", "chem21", "chem21_safety", "chem21_worst"]] = None,
    maximum_chem21_score: Optional[float] = None,
    max_retained_pct: Optional[float] = 3.0,
) -> str:
    """Screen a whole route and replace its worst solvent without hard-coded candidates; metric g_score (default) or chem21 = CHEM21 worst of Safety/Health/Environment, the default CHEM21 metric; a replacement keeps every other polymer at that stage at or below max_retained_pct (default 3 wt%, as in the planner).

    ``require_atmospheric=None`` keeps missing boiling-point data while
    excluding known-too-low conditions; ``True`` excludes both and ``False``
    excludes neither.
    """
    tool = "screen_route_solvent_substitutions"
    if not isinstance(feed_polymers, list) or len(feed_polymers) < 2:
        raise _InputError("invalid_feed", "At least two feed polymers are required.")
    if not isinstance(route_steps, list) or not route_steps:
        raise _InputError("missing_route_steps", "At least one route step is required.")
    polymers, unsupported = _grid_polymers([str(supplied) for supplied in feed_polymers])
    if unsupported:
        raise _InputError("unknown_polymer", f"Unknown polymer: {unsupported[0]}")
    try:
        lower = thermo.FITTED_TEMP_MIN_C if temperature_min_c is None else float(temperature_min_c)
        upper = thermo.FITTED_TEMP_MAX_C if temperature_max_c is None else float(temperature_max_c)
        retention = float(min_selectivity_retention_fraction)
    except (TypeError, ValueError):
        raise _InputError("invalid_numeric_input", "Bounds and retention fraction must be numeric.") from None
    if not all(math.isfinite(value) for value in (lower, upper, retention)) or upper < lower:
        raise _InputError("invalid_numeric_input", "Bounds and retention fraction must be finite and ordered.")
    if not 0.0 < retention <= 1.0:
        raise _InputError("invalid_retention_fraction", "Retention fraction must be in (0, 1].")
    # The same limit as the planner's: a replacement solvent may leave every other polymer at this stage at most this
    # dissolved, so a substitution never breaks the rule the route it changes was planned under.
    max_retained_pct = _retained_limit(max_retained_pct)
    metric_token = _screening_metric(metric, maximum_chem21_score)
    try:
        ceiling = None if maximum_chem21_score is None else float(maximum_chem21_score)
    except (TypeError, ValueError):
        raise _InputError("invalid_numeric_input", "Bounds and retention fraction must be numeric.") from None
    if ceiling is not None and not math.isfinite(ceiling):
        raise _InputError("invalid_numeric_input", "Bounds and retention fraction must be finite and ordered.")
    rule = _GScoreRule() if metric_token == "g_score" else _Chem21Rule(metric_token, ceiling)

    temperatures = _temperature_grid(lower, upper, 5.0, bool(strict_maximum))
    if not temperatures:
        raise _InputError("empty_temperature_grid", "No temperatures remain inside the requested bound.")
    remaining = list(polymers)
    stages: list[dict[str, Any]] = []
    substitutions: list[dict[str, Any]] = []
    try:
        for index, supplied in enumerate(route_steps, 1):
            stages.append(_route_stage(index, supplied, remaining, bool(include_pubchem)))
            remaining.remove(stages[-1]["dissolved_polymer"])
        stages = rule.scored(stages)
        worst = rule.worst(stages)
        grid = _DirectionGrid(
            worst["dissolved_polymer"], worst["retained_polymers"], temperatures, require_atmospheric,
            max_retained_pct=max_retained_pct,
        )
        candidates, _ = _rank_screen_candidates(grid.best_rows(), 12, "target_dissolution")
        minimum_selectivity = float(worst["selectivity_pct"]) * retention
        for candidate in candidates:
            solvent = str(candidate["solvent"])
            if (
                thermo.resolve_solvent(solvent) == worst["solvent_data_key"]
                or float(candidate.get("selectivity_pct") or -math.inf) < minimum_selectivity
                or (max_retained_pct is not None and candidate["max_off_target_solubility_pct"] > max_retained_pct)
            ):
                continue
            safety = _decision_safety(_row(build_safety_profile(
                solvent, float(candidate["temperature_c"]), bool(include_pubchem),
            )))
            metric_fields = rule.candidate_fields(solvent)
            if metric_fields is not None:
                substitutions.append(_substitution_row(worst, candidate, safety, metric_fields))
    except SafetySnapshotRefuse as error:
        return _refuse_snapshot(tool, error)
    source_families = list(dict.fromkeys(
        source for item in (*stages, *substitutions) for source in item["safety"]["source_families"]
    ))
    substitutions.sort(key=rule.order)
    recommended = next((row for row in substitutions if rule.improves(row, worst)), None)
    updated_route = _route_with_substitution(stages, worst, recommended, remaining) if recommended else None
    atmospheric_candidate_scope = (
        "strictly atmospheric" if require_atmospheric is True
        else "thermodynamic" if require_atmospheric is False
        else "known-atmospheric-or-unknown-BP"
    )
    return tool_success(
        tool, display=_format_substitution_comparison(worst, recommended, retention),
        analysis_type="route_solvent_substitution_screen",
        polymers=polymers, temperature_min_c=lower, temperature_max_c=upper,
        evaluated_temperature_max_c=max(temperatures), strict_maximum=bool(strict_maximum),
        require_atmospheric=require_atmospheric, pressure_basis=thermo.pressure_basis(require_atmospheric),
        min_selectivity_retention_fraction=retention, max_retained_pct=max_retained_pct,
        minimum_comparable_selectivity_points=minimum_selectivity,
        route_stage_assessments=stages, worst_stage=worst,
        worst_stage_basis=rule.worst_stage_basis,
        candidate_substitutions=substitutions,
        recommended_substitution=recommended,
        no_higher_g_score_comparable_substitution=recommended is None,
        recommended_route=updated_route,
        route_update_status=("model_screened_substitution" if updated_route else "unchanged"),
        comparison_rows=[worst["safety"]] + ([recommended["safety"]] if recommended else []),
        candidate_conditions=[
            {"solvent_name": row["solvent"], "operating_temp_c": row["temperature_c"]}
            for row in [worst, *substitutions]
        ],
        screened_conditions=grid.screened_conditions, **grid.exclusions,
        selection_basis=(
            f"{rule.aim} among {atmospheric_candidate_scope} "
            f"candidates retaining at least {retention:.0%} of the current "
            "modeled selectivity" + (
                f" and leaving every other polymer at the stage at or below {max_retained_pct:g} wt%"
                if max_retained_pct is not None else ""
            )
        ),
        provenance={"source_families": source_families},
        artifact={"kind": "route_solvent_substitution", "format": "text", "title": "Route solvent substitution"},
        warnings=[
            *rule.warnings,
            "Selectivity is a modeled percentage-point difference, not recovery or purity.",
            "The substituted route remains model-screened and requires experimental validation.",
            # Only the G-score screen says this; the CHEM21 one lacks it although it keeps such solvents too.
            *(
                [
                    "Candidates without a recorded normal boiling point remain in the "
                    "screen; their atmospheric feasibility is unknown."
                ]
                if metric_token == "g_score" and not require_atmospheric and any(
                    candidate.get("atmospheric_feasible") is None
                    for candidate in candidates
                ) else []
            ),
        ],
        **rule.summary(len(substitutions)),
    )
