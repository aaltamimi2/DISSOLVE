"""Dissolve a whole feed in one solvent and see which polymer drops out first on cooling."""

from __future__ import annotations

import math
from functools import partial
from typing import Any, NamedTuple, Optional, Sequence

from . import thermodynamics as thermo
from .contracts import tool_success
from .polymer_screens import _screen_catalog_provenance
from .thermodynamics import (
    _atmospheric_exclusion_counts,
    _excluded_at_every_temperature,
    _lowest_qualifying,
    _temperature_grid,
)
from .tool_inputs import (
    _answers_refusals,
    _feed_names,
    _grid_solvents,
    _InputError,
    _require_point_polymer,
    _require_solvents_in_scope,
    _unknown_solvents,
    _with_solvent_scope,
)


def _full_feed_order_summary(row: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "solvent", "dissolution_temperature_c", "precipitation_proxy_order",
        "precipitation_proxy_crossings_c", "adjacent_proxy_windows_c",
        "crossing_states",
        "minimum_adjacent_proxy_window_c", "unresolved_at_temperature_min",
        "full_feed_proxy_order_resolved", "meets_full_feed_minimum_window",
        "boiling_point_c", "boiling_point_margin_c", "atmospheric_feasible",
        "dissolution_value_clipped",
        "crossing_method_by_polymer",
        "ghs_signal_word",
    )
    return {key: row[key] for key in keys if key in row}


def _dissolves_every_polymer(
    polymers: Sequence[str], solvent: str, minimum_wt_pct: float, temperature: float,
) -> Optional[dict[str, dict[str, Any]]]:
    """Each polymer's stored solubility when all of them reach the minimum at this temperature, else None."""
    evidence = {polymer: thermo.get_solubility_result(polymer, solvent, temperature) for polymer in polymers}
    if all(result.get("available") and float(result["solubility_pct"]) >= minimum_wt_pct for result in evidence.values()):
        return evidence
    return None


def _threshold_crossing(
    polymer: str, solvent: str, lower: float, upper: float, threshold: float,
) -> dict[str, Any]:
    """Find the first capacity-threshold crossing encountered while cooling."""
    temperatures = _temperature_grid(lower, upper, 1.0, False)
    points = [
        (
            temperature,
            thermo.get_solubility_result(polymer, solvent, temperature),
        )
        for temperature in temperatures
    ]
    if not points or any(
        not evidence.get("available") for _, evidence in points
    ):
        return {
            "temperature_c": None,
            "status": "missing_solubility_evidence",
            "method": None,
        }
    numeric = [
        (temperature, float(evidence["solubility_pct"]))
        for temperature, evidence in points
    ]
    if numeric[-1][1] < threshold:
        return {
            "temperature_c": None,
            "status": "below_threshold_at_dissolution",
            "method": thermo.GRID_EXACT,
        }
    for index in range(len(numeric) - 1, 0, -1):
        low_t, low_value = numeric[index - 1]
        high_t, high_value = numeric[index]
        if low_value < threshold <= high_value:
            # The crossing lies between two stored nodes; a temperature between them is an interpolation the grid
            # cannot back (LDPE in toluene read 61.16 °C, where no state exists). Report the first node below the
            # threshold on cooling, where the polymer has precipitated, and the bracket (review finding A04-R1).
            return {
                "temperature_c": low_t,
                "bracket_c": [low_t, high_t],
                "status": "crossing_within_screen",
                "method": thermo.GRID_EXACT,
            }
    return {
        "temperature_c": None,
        "status": "remains_above_threshold_at_temperature_min",
        "method": thermo.GRID_EXACT,
    }


def _crossing_states(
    solvent: str,
    first_polymer: str,
    second_polymer: str,
    crossings: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Evaluate both ordered polymers at each modeled crossing."""
    states: list[dict[str, Any]] = []
    for crossing_polymer in (first_polymer, second_polymer):
        temperature = crossings[crossing_polymer].get("temperature_c")
        if not isinstance(temperature, (int, float)):
            continue
        evidence = {
            polymer: thermo.get_solubility_result(
                polymer, solvent, float(temperature),
            )
            for polymer in (first_polymer, second_polymer)
        }
        if any(not result.get("available") for result in evidence.values()):
            continue
        solubilities = {
            polymer: round(float(result["solubility_pct"]), 6)
            for polymer, result in evidence.items()
        }
        numerator = solubilities[second_polymer]
        denominator = solubilities[first_polymer]
        states.append({
            "polymer": crossing_polymer,
            "temperature_c": float(temperature),
            "solubilities_wt_pct": solubilities,
            "selectivity_ratio": (
                None if denominator == 0 else round(numerator / denominator, 6)
            ),
            "selectivity_ratio_orientation": (
                f"{second_polymer}/{first_polymer}"
            ),
            "selectivity_gap_wt_pct": round(numerator - denominator, 6),
        })
    return states


class _OrderRequest(NamedTuple):
    """What a precipitation-order screen was asked, checked and with its defaults filled in."""

    names: list[str]
    first: str
    second: str
    lower: float
    upper: float
    strict_maximum: bool
    require_atmospheric: Optional[bool]
    threshold: float
    minimum_dissolution: float
    minimum_window: float
    recovery_floor: float
    max_first: Optional[float]
    limit: int
    full_feed_order: bool

    @property
    def recovery_filter_active(self) -> bool:
        return self.recovery_floor > 0 or self.max_first is not None


def _full_feed_order(request: _OrderRequest, crossings: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The order in which the whole feed reaches the threshold on cooling, and the gaps between neighbours."""
    ordered = sorted(
        (
            (polymer, float(crossing["temperature_c"]))
            for polymer, crossing in crossings.items() if crossing["temperature_c"] is not None
        ),
        key=lambda item: (-item[1], item[0]),
    )
    windows = {
        f"{earlier}->{later}": round(earlier_c - later_c, 6)
        for (earlier, earlier_c), (later, later_c) in zip(ordered, ordered[1:])
    }
    narrowest = min(windows.values(), default=None)
    unresolved = [polymer for polymer in request.names if crossings[polymer]["temperature_c"] is None]
    return {
        "precipitation_proxy_order": [polymer for polymer, _ in ordered],
        "precipitation_proxy_crossings_c": {
            polymer: crossing["temperature_c"] for polymer, crossing in crossings.items()
        },
        "adjacent_proxy_windows_c": windows,
        "minimum_adjacent_proxy_window_c": narrowest,
        "unresolved_at_temperature_min": unresolved,
        "full_feed_proxy_order_resolved": not unresolved,
        "meets_full_feed_minimum_window": (
            not unresolved and narrowest is not None and narrowest >= request.minimum_window
        ),
    }


def _order_candidate(
    request: _OrderRequest, solvent: str, temperatures: list[float], exclusions: dict[str, Any],
) -> Optional[dict[str, Any]]:
    """One solvent: dissolve the whole feed at the lowest temperature that does it, then cool and see which of the two
    polymers drops below the threshold first. None after noting what leaves the solvent out."""
    boiling_point = thermo.get_boiling_point(solvent)
    excluded = _excluded_at_every_temperature(temperatures, boiling_point, request.require_atmospheric)
    if excluded is not None:
        exclusions[excluded] += 1
        return None
    missing_polymers = [polymer for polymer in request.names if not thermo.has_solubility_pair(polymer, solvent)]
    if missing_polymers:
        exclusions["excluded_for_missing_model"] += 1
        exclusions["excluded_for_missing_model_details"].append({
            "solvent": thermo.canonical_solvent_name(solvent), "missing_polymers": missing_polymers,
        })
        return None
    dissolution, evidence, excluded = _lowest_qualifying(
        temperatures, boiling_point, request.require_atmospheric,
        partial(_dissolves_every_polymer, request.names, solvent, request.minimum_dissolution),
    )
    if dissolution is None:
        exclusions[excluded or "excluded_for_dissolution"] += 1
        return None
    crossings = {
        polymer: _threshold_crossing(
            polymer, solvent, max(request.lower, thermo.FITTED_TEMP_MIN_C), dissolution, request.threshold,
        )
        for polymer in request.names
    }
    first_crossing = crossings[request.first]["temperature_c"]
    second_crossing = crossings[request.second]["temperature_c"]
    if first_crossing is None or second_crossing is None:
        exclusions["excluded_for_crossing"] += 1
        return None
    solubilities = {polymer: float(result["solubility_pct"]) for polymer, result in evidence.items()}
    grid_ranges = [result.get("source_grid_temperature_range_c") for result in evidence.values()]
    window = float(first_crossing) - float(second_crossing)
    recovery_window = round(float(dissolution) - float(first_crossing), 6)
    return {
        "solvent": thermo.canonical_solvent_name(solvent),
        "dissolution_temperature_c": dissolution,
        "dissolution_solubilities_wt_pct": solubilities,
        "dissolution_on_source_grid_boundary": all(
            grid_range is not None
            and math.isclose(float(dissolution), float(grid_range[1]), rel_tol=0.0, abs_tol=1e-9)
            for grid_range in grid_ranges
        ),
        "first_polymer": request.first,
        "first_precipitation_proxy_c": first_crossing,
        "second_polymer": request.second,
        "second_precipitation_proxy_c": second_crossing,
        "ordering_window_c": round(window, 6),
        "ordering_window_magnitude_c": round(abs(window), 6),
        "ordering_matches_request": window > 0,
        "meets_minimum_ordering_window": window > 0 and window >= request.minimum_window,
        "recovery_window_c": recovery_window,
        "meets_recovery_window": not request.recovery_filter_active or (
            recovery_window >= request.recovery_floor
            and (request.max_first is None or float(first_crossing) <= request.max_first)
        ),
        "crossing_temperatures_c": sorted((first_crossing, second_crossing)),
        "other_polymer_crossings": {
            polymer: crossings[polymer]
            for polymer in request.names if polymer not in {request.first, request.second}
        },
        "crossing_method_by_polymer": {
            polymer: crossing["method"] for polymer, crossing in crossings.items() if crossing["method"] is not None
        },
        # Each crossing lies between these two grid nodes; the proxy temperatures are the lower node of each.
        "crossing_brackets_c": {
            polymer: crossing["bracket_c"] for polymer, crossing in crossings.items() if crossing.get("bracket_c")
        },
        "boiling_point_c": boiling_point,
        "boiling_point_margin_c": None if boiling_point is None else round(boiling_point - dissolution, 6),
        "atmospheric_feasible": None if boiling_point is None else dissolution < boiling_point,
        "crossing_states": _crossing_states(solvent, request.first, request.second, crossings),
        "dissolution_value_clipped": any(value >= 100.0 for value in solubilities.values()),
        **thermo.get_solvent_hazard_framing(solvent),
        **(_full_feed_order(request, crossings) if request.full_feed_order else {}),
    }


def _recommended_order(
    selected: list[dict[str, Any]], matching: list[dict[str, Any]], limit: int, include_pubchem: bool,
) -> Optional[dict[str, Any]]:
    """The first solvent of the shortlist, or the next one known to stay below its flash point when the first is at or
    above its own; an unknown flash point is not treated as safe. Safety evidence is attached to the shortlist, and
    every matching solvent is searched for a less hazardous choice, without changing the order."""
    from .safety import (
        attach_lower_hazard_disclosure,
        condition_operability,
        merge_condition_operability,
        recommended_condition_operability,
    )

    if not selected:
        return None
    for item in selected:
        merge_condition_operability(item, condition_operability(item["solvent"], item["dissolution_temperature_c"]))
    recommended = selected[0]
    if include_pubchem:
        merge_condition_operability(recommended, recommended_condition_operability(
            recommended["solvent"], recommended["dissolution_temperature_c"], include_pubchem=True,
        ))
    if recommended.get("operating_at_or_above_flash_point") is True:
        below_flash = next((
            item for item in selected[1:]
            if item.get("flash_point_available") is True and item.get("operating_at_or_above_flash_point") is False
        ), None)
        if below_flash is None:
            recommended["above_flash_point"] = True
        else:
            recommended = below_flash
    return attach_lower_hazard_disclosure(
        recommended, matching, top_k=limit, value_key="ordering_window_c", unit="C",
        named_cost_key="ordering_window_cost_c",
    )


def _order_display(
    request: _OrderRequest, rows: list[dict[str, Any]], candidates: list[dict[str, Any]], narrow_count: int,
) -> str:
    lines = [
        f"{item['solvent']}: dissolve {item['dissolution_temperature_c']:g} C; "
        f"{request.first} proxy {item['first_precipitation_proxy_c']:.2f} C; "
        f"{request.second} proxy {item['second_precipitation_proxy_c']:.2f} C; "
        f"window {item['ordering_window_c']:.2f} C"
        + (
            " [at or above flash point; conditional option]"
            if item.get("operating_at_or_above_flash_point") is True
            else ""
        )
        for item in rows
    ]
    lines.append(
        "Ordering-window filter: "
        f"{sum(1 for item in candidates if item['meets_minimum_ordering_window'])} "
        "requested-direction candidate(s) met "
        f"min_ordering_window_c={request.minimum_window:g} C; "
        f"{narrow_count} additional requested-direction candidate(s) were "
        "excluded solely by this threshold."
    )
    if request.recovery_filter_active:
        met = sum(1 for item in candidates if item["meets_recovery_window"])
        lines.append(
            "Recovery-window filter: "
            f"{met} "
            f"candidate(s) met the requested recovery bound; "
            f"{len(candidates) - met} candidate(s) were excluded by "
            "min_recovery_window_c / max_first_precipitation_temperature_c."
        )
    return "\n".join(lines)


def _order_warnings(recommended: Optional[dict[str, Any]]) -> list[str]:
    chosen = recommended or {}
    if chosen.get("above_flash_point") is True:
        flash = (
            "NBP margin is operability, not safety; the recommended condition "
            "is at or above its flash point and remains a conditional option."
        )
    elif chosen.get("flash_point_available") is True:
        flash = (
            "NBP margin is operability, not safety; flash evidence is "
            "attached for the recommended condition."
        )
    else:
        flash = "NBP margin is operability, not safety; local flash point was not checked."
    return [
        "The capacity threshold is a grade/MW-dependent loading proxy, not a measured cloud point or validated precipitation recovery, and does not predict cloud-point ordering.",
        "The dissolution threshold is a solution-capacity screen, not proof that the feed dissolves at a practical solvent-to-solid ratio or residence time.",
        (
            "Recommended condition is on a pair-specific grid boundary; "
            "crossings are interpolated from the retained source grid and "
            "require experimental validation."
            if chosen.get("dissolution_on_source_grid_boundary") else
            "Crossings use exact retained-grid nodes or between-node interpolation "
            "and require experimental validation."
        ),
        flash,
    ]


@_with_solvent_scope
@_answers_refusals
def screen_precipitation_order(
    feed_polymers: list[str],
    first_polymer: str,
    second_polymer: str,
    solvents: Optional[list[str]] = None,
    temperature_min_c: Optional[float] = None,
    temperature_max_c: Optional[float] = None,
    strict_maximum: bool = False,
    precipitation_threshold_wt_pct: float = 1.0,
    min_dissolution_solubility_wt_pct: float = 5.0,
    require_atmospheric: Optional[bool] = None,
    min_ordering_window_c: float = 0.0,
    min_recovery_window_c: float = 0.0,
    max_first_precipitation_temperature_c: Optional[float] = None,
    top_k: int = 5,
    include_full_feed_order: bool = False,
    include_pubchem: bool = False,
) -> str:
    """Screen a user-named polymer pair across the stored-grid solvent catalog.

    This tool searches solvents, not polymers.  It requires a user-named
    polymer pair and cannot invent a second polymer.  A question that names
    one polymer and one solvent and asks for another polymer must use
    ``screen_cool_then_reheat_getter`` with the getter omitted.

    ``include_pubchem`` is opt-in for a current request that explicitly asks
    for flash-point or safety evidence.  Ordinary screens remain offline and
    disclose that flash evidence is unavailable rather than varying with
    network health.  Live enrichment is winner-only, so below-flash
    alternative demotion remains inactive until candidate-wide offline flash
    coverage is admitted; unavailable flash data are never treated as safe.

    ``min_ordering_window_c`` is a disclosed selectivity filter, not an
    intrinsic physical cutoff.  Use a nonzero value only when the user named
    that window or when the answer will disclose the applied threshold.  For
    an alternatives follow-up such as "what else" or "a different solvent",
    pass 0 unless the user explicitly named an ordering window.

    ``min_recovery_window_c`` and ``max_first_precipitation_temperature_c``
    are disclosed recovery-window filters, not measured process windows.
    ``recovery_window_c`` is dissolution temperature minus the first
    precipitation proxy.  A nonzero recovery floor or a maximum first-crossing
    temperature excludes candidates only when a query asks.

    Multi-polymer catalog provenance names only polymers whose actual
    pair-screen count at the highest screened temperature is below 90% of the
    stored-grid solvent catalog.

    ``require_atmospheric=None`` keeps missing boiling-point data while
    excluding known-too-low conditions; ``True`` excludes both and ``False``
    excludes neither.
    """
    names, unsupported = _feed_names(feed_polymers)
    _require_point_polymer(first_polymer, "first_polymer")
    _require_point_polymer(second_polymer, "second_polymer")
    first = thermo.resolve_polymer(str(first_polymer))
    second = thermo.resolve_polymer(str(second_polymer))
    if unsupported or first not in names or second not in names or first == second:
        raise _InputError(
            "invalid_precipitation_order", "The feed and two distinct ordered polymers must all be supported.",
            unsupported_polymers=unsupported,
        )
    try:
        request = _OrderRequest(
            names=names, first=first, second=second,
            lower=float(thermo.FITTED_TEMP_MIN_C if temperature_min_c is None else temperature_min_c),
            upper=float(thermo.FITTED_TEMP_MAX_C if temperature_max_c is None else temperature_max_c),
            strict_maximum=bool(strict_maximum), require_atmospheric=require_atmospheric,
            threshold=float(precipitation_threshold_wt_pct),
            minimum_dissolution=float(min_dissolution_solubility_wt_pct),
            minimum_window=float(min_ordering_window_c),
            recovery_floor=float(min_recovery_window_c),
            max_first=(
                None if max_first_precipitation_temperature_c is None
                else float(max_first_precipitation_temperature_c)
            ),
            limit=max(1, min(int(top_k), 10)), full_feed_order=bool(include_full_feed_order),
        )
    except (TypeError, ValueError):
        raise _InputError("invalid_numeric_input", "Precipitation screen inputs must be numeric.") from None
    lower, upper, threshold, limit = request.lower, request.upper, request.threshold, request.limit
    if upper < lower or not all(math.isfinite(value) for value in (
        lower, upper, threshold, request.minimum_dissolution, request.minimum_window, request.recovery_floor,
        *(() if request.max_first is None else (request.max_first,)),
    )):
        raise _InputError("invalid_numeric_input", "Temperature bounds and thresholds must be finite and ordered.")
    if (
        threshold <= 0 or request.minimum_dissolution <= threshold
        or request.minimum_window < 0 or request.recovery_floor < 0
    ):
        raise _InputError(
            "invalid_precipitation_threshold",
            "Use a positive precipitation proxy below the dissolution threshold and nonnegative ordering and recovery windows.",
        )
    available_solvents = thermo.get_available_solvents()
    requested_solvents, unknown_solvents = _grid_solvents([str(item) for item in solvents or sorted(available_solvents)])
    if unknown_solvents:
        raise _unknown_solvents(unknown_solvents[:1])
    _require_solvents_in_scope(requested_solvents)
    temperatures = _temperature_grid(lower, upper, 5.0, request.strict_maximum)
    if not temperatures:
        raise _InputError("empty_temperature_grid", "No temperatures remain inside the requested bounds.")

    exclusions: dict[str, Any] = {
        **_atmospheric_exclusion_counts(),
        "excluded_for_dissolution": 0,
        "excluded_for_missing_model": 0,
        "excluded_for_missing_model_details": [],
        "excluded_for_crossing": 0,
    }
    candidates = [
        row for solvent in requested_solvents
        if (row := _order_candidate(request, solvent, temperatures, exclusions)) is not None
    ]
    matching = sorted(
        (item for item in candidates if item["meets_minimum_ordering_window"] and item["meets_recovery_window"]),
        key=lambda item: (
            -item["ordering_window_c"],
            item["dissolution_value_clipped"],
            item["dissolution_temperature_c"],
            -float(item["boiling_point_margin_c"] or -math.inf),
            str(item["solvent"]),
        ),
    )
    narrow = sorted(
        (
            item for item in candidates
            if item["ordering_matches_request"] and not item["meets_minimum_ordering_window"]
        ),
        key=lambda item: (-item["ordering_window_c"], str(item["solvent"])),
    )
    opposite = sorted(
        (item for item in candidates if not item["ordering_matches_request"]),
        key=lambda item: (item["ordering_window_c"], str(item["solvent"])),
    )
    full_feed, partial_full_feed = [], []
    if request.full_feed_order:
        full_feed = sorted(
            (item for item in candidates if item["meets_full_feed_minimum_window"]),
            key=lambda item: (
                -item["minimum_adjacent_proxy_window_c"],
                item["dissolution_value_clipped"],
                -float(item["boiling_point_margin_c"] or -math.inf),
                str(item["solvent"]),
            ),
        )
        partial_full_feed = sorted(
            (item for item in candidates if not item["meets_full_feed_minimum_window"]),
            key=lambda item: (
                len(item["unresolved_at_temperature_min"]),
                -float(item["minimum_adjacent_proxy_window_c"] or -math.inf),
                str(item["solvent"]),
            ),
        )
    selected = matching[:limit]
    recommended = _recommended_order(selected, matching, limit, include_pubchem)
    return tool_success(
        "screen_precipitation_order",
        display=_order_display(
            request, selected or narrow[:limit] or opposite[:limit], candidates, len(narrow),
        ),
        analysis_type="precipitation_order_screen",
        polymers=names,
        first_polymer=first,
        second_polymer=second,
        temperature_min_c=max(lower, thermo.FITTED_TEMP_MIN_C),
        temperature_max_c=min(upper, thermo.SENSITIVITY_EXTRAPOLATION_MAX_C),
        strict_maximum=request.strict_maximum,
        precipitation_threshold_wt_pct=threshold,
        min_dissolution_solubility_wt_pct=request.minimum_dissolution,
        min_ordering_window_c=request.minimum_window,
        ordering_window_threshold_c=request.minimum_window,
        min_recovery_window_c=request.recovery_floor,
        **({} if request.max_first is None else {"max_first_precipitation_temperature_c": request.max_first}),
        require_atmospheric=require_atmospheric, pressure_basis=thermo.pressure_basis(require_atmospheric),
        ordering_definition=(
            "On cooling, the polymer with the higher modeled capacity-threshold "
            "crossing is the first precipitation proxy."
        ),
        candidate_solvents=selected,
        candidate_solvent_count=len(matching),
        narrow_order_examples=narrow[:limit],
        narrow_order_example_count=len(narrow),
        opposite_order_examples=[] if selected else opposite[:limit],
        opposite_order_example_count=len(opposite),
        no_matching_order=not selected,
        requested_direction_found=bool(matching or narrow),
        include_full_feed_order=request.full_feed_order,
        full_feed_proxy_order_candidates=[_full_feed_order_summary(item) for item in full_feed[:limit]],
        full_feed_proxy_order_candidate_count=len(full_feed),
        partial_full_feed_proxy_order_examples=[_full_feed_order_summary(item) for item in partial_full_feed[:limit]],
        best_full_feed_proxy_order_condition=_full_feed_order_summary(full_feed[0]) if full_feed else None,
        evaluated_candidate_count=len(candidates),
        screened_solvent_count=len(requested_solvents),
        solvent_universe={
            "kind": "stored_grid_thermodynamic_catalog",
            "modelable_solvent_count": len(available_solvents),
            "modelable_solvents": sorted(thermo.canonical_solvent_name(item) for item in available_solvents),
            "screened_entire_modelable_universe": set(requested_solvents) == available_solvents,
            "property_record_count": thermo.get_property_solvent_record_count(),
            "property_records_are_solubility_models": False,
            "screened_entire_property_catalog": False,
        },
        **exclusions,
        excluded_for_ordering_window=len(narrow),
        excluded_for_recovery_window=sum(1 for item in candidates if not item["meets_recovery_window"]),
        solvent_catalog_provenance=_screen_catalog_provenance(names, max(temperatures)),
        recommended_condition=recommended,
        warnings=_order_warnings(recommended),
        model_basis=(
            "pair-specific stored-grid values plus between-node threshold "
            "crossing interpolation; shared wt% precipitation proxy"
        ),
        **thermo.solvent_scope_stamp(),
    )
