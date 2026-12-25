"""Adaptive multi-stage separation capability and its isolated specialist."""

from __future__ import annotations

import math
from functools import partial
from typing import Any, Literal, NamedTuple, Optional, Sequence

from . import contaminant_removal
from . import contaminant_workbook as contaminant_screens
from . import thermodynamics as thermo
from .contracts import tool_error, tool_success
from .session import current_tool_session
from .thermodynamics import (
    ScreenRequest,
    TargetScreen,
    _answers_refusals,
    _atmospheric_exclusion_counts,
    _excluded_at_every_temperature,
    _grid_polymers,
    _grid_solvents,
    _InputError,
    _lowest_qualifying,
    _require_point_polymer,
    _require_solvents_in_scope,
    _screen_catalog_provenance,
    _temperature_grid,
    _temperature_scope,
    _unknown_solvents,
    _with_solvent_scope,
    normalize_feed_composition,
    read_screen_request,
    screen_target,
)


def _feed_names(values: object) -> tuple[list[str], list[str]]:
    if not isinstance(values, (list, tuple)):
        return [], ["feed_polymers must be a list"]
    names, unsupported = _grid_polymers([str(value).strip() for value in values])
    return names, list(dict.fromkeys(unsupported))


def resolve_polymer_data_scope(
    feed_polymers: list[str],
    operating_solvent: Optional[str] = None,
    operating_temperature_c: Optional[float] = None,
    include_capability_inventory: bool = False,
) -> str:
    """Resolve labels, then use the HSP ML model only after a grid-data gap."""
    tool = "resolve_polymer_data_scope"
    if not isinstance(feed_polymers, (list, tuple)):
        return tool_error(tool, "feed_polymers must be a list", error_code="invalid_feed_polymers")
    requested = list(dict.fromkeys(str(value).strip() for value in feed_polymers if str(value).strip()))
    if not requested and include_capability_inventory is not True:
        return tool_error(tool, "feed_polymers cannot be empty", error_code="invalid_feed_polymers")
    has_solvent = bool(str(operating_solvent or "").strip())
    has_temperature = operating_temperature_c is not None
    if has_solvent != has_temperature:
        return tool_error(
            tool, "operating_solvent and operating_temperature_c must be supplied together.",
            error_code="incomplete_operating_condition",
        )
    if has_temperature:
        try:
            operating_temperature_c = float(operating_temperature_c)
        except (TypeError, ValueError):
            return tool_error(tool, "operating_temperature_c must be numeric.", error_code="invalid_temperature")
        if not math.isfinite(operating_temperature_c):
            return tool_error(tool, "operating_temperature_c must be finite.", error_code="invalid_temperature")
    solvent_key = thermo.resolve_solvent(str(operating_solvent)) if has_solvent else None
    modeled, unsupported = _feed_names(requested)
    rows = []
    for label in requested:
        resolved, _ = _feed_names([label])
        row: dict[str, Any] = {
            "requested_polymer": label,
            "canonical_identity": thermo.resolve_polymer_identity(label),
            "modeled_polymers": resolved,
            "status": "supported" if resolved else "out_of_scope",
            "evidence_path": "thermodynamic" if resolved else "no_local_data",
        }
        if resolved and solvent_key and operating_temperature_c is not None:
            operating_results = []
            for polymer in resolved:
                evidence = thermo.get_solubility_result(
                    polymer, solvent_key, operating_temperature_c,
                )
                if not evidence.get("available"):
                    continue
                operating_results.append({
                    "polymer": polymer,
                    "solvent": thermo.canonical_solvent_name(solvent_key),
                    "temperature_c": operating_temperature_c,
                    "solubility_wt_pct": evidence["solubility_pct"],
                })
            row["operating_condition_results"] = operating_results
        if not resolved:
            from .analysis import hsp_fallback_evidence

            fallback = hsp_fallback_evidence(
                label, [str(operating_solvent)] if has_solvent else None,
            )
            row["hsp_fallback"] = fallback
            if fallback["status"] != "no_hsp_record":
                row["evidence_path"] = "hsp_fallback"
        rows.append(row)
    supported = [row["requested_polymer"] for row in rows if row["status"] == "supported"]
    fallback = [row["requested_polymer"] for row in rows if row["evidence_path"] == "hsp_fallback"]
    no_data = [row["requested_polymer"] for row in rows if row["evidence_path"] == "no_local_data"]
    operating_condition = (
        {
            "solvent": thermo.canonical_solvent_name(solvent_key) if solvent_key else str(operating_solvent),
            "temperature_c": operating_temperature_c,
        }
        if has_solvent else None
    )
    capability_inventory = ({
        "available_thermodynamic_solvents": sorted(thermo.canonical_solvent_name(item) for item in thermo.get_available_solvents()), "available_thermodynamic_solvent_count": len(thermo.get_available_solvents()),
    } if include_capability_inventory else {})
    return tool_success(
        tool, analysis_type="polymer_data_scope",
        requested_polymers=requested, requested_label_count=len(requested),
        supported_requested_polymers=supported,
        unsupported_requested_polymers=unsupported,
        hsp_fallback_requested_polymers=fallback,
        no_local_data_requested_polymers=no_data,
        available_thermodynamic_polymers=(
            sorted(thermo.get_available_polymers()) if unsupported or include_capability_inventory is True else []
        ),
        polymers=modeled, modeled_polymer_count=len(modeled), results=rows,
        operating_condition=operating_condition,
        **capability_inventory,
        **thermo.solvent_scope_stamp(),
        warnings=[
            "The HSP Random Forest is temperature-independent binary screening trained on RED < 1 labels; it is not wt% solubility.",
            "Coverage does not establish a feasible route or experimental validation.",
        ],
        model_basis=(
            "stored-grid thermodynamics, "
            "then checksummed HSP Random Forest fallback"
        ),
    )


def lookup_material_database_membership(material_names: list[str]) -> str:
    """Check each label independently against polymer and solvent namespaces."""
    tool = "lookup_material_database_membership"
    if not isinstance(material_names, (list, tuple)):
        return tool_error(
            tool, "material_names must be a list",
            error_code="invalid_material_names",
        )
    requested = list(dict.fromkeys(
        str(value).strip() for value in material_names
        if str(value).strip()
    ))
    if not requested:
        return tool_error(
            tool, "material_names cannot be empty",
            error_code="invalid_material_names",
        )
    results = []
    for label in requested:
        polymer_identity = thermo.resolve_polymer_identity(label)
        modeled_polymers = list(thermo.expand_polymer_identity(label))
        solvent_key = thermo.resolve_solvent(label)
        namespaces = []
        if polymer_identity is not None:
            namespaces.append("polymer_identity")
        if modeled_polymers:
            namespaces.append("thermodynamic_polymer")
        if solvent_key is not None:
            namespaces.append("thermodynamic_solvent")
        results.append({
            "requested_material": label,
            "namespace_memberships": namespaces,
            "polymer_identity": polymer_identity,
            "modeled_polymer_identities": modeled_polymers,
            "solvent_identity": (
                thermo.canonical_solvent_name(solvent_key)
                if solvent_key is not None else None
            ),
            "present_in_database": bool(namespaces),
        })
    return tool_success(
        tool,
        analysis_type="material_database_membership",
        requested_materials=requested,
        known_materials=[
            row["requested_material"] for row in results
            if row["present_in_database"]
        ],
        unknown_materials=[
            row["requested_material"] for row in results
            if not row["present_in_database"]
        ],
        results=results,
        warnings=[
            "Namespace membership identifies local records; it does not by "
            "itself establish a process condition or experimental validation.",
        ],
        model_basis="canonical polymer identity registry and admitted thermodynamic solvent aliases",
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


_COOL_THEN_REHEAT_PROCESS_KIND = "cool_then_reheat_getter"
_OCTANE_GETTER_REFERENCE_ID = "octane_ldpe_pp_125_70_85"
_OCTANE_GETTER_REFERENCE_TEMPERATURES_C = {
    "dissolve": 125.0,
    "cool": 70.0,
    "reheat": 85.0,
}
_GETTER_DISPOSITION = "deliberately_not_recovered"
_CYCLE_LIMITATIONS = (
    "phase_state_not_established_by_capacity_proxy",
    "cloud_points_not_modeled",
    "miscibility_and_phase_separation_not_modeled",
    "recovery_purity_yield_not_modeled",
    "mass_balance_not_quantified",
)
_CYCLE_MODEL_BASIS = (
    "D3 grid-first solubility capacity at each named thermal state; "
    "the 1 wt% threshold is a disclosed proxy, not a phase boundary"
)


class _Cycle(NamedTuple):
    """The requested cycle as far as it has been read: names, then numbers, replace what the caller supplied.
    A refusal repeats it, so the caller sees what was understood."""

    recovered: Any
    getter: Any
    disposition: Any
    solvent: Any
    temperatures: dict[str, Any]

    def refusal(self, message: str, *states: dict[str, Any]) -> _InputError:
        """The only failure of this tool besides an ambiguous polymer: the cycle cannot be evaluated."""
        return _InputError(
            "unsupported_process_cycle", message,
            process_kind=_COOL_THEN_REHEAT_PROCESS_KIND,
            requested_component_roles=[
                {
                    "polymer": str(self.recovered).strip(),
                    "role": "recovered_polymer",
                    "intended_terminal_disposition": "redissolved_product_stream",
                },
                {
                    "polymer": str(self.getter).strip(),
                    "role": "sacrificial_getter",
                    "intended_terminal_disposition": (
                        None if self.disposition is None else str(self.disposition).strip()
                    ),
                },
            ],
            solvent=str(self.solvent).strip(),
            requested_temperatures_c=self.temperatures,
            missing_or_invalid_states=list(states),
            recommended_as_literature_getter=False,
            warnings=[
                "The requested cool-then-reheat cycle was not replaced with a single-ramp precipitation screen.",
            ],
        )

    def require_disposition(self, message: str) -> None:
        if self.disposition != _GETTER_DISPOSITION:
            raise self.refusal(
                message, {"state_id": "component_roles", "reason": "missing_or_invalid_getter_disposition"},
            )

    def require_setpoints(self, message: str) -> None:
        missing = [
            {"state_id": state_id, "reason": "temperature_required"}
            for state_id, value in self.temperatures.items() if value is None
        ]
        if missing:
            raise self.refusal(message, *missing)


class _CycleVerdict(NamedTuple):
    """Whether the three states' solubilities point the way the cycle needs."""

    dissolution_gap: float
    reheat_gap: float
    dissolution_match: bool
    getter_dissolved: bool
    getter_below_threshold: bool
    reheat_match: bool
    supported: bool


def _unmodelable_solvent(solvent: object) -> dict[str, Any]:
    return {"state_id": "solvent", "solvent": str(solvent).strip(), "reason": "named_solvent_not_modelable"}


def _unmodelable_polymer(polymer: object, role: str) -> dict[str, Any]:
    return {"state_id": "component_roles", "polymer": str(polymer).strip(), "reason": f"{role}_not_modelable"}


def _with_numbers(cycle: _Cycle, capacity_threshold_wt_pct: object) -> tuple[_Cycle, float]:
    """The cycle with numeric setpoints, and the capacity threshold; refuses numbers that make no such cycle."""
    try:
        temperatures = {state_id: float(value) for state_id, value in cycle.temperatures.items()}
        threshold = float(capacity_threshold_wt_pct)
    except (TypeError, ValueError):
        raise cycle.refusal(
            "Cycle temperatures and the capacity threshold must be numeric.",
            {"state_id": "cycle_parameters", "reason": "nonnumeric_temperature_or_threshold"},
        ) from None
    cycle = cycle._replace(temperatures=temperatures)
    if not all(math.isfinite(value) for value in (*temperatures.values(), threshold)):
        raise cycle.refusal(
            "Cycle temperatures and the capacity threshold must be finite.",
            {"state_id": "cycle_parameters", "reason": "nonfinite_temperature_or_threshold"},
        )
    if threshold <= 0:
        raise cycle.refusal(
            "The capacity threshold must be positive.",
            {"state_id": "cycle_parameters", "reason": "nonpositive_capacity_threshold"},
        )
    if not temperatures["cool"] < temperatures["reheat"] <= temperatures["dissolve"]:
        raise cycle.refusal(
            "A cool-then-reheat cycle requires cool_temperature_c < "
            "reheat_temperature_c <= dissolution_temperature_c.",
            {"state_id": "thermal_order", "reason": "invalid_cool_reheat_dissolution_order"},
        )
    return cycle, threshold


def _cycle_solubilities(
    cycle: _Cycle, solvent_key: str,
) -> tuple[dict[str, dict[str, dict[str, Any]]], dict[str, dict[str, float]]]:
    """Both polymers' solubility results and wt% values at each state; refuses when one has no value."""
    results = {
        state_id: {
            polymer: thermo.get_solubility_result(polymer, solvent_key, temperature)
            for polymer in (cycle.recovered, cycle.getter)
        }
        for state_id, temperature in cycle.temperatures.items()
    }
    unavailable = [
        {
            "state_id": state_id, "polymer": polymer, "temperature_c": cycle.temperatures[state_id],
            "reason": result.get("unavailable_reason") or "value_unavailable",
        }
        for state_id, by_polymer in results.items()
        for polymer, result in by_polymer.items() if not result.get("available")
    ]
    if unavailable:
        raise cycle.refusal(
            "The D3 thermodynamic seam cannot evaluate every requested cycle state.", *unavailable,
        )
    return results, {
        state_id: {polymer: float(result["solubility_pct"]) for polymer, result in by_polymer.items()}
        for state_id, by_polymer in results.items()
    }


def _cycle_verdict(cycle: _Cycle, values: dict[str, dict[str, float]], threshold: float) -> _CycleVerdict:
    dissolve, reheat = values["dissolve"], values["reheat"]
    dissolution_gap = dissolve[cycle.recovered] - dissolve[cycle.getter]
    reheat_gap = reheat[cycle.recovered] - reheat[cycle.getter]
    dissolution_match = dissolution_gap > 0
    getter_dissolved = dissolve[cycle.getter] >= threshold
    getter_below_threshold = reheat[cycle.getter] < threshold
    reheat_match = reheat_gap > 0 and getter_below_threshold
    return _CycleVerdict(
        dissolution_gap, reheat_gap, dissolution_match, getter_dissolved, getter_below_threshold, reheat_match,
        supported=dissolution_match and getter_dissolved and reheat_match,
    )


def _screen_getter_polymer_catalog(
    supplied: _Cycle, capacity_threshold_wt_pct: float, reference_cycle_id: Optional[str],
) -> str:
    """Search the stored-grid polymer catalog for a sacrificial getter."""
    _require_point_polymer(supplied.recovered, "recovered_polymer")
    recovered = thermo.resolve_polymer(str(supplied.recovered))
    solvent_key = thermo.resolve_solvent(str(supplied.solvent))
    invalid_identities = [
        *([_unmodelable_polymer(supplied.recovered, "recovered_polymer")] if recovered is None else []),
        *([_unmodelable_solvent(supplied.solvent)] if solvent_key is None else []),
        *([{
            "state_id": "reference_cycle",
            "reason": "polymer_catalog_search_cannot_pin_named_pair_reference",
            "reference_cycle_id": str(reference_cycle_id),
        }] if reference_cycle_id not in (None, "") else []),
    ]
    if invalid_identities:
        raise supplied.refusal(
            "The polymer-catalog getter search contains an unsupported identity.", *invalid_identities,
        )
    search = supplied._replace(recovered=recovered, solvent=thermo.canonical_solvent_name(solvent_key))
    search.require_disposition(
        "A polymer-catalog getter search must explicitly designate "
        "the sacrificial getter as deliberately_not_recovered."
    )
    search.require_setpoints(
        "All three thermal setpoints are required for a polymer-catalog "
        "getter search; the octane/LDPE/PP 85 C reheat is not a default."
    )
    recommended: list[dict[str, Any]] = []
    evaluated_count = unavailable_count = 0
    for getter in sorted(thermo.get_available_polymers()):
        if getter == recovered:
            continue
        try:
            cycle, threshold = _with_numbers(search._replace(getter=getter), capacity_threshold_wt_pct)
            _, values = _cycle_solubilities(cycle, solvent_key)
        except _InputError:
            unavailable_count += 1
            continue
        evaluated_count += 1
        verdict = _cycle_verdict(cycle, values, threshold)
        if verdict.supported:
            recommended.append({
                "polymer": getter,
                "recommended_as_literature_getter": False,
                "recommended_by_capacity_proxy": True,
                "dissolve_getter_wt_pct": values["dissolve"][getter],
                "reheat_getter_wt_pct": values["reheat"][getter],
                "dissolve_recovered_wt_pct": values["dissolve"][recovered],
                "reheat_recovered_wt_pct": values["reheat"][recovered],
                "dissolution_selectivity_gap_wt_pct": round(verdict.dissolution_gap, 8),
                "getter_at_or_above_capacity_threshold_at_dissolve": verdict.getter_dissolved,
                "getter_below_capacity_threshold_at_reheat": verdict.getter_below_threshold,
            })
    return tool_success(
        "screen_cool_then_reheat_getter",
        display=(
            f"Polymer-catalog getter search for {recovered} in {search.solvent}: "
            + (", ".join(item["polymer"] for item in recommended) or "no recommended getters")
        ),
        analysis_type="cool_then_reheat_getter_discovery",
        process_kind=_COOL_THEN_REHEAT_PROCESS_KIND,
        getter_search_axis="stored_grid_polymer_catalog",
        cycle_evaluation_status=(
            "evaluated_recommended" if recommended else "evaluated_not_recommended"
        ),
        recovered_polymer=recovered,
        solvent=search.solvent,
        getter_disposition=_GETTER_DISPOSITION,
        requested_temperatures_c={state_id: float(value) for state_id, value in search.temperatures.items()},
        capacity_threshold_wt_pct=float(capacity_threshold_wt_pct),
        recommended_as_literature_getter=False,
        recommended_getters=recommended,
        evaluated_getter_count=evaluated_count,
        unavailable_getter_count=unavailable_count,
        component_roles=[{
            "polymer": recovered,
            "role": "recovered_polymer",
            "intended_terminal_disposition": "redissolved_product_stream",
        }],
        recovery_model_status="not_modeled",
        mass_balance_status="not_quantified",
        limitations=list(_CYCLE_LIMITATIONS),
        warnings=[
            "This search covers the stored-grid polymer catalog for one named solvent "
            "and never searches the solvent catalog.",
            "Recommended getters are capacity-proxy hits, not literature getters "
            "or proven phase states.",
            "Miscibility and phase separation are not modeled.",
        ],
        model_basis=_CYCLE_MODEL_BASIS,
    )


def _cycle_states(
    cycle: _Cycle, results: dict[str, dict[str, dict[str, Any]]], values: dict[str, dict[str, float]],
    verdict: _CycleVerdict, threshold: float,
) -> list[dict[str, Any]]:
    """What each of the three holds is for, and what the solubilities there say about it."""
    specs = (
        (
            "dissolve", "dissolution_hold", "preferentially_dissolve_recovered_polymer",
            "getter_below_capacity_threshold_not_in_solution" if not verdict.getter_dissolved else
            "direction_supported_not_recovery_proven" if verdict.dissolution_match else
            "dissolution_direction_contradicted",
        ),
        ("cool", "cooled_hold", "precipitate_both_polymers", "phase_state_not_established"),
        (
            "reheat", "reheat_hold", "redissolve_recovered_while_getter_remains_solid",
            "direction_supported_not_phase_state_proven" if verdict.reheat_match else
            "reheat_direction_contradicted" if verdict.reheat_gap <= 0 else
            "getter_not_below_threshold_phase_state_not_established",
        ),
    )
    return [
        {
            "state_id": state_id,
            "sequence": sequence,
            "state_kind": state_kind,
            "temperature_c": cycle.temperatures[state_id],
            "requested_material_intent": intent,
            "solubilities_wt_pct": values[state_id],
            "value_source_by_polymer": {
                polymer: (
                    {} if result.get("source_temperatures_c") is None
                    else {"source_temperatures_c": result["source_temperatures_c"]}
                )
                for polymer, result in results[state_id].items()
            },
            "recovered_minus_getter_wt_pct": round(
                values[state_id][cycle.recovered] - values[state_id][cycle.getter], 8,
            ),
            "capacity_threshold_state": {
                polymer: "below" if value < threshold else "at_or_above"
                for polymer, value in values[state_id].items()
            },
            "capacity_proxy_interpretation": interpretation,
        }
        for sequence, (state_id, state_kind, intent, interpretation) in enumerate(specs, 1)
    ]


def _cycle_transitions(
    cycle: _Cycle, values: dict[str, dict[str, float]], verdict: _CycleVerdict,
) -> list[dict[str, Any]]:
    """The four operations of the cycle, with each polymer's change in solubility over them."""

    def changes(before: str, after: str) -> dict[str, float]:
        return {polymer: round(value - values[before][polymer], 8) for polymer, value in values[after].items()}

    on_cooling, on_reheating = changes("dissolve", "cool"), changes("cool", "reheat")
    return [
        {
            "transition_id": "establish_dissolution",
            "from_state_id": "feed",
            "to_state_id": "dissolve",
            "operation": "dissolve_hold",
            "capacity_change_wt_pct": None,
            "evaluation": (
                "getter_below_threshold_not_in_solution" if not verdict.getter_dissolved else
                "recovered_polymer_direction_supported" if verdict.dissolution_match else
                "requested_dissolution_direction_contradicted"
            ),
        },
        {
            "transition_id": "cool_both",
            "from_state_id": "dissolve",
            "to_state_id": "cool",
            "operation": "cool",
            "capacity_change_wt_pct": on_cooling,
            "evaluation": (
                "both_capacities_fall_phase_state_not_established"
                if all(change < 0 for change in on_cooling.values())
                else "capacity_changes_reported_phase_state_not_established"
            ),
        },
        {
            "transition_id": "selective_reheat",
            "from_state_id": "cool",
            "to_state_id": "reheat",
            "operation": "reheat",
            "capacity_change_wt_pct": on_reheating,
            "evaluation": (
                "requested_reheat_direction_supported_not_phase_state_proven" if verdict.reheat_match else
                "getter_not_below_threshold_requested_phase_state_not_established" if verdict.reheat_gap > 0 else
                "getter_capacity_rises_more_requested_direction_contradicted"
                if on_reheating[cycle.getter] > on_reheating[cycle.recovered] else
                "getter_capacity_at_or_above_recovered_direction_contradicted"
            ),
        },
        {
            "transition_id": "filter_getter",
            "from_state_id": "reheat",
            "to_state_id": "terminal_dispositions",
            "operation": "filter",
            "capacity_change_wt_pct": None,
            "evaluation": "represented_and_recommended" if verdict.supported else "represented_not_recommended",
        },
    ]


@_answers_refusals
def screen_cool_then_reheat_getter(
    recovered_polymer: str,
    sacrificial_getter_polymer: Optional[str] = None,
    solvent: Optional[str] = None,
    dissolution_temperature_c: Optional[float] = None,
    cool_temperature_c: Optional[float] = None,
    reheat_temperature_c: Optional[float] = None,
    capacity_threshold_wt_pct: float = 1.0,
    getter_disposition: Optional[str] = None,
    reference_cycle_id: Optional[str] = None,
) -> str:
    """Evaluate one named dissolve -> cool -> reheat cycle, or search polymers.

    This operation never searches or ranks the solvent catalog.  A named
    sacrificial getter evaluates that recovered/getter pair.  Omitting the
    getter searches the stored-grid polymer catalog for the named recovered
    polymer, named solvent, and three explicit setpoints.  The canonical
    octane/LDPE/PP reference may omit its three setpoints and getter
    disposition; a catalog search and every other identity must state all
    four explicitly.  Returned capacities come from the centralized D3
    grid-first thermodynamic seam and do not prove cloud points, phase
    fractions, recovery, purity, or a mass balance.
    """
    supplied = _Cycle(
        recovered_polymer, sacrificial_getter_polymer, getter_disposition, solvent,
        {"dissolve": dissolution_temperature_c, "cool": cool_temperature_c, "reheat": reheat_temperature_c},
    )
    if not str(sacrificial_getter_polymer or "").strip():
        return _screen_getter_polymer_catalog(
            supplied._replace(getter=""), capacity_threshold_wt_pct, reference_cycle_id,
        )
    _require_point_polymer(recovered_polymer, "recovered_polymer")
    _require_point_polymer(sacrificial_getter_polymer, "sacrificial_getter_polymer")
    recovered = thermo.resolve_polymer(str(recovered_polymer))
    getter = thermo.resolve_polymer(str(sacrificial_getter_polymer))
    solvent_key = thermo.resolve_solvent(str(solvent))
    invalid_identities = [
        *([_unmodelable_polymer(recovered_polymer, "recovered_polymer")] if recovered is None else []),
        *([_unmodelable_polymer(sacrificial_getter_polymer, "sacrificial_getter_polymer")] if getter is None else []),
        *([{
            "state_id": "component_roles",
            "reason": "recovered_and_getter_roles_must_be_distinct",
        }] if recovered is not None and recovered == getter else []),
        *([_unmodelable_solvent(solvent)] if solvent_key is None else []),
    ]
    if invalid_identities:
        raise supplied.refusal(
            "The named cycle contains an unsupported or ambiguous component identity.", *invalid_identities,
        )
    cycle = supplied._replace(
        recovered=recovered, getter=getter, solvent=thermo.canonical_solvent_name(solvent_key),
    )

    is_reference = recovered == "LDPE" and getter == "PP" and solvent_key == "octane"
    if reference_cycle_id not in (None, _OCTANE_GETTER_REFERENCE_ID):
        raise cycle.refusal(
            "The requested reference cycle identity is not registered.",
            {
                "state_id": "reference_cycle", "reason": "unregistered_reference_cycle_id",
                "reference_cycle_id": str(reference_cycle_id),
            },
        )
    if reference_cycle_id is not None and not is_reference:
        raise cycle.refusal(
            "The registered reference cycle does not match the requested components.",
            {
                "state_id": "reference_cycle", "reason": "reference_cycle_component_mismatch",
                "reference_cycle_id": _OCTANE_GETTER_REFERENCE_ID,
            },
        )
    # Only the reference cycle has a disposition and setpoints to fall back on.
    if is_reference and getter_disposition is None:
        cycle = cycle._replace(disposition=_GETTER_DISPOSITION)
    cycle.require_disposition(
        "A generic cycle must explicitly designate the sacrificial getter "
        "as deliberately_not_recovered."
    )
    if is_reference:
        cycle = cycle._replace(temperatures={
            state_id: _OCTANE_GETTER_REFERENCE_TEMPERATURES_C[state_id] if value is None else value
            for state_id, value in cycle.temperatures.items()
        })
    cycle.require_setpoints("All three thermal setpoints are required for this non-reference cycle.")
    cycle, threshold = _with_numbers(cycle, capacity_threshold_wt_pct)
    at_reference_setpoints = cycle.temperatures == _OCTANE_GETTER_REFERENCE_TEMPERATURES_C
    if reference_cycle_id is not None and not at_reference_setpoints:
        raise cycle.refusal(
            "The registered reference cycle requires its 125 -> 70 -> 85 C setpoints.",
            {
                "state_id": "reference_cycle", "reason": "reference_cycle_setpoint_mismatch",
                "reference_cycle_id": _OCTANE_GETTER_REFERENCE_ID,
            },
        )

    results, values = _cycle_solubilities(cycle, solvent_key)
    verdict = _cycle_verdict(cycle, values, threshold)
    reheat = values["reheat"]
    return tool_success(
        "screen_cool_then_reheat_getter",
        analysis_type="cool_then_reheat_getter_cycle",
        process_kind=_COOL_THEN_REHEAT_PROCESS_KIND,
        cycle_evaluation_status=(
            "evaluated_recommended" if verdict.supported else "evaluated_not_recommended"
        ),
        reference_cycle_id=_OCTANE_GETTER_REFERENCE_ID if is_reference and at_reference_setpoints else None,
        recovered_polymer=recovered,
        sacrificial_getter_polymer=getter,
        solvent=cycle.solvent,
        getter_disposition=_GETTER_DISPOSITION,
        component_roles=[
            {
                "polymer": recovered,
                "role": "recovered_polymer",
                "intended_terminal_disposition": "redissolved_product_stream",
            },
            {
                "polymer": getter,
                "role": "sacrificial_getter",
                "intended_terminal_disposition": _GETTER_DISPOSITION,
                "counts_as_target_recovery_loss": False,
                "material_accounting": "tracked_sacrificial_process_aid",
            },
        ],
        states=_cycle_states(cycle, results, values, verdict, threshold),
        transitions=_cycle_transitions(cycle, values, verdict),
        decision_basis="stored_grid_values",
        capacity_proxy_basis="wt_pct_solution_concentration",
        capacity_threshold_wt_pct=threshold,
        dissolution_direction_match=verdict.dissolution_match,
        dissolution_selectivity_gap_wt_pct=round(verdict.dissolution_gap, 8),
        cool_both_phase_status="not_established_by_capacity_proxy",
        reheat_selectivity_match=verdict.reheat_match,
        reheat_selectivity_gap_wt_pct=round(verdict.reheat_gap, 8),
        getter_to_recovered_capacity_ratio_at_reheat=(
            None if reheat[recovered] == 0 else round(reheat[getter] / reheat[recovered], 9)
        ),
        getter_at_or_above_capacity_threshold_at_dissolve=verdict.getter_dissolved,
        getter_below_capacity_threshold_at_reheat=verdict.getter_below_threshold,
        literature_selectivity_match=verdict.supported,
        recommended_as_literature_getter=verdict.supported,
        mismatch_stage_id=(
            None if verdict.supported else
            "dissolve" if not verdict.dissolution_match or not verdict.getter_dissolved else "reheat"
        ),
        recovery_model_status="not_modeled",
        mass_balance_status="not_quantified",
        limitations=[*_CYCLE_LIMITATIONS, "grade_molecular_weight_transfer_requires_validation"],
        warnings=[
            "Stored-grid solution capacities are not cloud points or observed phase states.",
            "The cycle does not calculate phase fractions, recovery, purity, yield, or a mass balance.",
            "Polymer grade, molecular weight, kinetics, filtration, and pigment capture require experimental validation.",
        ],
        model_basis=_CYCLE_MODEL_BASIS,
    )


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
        recommended,
        matching,
        top_k=limit,
        decision_metric="ordering_window_c",
        decision_value_key="ordering_window_c",
        decision_unit="C",
        legacy_value_key="ordering_window_c",
        legacy_cost_key="ordering_window_cost_c",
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


_PLANNER_STAGE_CAP = 50
_PLANNER_BEAM_CAP = 50
_PLANNER_BUILT_IN_BREADTH = 1
_PLANNER_BUILT_IN_BEAM = 5
_PLANNER_SESSION_KEY = "planner_breadth"
_STAGE_COPY_KEYS = (
    "solvent", "temperature_c", "target_solubility_pct",
    "max_off_target_solubility_pct", "off_target_solubilities_pct",
    "limiting_off_target_polymer", "selectivity_pct", "boiling_point_c",
    "boiling_point_margin_c", "atmospheric_feasible",
    "is_clipped", "clip_limit_wt_percent",
    "heating_risk_level", "heating_flags", "catalog_hazard_reference_c",
    "ghs_signal_word", "g_score", "peroxide_former_class", "flash_point_c",
    "flash_point_available", "operating_at_or_above_flash_point",
    "safety_source", "typed_safety_evidence",
    "lower_hazard_search_scope", "lower_hazard_alternative_count",
    "lower_hazard_alternatives",
    "lower_hazard_alternatives_truncated", "ghs_danger_unavoidable",
)


def _planner_int(value: Any, *, code: str, field: str) -> int:
    if not isinstance(value, bool) and not (isinstance(value, float) and not value.is_integer()):
        try:
            return int(value)
        except (TypeError, ValueError):
            pass
    raise _InputError(code, f"{field} must be an integer.", field=field, requested=value)


class _Branching(NamedTuple):
    """Which of a target's qualifying solvents each split follows up: the best few, all, or those within a window of
    selectivity points of the best."""

    rule: Literal["count", "window"]
    breadth: Optional[int | Literal["all"]]
    window_pct: Optional[float]
    origin: str

    @property
    def shortlist(self) -> Optional[int]:
        """How many solvents per target to ask a screen for; None is its default, enough for the best one."""
        if self.breadth == 1:
            return None
        return self.breadth if isinstance(self.breadth, int) else _PLANNER_STAGE_CAP

    @property
    def token(self) -> Optional[str]:
        return "all" if self.breadth == "all" else None


def _read_branching(breadth: Any, branch_rule: Any, selectivity_window_pct: Any, origin: str) -> _Branching:
    rule = "count" if branch_rule is None else str(branch_rule).strip().casefold() or "count"
    if rule not in {"count", "window"}:
        raise _InputError("invalid_branch_rule", "branch_rule must be count or window.", requested=branch_rule)
    if rule == "count" and selectivity_window_pct is not None:
        raise _InputError(
            "not_applicable_in_branch_rule", "selectivity_window_pct applies on branch_rule=window.",
            branch_rule=rule, inapplicable_fields=["selectivity_window_pct"],
        )
    if rule == "window":
        if breadth is not None:
            raise _InputError(
                "not_applicable_in_branch_rule", "breadth applies on branch_rule=count.",
                branch_rule=rule, inapplicable_fields=["breadth"],
            )
        if selectivity_window_pct is None:
            raise _InputError("missing_selectivity_window", "branch_rule=window requires selectivity_window_pct.")
        try:
            window = float(selectivity_window_pct)
        except (TypeError, ValueError):
            window = math.nan
        if not math.isfinite(window) or window <= 0:
            raise _InputError(
                "invalid_selectivity_window", "selectivity_window_pct must be a positive finite number.",
                requested=selectivity_window_pct,
            )
        return _Branching(rule, None, window, origin)
    if isinstance(breadth, str) and breadth.strip().casefold() == "all":
        return _Branching(rule, "all", None, origin)
    if breadth is None:
        return _Branching(rule, _PLANNER_BUILT_IN_BREADTH, None, origin)
    count = _planner_int(breadth, code="invalid_breadth", field="breadth")
    if count < 1:
        raise _InputError(
            "invalid_breadth", "breadth must be a positive integer 1–50 or all.",
            requested=breadth, cap=_PLANNER_STAGE_CAP,
        )
    if count > _PLANNER_STAGE_CAP:
        raise _InputError(
            "stage_branch_exceeds_cap", f"breadth exceeds the stage-branch cap of {_PLANNER_STAGE_CAP}.",
            requested=count, cap=_PLANNER_STAGE_CAP,
        )
    return _Branching(rule, count, None, origin)


def _choose_branching(breadth: Any, branch_rule: Any, selectivity_window_pct: Any) -> _Branching:
    """From the call, else the chat's /breadth setting, else built in."""
    if any(value is not None for value in (breadth, branch_rule, selectivity_window_pct)):
        return _read_branching(breadth, branch_rule, selectivity_window_pct, "query")
    record = current_tool_session()
    stored = record.get(_PLANNER_SESSION_KEY) if isinstance(record, dict) else None
    if isinstance(stored, dict) and stored:
        return _read_branching(
            stored.get("breadth"), stored.get("branch_rule"), stored.get("selectivity_window_pct"), "session_default",
        )
    return _read_branching(None, None, None, "built_in")


def _read_beam(top_k_routes: Any) -> int:
    """How many routes to keep at every split and to publish."""
    if top_k_routes is None:
        return _PLANNER_BUILT_IN_BEAM
    beam = _planner_int(top_k_routes, code="invalid_numeric_input", field="top_k_routes")
    if beam < 1:
        raise _InputError(
            "invalid_numeric_input", "top_k_routes must be a positive integer.", requested=top_k_routes,
        )
    if beam > _PLANNER_BEAM_CAP:
        raise _InputError(
            "planner_beam_exceeds_cap", f"top_k_routes exceeds the planner beam cap of {_PLANNER_BEAM_CAP}.",
            requested=beam, cap=_PLANNER_BEAM_CAP,
        )
    return beam


def _route_step_kind(item: dict[str, Any]) -> str:
    kind = item.get("step_kind")
    if kind in {"wash", "dissolution"}:
        return kind
    return "dissolution" if item.get("dissolved_polymer") else "wash"


def finish_route(route: dict[str, Any], *, feed_polymers: Sequence[str]) -> dict[str, Any]:
    """Stamp sequence tokens, mappings, and bottlenecks. Washes do not KeyError."""
    names = list(feed_polymers)
    route = {**route, "steps": [dict(item) for item in route.get("steps", [])]}
    unresolved = set(route.get("unresolved_polymers", []))
    route["unresolved_polymers"] = [name for name in names if name in unresolved]
    wash_count = sum(
        1 for item in route["steps"] if _route_step_kind(item) == "wash"
    )
    wash_index = 0
    tokens: list[str] = []
    for index, item in enumerate(route["steps"], 1):
        item["step"] = index
        kind = _route_step_kind(item)
        item["step_kind"] = kind
        if kind == "wash":
            wash_index += 1
            tokens.append(f"wash {wash_index}" if wash_count > 1 else "wash")
        else:
            tokens.append(item["dissolved_polymer"])
    if route.get("complete") and route.get("final_residue"):
        tokens.append(route["final_residue"])
    route["sequence"] = tokens
    dissolutions = [
        item for item in route["steps"] if item["step_kind"] == "dissolution"
    ]
    route["solvent_mapping"] = {
        item["dissolved_polymer"]: item["solvent"] for item in dissolutions
    }
    route["bottleneck_selectivity_pct"] = min(
        (item["selectivity_pct"] for item in dissolutions), default=None
    )
    route["bottleneck_target_solubility_pct"] = min(
        (item["target_solubility_pct"] for item in dissolutions), default=None
    )
    route["cumulative_off_target_burden_wt_pct_sum"] = sum(
        float(value)
        for item in dissolutions
        for value in (item.get("off_target_solubilities_pct") or {}).values()
    )
    route["peak_temperature_c"] = max(
        (
            item["temperature_c"]
            for item in route["steps"]
            if item.get("temperature_c") is not None
        ),
        default=None,
    )
    return route


def _min_stage_g_score(steps: Any) -> float | None:
    """The route's least green stage, or None when any stage has no G score: a minimum over the scored stages alone
    would make a route with an unscored solvent look greener than it is."""
    scores = []
    for item in steps or []:
        if not isinstance(item, dict):
            continue
        try:
            score = float(item.get("g_score"))
        except (TypeError, ValueError):
            return None
        if not math.isfinite(score):
            return None
        scores.append(score)
    return min(scores) if scores else None


def route_step_summary(route: dict[str, Any]) -> dict[str, Any]:
    """Each step in order with its temperature, and whether any step's value sits on the 100 wt% ceiling. A route
    ranking named only the peak temperature, so four of five routes were given without step temperatures, and an
    answer that had said every route depends on a capped value stopped saying it."""
    steps = [item for item in route.get("steps") or [] if isinstance(item, dict)]
    return {
        "route_steps": [{
            "step_kind": item.get("step_kind") or "dissolution",
            "dissolves": item.get("dissolved_polymer") or item.get("polymer"),
            "solvent": item.get("solvent"),
            "temperature_c": item.get("temperature_c"),
            "is_clipped": item.get("is_clipped"),
        } for item in steps],
        "depends_on_clipped_value": any(item.get("is_clipped") is True for item in steps),
    }


def _ranked_path_index(routes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    index = []
    for route in routes:
        steps = route.get("steps") or []
        index.append({
            "rank": route.get("rank"),
            "sequence": list(route.get("sequence") or []),
            "complete": bool(route.get("complete")),
            "bottleneck_selectivity_pct": route.get("bottleneck_selectivity_pct"),
            "min_stage_g_score": _min_stage_g_score(steps),
            "peak_temperature_c": route.get("peak_temperature_c"),
            "solvent_mapping": dict(route.get("solvent_mapping") or {}),
            **route_step_summary(route),
        })
    return index


class _PlanRequest(NamedTuple):
    """What the planner was asked, checked and with its defaults filled in."""

    names: list[str]
    composition: Optional[dict[str, float]]
    lower: Optional[float]
    upper: Optional[float]
    strict_maximum: bool
    step_c: float
    require_atmospheric: Optional[bool]
    min_target: float
    min_selectivity: float
    max_retained: Optional[float]
    branching: _Branching
    beam: int


class _RoutePlanner:
    """Takes a feed apart one polymer at a time: screens what is left in the stream, dissolves each polymer in turn
    with its best solvents, and keeps the best routes for every set of polymers left."""

    def __init__(self, request: _PlanRequest) -> None:
        self.request = request
        self.screen_requests: dict[tuple[str, ...], ScreenRequest] = {}
        self.exclusions = _atmospheric_exclusion_counts()
        self.first_stage: list[dict[str, Any]] = []
        self.solved: dict[tuple[str, ...], list[dict[str, Any]]] = {}

    def routes(self) -> list[dict[str, Any]]:
        """The best routes for the whole feed, best first."""
        return self.solve(tuple(sorted(self.request.names)))

    def branches(self, subset: tuple[str, ...]) -> dict[str, list[dict[str, Any]]]:
        """For each polymer still in the stream, the solvents to follow up for dissolving it away from the others."""
        asked = self.request
        request = self.screen_requests[subset] = read_screen_request(
            list(subset), asked.lower, asked.upper, list(subset),
            strict_maximum=asked.strict_maximum, temperature_step_c=asked.step_c,
            require_atmospheric=asked.require_atmospheric, max_retained_pct=asked.max_retained,
            top_k=asked.branching.shortlist,
        )
        branches = {}
        for target in subset:
            screen = screen_target(request, target)
            branches[target] = self.viable(screen)
            for reason, count in screen.exclusions.items():
                self.exclusions[reason] += count
        return branches

    def viable(self, screen: TargetScreen) -> list[dict[str, Any]]:
        """The solvents to follow up for one target. Each dissolves the target enough, with a wide enough gap and,
        under a retained limit, without dissolving a polymer left behind above it."""
        asked, branching = self.request, self.request.branching
        viable = [
            row for row in screen.shortlist
            if row["target_solubility_pct"] >= asked.min_target
            and row["selectivity_pct"] >= asked.min_selectivity
            and (asked.max_retained is None or row["max_off_target_solubility_pct"] <= asked.max_retained)
        ]
        if branching.breadth == 1:
            return [row for row in viable if row is screen.best]
        # Solvents at the 100 wt% ceiling share a rank, so they come together, ordered by selectivity.
        viable.sort(key=lambda row: (row["rank"], -row["selectivity_pct"], row["solvent"]))
        if branching.rule == "window" and viable:
            floor = viable[0]["selectivity_pct"] - branching.window_pct
            viable = [row for row in viable if row["selectivity_pct"] >= floor]
        return viable

    def solve(self, subset: tuple[str, ...]) -> list[dict[str, Any]]:
        if subset not in self.solved:
            routes = self.split(subset) if len(subset) > 1 else [self.finish(True, [], subset[0], [])]
            self.solved[subset] = sorted(routes, key=self.score, reverse=True)[:self.request.beam]
        return self.solved[subset]

    def split(self, subset: tuple[str, ...]) -> list[dict[str, Any]]:
        """Every route that starts by dissolving one of these polymers; one unresolved route when there is none."""
        branching = self.request.branching
        routes = []
        for target, branches in self.branches(subset).items():
            if branches and len(subset) == len(self.request.names):
                self.first_stage.append({
                    "target_polymer": target,
                    "items": [
                        {
                            "target_polymer": target,
                            "solvent": row["solvent"],
                            "dissolution_temperature_c": row["temperature_c"],
                            "thermo_rank": rank,
                        }
                        for rank, row in enumerate(branches, 1)
                    ],
                })
            retained = tuple(polymer for polymer in subset if polymer != target)
            for row in branches:
                stage = {
                    "dissolved_polymer": target,
                    "polymer": target,
                    "retained_polymers": list(retained),
                    **{key: row.get(key) for key in _STAGE_COPY_KEYS},
                    "selectivity_unit": "percentage_points",
                    "stage_branch_requested": (
                        branching.breadth if branching.rule == "count" else branching.window_pct
                    ),
                    "stage_branch_supplied": len(branches),
                    "stage_branch_token": branching.token,
                    # The screen stops at the cap itself, so a window that holds more is not noticed here.
                    "window_truncated_to_screen_cap": False,
                }
                routes += [
                    self.finish(
                        tail["complete"], [stage, *tail["steps"]], tail["final_residue"],
                        list(tail["unresolved_polymers"]), failure_reason=tail.get("failure_reason"),
                    )
                    for tail in self.solve(retained)
                ]
        return routes or [self.finish(False, [], None, list(subset), failure_reason="no_viable_next_partition")]

    def finish(
        self, complete: bool, steps: list[dict[str, Any]], residue: Optional[str], unresolved: list[str],
        **failure: Optional[str],
    ) -> dict[str, Any]:
        return finish_route({
            "complete": complete, "steps": steps, "final_residue": residue, "unresolved_polymers": unresolved,
            **failure,
        }, feed_polymers=self.request.names)

    def score(self, route: dict[str, Any]) -> tuple[float, ...]:
        """Complete routes first, then the most polymers resolved, the widest worst gap, the least dissolved of what
        should stay, the highest worst solubility and the lowest peak temperature."""
        return (
            float(route["complete"]),
            float(len(self.request.names) - len(route["unresolved_polymers"])),
            float(route["bottleneck_selectivity_pct"] or -math.inf),
            -float(route["cumulative_off_target_burden_wt_pct_sum"]),
            float(route["bottleneck_target_solubility_pct"] or -math.inf),
            -float(route["peak_temperature_c"] or math.inf),
        )


def _read_plan_request(
    feed_polymers: Any, feed_mass_fractions: Any, temperature_min_c: Any, temperature_max_c: Any,
    strict_maximum: Any, temperature_step_c: Any, require_atmospheric: Any, min_target_solubility_pct: Any,
    min_selectivity_pct: Any, max_retained_pct: Any, breadth: Any, branch_rule: Any, selectivity_window_pct: Any,
    top_k_routes: Any,
) -> _PlanRequest:
    if not isinstance(feed_polymers, (list, tuple)):
        raise _InputError("invalid_feed_polymers", "feed_polymers must be a list.")
    names, unsupported = _feed_names(feed_polymers)
    if unsupported:
        raise _InputError(
            "unknown_polymer", "Unsupported feed polymer(s): " + ", ".join(unsupported),
            unsupported_polymers=unsupported, available_polymers=sorted(thermo.get_available_polymers()),
        )
    if len(names) < 2:
        raise _InputError(
            "insufficient_feed_polymers", "A route requires at least two distinct polymers.", polymers=names,
        )
    composition = normalize_feed_composition(feed_mass_fractions, names)
    try:
        step_c = float(temperature_step_c)
        min_target, min_selectivity = float(min_target_solubility_pct), float(min_selectivity_pct)
        max_retained, lower, upper = (
            None if value is None else float(value)
            for value in (max_retained_pct, temperature_min_c, temperature_max_c)
        )
    except (TypeError, ValueError):
        raise _InputError(
            "invalid_numeric_input", "Temperature, threshold, and route-count inputs must be numeric.",
        ) from None
    branching = _choose_branching(breadth, branch_rule, selectivity_window_pct)
    beam = _read_beam(top_k_routes)
    if not all(
        math.isfinite(value) for value in (step_c, min_target, min_selectivity, max_retained, lower, upper)
        if value is not None
    ):
        raise _InputError("non_finite_numeric_input", "Temperature and threshold inputs must be finite.")
    if max_retained is not None and max_retained < 0:
        raise _InputError("invalid_max_retained_pct", "max_retained_pct must be a finite wt% of at least 0.")
    if step_c <= 0 or min_target < 0 or min_selectivity < 0:
        raise _InputError(
            "invalid_route_parameters", "Temperature step must be positive and thresholds nonnegative.",
        )
    if lower is not None and upper is not None and upper < lower:
        raise _InputError("invalid_temperature_range", "temperature_max_c must be at least temperature_min_c.")
    # Without a stored temperature inside the bounds every screen below would refuse, and "nothing was evaluable"
    # would read as "these polymers could not be separated".
    nodes = thermo._grid_nodes()
    if not _temperature_grid(
        nodes[0] if lower is None else lower, nodes[-1] if upper is None else upper, step_c, bool(strict_maximum),
    ):
        nearest = (
            max((node for node in nodes if lower is None or node <= lower), default=None),
            min((node for node in nodes if upper is None or node >= upper), default=None),
        )
        raise _InputError(
            "empty_temperature_grid", "No stored temperature node lies inside the requested bounds.",
            temperature_min_c=lower, temperature_max_c=upper,
            nearest_stored_nodes_c=[node for node in nearest if node is not None],
        )
    return _PlanRequest(
        names=names, composition=composition, lower=lower, upper=upper, strict_maximum=bool(strict_maximum),
        step_c=step_c, require_atmospheric=require_atmospheric, min_target=min_target,
        min_selectivity=min_selectivity, max_retained=max_retained, branching=branching, beam=beam,
    )


@_with_solvent_scope
@_answers_refusals
def plan_multistage_separation(
    feed_polymers: list[str],
    temperature_min_c: Optional[float] = None,
    temperature_max_c: Optional[float] = None,
    strict_maximum: bool = False,
    temperature_step_c: float = 5.0,
    require_atmospheric: Optional[bool] = None,
    min_target_solubility_pct: float = 5.0,
    min_selectivity_pct: float = 5.0,
    max_retained_pct: Optional[float] = 3.0,
    top_k_routes: Optional[int] = None,
    feed_mass_fractions: Optional[dict[str, float]] = None,
    breadth: Optional[int | Literal["all"]] = None,
    branch_rule: Optional[Literal["count", "window"]] = None,
    selectivity_window_pct: Optional[float] = None,
    require_complete_routes: Optional[bool] = None,
    contaminants: Optional[str | Sequence[str]] = None,
    contaminant_route: Literal["auto", "strap", "wash"] = "auto",
) -> str:
    """Recursively rank complete or explicitly partial routes for any supported feed; name contaminants to have the best route assessed for STRAP or wash removal by a stated rule.

    Contaminants named are assessed on the best route only (contaminant_removal in the result): STRAP at every
    dissolution stage's own temperature and washes at every position, then STRAP when every stage passes, else the
    safest eligible wash, else no removal. contaminant_route="strap" or "wash" asks for that route; if it does not pass,
    the result says so and nothing else is applied. The separation itself never changes for removal.

    ``max_retained_pct`` (default 3 wt%) is the no-co-dissolution limit: a stage qualifies only when every polymer
    left behind dissolves at or below it, and among those the widest gap ranks first. A query may set another limit
    (1 wt%, 5 wt%, ...). From Python, None turns the limit off (the gap rule alone, under which a retained polymer can
    dissolve well above 3 wt%); the agent's null means "not given" and keeps the default.

    The tri-state atmospheric policy is passed unchanged to every subset
    screen: ``None`` keeps unknown BP and excludes known-too-low conditions,
    ``True`` excludes both, and ``False`` excludes neither.

    ``breadth`` is per-split branching m. ``top_k_routes`` is published beam B.
    Omit both to use ``/breadth`` session default then built-in m=1, B=5.
    """
    request = _read_plan_request(
        feed_polymers, feed_mass_fractions, temperature_min_c, temperature_max_c, strict_maximum, temperature_step_c,
        require_atmospheric, min_target_solubility_pct, min_selectivity_pct, max_retained_pct, breadth, branch_rule,
        selectivity_window_pct, top_k_routes,
    )
    names, branching = request.names, request.branching

    # Contaminants are assessed whenever they are named; unsupported names never stop the separation.
    requested_contaminants = contaminant_screens._items(contaminants)
    route_token = contaminant_screens._key(contaminant_route) if isinstance(contaminant_route, str) else None
    if route_token not in contaminant_removal.ROUTES:
        raise _InputError(
            "invalid_contaminant_route", "contaminant_route must be auto, strap or wash.", requested=contaminant_route,
        )
    if route_token != "auto" and not requested_contaminants:
        raise _InputError(
            "contaminant_route_without_contaminants",
            "A requested contaminant_route needs the contaminants it removes.", requested=contaminant_route,
        )
    supported_contaminants: list[str] = []
    contaminant_request: dict[str, Any] = {}
    if requested_contaminants:
        supported_contaminants, contaminant_request = contaminant_removal.resolve_request(requested_contaminants)

    planner = _RoutePlanner(request)
    routes = planner.routes()
    removal_summary: dict[str, Any] | None = None
    if supported_contaminants:
        # The best separation is assessed as found; removal never re-ranks or reshapes it beyond a wash step.
        steps, removal_summary = contaminant_removal.assess(
            routes[0], feed=names, supported=supported_contaminants, request=contaminant_request,
            requested_route=route_token, maximum=request.upper, strict_maximum=request.strict_maximum,
            step_c=request.step_c,
        )
        if steps != routes[0]["steps"]:
            routes[0] = finish_route({**routes[0], "steps": steps}, feed_polymers=names)
    elif requested_contaminants:
        removal_summary = contaminant_removal.unsupported_summary(contaminant_request, requested_route=route_token)
    for rank, route in enumerate(routes, 1):
        route["rank"] = rank
        route["min_stage_g_score"] = _min_stage_g_score(route["steps"])
    complete_route_count = sum(route["complete"] for route in routes)
    if require_complete_routes is True and complete_route_count == 0:
        raise _InputError(
            "incomplete_ranked_paths", "No complete ranked path was published.",
            complete_route_count=0, published_route_count=len(routes),
        )

    best = routes[0]
    runner_up = routes[1] if len(routes) > 1 else {}
    threshold_margin = (
        None if best["bottleneck_selectivity_pct"] is None
        else float(best["bottleneck_selectivity_pct"]) - request.min_selectivity
    )
    feed_screen = planner.screen_requests[tuple(sorted(names))]
    temperature_scope = _temperature_scope(temperature_min_c is not None, temperature_max_c is not None)
    return tool_success(
        "plan_multistage_separation",
        analysis_type="multistage_separation_route",
        polymers=names,
        feed_mass_fractions=request.composition,
        temperature_min_c=feed_screen.temperature_min_c,
        temperature_max_c=feed_screen.temperature_max_c,
        strict_maximum=request.strict_maximum,
        temperature_step_c=request.step_c,
        temperature_scope=temperature_scope,
        # In plain words, as the screen says it: with no temperature in the question each step is at its own best
        # grid temperature, so the answer must say so.
        temperature_basis=(
            ("not stated" if temperature_scope == "full_stored_grid_domain" else "range")
            + ": each step at its own best grid temperature between "
            + f"{feed_screen.temperature_min_c:g} and {feed_screen.temperature_max_c:g} °C"
        ),
        require_atmospheric=require_atmospheric, pressure_basis=thermo.pressure_basis(require_atmospheric),
        **planner.exclusions,
        min_target_solubility_pct=request.min_target,
        min_selectivity_pct=request.min_selectivity,
        max_retained_pct=request.max_retained,
        stage_rule=(
            f"each stage: target >= {request.min_target:g} wt%, gap >= {request.min_selectivity:g} points"
            + (
                "" if request.max_retained is None
                else f", every polymer left behind <= {request.max_retained:g} wt%"
            )
        ),
        solubility_unit="wt_pct_solution_concentration",
        selectivity_unit="percentage_points",
        breadth_origin=branching.origin,
        beam_origin="built_in" if top_k_routes is None else "query",
        branch_rule=branching.rule,
        breadth=branching.breadth,
        stage_branch_token=branching.token,
        stage_branch_cap=_PLANNER_STAGE_CAP,
        selectivity_window_pct=branching.window_pct,
        top_k_routes=request.beam,
        beam_cap=_PLANNER_BEAM_CAP,
        complete=best["complete"],
        best_sequence=best["sequence"],
        steps=best["steps"],
        solvent_mapping=best["solvent_mapping"],
        final_residue=best["final_residue"],
        unresolved_polymers=best["unresolved_polymers"],
        bottleneck_selectivity_pct=best["bottleneck_selectivity_pct"],
        bottleneck_target_solubility_pct=best["bottleneck_target_solubility_pct"],
        cumulative_off_target_burden_wt_pct_sum=best["cumulative_off_target_burden_wt_pct_sum"],
        cumulative_off_target_burden_unit="sum_of_stage_off_target_wt_pct_values",
        runner_up_sequence=runner_up.get("sequence"),
        runner_up_steps=runner_up.get("steps"),
        runner_up_cumulative_off_target_burden_wt_pct_sum=runner_up.get("cumulative_off_target_burden_wt_pct_sum"),
        best_result_is_marginal=(
            best["complete"] and threshold_margin is not None and 0.0 <= threshold_margin < 0.01
        ),
        threshold_margin_pct=threshold_margin,
        peak_temperature_c=best["peak_temperature_c"],
        top_k_sequences=routes,
        ranked_path_index=_ranked_path_index(routes),
        stage1_shortlists=planner.first_stage,
        complete_route_count=complete_route_count,
        subset_screens_evaluated=len(planner.screen_requests),
        warnings=[
            "Modeled solubility is wt% solution concentration, not feed recovery or product purity.",
            "A 100 wt% value is a clipped model ceiling, not a precise prediction.",
            "Each stage assumes complete prior-solvent removal before the next screen.",
            "Solvent loading, carryover, kinetics, residence time, filtration, washing, precipitation, and solvent recovery are not modeled.",
            "NBP margin is operability, not safety; local flash point was not checked.",
            "Candidates require experimental validation.",
        ],
        model_basis="recursive application of stored-grid solubility values",
        **thermo.solvent_scope_stamp(),
        **({
            "requested_contaminants": requested_contaminants,
            "supported_contaminants": supported_contaminants,
            "contaminant_catalog": contaminant_screens._contaminant_catalog(supported_contaminants),
            "contaminant_removal": removal_summary,
        } if requested_contaminants else {}),
    )
