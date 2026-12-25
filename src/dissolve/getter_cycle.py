"""Dissolve, cool and reheat with a second polymer that is meant to stay solid, the getter."""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Optional

from . import thermodynamics as thermo
from .contracts import tool_success
from .tool_inputs import _answers_refusals, _InputError, _require_point_polymer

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
_STATES_NOT_STORED = "The D3 thermodynamic seam cannot evaluate every requested cycle state."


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
        raise cycle.refusal(_STATES_NOT_STORED, *unavailable)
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
    search, threshold = _with_numbers(search, capacity_threshold_wt_pct)
    recommended: list[dict[str, Any]] = []
    unavailable: list[dict[str, Any]] = []
    evaluated_count = unavailable_count = 0
    for getter in sorted(thermo.get_available_polymers()):
        if getter == recovered:
            continue
        cycle = search._replace(getter=getter)
        try:
            _, values = _cycle_solubilities(cycle, solvent_key)
        except _InputError as refusal:
            unavailable += refusal.detail["missing_or_invalid_states"]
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
    if not evaluated_count:
        # A state without a value for the recovered polymer rules out every getter, so it is the whole reason.
        of_recovered = {state["state_id"]: state for state in unavailable if state["polymer"] == recovered}
        raise search.refusal(_STATES_NOT_STORED, *(of_recovered.values() or unavailable))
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
        requested_temperatures_c=search.temperatures,
        capacity_threshold_wt_pct=threshold,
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
    four explicitly.  Returned capacities are stored grid values and do not
    prove cloud points, phase fractions, recovery, purity, or a mass balance.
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
