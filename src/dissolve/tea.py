"""Route-aware TEA/LCA over cached or subprocess-isolated BioSTEAM evidence."""

from __future__ import annotations

import functools
import json
import statistics
from contextvars import ContextVar
from typing import Any, Callable, Literal, Mapping, Optional, Sequence

from . import tea_polymer_parameters, tea_worker
from .contracts import indented_json, parse_tool_result, tool_error, tool_success
from .tea_handles import (
    _compose_evaluate_scenarios, _compose_sensitivity_scenario, _load_stored_route_from_handle,
)
from .tea_live import (
    _checked_live_status, _live, live_engine_status, one_live_check, _require_live_parameter_standing,
)
from .tea_lookup import (
    _admitted_query, _admitted_records_answer, _cached_result, _campaign_request, _lookup_campaign_process_records,
    _process_rows_sort_metric, _rank_process_rows, _select_admitted_records, stored_results_off, _sweep_lookup,
)
from .tea_plan_ranking import _rank_planner_routes
from .tea_process_config import (
    _batch_field_origin, _evaluate_basis, _evaluate_energy_case, first_run_sheet_defaults,
    _refuse_process_config_ingest, _refuse_process_config_items, _scenario_config,
)
from .tea_records import (
    _METRICS, _cache_index, _config_key, _flowsheet_switch_deltas, _key_without, _provenance,
    _record_for_design_point, _records, _screening_estimate,
)
from .tea_results import (
    _NONFINITE_SERVED_TEA_ERROR_TYPES, _all_fail_error_code, _coerce_nonfinite_served_gwp,
    _coerce_nonfinite_served_tea, _comparison_metric_units, _comparison_row, _evaluate_row_usable,
    _executed_stage_polymer, _lca_coverage_gaps, _process_details, _sensitivity_row, _tied_lowest,
)
from .tea_route import (
    _RoutePlant, _RouteStage, _compared_route_scales, _costed_route, _feed_basis_gap, _names_the_route_polymers,
    _product_capacity_gap, _product_portfolio_gap, _requested_route_metrics, route_evidence_signature, _route_plant,
    _route_scale_capacities, _route_stages, _stage_failure, _unpriced_stage_result,
)
from .tea_schema import (
    _ENERGY_CASES, _NUMERIC_FIELDS, _SCENARIO_ALIASES, _ScenarioInputError, TeaRecordForm, TeaSensitivityAxis,
    TeaSensitivityLevelSelector, _energy_case_token, _finite, _key, _refusal,
)
from .thermodynamics import _InputError

# Other modules and the tests read these from here.
from .tea_live import (  # noqa: F401
    LIVE_CHILD_HANDSHAKE_TARGET, LIVE_TEA_EXECUTION_PATH, _REPO_TEA_PYTHON, live_environment_report,
)
from .tea_lookup import _sensitivity_axis_for_record, _sweep_engine_fingerprint  # noqa: F401
from .tea_plan_ranking import (  # noqa: F401
    _DENSITY_TABLE_CONTENT_DIGEST, _DENSITY_TABLE_DEFAULT, _PLANNER_OBJECTIVE_ALIASES, _PLANNER_SORT_OBJECTIVES,
    DensityTableRefuse, _density_table, _planner_pareto_quality, _planner_route_metric, _planner_route_point,
    _planner_specific_volume_exclusions,
)
from .tea_process_config import (  # noqa: F401
    missing_public_process_fields, _process_config_public_name, _process_config_values_equivalent,
    _public_twelve_from_row, _resolve_tea_solvent, seed_public_process_config, _stored_route_named_remainder,
)
from .tea_records import (  # noqa: F401
    _ASSET, _ASSET_SHA256, cache_payload, _default_live_lca_cfs, lca_factor_payload, _record_for_pair,
    _solvent_assumption,
)
from .tea_results import _comparison_safety_standing, _sensitivity_row_process_fields  # noqa: F401
from .tea_route import _reference_design_point_contract  # noqa: F401
from .tea_schema import (  # noqa: F401
    _COEFFICIENT_DEFAULTS, _CONFIG_FIELDS, _DESIGN_POINT_PUBLIC_FIELDS, _FLOWSHEET_SWITCH_DEFAULTS,
    _NATURAL_GAS_PRICE_USD_PER_M3, _NINE_HELD_PUBLIC_FIELDS, _PRECIPITATION_CONFIGURATIONS, _PUBLIC_REQUIRED_FIELDS,
    _STEAM_POWER_DEPRECIATION_DEFAULT, public_process_field_names, _sheet_values_match, _validated_flowsheet_switches,
)
from .tea_sheet import (  # noqa: F401
    _SHEET_FIELD_UNITS, _SHEET_ORIGIN_TOKENS, confirmation_sheet_column_widths,
    confirmation_sheet_derived_energy_case_label, confirmation_sheet_derived_energy_case_rows,
    confirmation_sheet_field_origin, confirmation_sheet_field_origin_after_edit, confirmation_sheet_format_row,
    confirmation_sheet_not_on_this_instance, confirmation_sheet_not_on_this_instance_label,
    confirmation_sheet_row_origin, confirmation_sheet_row_units, sheet_standing_preview,
)


_LIVE_TEA_SECONDS_PER_PAIR = 15.132821729521634

PROCESS_CONFIRM_TOOLS = frozenset({
    "evaluate_process",
})

_ENGINE_MODES = ("auto", "live")


def _live_tea_blocker() -> dict[str, Any] | None:
    """Why TEA cannot answer now, or None. Every TEA answer needs a working live engine: a stored
    result is the memo of that engine (its process model is hash-pinned to the one that made the
    cache), never a stand-in for it."""
    status = _checked_live_status()
    if status.get("available"):
        return None
    return {
        "success": False,
        "error_type": "live_tea_unavailable",
        "error": (
            "Live TEA is not available, so no TEA result is served, not even a stored one: "
            f"{status.get('detail') or status.get('reason')}"
        ),
        "live_tea_reason": status.get("reason"),
        "remediation": "Run `dissolve doctor` (./dissolve doctor in a checkout). Live TEA needs the plastics process "
        "model (vendor/plastics or DISSOLVE_PLASTICS_PATH) and the Python 3.12 worker environment that ./dissolve "
        "builds (.venv-tea or DISSOLVE_TEA_PYTHON).",
    }


def _requires_live_tea(function: Callable[..., str]) -> Callable[..., str]:
    """TEA entry points refuse unless live TEA works, then run with that check done once."""
    @functools.wraps(function)
    @one_live_check()
    def guarded(*args: Any, **kwargs: Any) -> str:
        blocker = _live_tea_blocker()
        if blocker is not None:
            return tool_error(
                function.__name__, blocker["error"], error_code="live_tea_unavailable",
                live_tea_reason=blocker["live_tea_reason"], remediation=blocker["remediation"],
            )
        return function(*args, **kwargs)
    return guarded


def _would_start_live_child(config: dict[str, Any], engine_mode: str) -> bool:
    """Detect a live BioSTEAM child without starting it."""
    mode = str(engine_mode or "auto").strip().casefold()
    if mode == "live" or "lca_cfs" in config:
        return True
    if mode != "auto" or stored_results_off():
        return mode == "auto"
    key = _config_key(config)
    return _cache_index().get(key) is None and _sweep_lookup(key, decode=False) is None


def _refuse_unconfirmed_live_tea(
    configs: Sequence[dict[str, Any]], engine_mode: str, confirm_live_tea: Optional[bool],
) -> None:
    """Refuse before any child when live work is requested without confirm, or engine_mode is not auto or live.

    Applies to screening_shortlist, a scenarios list, a stored route,
    and a sensitivity sweep. Omit is false.
    """
    named_mode = str(engine_mode or "auto")
    if named_mode.strip().casefold() not in _ENGINE_MODES:
        raise _ScenarioInputError(
            "engine_mode must be auto or live", error_code="invalid_engine_mode", engine_mode=named_mode,
        )
    live_flags = [
        _would_start_live_child(config, named_mode) for config in configs
    ]
    n_live = sum(1 for flag in live_flags if flag)
    if n_live <= 0 or confirm_live_tea is True:
        return
    seconds = _LIVE_TEA_SECONDS_PER_PAIR
    # A stored plant that matches the twelve but not the switches is never served; say which switch differs.
    other_plants = [
        {"cache_record_label": analog.get("label"), "flowsheet_switch_deltas": deltas}
        for config, flag in zip(configs, live_flags)
        if flag and (analog := _record_for_design_point(config)) is not None and (deltas := _flowsheet_switch_deltas(config))
    ]
    raise _ScenarioInputError(
        "live TEA children require confirm_live_tea=true",
        error_code="live_tea_cost_confirmation_required",
        engine_mode=named_mode,
        n_live=n_live,
        n_cache=len(configs) - n_live,
        seconds_per_pair=seconds,
        estimated_wall_seconds=float(n_live) * seconds,
        per_stage_per_ordering=True,
        **({"stored_plant_differs": other_plants} if other_plants else {}),
    )


def _run(config: dict[str, Any], engine_mode: str, timeout_seconds: int) -> dict[str, Any]:
    """auto serves the stored live result for exactly this configuration, else runs live; live always runs.
    Neither answers unless live TEA works, and neither succeeds without finite MSP, TCI and AOC."""
    mode = str(engine_mode or "auto").strip().casefold()
    if mode not in _ENGINE_MODES:
        return {"success": False, "error": "engine_mode must be auto or live", "error_type": "invalid_engine_mode"}
    blocker = _live_tea_blocker()
    if blocker is not None:
        return {**blocker, "engine_mode": mode, "cache_match_status": "not_consulted", "config": config}
    if mode == "auto" and (cached := _cached_result(config)) is not None:
        return _coerce_nonfinite_served_tea(cached)
    result = _live(config, timeout_seconds)
    result.update({
        "engine_mode": "live", "cache_match_status": "bypassed" if mode == "live" else "miss",
        "config": config,
    })
    if result.get("success") is True:
        result = _require_live_parameter_standing(result, config)
    return _coerce_nonfinite_served_tea(result)


@_requires_live_tea
def lookup_admitted_process_records(
    target_polymer: str | list[str] | None = None,
    solvent: Optional[str] = None,
    energy_cases: Optional[list[Literal["C1", "C2", "C3"]]] = None,
    sensitivity_labels: Optional[list[str]] = None,
    sensitivity_axes: Optional[list[TeaSensitivityAxis]] = None,
    sensitivity_level_selector: Optional[
        TeaSensitivityLevelSelector
    ] = None,
    record_form: TeaRecordForm = "per_record",
    dissolution_temperature_c: Optional[float] = None,
    processing_capacity_mt_per_yr: Optional[float] = None,
    requested_metrics: Optional[
        list[
            Literal[
                "msp", "tci", "aoc", "gwp", "etox", "htc", "htnc",
                "electricity", "heating", "cooling", "energy",
            ]
        ]
    ] = None,
    source: Literal["admitted_cache", "campaign"] = "admitted_cache",
    campaign_fingerprint: Optional[str] = None,
    process_config: Optional[dict[str, Any]] = None,
    allow_partial_campaign: bool = False,
    **kwargs: Any,
) -> str:
    """Query exact admitted BioSTEAM records without requiring a stored route.

    Admitted-cache lookup still requires a target polymer. Campaign lookup
    (`source=campaign`) requires campaign_fingerprint and locates the
    campaign through DISSOLVE_CAMPAIGN_REGISTRY; it does not ingest JSONL
    into the admitted cache. Solvent, energy cases, exact dissolution
    temperature, exact plant capacity, and sensitivity labels are optional
    filters. With no sensitivity labels, the canonical C1/C2/C3 energy-case
    records are returned. Sensitivity labels accept the seven admitted axes
    (solvent price, plant scale, solvent loss, dissolution temperature,
    precipitation temperature, feedstock distance, and feed composition) or an
    exact cache record label. Returned cache records retain their full
    configuration, economics, LCA, and normalized operations payloads. No
    interpolation, surrogate, or live provider is used. Unknown extra keys
    refuse unknown_process_field.
    """
    tool = "lookup_admitted_process_records"
    if kwargs:
        extra = sorted(str(name) for name in kwargs)
        return tool_error(
            tool,
            "unknown extra argument",
            error_code="unknown_process_field",
            extra_keys=extra,
        )
    source_token = str(source or "admitted_cache").strip().casefold()
    if source_token not in {"admitted_cache", "campaign"}:
        return tool_error(
            tool,
            "source must be admitted_cache or campaign.",
            error_code="invalid_admitted_record_query",
        )
    if source_token == "campaign":
        return _lookup_campaign_process_records(
            tool,
            target_polymer=target_polymer,
            solvent=solvent,
            energy_cases=energy_cases,
            dissolution_temperature_c=dissolution_temperature_c,
            processing_capacity_mt_per_yr=processing_capacity_mt_per_yr,
            campaign_fingerprint=campaign_fingerprint,
            process_config=process_config,
            allow_partial_campaign=allow_partial_campaign,
        )
    try:
        query = _admitted_query(
            target_polymer, solvent,
            energy_cases=energy_cases,
            sensitivity_labels=sensitivity_labels,
            sensitivity_axes=sensitivity_axes,
            sensitivity_level_selector=sensitivity_level_selector,
            record_form=record_form,
            dissolution_temperature_c=dissolution_temperature_c,
            processing_capacity_mt_per_yr=processing_capacity_mt_per_yr,
            requested_metrics=requested_metrics,
        )
        return _admitted_records_answer(tool, query, _select_admitted_records(query))
    except _ScenarioInputError as error:
        return _refusal(tool, error)


_EVALUATE_PROCESS_MODES = ("lookup", "evaluate", "sensitivity", "route")
_SCREEN_TO_ECONOMICS_ORDERS = (
    "independent",
    "thermo_then_economics",
    "safety_then_economics",
)
ScreenToEconomicsOrder = Literal[*_SCREEN_TO_ECONOMICS_ORDERS]
_EVALUATE_PROCESS_MODE_SCALARS = frozenset({
    "parameter",
    "values",
    "analysis_mode",
    "metric",
    "engine_mode",
    "handle",
    "row_id",
    "timeout_seconds",
})
_LOOKUP_MODE_SELECTORS = (
    "sensitivity_labels",
    "sensitivity_axes",
    "sensitivity_level_selector",
)
_INAPPLICABLE_ON_EVALUATE = {
    **{name: "lookup" for name in _LOOKUP_MODE_SELECTORS},
    "energy_cases": "lookup",
    "record_form": "lookup",
    "requested_metrics": "lookup",
    "parameter": "sensitivity",
    "values": "sensitivity",
    "analysis_mode": "sensitivity",
    "metric": "sensitivity",
}
_EVALUATE_MODE_FORWARD = frozenset({
    "engine_mode",
    "handle",
    "row_id",
    "timeout_seconds",
})
_ROUTE_MODE_FORWARD = frozenset({
    "feed_mass_fractions",
    "processing_capacity_mt_per_yr",
    "product_capacity_mt_per_yr",
    "comparison_capacities_mt_per_yr",
    "energy_case",
    "precipitation_temperature_c",
    "product_quality_intent",
    "engine_mode",
    "timeout_seconds",
    "allow_screening_estimate",
    "requested_metrics",
    "requested_product_count",
    "product_selection_basis",
    "feed_polymers",
    "compare_route_variants",
    "handle",
    "row_id",
})
_LOOKUP_FILTER_FIELDS = frozenset({
    "target_polymer",
    "solvent",
    "energy_cases",
    "sensitivity_labels",
    "sensitivity_axes",
    "sensitivity_level_selector",
    "record_form",
    "dissolution_temperature_c",
    "processing_capacity_mt_per_yr",
    "requested_metrics",
    "source",
    "campaign_fingerprint",
    "process_config",
    "allow_partial_campaign",
})


def _screen_to_economics_order_token(value: Any) -> str:
    """Closed composition choice. Omitted is independent. Do not invent a router."""
    if value in (None, ""):
        return "independent"
    if isinstance(value, str):
        token = value.strip().casefold()
        if not token:
            return "independent"
        if token in _SCREEN_TO_ECONOMICS_ORDERS:
            return token
    raise _ScenarioInputError(
        "screen_to_economics_order must be independent, "
        "thermo_then_economics, or safety_then_economics.",
        error_code="invalid_admitted_record_query",
        field="screen_to_economics_order",
        supplied=value,
        legal_orders=list(_SCREEN_TO_ECONOMICS_ORDERS),
    )


# The interactive CLI sets this around a call whose plant a person confirmed on the process sheet. --once, the web
# app and any other caller run the model's own plant values, and the result says they were not confirmed.
PROCESS_CONFIRMATION: ContextVar[str] = ContextVar("dissolve_process_confirmation", default="not_confirmed")


def _evaluate_process_envelope(
    raw: str,
    *,
    screen_to_economics_order: str,
    plant_run: bool = False,
    basis: Optional[Mapping[str, Any]] = None,
) -> str:
    """An engine's answer as evaluate_process gives it. basis: what _evaluate_basis needs to name the plant fields."""
    envelope = json.loads(raw)
    data = envelope["data"]
    if basis is not None:
        data.update(_evaluate_basis(data, **basis))
    data["tool_name"] = "evaluate_process"
    data["screen_to_economics_order"] = screen_to_economics_order
    if plant_run:
        data["process_confirmation"] = PROCESS_CONFIRMATION.get()
    if data.get("success") is True and data.get("stage_results") and not data.get("comparison_rows"):
        data["comparison_rows"] = data["stage_results"]  # a route's stages, so that dispatch can issue a handle
    return indented_json(envelope)


def _refuse_unknown_arguments(mode: str, kwargs: Mapping[str, Any]) -> None:
    allowed = _EVALUATE_PROCESS_MODE_SCALARS | (_ROUTE_MODE_FORWARD if mode == "route" else frozenset())
    extra = sorted(str(name) for name in kwargs if name not in allowed)
    lookup_only = [name for name in _INAPPLICABLE_ON_EVALUATE if name in extra]
    if lookup_only:  # every mode takes the sensitivity arguments this far
        raise _ScenarioInputError(
            "These arguments are not applicable in this mode.",
            error_code="not_applicable_in_mode",
            inapplicable_fields=lookup_only,
            applicable_mode_by_field={name: "lookup" for name in lookup_only},
            **({"mode": mode} if mode in _EVALUATE_PROCESS_MODES else {}),
            applicable_mode="lookup",
        )
    if extra:
        raise _ScenarioInputError("unknown extra argument", error_code="unknown_process_field", extra_keys=extra)


def _check_evaluate_process_mode(mode: str, order: str) -> None:
    if not mode:
        raise _ScenarioInputError(
            "mode is required: lookup, evaluate, sensitivity, or route.",
            error_code="missing_mode",
            legal_modes=list(_EVALUATE_PROCESS_MODES),
            screen_to_economics_order=order,
        )
    if mode not in _EVALUATE_PROCESS_MODES:
        raise _ScenarioInputError(
            "mode must be lookup, evaluate, sensitivity, or route.",
            error_code="invalid_admitted_record_query",
            mode=mode,
            legal_modes=list(_EVALUATE_PROCESS_MODES),
            screen_to_economics_order=order,
        )
    if mode == "lookup" and stored_results_off():
        raise _ScenarioInputError(
            "Stored TEA results are off on this deployment: every TEA number comes from a live run. Evaluate "
            "the plant (mode evaluate, with confirm_live_tea) instead of looking up stored records.",
            error_code="stored_results_off",
            screen_to_economics_order=order,
        )


def _refuse_extra_arguments(mode: str, kwargs: Mapping[str, Any], home_modes: Mapping[str, str]) -> None:
    """Refuse what an engine's own arguments did not take: what another mode reads, else what no mode knows."""
    elsewhere = {name: home_modes[name] for name in home_modes if name in kwargs}
    if elsewhere:
        modes = list(dict.fromkeys(elsewhere.values()))
        raise _ScenarioInputError(
            f"These arguments are not applicable in {mode} mode.",
            error_code="not_applicable_in_mode",
            mode=mode,
            inapplicable_fields=list(elsewhere),
            applicable_mode_by_field=elsewhere,
            **({"applicable_mode": modes[0]} if len(modes) == 1 else {}),
        )
    if kwargs:
        raise _ScenarioInputError(
            "unknown extra argument", error_code="unknown_process_field",
            extra_keys=sorted(str(name) for name in kwargs),
        )


def _refuse_inapplicable(
    mode: str, fields: Sequence[str], message: str, *, applicable_mode: Optional[str] = None,
) -> None:
    """Refuse the arguments this mode does not read; does nothing when there are none."""
    if fields:
        raise _ScenarioInputError(
            message,
            error_code="not_applicable_in_mode",
            mode=mode,
            inapplicable_fields=list(fields),
            **({"applicable_mode": applicable_mode} if applicable_mode else {}),
        )


def _refuse_objects_of_other_modes(mode: str, lookup_filter: Any, supplied: Mapping[str, Any]) -> None:
    _refuse_inapplicable(
        mode, ["lookup_filter"] if lookup_filter is not None else [],
        "lookup_filter is not applicable in this mode.", applicable_mode="lookup",
    )
    if mode == "evaluate":
        return
    _refuse_inapplicable(
        mode, ["process_configs"] if "process_configs" in supplied else [],
        "process_configs is not applicable in this mode.", applicable_mode="evaluate",
    )
    _refuse_inapplicable(
        mode, [name for name in ("screening_shortlist", "held_process_basis") if name in supplied],
        "These arguments are not applicable in this mode.", applicable_mode="evaluate",
    )
    if mode == "route":
        _refuse_inapplicable(
            mode, ["process_config"] if "process_config" in supplied else [],
            "process_config is not applicable in this mode.", applicable_mode="evaluate",
        )


def _invalid_request_object(field: str, message: str) -> _ScenarioInputError:
    return _ScenarioInputError(message, error_code="invalid_admitted_record_query", field=field)


def _lookup_request(lookup_filter: Any, supplied: Mapping[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    message = "These arguments are not applicable in lookup mode."
    _refuse_inapplicable("lookup", list(supplied), message, applicable_mode="evaluate")
    _refuse_inapplicable("lookup", sorted(kwargs), message)
    if lookup_filter is None:
        return {}
    if not isinstance(lookup_filter, dict):
        raise _invalid_request_object("lookup_filter", "lookup_filter must be an object.")
    extra = sorted(name for name in lookup_filter if name not in _LOOKUP_FILTER_FIELDS)
    if extra:
        allowed = sorted(_LOOKUP_FILTER_FIELDS)
        raise _ScenarioInputError(
            "unknown lookup_filter field: " + ", ".join(extra)
            + ". lookup_filter accepts: " + ", ".join(allowed)
            + " (a polymer is target_polymer; a sweep is sensitivity_axes, such as [\"solvent_price\"]).",
            error_code="unknown_process_field",
            extra_keys=extra,
            allowed_keys=allowed,
        )
    return dict(lookup_filter)


def _evaluate_request(supplied: dict[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    _refuse_inapplicable(
        "evaluate", sorted(name for name in kwargs if name not in _EVALUATE_MODE_FORWARD),
        "These arguments are not applicable in evaluate mode.",
    )
    one, several = supplied.pop("process_config", None), supplied.pop("process_configs", None)
    if one is not None and not isinstance(one, dict):
        raise _invalid_request_object("process_config", "process_config must be an object.")
    if several is not None and not isinstance(several, list):
        raise _invalid_request_object("process_configs", "process_configs must be a list.")
    if one is not None:
        _refuse_process_config_ingest(one)
    if several is not None:
        _refuse_process_config_items(several)
    if one is not None and several is not None:
        raise _ScenarioInputError(
            "Send process_config (one plant) or process_configs (several), not both: with both, the single "
            "plant would also run as part of the list.",
            error_code="conflicting_process_config_arguments",
        )
    return {"scenarios": [one] if one is not None else several, **supplied, **kwargs}


def _sensitivity_request(supplied: dict[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    request = {**supplied, **kwargs}
    if "process_config" in request:
        plant = request.pop("process_config")
        if not isinstance(plant, dict):
            raise _invalid_request_object("process_config", "process_config must be an object.")
        _refuse_process_config_ingest(plant)
        request["scenario"] = plant
    return request


def _route_request(supplied: dict[str, Any], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    _refuse_inapplicable(
        "route", sorted(name for name in kwargs if name not in _ROUTE_MODE_FORWARD),
        "These arguments are not applicable in route mode.",
    )
    request = {**supplied, **kwargs}
    route, exact = _load_stored_route_from_handle(request.pop("handle", None), request.pop("row_id", None))
    if "feed_mass_fractions" not in request and isinstance(exact.get("feed_mass_fractions"), dict):
        request["feed_mass_fractions"] = dict(exact["feed_mass_fractions"])
    return {**request, "route": route}


@_requires_live_tea
def evaluate_process(
    mode: Optional[str] = None,
    lookup_filter: Optional[dict[str, Any]] = None,
    process_config: Optional[dict[str, Any]] = None,
    process_configs: Optional[list[dict[str, Any]]] = None,
    screening_shortlist: Optional[dict[str, Any]] = None,
    held_process_basis: Optional[dict[str, Any]] = None,
    screen_to_economics_order: Optional[ScreenToEconomicsOrder] = None,
    confirm_live_tea: Optional[bool] = None,
    parameter: Optional[str] = None,
    values: Optional[list[float]] = None,
    **kwargs: Any,
) -> str:
    """Plant economics (TEA/LCA) by mode. lookup: stored records; lookup_filter takes target_polymer, solvent, energy_cases, sensitivity_axes (such as ["solvent_price"]) and record_form, or source="campaign" with campaign_fingerprint for a registered campaign of already-run plants (leave the fingerprint out to list campaigns). evaluate: process_config (one plant) or process_configs (several) with the public fields target_polymer, solvent, target_mass_percent, processing_capacity_mt_per_yr, energy_case, dissolution_temperature_c, precipitation_temperature_c, solvent_price_usd_per_kg, solvent_loss_pct, feedstock_distance_km, dissolution_capacity and labor_cost_usd_per_employee_yr, all required (flowsheet switches and financial coefficients left out take the first-run defaults). sensitivity: process_config plus the top-level parameter (a field such as solvent_price) and optional values. route: costs a route from plan_multistage_separation, given the top-level handle and row_id (the route's rank), with optional top-level processing_capacity_mt_per_yr, energy_case and precipitation_temperature_c. confirm_live_tea=true runs live BioSTEAM when no stored record matches.

    Closed mode: lookup, evaluate, sensitivity, route. lookup uses
    lookup_filter; evaluate uses process_config or process_configs,
    or screening_shortlist plus held_process_basis; sensitivity uses
    process_config plus parameter; route uses handle plus row_id,
    never last_route. Stage mass percent and capacity after the first
    come from the D-18 overlay, or the stage refuses. Identity is
    dissolved_polymer; a mismatch is stage_identity_mismatch.
    Closed screen_to_economics_order: omitted is independent. This wrap
    does not wait on safety and does not invent a router.
    confirm_live_tea applies to evaluate, sensitivity, and route; omit is
    false. A live or auto expansion that would start children refuses
    live_tea_cost_confirmation_required until it is true. engine_mode is
    named on that refusal.
    lookup_admitted_process_records, evaluate_tea_lca_scenarios,
    analyze_tea_sensitivity, and evaluate_stored_route_tea_lca remain
    Python engines; they are not registry names. The remaining TEA
    names still serve.
    Top-level lookup selectors refuse not_applicable_in_mode; they live
    on lookup_filter. Optimization is not a mode. Not a ranking.
    """
    tool = "evaluate_process"
    # parameter and values are in the schema because the model otherwise puts the swept field inside process_config;
    # every mode still reads them from kwargs, so a mode other than sensitivity refuses them.
    for name, value in (("parameter", parameter), ("values", values)):
        if value is not None:
            kwargs[name] = value
    objects = {
        "process_config": process_config,
        "process_configs": process_configs,
        "screening_shortlist": screening_shortlist,
        "held_process_basis": held_process_basis,
        "confirm_live_tea": confirm_live_tea,
    }
    supplied = {name: value for name, value in objects.items() if value is not None}
    token = str(mode or "").strip().casefold()
    try:
        _refuse_unknown_arguments(token, kwargs)
        order = _screen_to_economics_order_token(screen_to_economics_order)
        _check_evaluate_process_mode(token, order)
        if token == "lookup":
            request = _lookup_request(lookup_filter, supplied, kwargs)
        else:
            _refuse_objects_of_other_modes(token, lookup_filter, supplied)
            request = {
                "evaluate": _evaluate_request, "sensitivity": _sensitivity_request, "route": _route_request,
            }[token](supplied, kwargs)
    except _ScenarioInputError as error:
        return _refusal(tool, error)
    if token == "lookup":
        return _evaluate_process_envelope(lookup_admitted_process_records(**request), screen_to_economics_order=order)
    basis = None
    if token == "evaluate":
        callers = [item for item in request["scenarios"] or [] if isinstance(item, dict)]
        silent, origin, by_scenario = _batch_field_origin(callers)
        basis = {
            "field_origin": origin,
            "silently_defaulted": silent,
            "energy_case": _evaluate_energy_case(*callers[:1], held_process_basis),
            "field_origin_by_scenario": by_scenario,
        }
        raw = evaluate_tea_lca_scenarios(**request)
    elif token == "sensitivity":
        raw = analyze_tea_sensitivity(**request)
    else:
        raw = evaluate_stored_route_tea_lca(**request)
    return _evaluate_process_envelope(raw, screen_to_economics_order=order, plant_run=True, basis=basis)


def _live_tea_unless_planner_routes(function: Callable[..., str]) -> Callable[..., str]:
    """rank_landscape: a plan handle's routes rank on their thermodynamic, CHEM21, G-score and density fields, none of
    which needs the TEA engine, so source=planner_routes answers without it (the hosted site runs without TEA).
    Every other source is a TEA answer and keeps the live-TEA requirement."""
    gated = _requires_live_tea(function)

    @functools.wraps(function)
    def guarded(*args: Any, **kwargs: Any) -> str:
        source = kwargs.get("source", args[0] if args else "process_rows")
        if str(source or "").strip().casefold() == "planner_routes":
            return function(*args, **kwargs)
        return gated(*args, **kwargs)
    return guarded


@_live_tea_unless_planner_routes
def rank_landscape(
    source: Literal["process_rows", "planner_routes"] = "process_rows",
    operation: Literal["sort", "pareto_dominance"] = "pareto_dominance",
    campaign_fingerprint: Optional[str] = None,
    target_polymer: str | list[str] | None = None,
    solvent: Optional[str] = None,
    energy_cases: Optional[list[Literal["C1", "C2", "C3"]]] = None,
    process_config: Optional[dict[str, Any]] = None,
    polymer_grouping: Literal[
        "per_target_polymer", "mixed_polymer",
    ] = "per_target_polymer",
    allow_partial_campaign: bool = False,
    handle: Optional[str] = None,
    objective: Optional[str] = None,
    x_metric: Optional[str] = None,
    y_metric: Optional[str] = None,
    screen_to_economics_order: Optional[ScreenToEconomicsOrder] = None,
    **unexpected: Any,
) -> str:
    """Rank already-run process rows (a handle, or a registered campaign by campaign_fingerprint; leave both out to list campaigns), or rerank a plan handle (source=planner_routes; objective max_stage_chem21 = CHEM21 worst of S/H/E, the default CHEM21 rerank; max_stage_chem21_safety = Safety sub-score only). Does not spawn BioSTEAM.

    source=process_rows ranks a tool-1 handle (evaluate batch, admitted
    lookup, or sensitivity) at the configs those rows were run at, or locates a campaign
    through DISSOLVE_CAMPAIGN_REGISTRY and campaign_fingerprint. The usable
    projection returns the landscape AND the frontier. Held-field mismatch
    is not a ranking. This is a ranking of runs that already exist, not an
    optimizer: choosing a wash sequence and downstream technology is
    optimize_waste_pathway.
    Closed screen_to_economics_order: omitted is independent. Ranking
    does not wait on safety and does not invent a router.
    """
    tool = "rank_landscape"
    if unexpected:
        return tool_error(
            tool,
            "unknown extra argument",
            error_code="unknown_process_field",
            extra_keys=sorted(str(key) for key in unexpected),
        )
    try:
        order = _screen_to_economics_order_token(screen_to_economics_order)
    except _ScenarioInputError as error:
        return _refusal(tool, error)
    from . import tea_ranking

    source = str(source or "process_rows").strip().casefold()
    operation = str(operation or "pareto_dominance").strip().casefold()
    polymer_grouping = str(polymer_grouping or "per_target_polymer").strip().casefold()
    try:
        if polymer_grouping not in {"per_target_polymer", "mixed_polymer"}:
            raise _ScenarioInputError(
                "polymer_grouping must be per_target_polymer or mixed_polymer.",
                error_code="invalid_admitted_record_query",
            )
        if source not in {"process_rows", "planner_routes"}:
            raise _ScenarioInputError(
                "source must be process_rows or planner_routes.", error_code="invalid_admitted_record_query",
            )
        if source == "planner_routes":
            answer = _rank_planner_routes(
                operation=operation,
                handle=handle,
                objective=objective,
                x_metric=x_metric,
                y_metric=y_metric,
                process_row_fields={
                    "campaign_fingerprint": campaign_fingerprint,
                    "process_config": process_config,
                    "target_polymer": target_polymer,
                    "solvent": solvent,
                    "energy_cases": energy_cases,
                    "polymer_grouping": polymer_grouping if polymer_grouping != "per_target_polymer" else None,
                    "allow_partial_campaign": allow_partial_campaign or None,
                },
            )
        else:
            sort_metric = _process_rows_sort_metric(operation, objective, x_metric, y_metric)
            answer = _rank_process_rows(
                handle=handle,
                campaign_fingerprint=campaign_fingerprint,
                requested=_campaign_request(process_config, energy_cases),
                sort_metric=sort_metric,
                allow_partial=allow_partial_campaign,
                target_polymer=target_polymer,
                solvent=solvent,
                polymer_grouping=polymer_grouping,
                operation=operation,
            )
    except (_ScenarioInputError, _InputError, tea_ranking.CampaignConsumeError) as error:
        return _refusal(tool, error, screen_to_economics_order=order)
    return tool_success(tool, **answer, screen_to_economics_order=order)


def _no_scenario_evaluated(
    tool: str, engine_mode: str, failures: list[dict[str, Any]], results: list[dict[str, Any]],
) -> str:
    """The answer when every scenario failed: the distinct reasons, and the solvent gap when there was one plant."""
    reasons = list(dict.fromkeys(
        str(row["error"]).strip()[:500] for row in failures if str(row.get("error") or "").strip()
    ))
    summary = "No scenario could be evaluated."
    if reasons:
        summary += " Failure reasons: " + " | ".join(reasons[:3])
    if len(reasons) > 3:
        summary += f" | {len(reasons) - 3} additional distinct reason(s) omitted."
    primary = failures[0] if len(failures) == 1 else {}
    return tool_error(
        tool,
        summary,
        error_code=_all_fail_error_code(failures),
        engine_mode=engine_mode, cache_match_status="miss",
        failures=failures, live_engine=live_engine_status(),
        provenance=_provenance([str(result.get("engine_mode")) for result in results]),
        **{
            key: primary[key]
            for key in (
                "requested_solvent", "canonical_solvent",
                "engine_solvent", "solvent_support_status",
                "solvent_model_gap",
            )
            if primary.get(key) is not None
        },
    )


@_requires_live_tea
def evaluate_tea_lca_scenarios(
    scenarios: Optional[list[dict[str, Any]]] = None,
    engine_mode: str = "auto",
    timeout_seconds: int = 180,
    screening_shortlist: Optional[dict[str, Any]] = None,
    held_process_basis: Optional[dict[str, Any]] = None,
    handle: Optional[str] = None,
    row_id: Optional[str | int] = None,
    confirm_live_tea: Optional[bool] = None,
    **kwargs: Any,
) -> str:
    """Evaluate complete independent scenarios, or fill omitted fields from a handle.

    Each scenario requires the twelve public D-8 process fields unless a
    prior economics handle supplies the omitted ones. screening_shortlist.v1
    plus held_process_basis.v1 expands to one complete process_config per
    item (three from_screen, nine supplied). The same shortlist may inherit
    the nine from an economics handle when held_process_basis is omitted.
    temperature_c maps to dissolution_temperature_c only on that handoff.
    confirm_live_tea applies to screening_shortlist and to a scenarios
    list; omit is false. engine_mode=live, or auto with a cache miss,
    refuses live_tea_cost_confirmation_required until confirm_live_tea
    is true. Unknown extra keys refuse unknown_process_field. Wrong-mode scalars
    (lookup selectors, energy_cases, record_form, requested_metrics,
    parameter / values / analysis_mode / metric) refuse
    not_applicable_in_mode. Omitted
    switches and coefficients keep the production plant. This is not a
    third public TEA name and does not fill the nine from a cache pair or
    a screening payload.
    """
    tool = "evaluate_tea_lca_scenarios"
    try:
        _refuse_extra_arguments("evaluate", kwargs, _INAPPLICABLE_ON_EVALUATE)
        scenarios, field_origin, field_origins = _compose_evaluate_scenarios(
            scenarios, screening_shortlist, held_process_basis, handle, row_id,
        )
    except _ScenarioInputError as error:
        return _refusal(tool, error)
    if len(scenarios) > 20:
        return tool_error(
            tool, "At most 20 scenarios may run per call",
            error_code="too_many_scenarios",
        )
    try:
        timeout = max(1, min(int(timeout_seconds), 600))
        configs = [
            _scenario_config(item, require_complete_twelve=True)
            for item in scenarios
        ]
        _refuse_unconfirmed_live_tea(configs, engine_mode, confirm_live_tea)
    except (TypeError, ValueError) as error:
        return _refusal(tool, error, "invalid_scenario")
    results = [_coerce_nonfinite_served_gwp(_run(config, engine_mode, timeout)) for config in configs]
    labels = [str(item.get("label") or f"scenario-{index}") for index, item in enumerate(scenarios, 1)]
    rows = [_comparison_row(label, result) for label, result in zip(labels, results)]
    if field_origins is not None:
        for row, origin in zip(rows, field_origins):
            row["field_origin"] = dict(origin)
    elif field_origin is not None:
        for row in rows:
            row["field_origin"] = dict(field_origin)
    successes = [row for row in rows if _evaluate_row_usable(row)]
    failures = [row for row in rows if not _evaluate_row_usable(row)]
    if not successes:
        return _no_scenario_evaluated(tool, engine_mode, failures, results)
    by_msp = sorted(successes, key=lambda row: float(row["msp_usd_per_kg"]))
    by_gwp = sorted(successes, key=lambda row: float(row["gwp_kg_co2e_per_kg"]))
    modes = [str(row["engine_mode"]) for row in successes]
    process_details = [
        detail for label, result in zip(labels, results)
        if (detail := _process_details(label, result)) is not None
    ]
    return tool_success(
        tool, analysis_type="tea_lca_scenario_comparison",
        engine_mode=modes[0] if len(set(modes)) == 1 else "mixed",
        cache_match_status="exact" if set(modes) == {"cache"} else "mixed_or_live",
        scenarios_requested=len(scenarios), completed=len(successes), failed=len(failures),
        comparison_rows=rows, lowest_msp_scenario=by_msp[0]["label"],
        lowest_gwp_scenario=by_gwp[0]["label"],
        lowest_msp_tied_scenarios=_tied_lowest(by_msp, "msp_usd_per_kg"),
        lowest_gwp_tied_scenarios=_tied_lowest(by_gwp, "gwp_kg_co2e_per_kg"),
        energy_cases=_ENERGY_CASES,
        metric_units=_comparison_metric_units(rows),
        process_details=process_details,
        process_data_gaps=(
            ["Cached corpus does not contain unit-level equipment sizes or full stream mass balances."]
            if set(modes) == {"cache"} else []
        ) + _lca_coverage_gaps(results),
        provenance=_provenance(modes),
        warnings=[
            "Cached results are exact prior subprocess simulations, never interpolated process economics.",
            "Cached energy intensities correct the legacy worker's annual-total/hourly-flow normalization error using 8,409.6 operating hours per year.",
            "MSP and GWP are per kilogram of modeled recovered product; TCI and AOC are scenario-level estimates.",
            "Process simulation does not establish polymer recovery, purity, kinetics, or integrated plant performance.",
        ],
    )


def _run_stage(
    stage: _RouteStage, plant: _RoutePlant, engine_mode: str, timeout_seconds: int, allow_screening_estimate: bool,
) -> dict[str, Any]:
    if stage.config is None:
        return _unpriced_stage_result(stage, plant)
    result = _coerce_nonfinite_served_gwp(_run(stage.config, engine_mode, max(1, min(int(timeout_seconds), 600))))
    if (
        result.get("success") is not True
        and allow_screening_estimate
        and not stored_results_off()
        and result.get("error_type") not in {
            "invalid_engine_mode", "no_finite_gwp", *_NONFINITE_SERVED_TEA_ERROR_TYPES,
        }
    ):
        return _screening_estimate(stage.config, result)
    return result


def _cost_route(
    plant: _RoutePlant,
    *,
    engine_mode: str,
    timeout_seconds: int,
    allow_screening_estimate: bool,
    confirm_live_tea: Optional[bool] = None,
) -> dict[str, Any]:
    stages = _route_stages(plant)
    _refuse_unconfirmed_live_tea(
        [stage.config for stage in stages if stage.config is not None], engine_mode, confirm_live_tea,
    )
    results: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for stage in stages:
        result = _run_stage(stage, plant, engine_mode, timeout_seconds, allow_screening_estimate)
        results.append(result)
        row = {
            **_comparison_row(f"stage-{stage.index}-{stage.polymer}", result),
            "stage": stage.index,
            "original_feed_mass_fraction": stage.feed_fraction,
            "entering_feed_mass_fraction": stage.entering_fraction,
        }
        rows.append(row)
        if not result.get("success"):
            raise _stage_failure(stage, plant, rows)
        executed = _executed_stage_polymer(result)
        if _key(executed) != _key(stage.polymer):
            raise _ScenarioInputError(
                "Executed stage identity does not match dissolved_polymer.",
                error_code="stage_identity_mismatch",
                stage=stage.index,
                dissolved_polymer=stage.polymer,
                executed_target_polymer=executed,
                route_source="typed_session_state",
                route_signature=route_evidence_signature(plant.route),
                consumed_route=plant.route,
                failed_stage=row,
                completed_stage_results=rows[:-1],
            )
        row["modeled_stage_product_mt_per_yr"] = round(plant.capacity * stage.feed_fraction, 10)
        row["modeled_stage_gwp_t_co2e_per_yr"] = (
            row["modeled_stage_product_mt_per_yr"] * float(row["gwp_kg_co2e_per_kg"])
        )
    return _costed_route(plant, rows, results)


def _cost_route_at_scale(
    route: dict[str, Any], feed_mass_fractions: Any, fields: Mapping[str, Any], capacity: float, **run: Any,
) -> dict[str, Any]:
    """One capacity of a scale comparison. A stage that is not stored refuses for want of confirmation here, because
    a confirmation of the comparison is not passed on."""
    try:
        plant = _route_plant(
            route, feed_mass_fractions, {**fields, "processing_capacity_mt_per_yr": capacity}, {}, [],
        )
        return _cost_route(plant, **run)
    except (_InputError, _ScenarioInputError) as error:
        cause = parse_tool_result(_refusal("evaluate_stored_route_tea_lca", error))["data"]
    raise _ScenarioInputError(
        f"Stored-route scale evaluation failed at {capacity:g} mt/yr.",
        error_code="route_scale_failed",
        failed_capacity_mt_per_yr=capacity,
        cause={
            key: cause[key] for key in ("error", "error_code", "failed_stage", "live_engine")
            if cause.get(key) is not None
        },
    )


@_requires_live_tea
def evaluate_stored_route_tea_lca(
    route: dict[str, Any],
    feed_mass_fractions: Optional[dict[str, float]] = None,
    processing_capacity_mt_per_yr: Optional[float] = None,
    product_capacity_mt_per_yr: Optional[float] = None,
    comparison_capacities_mt_per_yr: Optional[list[float]] = None,
    energy_case: Optional[str] = None,
    precipitation_temperature_c: Optional[float] = None,
    product_quality_intent: Optional[str] = None,
    engine_mode: str = "auto",
    timeout_seconds: int = 180,
    allow_screening_estimate: bool = False,
    requested_metrics: Optional[list[str]] = None,
    requested_product_count: Optional[int] = None,
    product_selection_basis: Optional[str] = None,
    feed_polymers: Optional[list[str]] = None,
    compare_route_variants: bool = False,
    confirm_live_tea: Optional[bool] = None,
) -> str:
    """Evaluate every dissolution stage of the stored route that evaluate_process(mode="route") read from a handle.

    A feed_polymers list that names other polymers than the route returns a process-basis gap. One or more
    `comparison_capacities_mt_per_yr` compare the same route across scales; the first processing capacity is the
    baseline. A request to choose products by value returns a typed portfolio-basis gap: the model never makes that
    choice. confirm_live_tea applies here as on evaluate; omit is false. engine_mode=live, or auto with a cache miss,
    refuses live_tea_cost_confirmation_required until confirm_live_tea is true.
    """
    tool = "evaluate_stored_route_tea_lca"
    given = {"processing_capacity": processing_capacity_mt_per_yr, "product_capacity": product_capacity_mt_per_yr}
    selection_basis = str(product_selection_basis or "").strip().casefold()
    try:
        metrics = _requested_route_metrics(requested_metrics)
        if compare_route_variants:
            # No tool stores an original/substituted route pair, so there is never a basis to compare.
            raise _ScenarioInputError(
                "No stored original/substituted route pair is available for comparison.",
                error_code="missing_route_variant_basis",
                analysis_type="route_variant_tea_basis_gap",
                can_estimate_msp=False, can_estimate_gwp=False,
            )
        other_feed = bool(feed_polymers) and not _names_the_route_polymers(feed_polymers, route)
        if not other_feed and not route.get("complete"):
            raise _ScenarioInputError(
                "The stored separation route is incomplete and cannot define every TEA stage.",
                error_code="incomplete_stored_route", consumed_route=route,
            )
        if processing_capacity_mt_per_yr is not None and product_capacity_mt_per_yr is not None:
            raise _ScenarioInputError(
                "Supply either total-feed capacity or recovered-product capacity, not both.",
                error_code="conflicting_capacity_basis",
            )
        if other_feed:
            raise _feed_basis_gap(
                feed_mass_fractions, feed_polymers, **given,
                comparison_capacities=comparison_capacities_mt_per_yr, energy_case=energy_case, metrics=metrics,
            )
        if requested_product_count is not None or selection_basis:
            raise _product_portfolio_gap(route, requested_product_count, selection_basis, **given, metrics=metrics)
        if product_capacity_mt_per_yr is not None:
            raise _product_capacity_gap(route, product_capacity_mt_per_yr, product_quality_intent)
        # An omitted plant field takes the first-run sheet's default, as evaluate does, and is reported as a
        # default, never as a value the caller chose.
        fields = {
            "processing_capacity_mt_per_yr": processing_capacity_mt_per_yr,
            "energy_case": energy_case,
            "precipitation_temperature_c": precipitation_temperature_c,
        }
        sheet_defaults = first_run_sheet_defaults(energy_case=_energy_case_token(energy_case or "C1"))
        defaulted = {name: sheet_defaults[name] for name, value in fields.items() if value is None}
        fields = {**fields, **defaulted, "energy_case": _energy_case_token(energy_case or "C1")}
        run = {
            "engine_mode": engine_mode,
            "timeout_seconds": timeout_seconds,
            "allow_screening_estimate": allow_screening_estimate,
        }
        if comparison_capacities_mt_per_yr is not None:
            capacities = _route_scale_capacities(
                comparison_capacities_mt_per_yr, fields["processing_capacity_mt_per_yr"],
            )
            answer = _compared_route_scales(capacities, [
                _cost_route_at_scale(route, feed_mass_fractions, fields, capacity, **run) for capacity in capacities
            ], metrics)
        else:
            plant = _route_plant(route, feed_mass_fractions, fields, defaulted, metrics)
            answer = _cost_route(plant, **run, confirm_live_tea=confirm_live_tea)
    except (_InputError, _ScenarioInputError) as error:
        return _refusal(tool, error)
    return tool_success(tool, **answer)


_INAPPLICABLE_ON_SENSITIVITY = {
    "screening_shortlist": "evaluate",
    "held_process_basis": "evaluate",
}


@_requires_live_tea
def analyze_tea_sensitivity(
    scenario: Optional[dict[str, Any]] = None,
    parameter: str = "",
    values: Optional[list[float]] = None,
    metric: str = "msp_usd_per_kg",
    analysis_mode: str = "sweep",
    engine_mode: str = "auto",
    timeout_seconds: int = 180,
    handle: Optional[str] = None,
    row_id: Optional[str | int] = None,
    confirm_live_tea: Optional[bool] = None,
    **kwargs: Any,
) -> str:
    """Run a deterministic parameter sweep/tornado slice or sampled uncertainty summary.

    The baseline requires the same complete twelve public D-8 fields as
    evaluate unless a prior economics handle supplies the omitted ones.
    With values omitted, exact cached one-at-a-time variants are discovered
    around that baseline. Supported parameter names are every numeric
    scenario field the worker consumes, including dissolution_capacity
    and labor_cost. `uncertainty` describes only the supplied/discovered
    scenario sample; it is not a probabilistic Monte Carlo claim. This is
    not a cache-pair fill and not a screening payload. screening_shortlist
    and held_process_basis refuse not_applicable_in_mode; they expand only
    on evaluate. confirm_live_tea applies here as on evaluate; omit is
    false. engine_mode=live, or auto with a cache miss, refuses
    live_tea_cost_confirmation_required until confirm_live_tea is true.
    Unknown leftover extras refuse unknown_process_field.
    """
    tool = "analyze_tea_sensitivity"
    try:
        _refuse_extra_arguments("sensitivity", kwargs, _INAPPLICABLE_ON_SENSITIVITY)
    except _ScenarioInputError as error:
        return _refusal(tool, error)
    field = _SCENARIO_ALIASES.get(
        str(parameter or "").strip(), str(parameter or "").strip(),
    )
    mode = str(analysis_mode or "sweep").casefold()
    if field not in _NUMERIC_FIELDS:
        names = sorted(_NUMERIC_FIELDS)
        return tool_error(
            tool,
            (
                "Name the field to sweep in the parameter argument, not inside process_config"
                if not field else f"Unsupported sensitivity parameter {field!r}"
            ) + "; parameter is one of: " + ", ".join(names) + ".",
            error_code="unsupported_parameter",
            supported_parameters=names,
        )
    if metric not in _METRICS:
        return tool_error(tool, "Unsupported sensitivity metric.", error_code="unsupported_metric", supported_metrics=sorted(_METRICS))
    if mode not in {"sweep", "tornado", "uncertainty"}:
        return tool_error(tool, "analysis_mode must be sweep, tornado, or uncertainty", error_code="invalid_analysis_mode")
    field_origin = None
    try:
        scenario, field_origin = _compose_sensitivity_scenario(
            scenario, handle, row_id,
        )
        baseline = _scenario_config(scenario, require_complete_twelve=True)
        requested_values = [] if values is None else [_finite(value, field) for value in values]
    except ValueError as error:
        return _refusal(tool, error, "invalid_sensitivity_basis")
    if not requested_values:
        baseline_key = _key_without(baseline, field)
        requested_values = sorted({
            float(record["config"][field]) for record in _records()
            if _key_without(record["config"], field) == baseline_key
        })
    requested_values = list(dict.fromkeys([float(baseline[field]), *requested_values]))
    if len(requested_values) < 2:
        return tool_error(tool, "At least two exact sensitivity values are required.", error_code="insufficient_sensitivity_values")
    if len(requested_values) > 20:
        return tool_error(tool, "At most 20 sensitivity values may run per call.", error_code="too_many_sensitivity_values")
    sweep_configs = [
        {**baseline, field: value} for value in requested_values
    ]
    try:
        _refuse_unconfirmed_live_tea(sweep_configs, engine_mode, confirm_live_tea)
    except _ScenarioInputError as error:
        return _refusal(tool, error)
    timeout = max(1, min(int(timeout_seconds), 600))
    results = [_run(config, engine_mode, timeout) for config in sweep_configs]
    rows = [
        _sensitivity_row(field, metric, config, result, field_origin)
        for config, result in zip(sweep_configs, results)
    ]
    successes = [row for row in rows if row["success"] and row["metric_value"] is not None]
    if len(successes) < 2:
        return tool_error(tool, "Fewer than two sensitivity scenarios completed.", error_code="insufficient_sensitivity_results", sensitivity_rows=rows, live_engine=live_engine_status())
    values_out = [float(row["metric_value"]) for row in successes]
    baseline_row = min(successes, key=lambda row: abs(float(row["value"]) - float(baseline[field])))
    modes = [str(row["engine_mode"]) for row in successes]
    return tool_success(
        tool, analysis_type=f"tea_{mode}", engine_mode=modes[0] if len(set(modes)) == 1 else "mixed",
        polymer=baseline["target_plastic"], solvent=baseline["solvent"],
        energy_case=baseline["energy_case"],
        processing_capacity_mt_per_yr=baseline["processing_capacity"],
        temperature_c=baseline["dissolution_temperature_c"],
        parameter=field, metric=metric, metric_unit=_METRICS[metric][2],
        baseline_parameter_value=baseline[field], baseline_metric_value=baseline_row["metric_value"],
        sensitivity_rows=rows,
        **({"field_origin": dict(field_origin)} if field_origin is not None else {}),
        minimum_metric_value=min(values_out), maximum_metric_value=max(values_out),
        metric_span=max(values_out) - min(values_out),
        sample_median_metric_value=statistics.median(values_out),
        sample_count=len(successes),
        process_data_gaps=_lca_coverage_gaps(results),
        provenance=_provenance(modes),
        warnings=[
            "This is a one-parameter scenario analysis; it does not establish causal sensitivity outside the evaluated values.",
            "An uncertainty-mode summary describes the finite scenario sample, not a fitted probability distribution or Monte Carlo confidence interval."
            if mode == "uncertainty" else
            "Cached sensitivity points are exact prior simulations and are not interpolated between evaluated values.",
        ],
    )
