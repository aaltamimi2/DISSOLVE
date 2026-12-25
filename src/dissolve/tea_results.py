"""Result rows of costed plants: the columns, the units, and the results that carry no usable number."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence

from .tea_records import _METRICS
from .tea_schema import (
    _DESIGN_POINT_PUBLIC_FIELDS, _ORIGINAL_THERMO_RANK_KEY, _plant_columns, _project_coefficients,
    _project_flowsheet_switches,
)


_LCA_COMPARISON_METRIC_UNITS = {
    "htc_ctuh_per_kg": "CTUh/kg product",
    "htnc_ctuh_per_kg": "CTUh/kg product",
    "etox_ctue_per_kg": "CTUe/kg product",
}


def _tied_lowest(ordered: Sequence[dict[str, Any]], field: str) -> list[str] | None:
    """Every label sharing the lowest value when two or more do, else None: a stable sort alone would name the first."""
    low = float(ordered[0][field])
    tied = [str(row["label"]) for row in ordered if math.isclose(float(row[field]), low, rel_tol=1e-9, abs_tol=1e-12)]
    return tied if len(tied) > 1 else None


def _sensitivity_row_process_fields(
    config: dict[str, Any],
    source: Any = None,
) -> dict[str, Any]:
    """Executed twelve, comparison axes, and standing on a sensitivity row.

    Rank reads these as process_rows at the recorded bases. Tornado stays
    a tool-1 operation; this is not a rank_landscape payload.
    """
    public = {
        public_name: config.get(internal)
        for internal, public_name in _DESIGN_POINT_PUBLIC_FIELDS
    }
    public["polymer"] = public.get("target_polymer")
    public.update(_project_flowsheet_switches(config))
    public.update(_project_coefficients(config))
    public["safety_standing"] = _comparison_safety_standing(source)
    if not isinstance(source, dict):
        return public
    tea_block = source.get("tea") or {}
    lca_block = source.get("lca") or {}
    public["msp_usd_per_kg"] = tea_block.get("msp_usd_per_kg")
    public["gwp_kg_co2e_per_kg"] = lca_block.get("gwp_kg_co2e_per_kg")
    if source.get("lca_coverage"):
        public["lca_coverage"] = source["lca_coverage"]
    if source.get("process_parameter_status"):
        public["process_parameter_status"] = source["process_parameter_status"]
    if "can_cite_as_validated_process" in source:
        public["can_cite_as_validated_process"] = source[
            "can_cite_as_validated_process"
        ]
    return public


_SAFETY_STANDING_STATUSES = frozenset({
    "evaluated", "not_requested", "unavailable",
})


def _comparison_safety_standing(source: Any = None) -> dict[str, Any]:
    """Producer default: no safety call was made. Pass on a legal bound object."""
    if isinstance(source, dict):
        bound = source.get("safety_standing")
        if isinstance(bound, dict):
            status = str(bound.get("status") or "").strip()
            if status in _SAFETY_STANDING_STATUSES:
                return bound
    return {"status": "not_requested"}


def _executed_stage_polymer(result: dict[str, Any]) -> str:
    """Identity the stage actually costed. D-19 compares this to dissolved_polymer."""
    config = result.get("config") if isinstance(result.get("config"), dict) else {}
    for key in ("target_plastic", "target_polymer"):
        value = result.get(key)
        if value:
            return str(value).strip()
    for key in ("target_plastic", "target_polymer"):
        value = config.get(key)
        if value:
            return str(value).strip()
    return ""


_SERVED_TEA_METRIC_KEYS = ("msp_usd_per_kg", "tci_usd", "aoc_usd_per_yr")
_NONFINITE_SERVED_TEA_ERROR_TYPES = frozenset({
    "no_finite_msp", "tea_cashflow_undefined", "no_finite_capital_or_operating_cost",
})
_PROMOTED_ALL_FAIL_ERROR_TYPES = frozenset({
    "priced_solvent_unmodellable",
    "no_finite_msp",
    "tea_cashflow_undefined",
    "no_finite_capital_or_operating_cost",
    "no_finite_gwp",
})


def _nonfinite_served_tea_type(missing: Sequence[str], cashflow_named: bool) -> str:
    """The cash flow failed (the engine said so), else the selling price is missing, else capital or operating cost.
    The worker's _nonfinite_served_tea_refusal applies the same rule."""
    if cashflow_named:
        return "tea_cashflow_undefined"
    if "msp_usd_per_kg" in missing:
        return "no_finite_msp"
    return "no_finite_capital_or_operating_cost"


def _finite_served_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _coerce_nonfinite_served_tea(result: dict[str, Any]) -> dict[str, Any]:
    """Refuse success when a served TEA metric is not finite.

    Bound to the metric, not to an input such as 100 wt%. Idempotent on
    already-failed results. Parent-side counterpart of the worker refusal.
    """
    if not isinstance(result, dict) or result.get("success") is not True:
        return result
    tea = result.get("tea") if isinstance(result.get("tea"), dict) else {}
    missing = [
        key for key in _SERVED_TEA_METRIC_KEYS
        if not _finite_served_number(tea.get(key))
    ]
    if not missing:
        return result
    out = dict(result)
    out["success"] = False
    cashflow = "cashflow" in str(out.get("error") or "").casefold()
    out["error_type"] = _nonfinite_served_tea_type(missing, cashflow)
    out["error"] = (
        str(out.get("error") or "").strip()
        or (
            "TEA did not produce a finite served metric ("
            + ", ".join(missing)
            + ")."
        )
    )
    out["nonfinite_served_metrics"] = missing
    return out


def _coerce_nonfinite_served_gwp(result: dict[str, Any]) -> dict[str, Any]:
    """Type a success-with-null GWP so evaluate all-fail is not an untyped drop.

    Not a D-23 TEA type. Idempotent on already-failed results. Evaluate-batch
    only: sensitivity of an MSP axis must not die because GWP is missing.
    """
    if not isinstance(result, dict) or result.get("success") is not True:
        return result
    lca = result.get("lca") if isinstance(result.get("lca"), dict) else {}
    if _finite_served_number(lca.get("gwp_kg_co2e_per_kg")):
        return result
    out = dict(result)
    out["success"] = False
    out["error_type"] = "no_finite_gwp"
    out["error"] = (
        str(out.get("error") or "").strip()
        or "LCA did not produce a finite served GWP."
    )
    out["nonfinite_served_metrics"] = ["gwp_kg_co2e_per_kg"]
    return out


def _all_fail_error_code(failures: Sequence[dict[str, Any]]) -> str:
    """Promote a homogeneous classified all-fail onto the envelope error_code.

    Mixed or untyped failures stay ``no_simulation_result``. Same rule the
    two older classified types already used; D-23 types and typed null GWP
    join that set.
    """
    classified = {str(row.get("error_type") or "") for row in failures}
    if len(classified) == 1:
        token = next(iter(classified))
        if token in _PROMOTED_ALL_FAIL_ERROR_TYPES:
            return token
    return "no_simulation_result"


def _evaluate_row_usable(row: dict[str, Any]) -> bool:
    """Batch-evaluate counterpart of sensitivity's metric_value is not None.

    A success flag with a null MSP is not a completed scenario. GWP is
    required too so the comparison sort never calls float on None.
    """
    return bool(
        row.get("success")
        and _finite_served_number(row.get("msp_usd_per_kg"))
        and _finite_served_number(row.get("gwp_kg_co2e_per_kg"))
    )


def _comparison_row(label: str, result: dict[str, Any]) -> dict[str, Any]:
    tea, lca, operations = result.get("tea") or {}, result.get("lca") or {}, result.get("operations") or {}
    config = result.get("config") or {}
    return {
        "label": label, "success": bool(result.get("success")),
        **_plant_columns(config, result),
        **_project_flowsheet_switches(config),
        **_project_coefficients(config),
        "msp_usd_per_kg": tea.get("msp_usd_per_kg"),
        "tci_usd": tea.get("tci_usd"), "aoc_usd_per_yr": tea.get("aoc_usd_per_yr"),
        "gwp_kg_co2e_per_kg": lca.get("gwp_kg_co2e_per_kg"),
        **{
            field: lca[field]
            for field in _LCA_COMPARISON_METRIC_UNITS
            if lca.get(field) is not None
        },
        "water_consumed_m3_per_yr": operations.get("water_consumed_m3_yr"),
        "water_circulated_m3_per_yr": operations.get("water_circulated_m3_yr"),
        "electricity_mj_per_kg": operations.get("electricity_consumed_mj_per_kg"),
        "heating_mj_per_kg": operations.get("heating_duty_mj_per_kg"),
        "cooling_mj_per_kg": operations.get("cooling_duty_mj_per_kg"),
        "total_energy_mj_per_kg": operations.get("total_energy_mj_per_kg"),
        "waste_generated_kg_per_yr": operations.get("waste_generated_kg_yr"),
        "solvent_makeup_kg_per_yr": operations.get("solvent_makeup_kg_yr"),
        "waste_diverted_kg_per_yr": operations.get("waste_diverted_kg_yr"),
        "unit_operations": operations.get("unit_operations"),
        "energy_normalization_status": (result.get("energy_normalization") or {}).get("status"),
        "equipment_count": len((result.get("process_details") or {}).get("equipment") or []),
        "stream_count": len((result.get("process_details") or {}).get("stream_mass_balance") or []),
        "engine_mode": result.get("engine_mode"),
        "cache_record_label": result.get("cache_record_label"),
        "estimate_basis": result.get("estimate_basis"),
        **{
            key: result[key]
            for key in ("process_parameter_status", "process_parameter_status_definitions", "live_parameter_standing")
            if result.get(key)
        },
        **(
            {
                "can_cite_as_validated_process": result[
                    "can_cite_as_validated_process"
                ]
            }
            if "can_cite_as_validated_process" in result else {}
        ),
        **({"lca_coverage": result["lca_coverage"]} if result.get("lca_coverage") else {}),
        "safety_standing": _comparison_safety_standing(result),
        **({"live_provenance": result["live_provenance"]} if result.get("live_provenance") else {}),
        **(
            {
                "original_thermo_rank": config[_ORIGINAL_THERMO_RANK_KEY]
            }
            if _ORIGINAL_THERMO_RANK_KEY in config else {}
        ),
        **(
            {
                key: result[key]
                for key in (
                    "error", "error_type", "requested_solvent",
                    "canonical_solvent", "engine_solvent",
                    "solvent_support_status", "solvent_model_gap",
                    "flowsheet_switch_deltas",
                    "nonfinite_served_metrics", "underlying_errors",
                )
                if result.get(key) is not None
            }
            if not result.get("success") else {}
        ),
    }


def _comparison_metric_units(
    rows: Sequence[dict[str, Any]],
) -> dict[str, str]:
    """Return units only for metrics projected by at least one result row."""
    units = {key: unit for key, (_, _, unit) in _METRICS.items()}
    units.update({
        field: unit
        for field, unit in _LCA_COMPARISON_METRIC_UNITS.items()
        if any(row.get(field) is not None for row in rows)
    })
    return units


def _lca_coverage_gaps(
    results: Sequence[dict[str, Any]],
) -> list[str]:
    """Disclose partial LCA characterization, for live results and the stored copies of them."""
    partial = [
        result for result in results
        if (result.get("lca_coverage") or {}).get("lca_metrics_status")
        == "partial"
        and result.get("success") is not False
    ]
    if not partial:
        return []
    contributor_names = sorted({
        str(item.get("name"))
        for result in partial
        for item in (
            (result.get("lca_coverage") or {}).get(
                "uncharacterized_active_contributors"
            ) or []
        )
        if item.get("name")
    })
    contributor_clause = (
        " Uncharacterized active contributors: "
        + ", ".join(contributor_names)
        + "."
        if contributor_names else ""
    )
    application_notes = list(dict.fromkeys(
        str(note)
        for result in partial
        for note in (
            (result.get("lca_coverage") or {}).get(
                "factor_application_notes"
            ) or []
        )
        if str(note).strip()
    ))
    return [
        "Live LCA values are reported separately from characterization "
        "coverage; lca_coverage identifies each metric's factor source and "
        "active contributors that remain uncharacterized."
        + contributor_clause,
        *application_notes,
    ]


def _process_details(label: str, result: dict[str, Any]) -> Optional[dict[str, Any]]:
    details = result.get("process_details") or {}
    if not details:
        return None
    return {
        "label": label,
        "feed_mass_flow_kg_per_hr": details.get("feed_mass_flow_kg_per_hr"),
        "product_mass_flow_kg_per_hr": details.get("product_mass_flow_kg_per_hr"),
        "mass_balance_closure_kg_per_hr": details.get("mass_balance_closure_kg_per_hr"),
        "stream_mass_balance": list(details.get("stream_mass_balance") or [])[:8],
        "equipment": list(details.get("equipment") or [])[:8],
    }


def _mark_ties(points: list[dict[str, Any]], objective: str) -> None:
    """Routes whose every stage has a value and whose values are equal are ties: the planner's order only breaks
    them, so the answer must say so rather than present one as safer or greener."""
    for point in points:
        point["tied_with_ranks"] = [
            other["rank"] for other in points
            if other is not point and point[objective] is not None
            and other[objective] == point[objective]
            and other["unresolved_stages"] == 0 and point["unresolved_stages"] == 0
        ]


def _metric(row: dict[str, Any], metric: str) -> Optional[float]:
    section, key, _ = _METRICS[metric]
    value = (row.get(section) or {}).get(key)
    return None if value is None else float(value)


def _sensitivity_row(
    field: str, metric: str, config: dict[str, Any], result: dict[str, Any], field_origin: Optional[dict[str, str]],
) -> dict[str, Any]:
    """One plant of a sweep: the value it was run at, the metric read from it, and its other fields."""
    success = bool(result.get("success"))
    row = {
        "parameter": field, "value": config[field], "metric": metric,
        "metric_value": _metric(result, metric) if success else None, "success": success,
        "engine_mode": result.get("engine_mode"),
        "cache_record_label": result.get("cache_record_label"),
        **_sensitivity_row_process_fields(dict(result.get("config") or config), result),
    }
    if not success:
        row.update({
            key: result[key]
            for key in ("error", "error_type", "nonfinite_served_metrics", "underlying_errors")
            if result.get(key) is not None
        })
    if field_origin is not None:
        row["field_origin"] = dict(field_origin)
    return row
