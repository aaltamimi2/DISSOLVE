"""Plants that were already run: the stored grid, the shared result store and registered campaigns."""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, Optional, Sequence

from . import tea_polymer_parameters, tea_sweep_store
from .contracts import tool_error, tool_success
from .tea_handles import _economics_handle_rows, _stored_handle
from .tea_live import (
    _expected_live_runtime_versions, _live_cited_package_provenance, _live_process_model_provenance,
    _tea_worker_source_provenance,
)
from .tea_process_config import _expand_polymers, _resolve_solvent
from .tea_records import (
    _ENERGY_INTENSITY_FIELDS, _LEGACY_OPERATING_HOURS, _cache_index, cache_record_stored_basis,
    _cached_target_polymers, _config_key, _provenance, _record_energy_is_legacy, _records,
)
from .tea_results import _comparison_safety_standing, _lca_coverage_gaps
from .tea_schema import (
    _AXIS_BY_SPELLING, _ENERGY_CASE_BY_SPELLING, _ENERGY_CASES, _LEVEL_SELECTOR_BY_SPELLING, _RECORD_FORM_ALIASES,
    _RECORD_FORM_BY_SPELLING, _REQUESTED_METRIC_ALIASES, _SENSITIVITY_AXIS_ALIASES, _ScenarioInputError,
    _canonical_name, _finite, _key, normalize_tea_vocabulary, _not_applicable_in_source, _plant_columns, _refusal,
)
from .tool_inputs import _InputError


# The word in a stored record's label that says which axis the record varies, and the levels a selector asks for.
_SENSITIVITY_LABEL_TOKEN_BY_AXIS = {
    "solvent_price": "price",
    "plant_scale": "scale",
    "solvent_loss": "loss",
    "dissolution_temperature": "dissolution",
    "precipitation_temperature": "precipitation",
    "feedstock_distance": "distance",
    "feed_composition": "feed",
}
_LEVELS_BY_SELECTOR = {"low_high": ("low", "high")}

_PROCESS_ROWS_SORT_OBJECTIVES = frozenset({
    "msp_usd_per_kg", "gwp_kg_co2e_per_kg",
})

_ADMITTED_RECORD_METRICS = {
    "msp": ("economics", "msp_usd_per_kg", "USD/kg product"),
    "tci": ("economics", "tci_usd", "USD"),
    "aoc": ("economics", "aoc_usd_per_yr", "USD/yr"),
    "gwp": ("lca", "gwp_kg_co2e_per_kg", "kg CO2e/kg product"),
    "etox": ("lca", "etox_ctue_per_kg", "CTUe/kg product"),
    "htc": ("lca", "htc_ctuh_per_kg", "CTUh/kg product"),
    "htnc": ("lca", "htnc_ctuh_per_kg", "CTUh/kg product"),
    "electricity": (
        "operations", "electricity_consumed_mj_per_kg", "MJ/kg product",
    ),
    "heating": ("operations", "heating_duty_mj_per_kg", "MJ/kg product"),
    "cooling": ("operations", "cooling_duty_mj_per_kg", "MJ/kg product"),
    "energy": ("operations", "total_energy_mj_per_kg", "MJ/kg product"),
}
_ADMITTED_RECORD_METRIC_ALIASES = {
    **_REQUESTED_METRIC_ALIASES,
    "gwp_per_kg": "gwp",
    "global_warming": "gwp",
    "global_warming_potential": "gwp",
    "cost_per_kg": "msp",
    "capital": "tci",
    "ecotoxicity": "etox",
    "human_toxicity_carcinogenic": "htc",
    "human_toxicity_noncarcinogenic": "htnc",
    "total_energy": "energy",
    "energy_per_kg": "energy",
}

_PROCESS_ROWS_TOOLS = frozenset({
    "evaluate_process",
})

_ENV_STORED_RESULTS = "DISSOLVE_TEA_STORED_RESULTS"


def stored_results_off() -> bool:
    """True where no stored TEA result is served (DISSOLVE_TEA_STORED_RESULTS=off, as on the hosted site). Then every
    TEA number is a live run: auto runs live even for a stored plant, lookups refuse, and no route stage is
    estimated."""
    return (os.getenv(_ENV_STORED_RESULTS) or "").strip().casefold() in {"off", "0", "false", "no"}


@lru_cache(maxsize=1)
def _sweep_engine_fingerprint() -> dict[str, Any] | None:
    """The running engine's fingerprint, from its files (no worker is started): what the sweep store's manifest
    must match before any stored grid plant is served."""
    plastics = tea_polymer_parameters.resolve_plastics_path()
    if plastics is None:
        return None
    model, model_error = _live_process_model_provenance(str(plastics))
    worker, worker_error = _tea_worker_source_provenance()
    cited, cited_error = _live_cited_package_provenance(str(plastics))
    if model_error or worker_error or cited_error:
        return None
    try:
        pins = _expected_live_runtime_versions()
    except RuntimeError:
        return None
    return tea_sweep_store.engine_fingerprint({**model, **worker, **cited, "expected_runtime_versions": pins})


def _sweep_lookup(key: str, *, decode: bool = True) -> dict[str, Any] | None:
    """A plant from the Euler core grid (tea_sweep_store), when one is configured and its engine is this one."""
    store = tea_sweep_store.store()
    if store is None:
        return None
    return store.lookup(key, _sweep_engine_fingerprint(), decode=decode)


def _cached_result(config: dict[str, Any]) -> dict[str, Any] | None:
    """The stored live result for exactly this configuration, or None (an lca_cfs override is never stored, and a
    deployment with stored results off serves none). The 24 shipped plants come first, then the core grid."""
    if stored_results_off() or "lca_cfs" in config:
        return None
    key = _config_key(config)
    record = _cache_index().get(key)
    if not record:
        stored = _sweep_lookup(key)
        if stored is None:
            return None
        stored.update({
            "engine_mode": "cache", "cache_match_status": "exact",
            "cache_record_label": f"core-grid:{tea_sweep_store.partition_id(key)}", "config": config,
        })
        return stored
    result = copy.deepcopy(record["result"])
    operations = result.get("operations") or {}
    if _record_energy_is_legacy(record):
        for field in _ENERGY_INTENSITY_FIELDS:
            if operations.get(field) is not None:
                operations[field] = float(operations[field]) / _LEGACY_OPERATING_HOURS
        result["energy_normalization"] = {
            "status": "corrected_legacy_annual_hour_basis",
            "operating_hours_per_year": _LEGACY_OPERATING_HOURS,
            "basis": "BioSTEAM annual kWh-or-kJ divided by annual resin kg",
        }
    result.update({
        "engine_mode": "cache", "cache_match_status": "exact",
        "cache_record_label": record["label"], "config": config,
    })
    return result


def _sensitivity_axis_for_record(label: str) -> str | None:
    normalized = f"-{str(label).casefold().replace('_', '-')}-"
    return next((
        axis for axis, token in _SENSITIVITY_LABEL_TOKEN_BY_AXIS.items()
        if f"-{token}-" in normalized
    ), None)


def _normalize_sensitivity_labels(
    values: Sequence[str] | None,
    axes_values: Sequence[str] | None = None,
) -> tuple[set[str], set[str], list[str]]:
    axes: set[str] = set()
    exact_labels: set[str] = set()
    unknown: list[str] = []
    available_labels = {
        str(record.get("label") or "").casefold(): str(record.get("label") or "")
        for record in _records()
    }
    for supplied in (*tuple(values or ()), *tuple(axes_values or ())):
        text = str(supplied or "").strip()
        if not text:
            continue
        if text.casefold() in available_labels:
            exact_labels.add(available_labels[text.casefold()])
            continue
        normalized = normalize_tea_vocabulary(text)
        axis = _AXIS_BY_SPELLING.get(normalized)
        if axis is None:
            axis = next((
                candidate_axis
                for alias, candidate_axis in _AXIS_BY_SPELLING.items()
                if normalized in {
                    f"{alias}_low", f"{alias}_mid", f"{alias}_high",
                }
            ), None)
        if axis is None:
            unknown.append(text)
        else:
            axes.add(axis)
    return axes, exact_labels, unknown


def _normalized_admitted_record(record: dict[str, Any]) -> dict[str, Any]:
    config = record.get("config") or {}
    result = _cached_result(config) or {}
    label = str(record.get("label") or "")
    axis = _sensitivity_axis_for_record(label)
    level = (
        label.rsplit("-", 1)[-1].casefold()
        if axis is not None and "-" in label else None
    )
    return {
        "record_id": label,
        "record_group": "sensitivity" if axis else "energy_case",
        **({"sensitivity_axis": axis, "sensitivity_level": level} if axis else {}),
        "config": config,
        "economics": result.get("tea") or {},
        "lca": result.get("lca") or {},
        "operations": result.get("operations") or {},
        "energy_normalization": result.get("energy_normalization") or {},
        **({"lca_coverage": result["lca_coverage"]} if result.get("lca_coverage") else {}),
        "cache_stored_basis": cache_record_stored_basis(config),
    }


def _admitted_record_summary(record: dict[str, Any]) -> dict[str, Any]:
    config = record["config"]
    summary = {
        "label": record["record_id"],
        "record_group": record["record_group"],
        **_plant_columns(config, {}),
        "energy_normalization_status": record[
            "energy_normalization"
        ].get("status"),
        "engine_mode": "cache",
        "cache_match_status": "exact",
    }
    if record.get("sensitivity_axis"):
        summary.update({
            "sensitivity_axis": record["sensitivity_axis"],
            "sensitivity_level": record.get("sensitivity_level"),
        })
    if record.get("lca_coverage"):
        summary["lca_coverage"] = record["lca_coverage"]
    for _metric, (section, field, _unit) in (
        _ADMITTED_RECORD_METRICS.items()
    ):
        value = (record.get(section) or {}).get(field)
        if value is not None:
            summary[field] = value
    summary["safety_standing"] = _comparison_safety_standing(record)
    return summary


def _stored_campaign_hint(polymers: Optional[list[str]], *, pointer: bool = False) -> dict[str, Any]:
    """Registered campaigns that hold plants already run for these polymers.

    A lookup that found no record carries them in full, with the next step. One that found records carries a pointer
    (pointer=True), so that its records are not read as everything that is stored.
    """
    from . import tea_ranking

    found = tea_ranking.campaign_discovery(polymers=polymers)
    if not pointer or not found:
        return found
    wanted = {tea_ranking._key(item) for item in (polymers or [])}
    return {"more_stored_plants": {
        "registered_campaigns": [{
            "campaign": item["campaign"],
            "campaign_fingerprint": item["campaign_fingerprint"],
            "rows_by_polymer": {
                name: count for name, count in item["rows_by_polymer"].items()
                if not wanted or tea_ranking._key(name) in wanted
            },
            "held_basis": item["held_basis"],
        } for item in found["registered_campaigns"]],
        "next_step": found["next_step"],
    }}


def _lookup_campaign_process_records(
    tool: str,
    *,
    target_polymer: str | list[str] | None,
    solvent: Optional[str],
    energy_cases: Optional[list[Literal["C1", "C2", "C3"]]],
    dissolution_temperature_c: Optional[float],
    processing_capacity_mt_per_yr: Optional[float],
    campaign_fingerprint: Optional[str],
    process_config: Optional[dict[str, Any]],
    allow_partial_campaign: bool,
) -> str:
    from . import tea_ranking

    if not str(campaign_fingerprint or "").strip():
        return tool_error(
            tool,
            "source=campaign requires campaign_fingerprint",
            error_code="missing_campaign_fingerprint",
            **tea_ranking.campaign_discovery(),
        )
    try:
        requested = _campaign_request(process_config, energy_cases)
        if dissolution_temperature_c is not None:
            requested["dissolution_temperature_c"] = dissolution_temperature_c
        if processing_capacity_mt_per_yr is not None:
            requested["processing_capacity_mt_per_yr"] = processing_capacity_mt_per_yr
        polymers, resolved_solvent = _campaign_filters(target_polymer, solvent)
        payload = tea_ranking.consume_campaign_lookup(
            fingerprint=campaign_fingerprint,
            requested=requested,
            polymers=polymers,
            solvent=resolved_solvent,
            allow_partial=allow_partial_campaign,
        )
    except (_ScenarioInputError, _InputError, tea_ranking.CampaignConsumeError) as error:
        return _refusal(tool, error)
    return tool_success(
        tool,
        analysis_type="campaign_process_records",
        engine_mode="campaign",
        **payload,
    )


@dataclass(frozen=True)
class _AdmittedQuery:
    """One question to the stored grid, checked and in canonical names. An empty filter is None or empty."""

    polymers: list[str]
    solvent: Optional[str]
    temperature_c: Optional[float]
    capacity_mt_per_yr: Optional[float]
    metrics: list[str]
    energy_cases: list[str]
    axes: set[str]
    labels: set[str]
    supplied_labels: list[str]
    sensitivity_requested: bool
    level_selector: Optional[str]
    record_form: str


def _admitted_query(
    target_polymer: str | list[str] | None,
    solvent: Optional[str],
    *,
    energy_cases: Optional[Sequence[str]],
    sensitivity_labels: Optional[list[str]],
    sensitivity_axes: Optional[Sequence[str]],
    sensitivity_level_selector: Optional[str],
    record_form: str,
    dissolution_temperature_c: Optional[float],
    processing_capacity_mt_per_yr: Optional[float],
    requested_metrics: Optional[Sequence[str]],
) -> _AdmittedQuery:
    """Check the arguments of a stored-grid lookup. The first one that cannot be used raises."""
    supplied_polymers = target_polymer if isinstance(target_polymer, list) else [target_polymer]
    if not any(str(item or "").strip() for item in supplied_polymers):
        raise _ScenarioInputError(
            "Admitted-cache lookup requires target_polymer.", error_code="missing_target_polymer",
        )
    try:
        polymers = _expand_polymers(supplied_polymers, "target polymer")
        resolved_solvent = _resolve_solvent(solvent) if solvent else None
        temperature = (
            None if dissolution_temperature_c is None
            else _finite(dissolution_temperature_c, "dissolution_temperature_c")
        )
        capacity = (
            None if processing_capacity_mt_per_yr is None
            else _finite(processing_capacity_mt_per_yr, "processing_capacity_mt_per_yr")
        )
        if capacity is not None and capacity <= 0:
            raise ValueError("processing_capacity_mt_per_yr must be positive")
    except ValueError as error:
        raise _ScenarioInputError(str(error), error_code="invalid_admitted_record_query") from error
    metrics = _admitted_metrics(requested_metrics)
    cases = _admitted_energy_cases(energy_cases)
    axes, labels = _admitted_sensitivity_labels(sensitivity_labels, sensitivity_axes)
    level_selector = _admitted_level_selector(sensitivity_level_selector)
    form = _admitted_record_form(record_form)
    if level_selector and not (axes or labels):
        raise _ScenarioInputError(
            "sensitivity_level_selector is not applicable without sensitivity_axes or sensitivity_labels.",
            error_code="not_applicable_in_mode",
            mode="lookup",
            inapplicable_fields=["sensitivity_level_selector"],
        )
    return _AdmittedQuery(
        polymers=polymers,
        solvent=resolved_solvent,
        temperature_c=temperature,
        capacity_mt_per_yr=capacity,
        metrics=metrics,
        energy_cases=cases,
        axes=axes,
        labels=labels,
        supplied_labels=list(sensitivity_labels or []),
        sensitivity_requested=bool(sensitivity_labels or sensitivity_axes),
        level_selector=level_selector,
        record_form=form,
    )


def _admitted_metrics(requested: Optional[Sequence[str]]) -> list[str]:
    tokens = [normalize_tea_vocabulary(value) for value in requested or list(_ADMITTED_RECORD_METRICS)]
    metrics = list(dict.fromkeys(_ADMITTED_RECORD_METRIC_ALIASES.get(token, token) for token in tokens if token))
    invalid = sorted(set(metrics) - set(_ADMITTED_RECORD_METRICS))
    if invalid:
        raise _ScenarioInputError(
            "Unsupported admitted-record metrics: " + ", ".join(invalid) + ".",
            error_code="invalid_admitted_record_metrics",
            available_metrics=list(_ADMITTED_RECORD_METRICS),
        )
    return metrics


def _admitted_energy_cases(requested: Optional[Sequence[str]]) -> list[str]:
    cases = list(dict.fromkeys(
        _canonical_name(value, _ENERGY_CASE_BY_SPELLING) for value in requested or [] if str(value or "").strip()
    ))
    invalid = sorted(set(cases) - set(_ENERGY_CASES))
    if invalid:
        raise _ScenarioInputError(
            "energy_cases must contain only C1, C2, or C3.",
            error_code="invalid_admitted_energy_case",
            invalid_energy_cases=invalid,
        )
    return cases


def _admitted_sensitivity_labels(
    supplied_labels: Optional[Sequence[str]], supplied_axes: Optional[Sequence[str]],
) -> tuple[set[str], set[str]]:
    """The sensitivity axes and the exact record labels asked for."""
    axes, labels, unknown = _normalize_sensitivity_labels(supplied_labels, supplied_axes)
    if unknown:
        stored = [str(record.get("label") or "") for record in _records()]
        raise _ScenarioInputError(
            "Unknown sensitivity labels: " + ", ".join(unknown) + ".",
            error_code="unknown_admitted_sensitivity_label",
            available_sensitivity_axes=list(_SENSITIVITY_AXIS_ALIASES),
            available_sensitivity_labels=sorted(label for label in stored if _sensitivity_axis_for_record(label)),
        )
    return axes, labels


def _admitted_level_selector(supplied: Optional[str]) -> Optional[str]:
    if supplied is None:
        return None
    selector = _canonical_name(supplied, _LEVEL_SELECTOR_BY_SPELLING)
    if selector is not None and selector not in _LEVELS_BY_SELECTOR:
        raise _ScenarioInputError(
            "Unknown sensitivity level selector.",
            error_code="unknown_sensitivity_level_selector",
            available_sensitivity_level_selectors=list(_LEVELS_BY_SELECTOR),
        )
    return selector


def _admitted_record_form(supplied: str) -> str:
    form = _canonical_name(supplied, _RECORD_FORM_BY_SPELLING)
    if form not in _RECORD_FORM_ALIASES:
        raise _ScenarioInputError(
            "Unknown admitted-record output form.",
            error_code="unknown_admitted_record_form",
            available_record_forms=list(_RECORD_FORM_ALIASES),
        )
    return form


def _select_admitted_records(query: _AdmittedQuery) -> list[dict[str, Any]]:
    """The stored records that answer a query. Raises when there is none."""
    polymers = {_key(polymer) for polymer in query.polymers}
    pair_records = [
        record for record in _records()
        if _key((record.get("config") or {}).get("target_plastic")) in polymers
        and (query.solvent is None or _key((record.get("config") or {}).get("solvent")) == _key(query.solvent))
    ]
    if query.sensitivity_requested:
        selected = _sensitivity_records(query, pair_records)
    else:
        endings = tuple(f"-route-{case.casefold()}" for case in query.energy_cases or _ENERGY_CASES)
        selected = [record for record in pair_records if str(record.get("label") or "").casefold().endswith(endings)]
    for field, wanted in (
        ("dissolution_temperature_c", query.temperature_c),
        ("processing_capacity", query.capacity_mt_per_yr),
    ):
        if wanted is not None:
            selected = [
                record for record in selected
                if math.isclose(float(record["config"][field]), wanted, rel_tol=0.0, abs_tol=1e-9)
            ]
    if not selected:
        raise _no_admitted_record(query, pair_records)
    return selected


def _sensitivity_records(query: _AdmittedQuery, pair_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The records of the axes and labels asked for, with the C1 route record they are changed from. Energy cases
    filter all of them."""
    if query.energy_cases:
        pair_records = [record for record in pair_records if record["config"]["energy_case"] in query.energy_cases]
    selected = [
        record for record in pair_records
        if str(record.get("label") or "") in query.labels
        or _sensitivity_axis_for_record(str(record.get("label") or "")) in query.axes
    ]
    baseline = next((
        record for record in pair_records if str(record.get("label") or "").casefold().endswith("-route-c1")
    ), None)
    if baseline is not None and baseline not in selected:
        selected.insert(0, baseline)
    levels = _LEVELS_BY_SELECTOR.get(query.level_selector, ())
    return _axis_endpoints(selected, levels) if levels else selected


def _axis_endpoints(records: list[dict[str, Any]], levels: Sequence[str]) -> list[dict[str, Any]]:
    """The two outer records of each axis, after the records that belong to no axis."""
    by_axis: dict[Optional[str], list[dict[str, Any]]] = {}
    for record in records:
        by_axis.setdefault(_sensitivity_axis_for_record(str(record.get("label") or "")), []).append(record)
    selected = list(by_axis.get(None, []))
    for axis in _SENSITIVITY_AXIS_ALIASES:
        on_axis = by_axis.get(axis, [])
        endpoints = [
            record for record in on_axis
            if str(record.get("label") or "").casefold().rsplit("-", 1)[-1] in levels
        ]
        # Some axes store their lower end under the label "mid". Those give their first and last record.
        if len(endpoints) < 2:
            endpoints = on_axis if len(on_axis) <= 2 else [on_axis[0], on_axis[-1]]
        selected.extend(endpoints)
    return selected


def _no_admitted_record(query: _AdmittedQuery, pair_records: list[dict[str, Any]]) -> _ScenarioInputError:
    """The refusal of a lookup that found nothing, with what is stored for the same polymer and solvent."""
    available = [{
        "record_id": str(record.get("label") or ""),
        "solvent": config.get("solvent"),
        "energy_case": config.get("energy_case"),
        "processing_capacity_mt_per_yr": config.get("processing_capacity"),
        "dissolution_temperature_c": config.get("dissolution_temperature_c"),
    } for record in pair_records[:24] for config in [record.get("config") or {}]]
    return _ScenarioInputError(
        "No admitted process record matches the requested configuration.",
        error_code="admitted_process_record_gap",
        analysis_type="admitted_process_record_gap",
        target_polymer=query.polymers[0] if len(query.polymers) == 1 else None,
        target_polymers=query.polymers,
        solvent=query.solvent,
        requested_energy_cases=query.energy_cases,
        requested_sensitivity_labels=query.supplied_labels,
        dissolution_temperature_c=query.temperature_c,
        processing_capacity_mt_per_yr=query.capacity_mt_per_yr,
        requested_metrics=query.metrics,
        can_estimate_msp=False,
        can_estimate_gwp=False,
        exact_cache_basis_available=False,
        available_pair_configurations=available,
        cached_target_polymers=_cached_target_polymers(),
        missing_basis_codes=["admitted_configuration"],
        process_data_gaps=[
            "The admitted cache contains no record for this exact "
            "polymer, solvent, condition, and requested record group.",
        ],
        **_stored_campaign_hint(query.polymers),
        provenance=_provenance(["cache"]),
    )


def _admitted_records_answer(tool: str, query: _AdmittedQuery, selected: list[dict[str, Any]]) -> str:
    """The answer of a stored-grid lookup: every selected record in full, and one comparison row each."""
    normalized_records = [
        _normalized_admitted_record(record) for record in selected
    ]
    comparison_rows = [
        _admitted_record_summary(record) for record in normalized_records
    ]
    baseline = next((
        row for row in normalized_records
        if str(row["record_id"]).casefold().endswith("-route-c1")
    ), None)
    sensitivity_extra: dict[str, Any] = {}
    if query.sensitivity_requested:
        # The C1 route record is each axis's base level (price 4.08 between 2.04 and 6.12). It comes back with the
        # swept records, flagged, so a sweep is never read as having one more level than it has.
        for row, summary in zip(normalized_records, comparison_rows):
            is_base = baseline is not None and row is baseline
            row["is_baseline"] = is_base
            summary["is_baseline"] = is_base
        sensitivity_extra["sensitivity_record_count"] = sum(
            1 for row in normalized_records if not row.get("is_baseline")
        )
    if query.record_form == "grouped_comparison":
        sensitivity_extra["record_form_note"] = (
            "grouped_comparison does not reshape the records: records and comparison_rows list every stored record, "
            "one row each, for the answer to compare side by side."
        )
    assumptions = [{
        "record_id": row["record_id"],
        **row["config"],
    } for row in normalized_records]
    stored_basis_statuses = [
        str((row.get("cache_stored_basis") or {}).get("status") or "")
        for row in normalized_records
    ]
    incomplete_stored = sum(
        status == "incomplete_stored_basis" for status in stored_basis_statuses
    )
    return tool_success(
        tool,
        analysis_type=(
            "admitted_process_sensitivity_records"
            if query.sensitivity_requested
            else "admitted_process_energy_case_records"
        ),
        engine_mode="cache",
        cache_match_status="exact",
        target_polymer=query.polymers[0] if len(query.polymers) == 1 else None,
        target_polymers=query.polymers,
        solvent=query.solvent,
        requested_metrics=query.metrics,
        requested_energy_cases=query.energy_cases or list(_ENERGY_CASES),
        selected_sensitivity_labels=[axis for axis in _SENSITIVITY_AXIS_ALIASES if axis in query.axes],
        sensitivity_level_selector=query.level_selector,
        record_form=query.record_form,
        record_count=len(normalized_records),
        baseline_record_id=(
            baseline["record_id"] if baseline is not None else None
        ),
        records=normalized_records,
        comparison_rows=comparison_rows,
        **sensitivity_extra,
        metric_units={metric: _ADMITTED_RECORD_METRICS[metric][2] for metric in query.metrics},
        record_assumptions=assumptions,
        record_basis=(
            "exact admitted BioSTEAM cache records; no interpolation, "
            "surrogate, or live execution"
        ),
        **_stored_campaign_hint(query.polymers, pointer=True),
        energy_normalization_status="corrected_legacy_annual_hour_basis",
        energy_case_descriptions=dict(_ENERGY_CASES),
        exact_cache_basis_available=True,
        cache_stored_basis_status=(
            "incomplete_stored_basis"
            if incomplete_stored
            else "complete_stored_basis"
        ),
        records_with_incomplete_stored_basis=incomplete_stored,
        provenance=_provenance(["cache"]),
        process_data_gaps=[
            "These are admitted single-process records, not a newly integrated "
            "multistage route or experimental recovery/purity result.",
            *_lca_coverage_gaps(normalized_records),
        ],
        warnings=[
            "Energy intensities apply the recorded legacy annual-hour "
            "normalization correction at the cache boundary.",
            "Every metric uses the product basis and configuration stored with "
            "its record; records are not interpolated across conditions.",
            *(
                [(
                    "Each cache record stores the D-8 twelve. The serve key is "
                    "44/46 fields; missing switch and coefficient fields are "
                    "filled from defaults and are not stored on the record."
                )]
                if incomplete_stored else []
            ),
        ],
    )


def _load_process_rows_handle(
    handle: Any,
) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    """The rows of an earlier economics answer: the tool that gave them, the rows, and the stored answer."""
    token, stored = _stored_handle(handle)
    source_tool = str(stored.get("tool") or "")
    if source_tool not in _PROCESS_ROWS_TOOLS:
        raise _ScenarioInputError(
            "handle is not a tool-1 process_rows source",
            error_code="not_economics_handle",
            handle=token,
            source_tool=source_tool,
        )
    try:
        rows = _economics_handle_rows(stored)
    except (ValueError, KeyError, TypeError):
        raise _ScenarioInputError(
            "handle has no economics comparison rows",
            error_code="not_economics_handle",
            handle=token,
            source_tool=source_tool,
        )
    return source_tool, rows, stored


def _campaign_handle_exact(stored: dict[str, Any]) -> dict[str, Any] | None:
    exact = stored.get("exact") if isinstance(stored, dict) else None
    if not isinstance(exact, dict):
        return None
    if str(exact.get("source") or "").strip().casefold() != "campaign":
        return None
    if not str(exact.get("campaign_fingerprint") or "").strip():
        return None
    return exact


def _campaign_rank_census(exact: dict[str, Any]) -> dict[str, Any]:
    census: dict[str, Any] = {}
    for key in (
        "campaign_fingerprint",
        "append_log_fingerprint",
        "campaign_basis",
        "campaign_basis_projection",
        "campaign_definition_schema",
    ):
        if key in exact:
            census[key] = exact[key]
    return census


def _rank_handle_engine_mode(rows: Sequence[dict[str, Any]]) -> str:
    modes = {
        str(row.get("engine_mode") or "").strip()
        for row in rows
        if isinstance(row, dict) and str(row.get("engine_mode") or "").strip()
    }
    if modes == {"cache"}:
        return "cache"
    if len(modes) == 1:
        return next(iter(modes))
    return "handle"


def _process_rows_sort_metric(operation: str, objective: Any, x_metric: Any, y_metric: Any) -> str | None:
    """What process rows are sorted by, or None for the frontier; refuses the arguments only a plan's routes take."""
    sort_metric = None
    if operation == "sort":
        name = "msp_usd_per_kg" if objective is None else str(objective).strip()
        sort_metric = name if name in _PROCESS_ROWS_SORT_OBJECTIVES else None
    given = {
        "objective": objective if sort_metric is None else None,
        "x_metric": x_metric,
        "y_metric": y_metric,
    }
    inapplicable = [name for name, value in given.items() if value is not None]
    if inapplicable:
        raise _not_applicable_in_source(
            "process_rows",
            "objective, x_metric, and y_metric are not applicable on source=process_rows",
            inapplicable_fields=inapplicable,
        )
    if operation in {"optimum", "epsilon"}:
        raise _not_applicable_in_source(
            "process_rows", "optimum and epsilon are not legal on source=process_rows", operation=operation,
        )
    if operation not in {"sort", "pareto_dominance"}:
        raise _not_applicable_in_source(
            "process_rows", "operation must be sort or pareto_dominance on process_rows.", operation=operation,
        )
    return sort_metric


def _campaign_request(process_config: Any, energy_cases: Any) -> dict[str, Any]:
    if process_config is not None and not isinstance(process_config, dict):
        raise _ScenarioInputError("process_config must be an object.", error_code="invalid_admitted_record_query")
    requested = dict(process_config or {})
    if energy_cases:
        requested["energy_cases"] = list(energy_cases)
    return requested


def _campaign_filters(target_polymer: Any, solvent: Any) -> tuple[list[str] | None, str | None]:
    """The polymers and the solvent to keep rows of, by their own names; None where the caller named none."""
    polymers = None
    try:
        if target_polymer not in (None, "", []):
            polymers = _expand_polymers(
                target_polymer if isinstance(target_polymer, list) else [target_polymer], "target polymer",
            )
        return polymers, _resolve_solvent(solvent) if solvent else None
    except (_ScenarioInputError, _InputError):
        raise
    except ValueError as error:
        raise _ScenarioInputError(str(error), error_code="invalid_admitted_record_query") from None


def _rank_process_rows(
    *,
    handle: Any,
    campaign_fingerprint: Any,
    requested: dict[str, Any],
    allow_partial: bool,
    target_polymer: Any,
    solvent: Any,
    **ranking: Any,
) -> dict[str, Any]:
    """The answer to a ranking of runs that exist already: those of a handle, or those of a registered campaign."""
    from . import tea_ranking

    polymers, resolved_solvent = _campaign_filters(target_polymer, solvent)
    ranking.update(polymers=polymers, solvent=resolved_solvent)
    campaign = {
        "analysis_type": "campaign_process_rows_landscape", "engine_mode": "campaign", "source": "process_rows",
    }
    if handle is None:
        bound = tea_ranking.prepare_registered_campaign(
            fingerprint=campaign_fingerprint, requested=requested, allow_partial=allow_partial,
        )
        return {**campaign, **tea_ranking.rank_process_rows(bound, **ranking)}
    _source_tool, rows, stored = _load_process_rows_handle(handle)
    campaign_exact = _campaign_handle_exact(stored)
    if campaign_exact is None:
        return {
            "analysis_type": "process_rows_landscape",
            "engine_mode": _rank_handle_engine_mode(rows),
            "source": "process_rows",
            **tea_ranking.rank_handle_process_rows(rows, **ranking),
        }
    fingerprint = str(campaign_exact.get("campaign_fingerprint") or "").strip()
    supplied = str(campaign_fingerprint or "").strip()
    if supplied and supplied.casefold() != fingerprint.casefold():
        raise tea_ranking.CampaignConsumeError(
            "campaign_fingerprint disagrees with the handle",
            error_code="campaign_fingerprint_mismatch",
            supplied=supplied,
            canonical=fingerprint,
        )
    if requested:
        tea_ranking.prepare_registered_campaign(
            fingerprint=fingerprint, requested=requested, allow_partial=allow_partial,
        )
    return {**campaign, **tea_ranking.rank_handle_process_rows(
        rows,
        **ranking,
        skip_campaign_identity=False,
        canonical=fingerprint.casefold(),
        extra_census=_campaign_rank_census(campaign_exact),
    )}
