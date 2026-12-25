"""The stored grid of TEA plants: the key a plant is found by, the LCA factors, and the estimate scaled from records."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import statistics
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from . import thermodynamics as thermo
from .tea_schema import (
    _CONFIG_FIELDS, _DESIGN_POINT_PUBLIC_FIELDS, _FLOWSHEET_SWITCH_DEFAULTS, _coefficient_defaults_for,
    _coerce_flowsheet_bool, _energy_case_token, _key, _project_coefficients, _project_flowsheet_switches,
    public_process_field_names, _sheet_values_match, _validated_lca_cfs,
)


_ASSET = Path(str(files("dissolve").joinpath("data/tea_cache.json.gz")))
_ASSET_SHA256 = "0be09099dc2c994e9a47eef65b8da458c468599e50b8cde47786ca3210a2df93"
_LCA_FACTORS_ASSET = Path(str(
    files("dissolve").joinpath("data/tea_lca_characterization_factors.json")
))
_LCA_FACTORS_ASSET_SHA256 = (
    "825e9e02a9366250ef0357407cc26bea1ef4ee04aa12720c3892e9eb44d8a083"
)

_LEGACY_OPERATING_HOURS = 350.4 * 24.0
_METRICS = {
    "msp_usd_per_kg": ("tea", "msp_usd_per_kg", "USD/kg product"),
    "tci_usd": ("tea", "tci_usd", "USD"),
    "aoc_usd_per_yr": ("tea", "aoc_usd_per_yr", "USD/yr"),
    "gwp_kg_co2e_per_kg": ("lca", "gwp_kg_co2e_per_kg", "kg CO2e/kg product"),
    "total_energy_mj_per_kg": ("operations", "total_energy_mj_per_kg", "MJ/kg product"),
}


@lru_cache(maxsize=1)
def cache_payload() -> dict[str, Any]:
    raw = _ASSET.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _ASSET_SHA256:
        raise RuntimeError(f"TEA cache checksum mismatch: {digest}")
    return json.loads(gzip.decompress(raw))


@lru_cache(maxsize=1)
def lca_factor_payload() -> dict[str, Any]:
    """Load the governed cache-generator factor table by content digest (the tests check what the pinned file says)."""
    raw = _LCA_FACTORS_ASSET.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != _LCA_FACTORS_ASSET_SHA256:
        raise RuntimeError(
            f"TEA LCA characterization-factor checksum mismatch: {digest}"
        )
    return json.loads(raw)


def _default_live_lca_cfs(config: dict[str, Any]) -> dict[str, float]:
    """Rebuild the factor payload recorded by the admitted cache generator."""
    payload = lca_factor_payload()
    order = [str(item).casefold() for item in payload["metric_order"]]
    if order != ["gwp", "htc", "htnc", "etox"]:
        raise RuntimeError("Unexpected TEA LCA characterization-factor order")
    shared = payload["shared"]
    result: dict[str, float] = {}
    for name in ("natural_gas", "water"):
        result.update({
            f"{name}_{metric}": float(value)
            for metric, value in zip(order, shared[name]["values"])
        })

    solvent_name = str(config.get("solvent") or "")
    solvent_rows = payload.get("solvents") or {}
    solvent_row = next(
        (
            row for name, row in solvent_rows.items()
            if _key(name) == _key(solvent_name)
        ),
        None,
    )
    if solvent_row is None:
        raise ValueError(
            "No governed cache-generator LCA factors are admitted for "
            f"{solvent_name or '(missing solvent)'}; supply an explicit "
            "lca_cfs mapping for a live comparison."
        )
    base_values = solvent_row[2:]
    result.update({
        f"solvent_{metric}": float(base)
        for metric, base in zip(order, base_values)
    })

    if str(config.get("energy_case") or "").upper() in {"C2", "C3"}:
        values = shared["grid_electricity"]["values"]
        result.update({
            f"electricity_{metric}": float(value)
            for metric, value in zip(order, values)
        })
    return result


# The BioSTEAM call basis of each factor group, as the factor file declares it (a test holds the two together).
_LCA_FACTOR_BASES = {"natural_gas": "kg", "water": "kg", "solvent": "kg", "electricity": "MJ"}


def _governed_live_lca_application(
    config: dict[str, Any],
) -> tuple[dict[str, float], dict[str, str], dict[str, float], dict[str, Any]]:
    """Select only method-compatible governed factors for a live run.

    The cache-generator GWP table spans a different system boundary: its
    natural-gas value includes combustion while this process already records
    stack CO2 directly. All generator GWP substitutions therefore stay out of
    the coherent model-native GWP calculation. C2/C3 toxicity factors are also
    held because applying them would replace existing electricity/steam
    methods, not fill omitted characterization. C1 toxicity has no direct
    process inventory counterpart and can be restored without either conflict.
    """
    # C2 and C3 apply none of these factors, but a solvent without them is refused in every energy case.
    recorded = _default_live_lca_cfs(config)
    energy_case = str(config.get("energy_case") or "C1").upper()
    metric_fields = {
        "gwp_kg_co2e_per_kg": "GWP",
        "htc_ctuh_per_kg": "HTC",
        "htnc_ctuh_per_kg": "HTNC",
        "etox_ctue_per_kg": "ETOX",
    }
    if energy_case == "C1":
        applied = {
            key: value for key, value in recorded.items()
            if not key.endswith("_gwp")
        }
        metric_sources = {
            "gwp_kg_co2e_per_kg": "live_process_model_native_boundary",
            **{
                field: "governed_cache_generator_table"
                for field in metric_fields
                if field != "gwp_kg_co2e_per_kg"
            },
        }
        _gwp, *toxicity = lca_factor_payload()["shared"]["solvent_transport_offset"]["values"]
        offsets = dict(zip(("htc", "htnc", "etox"), toxicity))
        notes = [
            "Cache-generator GWP factors were not applied: their production-"
            "plus-use natural-gas boundary overlaps the model's direct stack-"
            "CO2 inventory; live GWP retains the coherent model-native boundary.",
            "C1 HTC, HTNC, and ETOX factors were applied because those process "
            "impact inventories are explicitly zero and have no direct-inventory "
            "counterpart.",
        ]
        source = "mixed_live_model_and_governed_table"
    else:
        applied = {}
        offsets = {}
        metric_sources = {
            field: "live_process_model_native_unharmonized"
            for field in metric_fields
        }
        notes = [
            "Cache-generator GWP factors were not applied because their system "
            "boundary overlaps the model's direct stack-CO2 inventory.",
            "Cache-generator C2/C3 toxicity factors were not applied because "
            "they replace, rather than complete, the model's existing electricity "
            "and steam characterization; no harmonized method has been admitted.",
        ]
        source = "live_process_model_native_unharmonized"
    provenance = {
        "source": source,
        "factor_asset_sha256": _LCA_FACTORS_ASSET_SHA256,
        "cache_generator_commit": lca_factor_payload()["provenance"][
            "cache_generator_commit"
        ],
        "metric_factor_sources": metric_sources,
        "factor_application_notes": notes,
    }
    return applied, dict(_LCA_FACTOR_BASES), offsets, provenance


def _records() -> list[dict[str, Any]]:
    return list(cache_payload().get("records") or [])


def _solvent_assumption(solvent: str) -> Optional[dict[str, Any]]:
    target = thermo.resolve_solvent(solvent)
    if target is None:
        return None
    for row in (cache_payload().get("solvent_assumptions") or {}).get("records") or []:
        for candidate in (row.get("name_cosmobase"), row.get("name_biosteam")):
            if candidate and thermo.resolve_solvent(str(candidate)) == target:
                return dict(row)
    return None


def _record_for_pair(polymer: str, solvent: str) -> Optional[dict[str, Any]]:
    matches = [
        item for item in _records()
        if _key(item["config"].get("target_plastic")) == _key(polymer)
        and _key(item["config"].get("solvent")) == _key(solvent)
        and str(item["config"].get("energy_case") or "").upper() == "C1"
    ]
    preferred = [item for item in matches if str(item.get("label", "")).endswith("route-c1")]
    return (preferred or matches or [None])[0]


def _public_design_point(
    config: dict[str, Any], *, record_id: Optional[str] = None,
) -> dict[str, Any]:
    """The twelve required fields of a plant by their public names, after the id of its record when one is given."""
    point = {
        public: config.get(internal)
        for internal, public in _DESIGN_POINT_PUBLIC_FIELDS
    }
    if record_id is not None:
        point = {"reference_record_id": record_id, **point}
    return point


def _twelve_normalized(config: dict[str, Any]) -> dict[str, Any]:
    """The twelve required fields, each written in one way, so that equal plants compare equal."""
    return {
        key: (
            _key(config[key]) if key in {"solvent", "target_plastic"}
            else _energy_case_token(config[key]) if key == "energy_case"
            else round(float(config[key]), 10)
        )
        for key in _CONFIG_FIELDS
    }


def _design_point_key(config: dict[str, Any]) -> str:
    """The twelve required fields as text. No two stored plants share it."""
    return json.dumps(
        _twelve_normalized(config), sort_keys=True, separators=(",", ":"),
    )


def _flowsheet_switch_deltas(config: dict[str, Any]) -> list[dict[str, Any]]:
    """The switches and coefficients that differ from the defaults, which the stored plants ran at."""
    defaults = {**_FLOWSHEET_SWITCH_DEFAULTS, **_coefficient_defaults_for(config)}
    requested = {**_project_flowsheet_switches(config), **_project_coefficients(config)}
    return [
        {"field": key, "recorded_value": default, "requested_value": requested[key]}
        for key, default in defaults.items()
        if not _sheet_values_match(default, requested[key])
    ]


def _config_key(config: dict[str, Any]) -> str:
    """The key a stored plant is found by: the twelve required fields and every other field that changes a number."""
    normalized = _twelve_normalized(config)
    switches = _project_flowsheet_switches(config)
    for key in _FLOWSHEET_SWITCH_DEFAULTS:
        value = switches[key]
        if isinstance(_FLOWSHEET_SWITCH_DEFAULTS[key], bool):
            normalized[key] = _coerce_flowsheet_bool(value, key)  # bool("false") would be True
        else:
            normalized[key] = str(value)
    for key, value in _project_coefficients(config).items():
        if value is None:
            normalized[key] = None
        elif isinstance(value, str):
            normalized[key] = value
        elif isinstance(value, (tuple, list)):
            if key == "duration":
                normalized[key] = [int(item) for item in value]
            else:
                normalized[key] = [round(float(item), 10) for item in value]
        else:
            normalized[key] = round(float(value), 10)
    return json.dumps(normalized, sort_keys=True, separators=(",", ":"))


def _key_without(config: dict[str, Any], field: str) -> dict[str, Any]:
    """The key without one field: plants for which it is the same differ in that field only, if at all. Switches and
    coefficients count, so a stored plant that burns its leftover is never read as a price point."""
    key = json.loads(_config_key(config))
    key.pop(field, None)
    return key


def cache_record_stored_basis(config: Mapping[str, Any]) -> dict[str, Any]:
    """Which fields of its key a stored plant holds itself, and which were filled from the defaults.

    The shipped records hold the twelve required fields only.
    """
    stored = dict(config or {})
    key_fields = json.loads(_config_key(stored))
    stored_names = sorted(stored)
    key_names = sorted(key_fields)
    missing = [name for name in key_names if name not in stored]
    case = str(stored.get("energy_case") or "C1").upper()
    return {
        "status": (
            "complete_stored_basis" if not missing else "incomplete_stored_basis"
        ),
        "stored_field_count": len(stored_names),
        "serve_key_field_count": len(key_names),
        "expected_public_basis_count": len(
            public_process_field_names(energy_case=case)
        ),
        "stored_fields": stored_names,
        "missing_from_stored_record": missing,
        "reconstructed_defaults_are_not_stored": bool(missing),
        "note": (
            "The serve key fills switches and coefficients from defaults. "
            "Those values are not stored on the cache record."
        ),
    }


def _record_for_design_point(config: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The stored plant with the same twelve required fields, whatever its switches and coefficients."""
    key = _design_point_key(config)
    for item in _records():
        try:
            if _design_point_key(item["config"]) == key:
                return item
        except (TypeError, ValueError, KeyError):
            continue
    return None


@lru_cache(maxsize=1)
def _cache_index() -> dict[str, dict[str, Any]]:
    return {_config_key(item["config"]): item for item in _records()}


def _supplied_lca_application(
    config: dict[str, Any],
) -> tuple[dict[str, float], dict[str, str], dict[str, float], dict[str, Any]]:
    """The caller's own factors, in the form _governed_live_lca_application gives the governed ones."""
    provenance = {
        "source": "config.lca_cfs",
        "metric_factor_sources": {
            field: "config.lca_cfs"
            for field in (
                "gwp_kg_co2e_per_kg", "htc_ctuh_per_kg",
                "htnc_ctuh_per_kg", "etox_ctue_per_kg",
            )
        },
        "factor_application_notes": [
            "Explicit lca_cfs material factors use a per-kg basis and "
            "electricity factors use a per-MJ basis."
        ],
    }
    return _validated_lca_cfs(config["lca_cfs"]), dict(_LCA_FACTOR_BASES), {}, provenance


_ENERGY_INTENSITY_FIELDS = (
    "electricity_consumed_mj_per_kg", "heating_duty_mj_per_kg",
    "cooling_duty_mj_per_kg", "total_energy_mj_per_kg",
)
_WORKER_ENERGY_BASIS = "annual_energy_over_annual_product_mass"


def _record_energy_is_legacy(record: dict[str, Any]) -> bool:
    """The shipped cache stores the legacy worker's annual totals over an hourly flow (LDPE route C1: 38,396 MJ/kg
    stored, 4.57 MJ/kg served) and carries no basis stamp. The current worker stamps its per-kilogram basis, so a
    record it wrote is served as stored rather than divided a second time."""
    stamp = (record.get("result") or {}).get("energy_normalization") or {}
    return str(stamp.get("status") or "") != _WORKER_ENERGY_BASIS


def _record_metric(record: dict[str, Any], section: str, field: str) -> float:
    value = float((record["result"].get(section) or {})[field])
    if section == "operations" and field in _ENERGY_INTENSITY_FIELDS and _record_energy_is_legacy(record):
        value /= _LEGACY_OPERATING_HOURS
    return value


def _power_estimate(
    rows: list[dict[str, Any]], capacity: float, section: str, field: str,
) -> tuple[float, float]:
    points = [
        (math.log(float(row["config"]["processing_capacity"])),
         math.log(_record_metric(row, section, field)))
        for row in rows if _record_metric(row, section, field) > 0
    ]
    if len(points) < 2:
        raise ValueError("At least two cached scale points are required")
    x_mean = statistics.mean(point[0] for point in points)
    y_mean = statistics.mean(point[1] for point in points)
    denominator = sum((x - x_mean) ** 2 for x, _ in points)
    if denominator <= 0:
        raise ValueError("Cached scale points must use distinct capacities")
    exponent = sum((x - x_mean) * (y - y_mean) for x, y in points) / denominator
    estimate = math.exp(y_mean + exponent * (math.log(capacity) - x_mean))
    return estimate, exponent


def _linear_slope(
    rows: list[dict[str, Any]], config_field: str, section: str, metric: str,
) -> float:
    points = [
        (float(row["config"][config_field]), _record_metric(row, section, metric))
        for row in rows
    ]
    if len({point[0] for point in points}) < 2:
        return 0.0
    x_mean = statistics.mean(point[0] for point in points)
    y_mean = statistics.mean(point[1] for point in points)
    denominator = sum((x - x_mean) ** 2 for x, _ in points)
    return sum((x - x_mean) * (y - y_mean) for x, y in points) / denominator


def _one_field_variants(records: list[dict[str, Any]], field: str) -> list[list[dict[str, Any]]]:
    """For each record, the records (itself included) whose plant differs from its plant in this field only."""
    keys = [_key_without(record["config"], field) for record in records]
    return [[other for other, other_key in zip(records, keys) if other_key == key] for key in keys]


def _nearest_analog(
    config: dict[str, Any], analogs: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """The stored plant an estimate starts from, and its variants in capacity, solvent price and temperature.

    The plant with the most stored variants wins; among those, the one nearest to the request.
    """
    variants = [
        _one_field_variants(analogs, field)
        for field in ("processing_capacity", "solvent_price", "dissolution_temperature_c")
    ]

    def distance(position: int) -> tuple[float, ...]:
        plant = analogs[position]["config"]
        return (
            -sum(len(rows[position]) for rows in variants),
            abs(float(plant["target_plastic_percent"]) - config["target_plastic_percent"]),
            abs(float(plant["dissolution_temperature_c"]) - config["dissolution_temperature_c"]),
            abs(math.log(float(plant["processing_capacity"]) / config["processing_capacity"])),
        )

    chosen = min(range(len(analogs)), key=distance)
    return analogs[chosen], [rows[chosen] for rows in variants]


def _estimated_metric(
    config: dict[str, Any], base_config: dict[str, Any], variants: list[list[dict[str, Any]]],
    section: str, field: str,
) -> tuple[float, float]:
    """One metric at the requested plant, and the exponent it was scaled with."""
    scale_rows, price_rows, temperature_rows = variants
    estimate, exponent = _power_estimate(scale_rows, config["processing_capacity"], section, field)
    if section == "tea":
        for name, rows in (("solvent_price", price_rows), ("dissolution_temperature_c", temperature_rows)):
            estimate += _linear_slope(rows, name, section, field) * (config[name] - float(base_config[name]))
    return estimate, exponent


def _screening_estimate(
    config: dict[str, Any], failed_evaluation: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    analogs = [
        row for row in _records()
        if _key(row["config"].get("target_plastic")) == _key(config["target_plastic"])
        and str(row["config"].get("energy_case") or "").upper() == config["energy_case"]
    ]
    if not analogs:
        return {
            "success": False, "error": "No cached polymer analog is available.",
            "error_type": "surrogate_unavailable", "config": config,
        }
    base, variants = _nearest_analog(config, analogs)
    base_config = base["config"]
    scale_rows, price_rows, temperature_rows = variants
    estimates: dict[str, float] = {}
    exponents: dict[str, float] = {}
    try:
        for name, (section, field, _unit) in _METRICS.items():
            estimates[name], exponents[name] = _estimated_metric(config, base_config, variants, section, field)
    except (KeyError, ValueError) as error:
        return {
            "success": False, "error": str(error),
            "error_type": "insufficient_surrogate_evidence", "config": config,
        }
    negative = {name: value for name, value in estimates.items() if value < 0}
    if negative:
        return {
            "success": False,
            "error": (
                "The cached analog, scaled to this plant, gives a negative "
                + ", ".join(sorted(negative))
                + ": the request is outside the range the analog records cover, so no estimate is served."
            ),
            "error_type": "insufficient_surrogate_evidence",
            "unclamped_estimates": negative,
            "analog_record": base["label"],
            "config": config,
        }
    capacities = sorted(float(row["config"]["processing_capacity"]) for row in scale_rows)
    requested_capacity = float(config["processing_capacity"])
    nearest_cached_capacity = min(max(requested_capacity, capacities[0]), capacities[-1])
    price_values = {float(row["config"]["solvent_price"]) for row in price_rows}
    temperature_values = {
        float(row["config"]["dissolution_temperature_c"])
        for row in temperature_rows
    }
    assumptions = cache_payload().get("solvent_assumptions") or {}
    return {
        "success": True,
        "tea": {key: estimates[key] for key in (
            "msp_usd_per_kg", "tci_usd", "aoc_usd_per_yr",
        )},
        "lca": {"gwp_kg_co2e_per_kg": estimates["gwp_kg_co2e_per_kg"]},
        "operations": {"total_energy_mj_per_kg": estimates["total_energy_mj_per_kg"]},
        "engine_mode": "screening_estimate", "cache_match_status": "surrogate",
        "config": config,
        "energy_normalization": {
            "status": "corrected_legacy_annual_hour_basis",
            "operating_hours_per_year": _LEGACY_OPERATING_HOURS,
            "basis": "cached analog annual energy divided by annual product mass",
        },
        "estimate_basis": {
            "quality": "screening_only", "analog_record": base["label"],
            "analog_solvent": base_config["solvent"],
            "scale_record_labels": [row["label"] for row in scale_rows],
            "cached_capacity_range_mt_per_yr": capacities,
            "capacity_extrapolated": not capacities[0] <= requested_capacity <= capacities[-1],
            "capacity_ratio_to_nearest_cached_bound": requested_capacity / nearest_cached_capacity,
            "metric_scale_exponents": exponents,
            "solvent_price_usd_per_kg": config["solvent_price"],
            "solvent_price_adjustment_available": len(price_values) > 1,
            "temperature_adjustment_available": len(temperature_values) > 1,
            "solvent_assumption_source": assumptions.get("source"),
            "solvent_assumption_source_sha256": assumptions.get("source_sha256"),
            "selected_solvent_simulated": False,
            "solvent_substitution_reflected_in_lca": False,
            "fallback_from": {
                key: (failed_evaluation or {}).get(key)
                for key in ("engine_mode", "cache_match_status", "error_type", "error")
                if (failed_evaluation or {}).get(key) is not None
            },
        },
    }


def _provenance(modes: Sequence[str]) -> dict[str, Any]:
    generator = cache_payload().get("generator") or {}
    return {
        "engine_modes": sorted(set(modes)), "cache_asset_sha256": _ASSET_SHA256,
        "cache_records": len(_records()), "generation_v10_commit": generator.get("v10_commit"),
        "worker_sha256": generator.get("worker_sha256"),
        "process_model_sha256": generator.get("process_model_sha256"),
        "biosteam_version": generator.get("biosteam_version"),
        "thermosteam_version": generator.get("thermosteam_version"),
        "energy_normalization": "legacy annual/hour basis corrected at v11 cache boundary",
    }


def _cached_target_polymers(energy_case: Optional[str] = None) -> list[str]:
    """The polymers with a stored plant (of this energy case)."""
    return sorted({
        str(record["config"]["target_plastic"]) for record in _records()
        if energy_case is None or str(record["config"].get("energy_case") or "").upper() == energy_case
    })
