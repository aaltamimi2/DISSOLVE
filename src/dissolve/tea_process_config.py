"""The caller's process_config read into one checked plant, with a note of where each value came from."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from . import tea_polymer_parameters
from . import thermodynamics as thermo
from .tea_records import cache_payload, _solvent_assumption
from .tea_schema import (
    _BOILER_COEFFICIENT_DEFAULTS, _COEFFICIENT_DEFAULTS, _CONFIG_FIELDS, _ROUTE_REMAINDER_PUBLIC_FIELDS,
    _DESIGN_POINT_PUBLIC_FIELDS, _ENERGY_CASES, _FLOWSHEET_SWITCH_DEFAULTS, _INHERIT_OPTIONAL_KEYS,
    _NINE_HELD_PUBLIC_FIELDS, _NUMERIC_FIELDS, _ORIGINAL_THERMO_RANK_KEY, _PUBLIC_BY_INTERNAL,
    _PUBLIC_FIELD_SOURCE_KEYS, _SCENARIO_ALIASES, _SCENARIO_ALLOWED_KEYS, _MissingScenarioBasis, _ScenarioInputError,
    _energy_case_token, _finite, _missing_public_fields, public_process_field_names, _refuse_reserved_process_fields,
    _scenario_value_present, _sheet_values_match, _validated_coefficients, _validated_flowsheet_switches,
    _validated_lca_cfs,
)
from .tool_inputs import _InputError, _polymer_ambiguity_detail


_STORED_ROUTE_PRODUCTION_REMAINDER = {
    "solvent_loss_pct": 0.01,
    "feedstock_distance_km": 0.0,
    "dissolution_capacity": 3.0,
    "labor_cost_usd_per_employee_yr": 120_000.0,
}

_SHEET_REQUIRED_FIELDS = (
    "target_polymer", "solvent", "dissolution_temperature_c",
)


def first_run_sheet_defaults(*, energy_case: str = "C1") -> dict[str, Any]:
    """The values the process sheet starts from. An answer reports each of them that the caller left out."""
    case = _energy_case_token(energy_case or "C1") or "C1"
    defaults: dict[str, Any] = {
        "target_mass_percent": 60.0,
        "processing_capacity_mt_per_yr": 20_000.0,
        "energy_case": case if case in _ENERGY_CASES else "C1",
        "precipitation_temperature_c": (
            tea_polymer_parameters.GENERIC_FACTORY_PRECIPITATION_T_C
        ),
        **_STORED_ROUTE_PRODUCTION_REMAINDER,
        **_FLOWSHEET_SWITCH_DEFAULTS,
        **_COEFFICIENT_DEFAULTS,
    }
    if defaults["energy_case"] in {"C1", "C3"}:
        defaults.update(_BOILER_COEFFICIENT_DEFAULTS)
    return defaults


def _process_config_public_name(key: str) -> str | None:
    """Public name for a process_config key, or None if it is not one."""
    token = str(key)
    if token not in _SCENARIO_ALLOWED_KEYS:
        return None
    return _PUBLIC_BY_INTERNAL.get(_SCENARIO_ALIASES.get(token, token), token)


def _unknown_process_config_keys(config: Mapping[str, Any]) -> list[str]:
    return sorted(
        str(key) for key in config
        if str(key) not in _SCENARIO_ALLOWED_KEYS
    )


def _process_config_values_equivalent(public: str, left: Any, right: Any) -> bool:
    if _sheet_values_match(left, right):
        return True
    if public == "solvent":
        try:
            return (
                _resolve_tea_solvent(left)["canonical"]
                == _resolve_tea_solvent(right)["canonical"]
            )
        except (_ScenarioInputError, ValueError, TypeError, KeyError):
            return False
    if public == "target_polymer":
        try:
            return _resolve_polymer(left) == _resolve_polymer(right)
        except Exception:
            return False
    return False


def _process_config_collisions(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    seen: dict[str, tuple[str, Any]] = {}
    found: list[dict[str, Any]] = []
    for key, value in config.items():
        public = _process_config_public_name(str(key))
        if public is None:
            continue
        if public in seen:
            prior_key, prior_value = seen[public]
            if not _process_config_values_equivalent(public, prior_value, value):
                found.append({
                    "public": public,
                    "keys": [prior_key, str(key)],
                    "values": [prior_value, value],
                })
        else:
            seen[public] = (str(key), value)
    return found


def _refuse_process_config_ingest(config: Mapping[str, Any]) -> None:
    """Refuse unknown fields, and two names for one field that disagree. Neither is dropped silently."""
    supplied = dict(config)
    _refuse_reserved_process_fields(supplied)
    unknown = _unknown_process_config_keys(supplied)
    if unknown:
        raise _ScenarioInputError(
            "unknown extra process field: " + ", ".join(unknown)
            + "; process_config takes the plant's fields only (allowed_fields lists them); a field to sweep is the "
            "parameter argument, not a process_config field",
            error_code="unknown_process_field",
            extra_keys=unknown,
            allowed_fields=sorted({*public_process_field_names(energy_case="C1"), "target_polymer", "solvent", "label"}),
        )
    _refuse_process_config_collisions(supplied, label="process_config")


def _refuse_process_config_collisions(config: Mapping[str, Any], *, label: str) -> None:
    """Two names for one field (target_mass_percent and target_plastic_percent) that disagree are refused, never
    resolved by whichever key came last."""
    collisions = _process_config_collisions(config)
    if not collisions:
        return
    parts = [
        f"{item['public']}: {item['keys'][0]}={item['values'][0]!r} vs "
        f"{item['keys'][1]}={item['values'][1]!r}"
        for item in collisions
    ]
    raise _ScenarioInputError(
        f"conflicting {label} keys for " + "; ".join(parts),
        error_code="conflicting_process_field",
        collisions=collisions,
    )


def _refuse_process_config_items(items: Sequence[Any]) -> None:
    for item in items:
        if isinstance(item, dict):
            _refuse_process_config_ingest(item)


def seed_public_process_config(
    scenario: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Map a scenario object onto the public sheet vocabulary."""
    raw = dict(scenario or {})
    visible = {
        key: value for key, value in raw.items()
        if not str(key).startswith("_")
    }
    _refuse_process_config_ingest(visible)
    energy = _energy_case_token(raw.get("energy_case") or "C1") or "C1"
    seeded = first_run_sheet_defaults(energy_case=energy)
    internal_to_public = dict(_DESIGN_POINT_PUBLIC_FIELDS)
    public_names = set(public_process_field_names(energy_case=energy)) | {
        "target_polymer", "solvent",
    }
    for key, value in raw.items():
        if value is None or str(key).startswith("_"):
            continue
        if key in internal_to_public:
            public = internal_to_public[key]
        elif key in _SCENARIO_ALIASES:
            internal = _SCENARIO_ALIASES[key]
            public = internal_to_public.get(internal, key)
        elif key in public_names:
            public = key
        else:
            continue
        seeded[public] = energy if public == "energy_case" else value
    if energy == "C2":
        for name in _BOILER_COEFFICIENT_DEFAULTS:
            seeded.pop(name, None)
    return seeded


def missing_public_process_fields(config: dict[str, Any]) -> list[str]:
    missing = []
    for field in _SHEET_REQUIRED_FIELDS:
        value = config.get(field)
        if value is None or (isinstance(value, str) and not value.strip()):
            missing.append(field)
    return missing


def caller_named_public_process_fields(config: Mapping[str, Any]) -> list[str]:
    """Public names the caller actually sent, including surviving aliases: the plant's fields in field order, then
    the other keys, such as label, as they were sent."""
    named = dict.fromkeys(
        public for key, value in config.items()
        if _scenario_value_present(value) and (public := _process_config_public_name(str(key))) is not None
    )
    in_order = public_process_field_names()
    return [name for name in in_order if name in named] + [name for name in named if name not in in_order]


def silently_defaulted_process_fields(
    config: Optional[Mapping[str, Any]] = None, energy_case: str = "C1",
) -> dict[str, Any]:
    """The sheet's defaults for the fields the caller did not name. A default that is empty is left out. energy_case is
    the plant's own, for a caller who named none."""
    raw = dict(config or {})
    energy = _energy_case_token(raw.get("energy_case") or "") or energy_case
    defaults = first_run_sheet_defaults(energy_case=energy)
    named = caller_named_public_process_fields(raw)
    silent: dict[str, Any] = {}
    for key, value in defaults.items():
        if key in named:
            continue
        if not _scenario_value_present(value):
            continue
        silent[str(key)] = value
    return silent


def evaluate_caller_field_origin(
    config: Optional[Mapping[str, Any]] = None, energy_case: str = "C1",
) -> dict[str, str]:
    """Where each field of an evaluate call came from: supplied by the caller, or a default."""
    raw = dict(config or {})
    origin = {name: "supplied" for name in caller_named_public_process_fields(raw)}
    origin.update({
        name: "default" for name in silently_defaulted_process_fields(raw, energy_case)
    })
    return origin


def _evaluate_energy_case(*sources: Any) -> str:
    for src in sources:
        if not isinstance(src, dict):
            continue
        token = _energy_case_token(src.get("energy_case") or "")
        if token in _ENERGY_CASES:
            return token
    return "C1"


def _complete_evaluate_basis_origin(
    origin: Optional[Mapping[str, str]],
    *,
    energy_case: str,
    inherited: Optional[Mapping[str, str]] = None,
) -> dict[str, str]:
    completed = dict(origin or {})
    if inherited:
        completed.update(inherited)
    defaults = first_run_sheet_defaults(energy_case=energy_case)
    for name in public_process_field_names(energy_case=energy_case):
        if name in completed:
            continue
        if name in defaults:
            completed[name] = "default"
    return completed


def _first_row_field_origin(data: Mapping[str, Any]) -> dict[str, str] | None:
    rows = data.get("comparison_rows")
    if not isinstance(rows, list) or not rows:
        return None
    existing = rows[0].get("field_origin") if isinstance(rows[0], dict) else None
    if isinstance(existing, dict):
        return dict(existing)
    return None


def _resolve_polymer(value: Any, field: str = "target_polymer") -> str:
    supplied = str(value or "").strip()
    ambiguity = _polymer_ambiguity_detail(supplied, field)
    if ambiguity is not None:
        raise _InputError(
            "ambiguous_polymer",
            f"{field} names a polymer family; choose one member.",
            **ambiguity,
        )
    expanded = thermo.expand_polymer_identity(supplied)
    if len(expanded) != 1:
        raise ValueError(f"Unsupported target polymer: {supplied or '(missing)'}")
    return expanded[0]


def _expand_polymers(values: Sequence[Any], field: str) -> list[str]:
    """Flatten a collection-valued polymer field without choosing a member."""
    resolved: list[str] = []
    for value in values:
        supplied = str(value or "").strip()
        members = thermo.expand_polymer_identity(supplied)
        if not members:
            raise ValueError(f"Unsupported {field}: {supplied or '(missing)'}")
        for member in members:
            if member not in resolved:
                resolved.append(member)
    return resolved


def _known_assumption(identity: dict[str, Any]) -> Optional[dict[str, Any]]:
    """The stored price row of a solvent, found by its CAS number."""
    cas_number = str(identity.get("cas_number") or "").strip()
    if not cas_number:
        return None
    return next(
        (
            dict(row)
            for row in (
                (cache_payload().get("solvent_assumptions") or {}).get(
                    "records"
                ) or []
            )
            if str(row.get("cas_number") or "").strip() == cas_number
        ),
        None,
    )


def _resolve_tea_solvent(value: Any) -> dict[str, Any]:
    """Resolve user, public, and BioSTEAM identities without conflating them."""
    supplied = str(value or "").strip()
    resolved = thermo.resolve_solvent(supplied)
    if resolved is None:
        known_identity = thermo.identify_known_solvent(supplied)
        if known_identity is not None:
            canonical = str(
                known_identity.get("solvent_name") or supplied
            )
            admitted_row = _known_assumption(known_identity)
            registered_identity = thermo.resolve_solvent(str(
                known_identity.get("cosmobase_name")
                or known_identity.get("solvent_name") or ""
            ))
            if admitted_row is not None and registered_identity is not None:
                message = (
                    f"Solvent token '{supplied or '(missing)'}' identifies "
                    f"{canonical}, but that token is not a registered TEA "
                    f"solvent name; use '{canonical}' or another registered alias."
                )
                status = "known_identity_unregistered_alias"
                error_code = "unregistered_solvent_alias"
            else:
                message = (
                    f"Solvent '{supplied or '(missing)'}' is a known chemical "
                    f"identity ({canonical}) but is not admitted to the fitted "
                    "TEA solvent model; choose an admitted solvent."
                )
                status = "known_but_not_modelled"
                error_code = "solvent_not_admitted"
            raise _ScenarioInputError(
                message,
                error_code=error_code,
                requested_solvent=supplied or None,
                canonical_solvent=canonical,
                solvent_support_status=status,
            )
        raise _ScenarioInputError(
            f"Unknown solvent name '{supplied or '(missing)'}'; correct the "
            "spelling or use a registered solvent name.",
            error_code="unknown_solvent",
            requested_solvent=supplied or None,
            solvent_support_status="unknown_name",
        )

    canonical = thermo.canonical_solvent_name(resolved)
    identity = thermo.identify_known_solvent(resolved) or {}
    assumption = _solvent_assumption(resolved)
    engine_name = str(
        (assumption or {}).get("name_biosteam")
        or canonical
    ).strip()
    cas_number = str(
        (assumption or {}).get("cas_number")
        or identity.get("cas_number")
        or ""
    ).strip()
    return {
        "requested": supplied,
        "resolved": resolved,
        "canonical": canonical,
        "engine": engine_name,
        "cas_number": cas_number,
        "assumption": assumption,
    }


def _resolve_solvent(value: Any) -> str:
    """The solvent's own name for any name it is known by."""
    return str(_resolve_tea_solvent(value)["canonical"])


def _canonical_held_process_basis(basis: dict[str, Any]) -> dict[str, Any]:
    supplied = {
        _SCENARIO_ALIASES.get(str(key), str(key)): value
        for key, value in basis.items()
    }
    public: dict[str, Any] = {}
    for internal, public_name in _DESIGN_POINT_PUBLIC_FIELDS:
        if public_name not in _NINE_HELD_PUBLIC_FIELDS:
            continue
        if internal in supplied:
            public[public_name] = supplied[internal]
        elif public_name in supplied:
            public[public_name] = supplied[public_name]
    for key in _INHERIT_OPTIONAL_KEYS:
        if key in supplied:
            public[key] = supplied[key]
    return public


def _public_twelve_from_row(row: dict[str, Any]) -> dict[str, Any] | None:
    """The twelve required fields of a result row by their public names, or None when it lacks one."""
    if not isinstance(row, dict):
        return None
    public: dict[str, Any] = {}
    for _internal, public_name in _DESIGN_POINT_PUBLIC_FIELDS:
        found = None
        present = [
            key for key in sorted(_PUBLIC_FIELD_SOURCE_KEYS[public_name])
            if key in row and _scenario_value_present(row.get(key))
        ]
        for key in present:
            if found is None:
                found = row[key]
            elif not _process_config_values_equivalent(public_name, found, row[key]):
                raise _ScenarioInputError(
                    f"the handle row names {public_name} twice with different values: "
                    + ", ".join(f"{name}={row[name]!r}" for name in present),
                    error_code="conflicting_process_field",
                    collisions=[{"public": public_name, "keys": present, "values": [row[name] for name in present]}],
                )
        if (
            found is None
            and public_name == "target_polymer"
            and _scenario_value_present(row.get("polymer"))
        ):
            found = row["polymer"]
        if found is None:
            return None
        public[public_name] = found
    return public


def _executed_public_config(row: dict[str, Any]) -> dict[str, Any] | None:
    twelve = _public_twelve_from_row(row)
    if twelve is None:
        return None
    executed = dict(twelve)
    for key in _INHERIT_OPTIONAL_KEYS:
        if key in row and _scenario_value_present(row.get(key)):
            executed[key] = row[key]
    return executed


def _stored_route_named_remainder(solvent: str) -> dict[str, Any]:
    """What a route stage does not set: the production plant's values, and the stored price of the solvent."""
    identity = _resolve_tea_solvent(solvent)
    remainder = dict(_STORED_ROUTE_PRODUCTION_REMAINDER)
    assumption = identity.get("assumption")
    if assumption is None or assumption.get("price_usd_per_kg") is None:
        raise _MissingScenarioBasis(
            f"Solvent '{identity['requested']}' is recognized as "
            f"{identity['canonical']}, but no admitted solvent-price basis "
            "is available; supply solvent_price or choose a priced solvent.",
            error_code="solvent_price_unavailable",
            requested_solvent=identity["requested"],
            canonical_solvent=identity["canonical"],
            solvent_support_status="known_but_unpriced",
        )
    remainder["solvent_price_usd_per_kg"] = assumption["price_usd_per_kg"]
    return remainder


def _refuse_out_of_range(config: Mapping[str, Any]) -> None:
    """Refuse a number no plant can run at. The process model does not check them, so every plant that may run, one of
    a sweep too, passes here first."""
    if not 0 < config["target_plastic_percent"] < 100:  # a pure feed: nan cash flow however the leftover is handled
        raise ValueError(
            "target_plastic_percent must be above 0 and below 100: the process model costs the feed's other "
            "plastics, and a feed of only the target polymer leaves its cash flow undefined; use, say, 99 for an "
            "almost pure feed"
        )
    if config["processing_capacity"] <= 0 or config["dissolution_capacity"] <= 0:
        raise ValueError("processing and dissolution capacity must be positive")
    if config["solvent_price"] < 0 or config["solvent_loss_pct"] < 0:
        raise ValueError("solvent price and loss must be nonnegative")


def _scenario_config(
    scenario: dict[str, Any],
    *,
    require_complete_twelve: bool = False,
) -> dict[str, Any]:
    if not isinstance(scenario, dict):
        raise ValueError("Each scenario must be an object")
    working_keys = dict(scenario)
    thermo_rank_supplied = _ORIGINAL_THERMO_RANK_KEY in working_keys
    thermo_rank = working_keys.pop(_ORIGINAL_THERMO_RANK_KEY, None)
    _refuse_process_config_ingest(working_keys)
    working = dict(working_keys)
    missing = _missing_public_fields(working)
    if (
        missing
        and not require_complete_twelve
        and all(name in _ROUTE_REMAINDER_PUBLIC_FIELDS for name in missing)
        and working.get("solvent") not in (None, "")
    ):
        remainder = _stored_route_named_remainder(str(working["solvent"]))
        missing_set = set(missing)
        for key, value in remainder.items():
            if key in missing_set:
                working[key] = value
        missing = _missing_public_fields(working)
    if missing:
        raise _ScenarioInputError(
            "process_config is incomplete; missing public fields: "
            + ", ".join(missing),
            error_code="incomplete_process_config",
            missing=list(missing),
        )
    supplied = {
        _SCENARIO_ALIASES.get(str(key), str(key)): value
        for key, value in working.items()
    }
    polymer = _resolve_polymer(
        supplied.get("target_polymer") or supplied.get("target_plastic")
    )
    solvent_identity = _resolve_tea_solvent(supplied.get("solvent"))
    solvent = str(solvent_identity["canonical"])
    config = {
        **{key: supplied[key] for key in _CONFIG_FIELDS if key in supplied},
        "target_plastic": polymer,
        "solvent": solvent,
    }
    config["energy_case"] = _energy_case_token(config.get("energy_case") or "")
    if config["energy_case"] not in _ENERGY_CASES:
        raise ValueError("energy_case must be C1, C2, or C3")
    for field in _NUMERIC_FIELDS:
        config[field] = _finite(config.get(field), field)
    _refuse_out_of_range(config)
    switches = _validated_flowsheet_switches(
        supplied, energy_case=str(config["energy_case"]),
    )
    coefficients = _validated_coefficients(
        supplied, energy_case=str(config["energy_case"]),
    )
    normalized = {key: config[key] for key in _CONFIG_FIELDS}
    normalized.update(switches)
    normalized.update(coefficients)
    normalized.update({
        "_requested_solvent": solvent_identity["requested"],
        "_engine_solvent": solvent_identity["canonical"],
        "_admitted_engine_solvent": solvent_identity["engine"],
        "_engine_solvent_cas": solvent_identity["cas_number"],
        "_allow_cas_safe_alias": False,
    })
    if "lca_cfs" in supplied:
        normalized["lca_cfs"] = _validated_lca_cfs(supplied["lca_cfs"])
    if thermo_rank_supplied:
        normalized[_ORIGINAL_THERMO_RANK_KEY] = thermo_rank
    return normalized


def _batch_field_origin(
    callers: Sequence[Mapping[str, Any]], rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any] | None, dict[str, str], dict[str, list[str]] | None]:
    """Silently defaulted fields, field origin, and per-scenario origins for the fields where scenarios differ.

    One scenario: its own. Several: a field defaulted in every scenario is defaulted; a field one scenario sets and
    another leaves at the default is "mixed_by_scenario", with each scenario's origin in scenario order, so the
    envelope never reports the first scenario's origin for all of them.

    rows are the scenarios' result rows; a refused call has none."""
    if not callers:
        return None, {}, None
    cases = [_evaluate_energy_case(row) for row in rows] or ["C1"] * len(callers)
    silents = [silently_defaulted_process_fields(item, case) for item, case in zip(callers, cases)]
    origins = [evaluate_caller_field_origin(item, case) for item, case in zip(callers, cases)]
    if len(callers) == 1:
        return silents[0], origins[0], None
    names = sorted({name for origin in origins for name in origin})
    merged: dict[str, str] = {}
    by_scenario: dict[str, list[str]] = {}
    for name in names:
        tokens = [origin.get(name, "default") for origin in origins]
        if len(set(tokens)) == 1:
            merged[name] = tokens[0]
        else:
            merged[name] = "mixed_by_scenario"
            by_scenario[name] = tokens
    silent = {
        name: value for name, value in silents[0].items()
        if all(name in other for other in silents[1:])
    }
    return silent, merged, by_scenario or None


def _evaluate_basis(
    data: Mapping[str, Any], *, callers: Sequence[Mapping[str, Any]], held: Optional[Mapping[str, Any]],
) -> dict[str, Any]:
    """The plant fields an answer rests on, where each value came from, and which were silently defaulted.

    A plant taken from a handle has its energy case, and with it its fields, from there: the result row names it."""
    rows = data.get("comparison_rows") or data.get("failures") or []
    silently_defaulted, field_origin, by_scenario = _batch_field_origin(callers, rows)
    energy_case = _evaluate_energy_case(*callers[:1], held, *rows[:1])
    return {
        **({"field_origin_by_scenario": by_scenario} if by_scenario else {}),
        **({"silently_defaulted": silently_defaulted} if silently_defaulted else {}),
        "field_origin": _complete_evaluate_basis_origin(
            field_origin, energy_case=energy_case, inherited=_first_row_field_origin(data),
        ),
        "process_basis": list(public_process_field_names(energy_case=energy_case)),
    }
