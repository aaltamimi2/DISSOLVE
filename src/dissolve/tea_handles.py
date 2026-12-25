"""Plants and routes taken from earlier answers: screening shortlists, economics rows and separation plans."""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Optional, Sequence

from . import thermodynamics as thermo
from .session import current_tool_session, handle_rows, load_handle
from .tea_process_config import (
    _canonical_held_process_basis, _executed_public_config, _process_config_public_name,
    _refuse_process_config_collisions,
)
from .tea_schema import (
    _FROM_SCREEN_FIELDS, _INHERIT_OPTIONAL_KEYS, _NINE_HELD_PUBLIC_FIELDS, _ORIGINAL_THERMO_RANK_KEY, _PLANT_FIELDS,
    _PUBLIC_FIELD_SOURCE_KEYS, _PUBLIC_REQUIRED_FIELDS, _ScenarioInputError, _key, _missing_public_fields,
    _refuse_unknown_keys, _scenario_has_complete_twelve, _scenario_value_present,
)


_SCREENING_SHORTLIST_SOURCES = frozenset({
    "plan_multistage_separation",
    "screen_polymer_separation",
    "explicit",
})
_SCREENING_SHORTLIST_KEYS = frozenset({"source", "handle", "items"})
_SCREENING_ITEM_KEYS = frozenset({
    "target_polymer", "target_plastic", "solvent",
    "dissolution_temperature_c", "dissolution_temp_c",
    "temperature_c",
    "thermo_rank",
})

_HELD_PROCESS_BASIS_KEYS = frozenset(_INHERIT_OPTIONAL_KEYS).union(
    *(_PUBLIC_FIELD_SOURCE_KEYS[name] for name in _NINE_HELD_PUBLIC_FIELDS),
)


def _handoff_field_origin(
    held: dict[str, Any], *, nine_origin: str = "supplied",
) -> dict[str, str]:
    origin = {name: "from_screen" for name in _FROM_SCREEN_FIELDS}
    for name in _NINE_HELD_PUBLIC_FIELDS:
        origin[name] = nine_origin
    for key in _INHERIT_OPTIONAL_KEYS:
        if key in held:
            origin[key] = nine_origin
    return origin


def _canonical_screening_shortlist_item(
    item: Any, index: int,
) -> dict[str, Any]:
    if not isinstance(item, dict):
        raise _ScenarioInputError(
            "screening_shortlist items must be objects",
            error_code="screening_shortlist_incomplete",
            item_index=index,
            missing=["target_polymer", "solvent", "dissolution_temperature_c"],
        )
    _refuse_unknown_keys(item, _SCREENING_ITEM_KEYS, item_index=index)
    mapped = dict(item)
    has_dissolution = any(
        key in mapped and _scenario_value_present(mapped.get(key))
        for key in (
            "dissolution_temperature_c", "dissolution_temp_c",
        )
    )
    if "temperature_c" in mapped:
        if has_dissolution:
            raise _ScenarioInputError(
                "unknown extra process field: temperature_c",
                error_code="unknown_process_field",
                extra_keys=["temperature_c"],
                item_index=index,
            )
        mapped["dissolution_temperature_c"] = mapped.pop("temperature_c")
    polymer = mapped.get("target_polymer") or mapped.get("target_plastic")
    missing = []
    if not _scenario_value_present(polymer):
        missing.append("target_polymer")
    if not _scenario_value_present(mapped.get("solvent")):
        missing.append("solvent")
    temperature = mapped.get("dissolution_temperature_c")
    if temperature is None:
        temperature = mapped.get("dissolution_temp_c")
    if not _scenario_value_present(temperature):
        missing.append("dissolution_temperature_c")
    if missing:
        raise _ScenarioInputError(
            "screening_shortlist item is incomplete; missing: "
            + ", ".join(missing),
            error_code="screening_shortlist_incomplete",
            item_index=index,
            missing=missing,
        )
    return {
        "target_polymer": polymer,
        "solvent": mapped.get("solvent"),
        "dissolution_temperature_c": temperature,
    }


def _canonical_thermo_rank(value: Any, index: int) -> int | None:
    if value is None:
        return None
    whole = isinstance(value, int) or (isinstance(value, float) and math.isfinite(value) and value == int(value))
    is_number = whole and not isinstance(value, bool)
    if not is_number or value < 1:
        raise _ScenarioInputError(
            "thermo_rank must be a positive integer",
            error_code="screening_shortlist_incomplete",
            item_index=index,
            field="thermo_rank",
            **({"supplied": value} if is_number else {}),
        )
    return int(value)


_WASH_BASIS_FIELDS = (
    "solvent_charge",
    "vessel",
    "residence_time",
    "waste_mass",
)


def _tea_route_step_kind(item: Mapping[str, Any] | None) -> str:
    """wash or dissolution. A step that says neither is a dissolution when it names a polymer, else a wash."""
    if not isinstance(item, Mapping):
        return "dissolution"
    kind = str(item.get("step_kind") or "").strip().casefold()
    if kind in {"wash", "dissolution"}:
        return kind
    if item.get("dissolved_polymer") or item.get("polymer"):
        return "dissolution"
    return "wash"


def _stage_identity(
    polymer: Any,
    solvent: Any,
    temperature: Any,
    step_kind: Any = None,
) -> tuple[str, str, float | None, str]:
    text = str(solvent or "").strip()
    resolved = thermo.resolve_solvent(text) if text else None
    try:
        temp = (
            round(float(temperature), 6)
            if temperature is not None and not isinstance(temperature, bool)
            else None
        )
        if temp is not None and not math.isfinite(temp):
            temp = None
    except (TypeError, ValueError):
        temp = None
    kind = str(step_kind or "").strip().casefold()
    if kind not in {"wash", "dissolution"}:
        kind = "wash" if not _key(polymer) else "dissolution"
    return (_key(polymer), _key(resolved or text), temp, kind)


def _stage_visible(ident: tuple[str, str, float | None, str]) -> bool:
    """False for a step that dissolves no polymer and is not a wash."""
    return bool(ident[0]) or ident[3] == "wash"


def _wash_cited_basis(step: Mapping[str, Any]) -> tuple[list[str], dict[str, str]]:
    origin = step.get("field_origin") if isinstance(step.get("field_origin"), dict) else {}
    missing: list[str] = []
    cited: dict[str, str] = {}
    for name in _WASH_BASIS_FIELDS:
        if step.get(name) is not None and origin.get(name):
            cited[name] = str(origin[name])
        else:
            missing.append(name)
    return missing, cited


def _wash_not_derived(stage: int, step: Mapping[str, Any], route: Mapping[str, Any]) -> _ScenarioInputError:
    position_zero = stage == 1
    missing, cited = _wash_cited_basis(step)
    message = (
        "A position-0 wash has no cited solvent-charge, vessel, residence, "
        "or waste-mass basis."
        if position_zero else
        "A later-position wash is not stage-1 feed-basis TEA."
    )
    return _ScenarioInputError(
        message,
        error_code="stage_basis_not_derived",
        named_blocker="incomplete_stage_basis_grid",
        stage=stage,
        step_kind="wash",
        wash_position=0 if position_zero else stage - 1,
        missing_wash_basis=missing,
        cited_wash_basis=cited,
        recovered_polymer_kg=0.0,
        disposal_cost="not_costed",
        disposal_reason="no_disposal_cost_data",
        per_stage_usd_per_kg=None,
        per_stage_usd_per_kg_reason="cost_over_zero_recovered_polymer",
        route_source="typed_session_state",
        consumed_route=dict(route),
    )


def _stored_handle(handle: Any) -> tuple[str, dict[str, Any]]:
    """The handle's name and the result this session stored under it."""
    token = handle.strip() if isinstance(handle, str) else ""
    record = current_tool_session()
    stored = load_handle(record, token) if token and record is not None else None
    if stored is None:
        raise _ScenarioInputError("unknown handle", error_code="unknown_handle", handle=token or handle)
    return token, stored


def _plan_exact_from_shortlist_handle(handle: Any) -> dict[str, Any] | None:
    if not (isinstance(handle, str) and handle.strip()) or current_tool_session() is None:
        return None
    _token, stored = _stored_handle(handle)
    exact = stored.get("exact")
    if (
        stored.get("tool") != "plan_multistage_separation"
        or not isinstance(exact, dict)
        or exact.get("success") is not True
    ):
        return None
    return exact


def _designated_residue_polymer(exact: dict[str, Any]) -> str | None:
    accounting = exact.get("residue_accounting")
    if isinstance(accounting, dict):
        named = accounting.get("polymer")
        if _scenario_value_present(named):
            return str(named)
    residue = exact.get("final_residue")
    if _scenario_value_present(residue):
        return str(residue)
    return None


def _plan_route_steps(exact: dict[str, Any]) -> list[list[dict[str, Any]]]:
    sequences: list[list[dict[str, Any]]] = []
    for route in exact.get("top_k_sequences") or []:
        if not isinstance(route, dict):
            continue
        steps = [
            item for item in (route.get("steps") or []) if isinstance(item, dict)
        ]
        if steps:
            sequences.append(steps)
    winner = [item for item in (exact.get("steps") or []) if isinstance(item, dict)]
    if winner:
        sequences.append(winner)
    return sequences


def _visible_route_stages(steps: Sequence[dict[str, Any]]) -> set[tuple[str, str, float | None, str]]:
    identities = {
        _stage_identity(
            step.get("dissolved_polymer") or step.get("polymer"),
            step.get("solvent"),
            step.get("temperature_c") or step.get("dissolution_temperature_c"),
            step.get("step_kind"),
        )
        for step in steps
    }
    return {identity for identity in identities if _stage_visible(identity)}


def _plan_first_stage_identities(
    exact: dict[str, Any],
) -> set[tuple[str, str, float | None, str]]:
    shortlists = exact.get("stage1_shortlists")
    identities = {
        _stage_identity(
            item.get("target_polymer") or item.get("target_plastic"),
            item.get("solvent"),
            item.get("dissolution_temperature_c") or item.get("temperature_c"),
            item.get("step_kind"),
        )
        for block in (shortlists if isinstance(shortlists, list) else []) if isinstance(block, dict)
        for item in block.get("items") or [] if isinstance(item, dict)
    }
    return (
        {identity for identity in identities if _stage_visible(identity)}
        | _visible_route_stages([steps[0] for steps in _plan_route_steps(exact)])
    )


def _plan_later_stage_identities(
    exact: dict[str, Any],
) -> set[tuple[str, str, float | None, str]]:
    return _visible_route_stages([step for steps in _plan_route_steps(exact) for step in steps[1:]])


def _refuse_residue_or_later_stage_shortlist(
    items: list[dict[str, Any]], exact: dict[str, Any],
) -> None:
    residue = _designated_residue_polymer(exact)
    residue_key = _key(residue) if residue else ""
    first = _plan_first_stage_identities(exact)
    later = _plan_later_stage_identities(exact)
    for index, three in enumerate(items):
        polymer = three.get("target_polymer")
        ident = _stage_identity(
            polymer,
            three.get("solvent"),
            three.get("dissolution_temperature_c"),
        )
        if residue_key and _key(polymer) == residue_key and ident not in first:
            raise _ScenarioInputError(
                "the designated residue is not a costed stage",
                error_code="residue_was_costed",
                item_index=index,
                polymer=polymer,
                final_residue=residue,
            )
        if ident in later and ident not in first:
            raise _ScenarioInputError(
                "later-stage shortlist items are not stage-1 feed-basis TEA",
                error_code="stage_basis_not_derived",
                item_index=index,
                named_blocker="incomplete_stage_basis_grid",
                identity={
                    "target_polymer": three.get("target_polymer"),
                    "solvent": three.get("solvent"),
                    "dissolution_temperature_c": three.get(
                        "dissolution_temperature_c"
                    ),
                },
            )


def _check_screening_shortlist(shortlist: Any) -> None:
    """Refuse a shortlist whose own fields cannot be used. Its items are checked one by one later."""
    if not isinstance(shortlist, dict):
        raise _ScenarioInputError(
            "screening_shortlist must be an object",
            error_code="screening_shortlist_incomplete",
            missing=["source", "items"],
        )
    _refuse_unknown_keys(shortlist, _SCREENING_SHORTLIST_KEYS)
    if str(shortlist.get("source") or "").strip() not in _SCREENING_SHORTLIST_SOURCES:
        raise _ScenarioInputError(
            "screening_shortlist.source must be "
            "plan_multistage_separation, screen_polymer_separation, "
            "or explicit",
            error_code="screening_shortlist_incomplete",
            missing=["source"],
            allowed_sources=sorted(_SCREENING_SHORTLIST_SOURCES),
        )
    handle = shortlist.get("handle")
    if handle is not None and not isinstance(handle, str):
        raise _ScenarioInputError(
            "screening_shortlist.handle must be a string when supplied",
            error_code="screening_shortlist_incomplete",
            missing=["handle"],
        )
    items = shortlist.get("items")
    if not isinstance(items, list) or not items:
        raise _ScenarioInputError(
            "screening_shortlist.items must be a non-empty list",
            error_code="screening_shortlist_incomplete",
            missing=["items"],
        )


def _check_held_process_basis(held: Any) -> None:
    """Refuse a held basis that does not give the nine fields a shortlist leaves open."""
    if not isinstance(held, dict):
        raise _ScenarioInputError(
            "held_process_basis is required with screening_shortlist",
            error_code="screening_basis_incomplete",
            missing=list(_NINE_HELD_PUBLIC_FIELDS),
        )
    _refuse_unknown_keys(held, _HELD_PROCESS_BASIS_KEYS)
    _refuse_process_config_collisions(held, label="held_process_basis")
    missing_held = _missing_public_fields(held, _NINE_HELD_PUBLIC_FIELDS)
    if missing_held:
        raise _ScenarioInputError(
            "held_process_basis is incomplete; missing public fields: "
            + ", ".join(missing_held),
            error_code="screening_basis_incomplete",
            missing=missing_held,
        )


def _expand_screening_evaluate_handoff(
    shortlist: Any,
    held: Any,
    *,
    nine_origin: str = "supplied",
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """One plant per shortlist item: three fields from the item, the nine others held for all."""
    _check_screening_shortlist(shortlist)
    _check_held_process_basis(held)
    items = shortlist["items"]
    if len(items) > 20:
        raise _ScenarioInputError("At most 20 scenarios may run per call", error_code="too_many_scenarios")
    canonical_held = _canonical_held_process_basis(held)
    from_screen: list[dict[str, Any]] = []
    ranks: list[int | None] = []
    for index, item in enumerate(items):
        from_screen.append(_canonical_screening_shortlist_item(item, index))
        ranks.append(_canonical_thermo_rank(item.get("thermo_rank"), index))
    plan_exact = _plan_exact_from_shortlist_handle(shortlist.get("handle"))
    if plan_exact is not None:
        _refuse_residue_or_later_stage_shortlist(from_screen, plan_exact)
    scenarios = [
        {**canonical_held, **three, _ORIGINAL_THERMO_RANK_KEY: rank} for three, rank in zip(from_screen, ranks)
    ]
    return scenarios, _handoff_field_origin(held, nine_origin=nine_origin)


def _held_nine_from_inherit(inherited: dict[str, Any]) -> dict[str, Any]:
    held: dict[str, Any] = {}
    for name in _NINE_HELD_PUBLIC_FIELDS:
        if name in inherited:
            held[name] = inherited[name]
    for key in _INHERIT_OPTIONAL_KEYS:
        if key in inherited:
            held[key] = inherited[key]
    return held


def _select_economics_handle_row(
    rows: list[dict[str, Any]],
    row_id: Any,
    *,
    handle: str,
) -> dict[str, Any]:
    if not rows:
        raise _ScenarioInputError(
            "handle has no economics comparison rows",
            error_code="not_economics_handle",
            handle=handle,
        )
    if row_id is None:
        if len(rows) > 1:
            raise _ScenarioInputError(
                "multi-row handle requires row_id",
                error_code="ambiguous_handle_row",
                handle=handle,
                n_rows=len(rows),
            )
        return rows[0]
    token = str(row_id).strip()
    labelled = [
        row for row in rows
        if token and (
            str(row.get("label") or "") == token
            or str(row.get("record_id") or "") == token
            or str(row.get("pair_id") or "") == token
        )
    ]
    if len(labelled) == 1:  # "1" is a record's id before it is a position
        return labelled[0]
    index = None
    if isinstance(row_id, int) and not isinstance(row_id, bool):
        index = row_id
    elif isinstance(row_id, float) and row_id.is_integer():
        index = int(row_id)
    elif isinstance(row_id, str) and row_id.strip().isdigit():
        index = int(row_id.strip())
    if index is not None and not labelled:
        if index < 1 or index > len(rows):
            raise _ScenarioInputError(
                f"row_id {index} is out of range for {len(rows)} rows",
                error_code="unknown_handle",
                handle=handle,
                row_id=row_id,
                n_rows=len(rows),
            )
        return rows[index - 1]
    if len(labelled) > 1:
        raise _ScenarioInputError(
            "row_id matches more than one handle row",
            error_code="ambiguous_handle_row",
            handle=handle,
            row_id=row_id,
            n_rows=len(labelled),
        )
    raise _ScenarioInputError(
        "row_id does not match a handle row",
        error_code="unknown_handle",
        handle=handle,
        row_id=row_id,
        n_rows=len(rows),
    )


def _flatten_grouped_landscape_points(
    rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """A grouped landscape keeps its points inside the groups; here they are in one list."""
    if not rows or not all(isinstance(row, dict) for row in rows):
        return rows
    if any(_executed_public_config(row) is not None for row in rows):
        return rows
    nested: list[dict[str, Any]] = []
    for block in rows:
        inner = block.get("landscape_points")
        if not isinstance(inner, list):
            return rows
        nested.extend(item for item in inner if isinstance(item, dict))
    return nested or rows


def _economics_handle_rows(stored: dict[str, Any]) -> list[dict[str, Any]]:
    return _flatten_grouped_landscape_points(handle_rows(stored))


def _load_economics_inherit(handle: Any, row_id: Any) -> dict[str, Any]:
    """The plant of one row of an earlier economics answer."""
    token, stored = _stored_handle(handle)
    try:
        rows = _economics_handle_rows(stored)
    except (ValueError, KeyError, TypeError):
        raise _ScenarioInputError(
            "handle has no economics comparison rows",
            error_code="not_economics_handle",
            handle=token,
            source_tool=stored.get("tool"),
        )
    if not any(_executed_public_config(row) is not None for row in rows):
        raise _ScenarioInputError(
            "handle row has no executed twelve-field process config",
            error_code="not_economics_handle",
            handle=token,
            source_tool=stored.get("tool"),
        )
    row = _select_economics_handle_row(rows, row_id, handle=token)
    executed = _executed_public_config(row)
    if executed is None:
        raise _ScenarioInputError(
            "handle row has no executed twelve-field process config",
            error_code="not_economics_handle",
            handle=token,
            source_tool=stored.get("tool"),
        )
    return executed


def _merge_inherited_scenario(
    scenario: dict[str, Any],
    inherited: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    origin = dict.fromkeys(inherited, "inherited")
    merged = dict(inherited)
    for key, value in scenario.items():
        if not _scenario_value_present(value):
            continue
        merged[key] = value
        public = _process_config_public_name(key)
        if public in _PLANT_FIELDS:
            origin[public] = "supplied"
    return merged, origin


def _compose_evaluate_scenarios(
    scenarios: Optional[list[dict[str, Any]]],
    screening_shortlist: Optional[dict[str, Any]],
    held_process_basis: Optional[dict[str, Any]],
    handle: Any,
    row_id: Any,
) -> tuple[
    list[dict[str, Any]],
    dict[str, str] | None,
    list[dict[str, str]] | None,
]:
    """The plants of an evaluate call, and where their fields came from.

    A scenario with all twelve required fields runs as sent. One that lacks some takes them from a row of an earlier
    economics answer; a screening answer cannot supply them.
    """
    has_scenarios = isinstance(scenarios, list) and bool(scenarios)
    has_shortlist = screening_shortlist is not None
    has_held = held_process_basis is not None
    if has_scenarios and has_shortlist:
        raise _ScenarioInputError(
            "send either scenarios or screening_shortlist, not both",
            error_code="conflicting_evaluate_composition",
        )
    if has_held and not has_shortlist:
        raise _ScenarioInputError(
            "held_process_basis is only legal with screening_shortlist",
            error_code="conflicting_evaluate_composition",
        )
    handle_present = isinstance(handle, str) and bool(handle.strip())
    if row_id is not None and not handle_present and not (
        has_shortlist and has_held
    ) and not (has_scenarios and all(
        _scenario_has_complete_twelve(item) for item in (scenarios or [])
    )):
        raise _ScenarioInputError(
            "row_id requires handle",
            error_code="unknown_handle",
            row_id=row_id,
        )
    if has_shortlist:
        if has_held:
            return _expand_screening_evaluate_handoff(
                screening_shortlist, held_process_basis,
            ) + (None,)
        if not handle_present:
            raise _ScenarioInputError(
                "held_process_basis is required with screening_shortlist",
                error_code="screening_basis_incomplete",
                missing=list(_NINE_HELD_PUBLIC_FIELDS),
            )
        inherited = _load_economics_inherit(handle, row_id)
        held = _held_nine_from_inherit(inherited)
        expanded, origin = _expand_screening_evaluate_handoff(
            screening_shortlist, held, nine_origin="inherited",
        )
        return expanded, origin, None
    if has_scenarios:
        items = list(scenarios or [])
        if all(_scenario_has_complete_twelve(item) for item in items):
            return items, None, None
        if not handle_present:
            return items, None, None
        inherited = _load_economics_inherit(handle, row_id)
        merged = []
        origins = []
        for item in items:
            if not isinstance(item, dict):
                raise _ScenarioInputError(
                    "Each scenario must be an object",
                    error_code="invalid_scenario",
                )
            scenario, origin = _merge_inherited_scenario(item, inherited)
            merged.append(scenario)
            origins.append(origin)
        return merged, None, origins
    if handle_present or row_id is not None:
        inherited = _load_economics_inherit(handle, row_id)
        return [inherited], dict.fromkeys(inherited, "inherited"), None
    raise _ScenarioInputError(
        "scenarios must be a non-empty list",
        error_code="missing_scenarios",
    )


def _compose_sensitivity_scenario(
    scenario: Any,
    handle: Any,
    row_id: Any,
) -> tuple[dict[str, Any], dict[str, str] | None]:
    """The plant a sweep starts from. Fields it lacks come from a row of an earlier economics answer."""
    handle_present = isinstance(handle, str) and bool(handle.strip())
    complete = _scenario_has_complete_twelve(scenario)
    if row_id is not None and not handle_present and not complete:
        raise _ScenarioInputError(
            "row_id requires handle",
            error_code="unknown_handle",
            row_id=row_id,
        )
    if scenario is None:
        if not handle_present:
            raise _ScenarioInputError(
                "process_config is incomplete; missing public fields: "
                + ", ".join(_PUBLIC_REQUIRED_FIELDS),
                error_code="incomplete_process_config",
                missing=list(_PUBLIC_REQUIRED_FIELDS),
            )
        inherited = _load_economics_inherit(handle, row_id)
        return inherited, dict.fromkeys(inherited, "inherited")
    if not isinstance(scenario, dict):
        raise _ScenarioInputError(
            "scenario must be an object",
            error_code="invalid_scenario",
        )
    if complete:
        return dict(scenario), None
    if not handle_present:
        return dict(scenario), None
    inherited = _load_economics_inherit(handle, row_id)
    return _merge_inherited_scenario(scenario, inherited)


def _planner_route_shape(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    steps = value.get("steps")
    if not isinstance(steps, list) or not steps:
        return False
    if not all(isinstance(step, dict) for step in steps):
        return False
    return any(
        str(step.get("dissolved_polymer") or "").strip() for step in steps
    )


def _published_route_from_plan(exact: dict[str, Any]) -> dict[str, Any] | None:
    if not _planner_route_shape(exact):
        return None
    route: dict[str, Any] = {
        "complete": exact.get("complete"),
        "steps": exact["steps"],
    }
    if "final_residue" in exact:
        route["final_residue"] = exact["final_residue"]
    sequence = exact.get("best_sequence")
    if sequence is None:
        sequence = exact.get("sequence")
    if sequence is not None:
        route["sequence"] = sequence
    mapping = exact.get("solvent_mapping")
    if mapping is not None:
        route["solvent_mapping"] = mapping
    return route


def _load_stored_route_from_handle(
    handle: Any,
    row_id: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The route that handle and row_id name, from the plan stored under the handle."""
    token, stored = _stored_handle(handle)
    exact = stored.get("exact")
    source_tool = stored.get("tool")
    if not isinstance(exact, dict):
        raise _ScenarioInputError(
            "handle is not a stored separation route",
            error_code="not_route_handle",
            handle=token,
            source_tool=source_tool,
        )
    sequences = exact.get("top_k_sequences")
    route_rows = [
        item for item in sequences
        if isinstance(item, dict) and _planner_route_shape(item)
    ] if isinstance(sequences, list) else []
    published = _published_route_from_plan(exact)
    if not route_rows and published is not None:
        route_rows = [published]
    if row_id is not None:
        if not route_rows:
            raise _ScenarioInputError(
                "handle has no stored route rows",
                error_code="not_route_handle",
                handle=token,
                row_id=row_id,
                source_tool=source_tool,
            )
        return (
            copy.deepcopy(
                _select_economics_handle_row(route_rows, row_id, handle=token)
            ),
            exact,
        )
    if len(route_rows) > 1:
        raise _ScenarioInputError(
            "multi-row handle requires row_id",
            error_code="ambiguous_handle_row",
            handle=token,
            n_rows=len(route_rows),
        )
    if len(route_rows) == 1:
        return copy.deepcopy(route_rows[0]), exact
    raise _ScenarioInputError(
        "handle is not a stored separation route",
        error_code="not_route_handle",
        handle=token,
        source_tool=source_tool,
    )


def _load_plan(handle: Any) -> tuple[str, dict[str, Any], list[dict[str, Any]]]:
    """The handle's name, the plan stored under it, and the plan's routes."""
    token, stored = _stored_handle(handle)
    exact = stored.get("exact")
    source_tool = stored.get("tool")
    sequences = exact.get("top_k_sequences") if isinstance(exact, dict) else None
    if (
        source_tool != "plan_multistage_separation"
        or not isinstance(exact, dict)
        or exact.get("success") is not True
        or not isinstance(sequences, list)
        or not any(isinstance(item, dict) for item in sequences)
    ):
        raise _ScenarioInputError(
            "handle is not a plan success with ranked paths",
            error_code="not_plan_handle", handle=token, source_tool=source_tool,
        )
    breadth = exact.get("breadth")
    rule = str(exact.get("branch_rule") or "count").strip().casefold()
    if breadth in (None, 1) and rule != "window":
        raise _ScenarioInputError(
            "rerank of a plan handle requires stage branching (m>1 or window)",
            error_code="rerank_requires_stage_branch", handle=token, breadth=breadth, branch_rule=rule,
        )
    return token, exact, [item for item in sequences if isinstance(item, dict)]
