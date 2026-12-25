"""Query the stored solubility values, alone or joined with Hansen distances."""

from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Callable, Sequence

import duckdb

from .contracts import tool_error, tool_success
from .thermodynamics import (
    _available_solvents,
    _grid_nodes,
    _nearest_nodes,
    canonical_solvent_name,
    expand_polymer_identity,
    get_available_polymers,
    get_available_solvents,
    get_boiling_point,
    get_connection,
    get_solvent_hazard_framing,
    resolve_polymer,
    resolve_solvent,
    solvent_scope_stamp,
)
from .tool_inputs import (
    _finite_optional,
    _InputError,
    _page_integer,
    _require_solvents_in_scope,
    _solvent_resolution_detail,
    _table,
    _with_solvent_scope,
)

_TOOL = "solubility_query"
_HANSEN_ASSET = Path(str(files("dissolve").joinpath("data/hansen.duckdb")))
_ORDER_FIELDS = {
    "solubility": "solubility_pct",
    "boiling_point_margin": "boiling_point_margin_c",
    "temperature": "temperature_c",
}


def _name_axis(
    values: list[str] | None,
    *,
    axis: str,
    universe: Sequence[str],
    resolver: Callable[[str], str | None],
    expander: Callable[[str], Sequence[str]] | None = None,
    unresolved_detail: Callable[[str], dict[str, Any]] | None = None,
    available_count: int | None = None,
) -> tuple[list[str], bool, int]:
    """Resolve and deduplicate one name axis, or select its whole domain."""
    if values is None:
        return list(universe), True, 0
    if not isinstance(values, list):
        raise _InputError(
            f"invalid_{axis}", f"{axis} must be a list of names or null.",
            field=axis,
        )
    if not values:
        raise _InputError(
            f"empty_{axis}",
            f"{axis} cannot be empty; use null to select every {axis[:-1]}.",
            field=axis,
        )

    resolved: list[str] = []
    unsupported: list[str] = []
    duplicate_count = 0
    seen: set[str] = set()
    for value in values:
        if not isinstance(value, str) or not value.strip():
            unsupported.append(str(value))
            continue
        canonicals = list(expander(value)) if expander is not None else []
        if expander is None:
            canonical = resolver(value)
            canonicals = [] if canonical is None else [canonical]
        if not canonicals:
            unsupported.append(value)
            continue
        for canonical in canonicals:
            if canonical in seen:
                duplicate_count += 1
                continue
            seen.add(canonical)
            resolved.append(canonical)
    if unsupported:
        detail: dict[str, Any] = {
            "field": axis,
            "unsupported": unsupported,
            "unsupported_count": len(unsupported),
            "available_count": (
                len(universe) if available_count is None else int(available_count)
            ),
        }
        if unresolved_detail is not None:
            detail[f"unsupported_{axis[:-1]}_details"] = [
                unresolved_detail(item) for item in unsupported
            ]
        raise _InputError(
            f"unknown_{axis}",
            f"Unsupported {axis}: "
            + ", ".join(repr(item) for item in unsupported),
            **detail,
        )
    return resolved, False, duplicate_count


def _temperature_axis(
    values: list[float] | None,
    nodes: Sequence[float],
) -> tuple[list[float], bool, int]:
    if values is None:
        return list(nodes), True, 0
    if not isinstance(values, list):
        raise _InputError(
            "invalid_temperatures",
            "temperatures must be a list of stored grid nodes or null.",
            field="temperatures",
        )
    if not values:
        raise _InputError(
            "empty_temperatures",
            "temperatures cannot be empty; use null to select every grid node.",
            field="temperatures",
        )

    parsed: list[float] = []
    invalid: list[object] = []
    for value in values:
        if isinstance(value, bool):
            invalid.append(value)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            invalid.append(value)
            continue
        if not math.isfinite(number):
            invalid.append(value)
            continue
        parsed.append(number)
    if invalid:
        raise _InputError(
            "invalid_temperatures",
            "Every requested temperature must be a finite number.",
            field="temperatures", invalid_temperatures=invalid,
        )

    node_set = set(nodes)
    off_grid = [temperature for temperature in parsed if temperature not in node_set]
    if off_grid:
        raise _InputError(
            "temperature_off_grid",
            "Requested temperature(s) are not stored grid nodes: "
            + ", ".join(f"{temperature:g} C" for temperature in off_grid) + ".",
            field="temperatures",
            off_grid_temperatures_c=list(dict.fromkeys(off_grid)),
            off_grid_temperature_count=len(set(off_grid)),
            nearest_grid_temperatures_c=[
                {
                    "temperature_c": temperature,
                    "nearest_nodes_c": _nearest_nodes(temperature),
                }
                for temperature in dict.fromkeys(off_grid)
            ],
            available_grid_temperatures_c=list(nodes),
        )

    deduplicated = list(dict.fromkeys(parsed))
    return deduplicated, False, len(parsed) - len(deduplicated)


def _fetch_grid_rows(
    polymers: Sequence[str],
    solvents: Sequence[str],
    temperatures: Sequence[float],
) -> list[tuple[Any, ...]]:
    filters: list[str] = []
    parameters: list[object] = []
    for column, values in (
        ("polymer", polymers),
        ("solvent", solvents),
        ("temperature_c", temperatures),
    ):
        placeholders = ", ".join("?" for _ in values)
        filters.append(f"{column} IN ({placeholders})")
        parameters.extend(values)
    return get_connection().execute(
        "SELECT polymer, solvent, temperature_c, solubility_pct, is_valid, "
        "invalid_reason, source_table FROM solubility_grid WHERE "
        + " AND ".join(filters),
        parameters,
    ).fetchall()


def _fetch_red_source_rows(
    polymers: Sequence[str],
    solvents: Sequence[str],
) -> tuple[list[tuple[Any, ...]], dict[str, int]]:
    """Return every admitted HSP source-row pair without collapsing grades."""
    polymer_slots = ", ".join("?" for _ in polymers)
    solvent_slots = ", ".join("?" for _ in solvents)
    connection = duckdb.connect(str(_HANSEN_ASSET), read_only=True)
    try:
        rows = connection.execute(
            "SELECT pm.thermo_polymer, sm.grid_solvent, "
            "rg.hsp_polymer_row_id, rg.hsp_solvent_row_id, "
            "rg.hsp_polymer_name, rg.hsp_solvent_name, "
            "pm.route, sm.route, rg.red, rg.ra "
            "FROM red_grid rg "
            "JOIN polymer_identity_map pm "
            "ON pm.hsp_row_id = rg.hsp_polymer_row_id "
            "JOIN solvent_identity_map sm "
            "ON sm.hsp_name = rg.hsp_solvent_name "
            f"WHERE pm.thermo_polymer IN ({polymer_slots}) "
            f"AND sm.grid_solvent IN ({solvent_slots}) "
            "ORDER BY pm.thermo_polymer, sm.grid_solvent, "
            "rg.hsp_polymer_row_id, rg.hsp_solvent_row_id",
            [*polymers, *solvents],
        ).fetchall()
        polymer_map_rows, polymer_targets = connection.execute(
            "SELECT count(*), count(DISTINCT thermo_polymer) "
            "FROM polymer_identity_map"
        ).fetchone()
        solvent_map_names, solvent_targets = connection.execute(
            "SELECT count(*), count(DISTINCT grid_solvent) "
            "FROM solvent_identity_map"
        ).fetchone()
        matched_solvent_source_rows = connection.execute(
            "SELECT count(DISTINCT rg.hsp_solvent_row_id) "
            "FROM red_grid rg JOIN solvent_identity_map sm "
            "ON sm.hsp_name = rg.hsp_solvent_name"
        ).fetchone()[0]
    finally:
        connection.close()
    return rows, {
        "matched_hsp_polymer_source_row_count": int(polymer_map_rows),
        "total_hsp_polymer_source_row_count": 466,
        "thermodynamic_polymer_with_hsp_count": int(polymer_targets),
        "matched_hsp_solvent_source_row_count": int(matched_solvent_source_rows),
        "total_hsp_solvent_source_row_count": 1_180,
        "matched_hsp_solvent_name_count": int(solvent_map_names),
        "total_unique_hsp_solvent_name_count": 1_149,
        "grid_solvent_with_hsp_count": int(solvent_targets),
    }


@lru_cache(maxsize=1)
def _hsp_interaction_radii() -> dict[int, float]:
    """Read R0 from its existing component-record home, never the RED asset."""
    # Imported lazily because analysis uses the shared ambiguity helper from
    # this module. At tool-call time both engines are fully initialized.
    from .analysis import asset_payload

    records = asset_payload()["hsp"]["polymer_source_records"]
    return {
        int(record["source_record_id"]): float(record["interaction_radius"])
        for record in records
        if record.get("interaction_radius") is not None
    }


def _sort_rows(rows: list[dict[str, Any]], field: str, descending: bool) -> None:
    """Sort null primary values last and use cell identity as a stable tie-break."""
    def key(row: dict[str, Any]) -> tuple[object, ...]:
        primary = row[field]
        missing = primary is None
        numeric = 0.0 if missing else float(primary)
        directed = -numeric if descending else numeric
        return (
            missing,
            directed,
            row["polymer"],
            row["solvent"],
            float(row["temperature_c"]),
            int(row.get("hsp_polymer_row_id", -1)),
            int(row.get("hsp_solvent_row_id", -1)),
        )

    rows.sort(key=key)


def _display(rows: Sequence[dict[str, Any]]) -> str:
    if not rows:
        return "No solubility cells qualified."

    def value(item: object) -> str:
        return "—" if item is None else f"{float(item):.6g}"

    if "red" in rows[0]:
        return _table(
            ("Polymer", "HSP polymer", "HSP row", "Solvent", "HSP solvent row",
             "T (C)", "Solubility (wt%)", "RED", "Ra", "R0"),
            tuple(
                (
                    row["polymer"], row["hsp_polymer_name"],
                    row["hsp_polymer_row_id"], row["solvent_name"],
                    row["hsp_solvent_row_id"], value(row["temperature_c"]),
                    value(row["solubility_pct"]), value(row["red"]),
                    value(row["ra"]), value(row["r0"]),
                )
                for row in rows
            ),
        )
    return _table(
        ("Polymer", "Solvent", "T (C)", "Solubility (wt%)", "BP (C)",
         "BP margin (C)", "GHS", "Clipped"),
        tuple(
            (
                row["polymer"], row["solvent_name"], value(row["temperature_c"]),
                value(row["solubility_pct"]), value(row["boiling_point_c"]),
                value(row["boiling_point_margin_c"]), row["ghs_signal_word"],
                "yes" if row["is_clipped"] else "no",
            )
            for row in rows
        ),
    )


@_with_solvent_scope
def solubility_query(
    polymers: list[str] | None = None,
    solvents: list[str] | None = None,
    temperatures: list[float] | None = None,
    min_solubility_pct: float | None = None,
    max_solubility_pct: float | None = None,
    min_red: float | None = None,
    max_red: float | None = None,
    require_atmospheric: bool = False,
    min_boiling_point_margin_c: float | None = None,
    order_by: str = "solubility",
    descending: bool = True,
    top_k: int = 50,
    offset: int = 0,
) -> str:
    """Query measured solubility cells across any combination of grid axes.

    Supplying ``min_red`` or ``max_red`` activates the Hansen join. Each
    qualifying HSP source-record pair is published separately; omitting both
    bounds leaves the thermodynamic response unchanged.
    """
    try:
        minimum = _finite_optional(min_solubility_pct, "min_solubility_pct")
        maximum = _finite_optional(max_solubility_pct, "max_solubility_pct")
        minimum_red = _finite_optional(min_red, "min_red")
        maximum_red = _finite_optional(max_red, "max_red")
        red_active = minimum_red is not None or maximum_red is not None
        minimum_margin = _finite_optional(
            min_boiling_point_margin_c, "min_boiling_point_margin_c",
        )
        if minimum is not None and maximum is not None and minimum > maximum:
            raise _InputError(
                "invalid_solubility_range",
                "min_solubility_pct cannot exceed max_solubility_pct.",
                min_solubility_pct=minimum, max_solubility_pct=maximum,
            )
        if (
            minimum_red is not None
            and maximum_red is not None
            and minimum_red > maximum_red
        ):
            raise _InputError(
                "invalid_red_range",
                "min_red cannot exceed max_red.",
                min_red=minimum_red, max_red=maximum_red,
            )
        if not isinstance(require_atmospheric, bool):
            raise _InputError(
                "invalid_require_atmospheric",
                "require_atmospheric must be true or false.",
                supplied_value=require_atmospheric,
            )
        if not isinstance(descending, bool):
            raise _InputError(
                "invalid_descending", "descending must be true or false.",
                supplied_value=descending,
            )
        if not isinstance(order_by, str) or order_by.strip() not in _ORDER_FIELDS:
            raise _InputError(
                "invalid_order_by",
                "order_by must be solubility, boiling_point_margin, or temperature.",
                supplied_value=order_by, available_orderings=sorted(_ORDER_FIELDS),
            )
        ordering = order_by.strip()
        limit = _page_integer(top_k, "top_k", minimum=1)
        start = _page_integer(offset, "offset", minimum=0)

        polymer_universe = sorted(get_available_polymers())
        solvent_universe = sorted(get_available_solvents())
        temperature_universe = list(_grid_nodes())
        selected_polymers, all_polymers, duplicate_polymers = _name_axis(
            polymers,
            axis="polymers",
            universe=polymer_universe,
            resolver=resolve_polymer,
            expander=expand_polymer_identity,
        )
        selected_solvents, all_solvents, duplicate_solvents = _name_axis(
            solvents,
            axis="solvents",
            universe=solvent_universe,
            resolver=resolve_solvent,
            unresolved_detail=_solvent_resolution_detail,
            available_count=len(_available_solvents()),
        )
        if not all_solvents:
            _require_solvents_in_scope(selected_solvents)
        selected_temperatures, all_temperatures, duplicate_temperatures = (
            _temperature_axis(temperatures, temperature_universe)
        )
    except _InputError as error:
        no_rows = {} if error.code == "solvent_not_in_scope" else {"total": 0, "offset": offset, "returned": 0}
        return tool_error(_TOOL, str(error), error_code=error.code, **no_rows, **error.detail)

    grid_rows = _fetch_grid_rows(
        selected_polymers, selected_solvents, selected_temperatures,
    )
    selected_cell_count = (
        len(selected_polymers) * len(selected_solvents) * len(selected_temperatures)
    )
    stored_cell_count = len(grid_rows)
    missing_cell_count = selected_cell_count - stored_cell_count
    assert missing_cell_count >= 0

    rejected_measurements: Counter[str] = Counter()
    evaluable_rows: list[dict[str, Any]] = []
    solvent_context: dict[str, tuple[str, float | None, str]] = {}
    for (
        polymer, solvent, temperature_c, solubility_pct, is_valid,
        invalid_reason, source_table,
    ) in grid_rows:
        if not is_valid:
            rejected_measurements[str(invalid_reason or "invalid")] += 1
            continue
        polymer_key = str(polymer)
        solvent_key = str(solvent)
        if solvent_key not in solvent_context:
            boiling_point = get_boiling_point(solvent_key)
            hazard = get_solvent_hazard_framing(solvent_key)
            solvent_context[solvent_key] = (
                canonical_solvent_name(solvent_key),
                None if boiling_point is None else float(boiling_point),
                str(hazard.get("ghs_signal_word") or "unknown"),
            )
        solvent_name, boiling_point, signal_word = solvent_context[solvent_key]
        temperature = float(temperature_c)
        solubility = float(solubility_pct)
        margin = None if boiling_point is None else boiling_point - temperature
        evaluable_rows.append({
            "polymer": polymer_key,
            "solvent": solvent_key,
            "solvent_name": solvent_name,
            "temperature_c": temperature,
            "solubility_pct": solubility,
            "boiling_point_c": boiling_point,
            "boiling_point_margin_c": margin,
            "atmospheric_operation": None if margin is None else margin > 0.0,
            "ghs_signal_word": signal_word,
            "is_clipped": solubility >= 100.0,
            "clip_limit_wt_percent": 100.0,
            "source_table": str(source_table),
        })

    red_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    hsp_catalog_coverage: dict[str, int] = {}
    if red_active:
        interaction_radii = _hsp_interaction_radii()
        red_source_rows, hsp_catalog_coverage = _fetch_red_source_rows(
            selected_polymers, selected_solvents,
        )
        for (
            polymer, solvent, hsp_polymer_row_id, hsp_solvent_row_id,
            hsp_polymer_name, hsp_solvent_name, polymer_route, solvent_route,
            red, ra,
        ) in red_source_rows:
            polymer_source_id = int(hsp_polymer_row_id)
            if polymer_source_id not in interaction_radii:
                raise RuntimeError(
                    f"HSP polymer row {polymer_source_id} has no interaction radius"
                )
            red_by_pair.setdefault((str(polymer), str(solvent)), []).append({
                "red": float(red),
                "ra": float(ra),
                "r0": interaction_radii[polymer_source_id],
                "hsp_source_id": {
                    "polymer_row_id": polymer_source_id,
                    "solvent_row_id": int(hsp_solvent_row_id),
                },
                "hsp_polymer_row_id": polymer_source_id,
                "hsp_solvent_row_id": int(hsp_solvent_row_id),
                "hsp_polymer_name": str(hsp_polymer_name),
                "hsp_solvent_name": str(hsp_solvent_name),
                "hsp_polymer_identity_route": str(polymer_route),
                "hsp_solvent_identity_route": str(solvent_route),
            })

    qualifying_red_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if red_active:
        for pair, candidates in red_by_pair.items():
            qualifying_red_by_pair[pair] = [
                candidate for candidate in candidates
                if (
                    minimum_red is None or candidate["red"] >= minimum_red
                ) and (
                    maximum_red is None or candidate["red"] <= maximum_red
                )
            ]

    exclusion_counts = {
        "below_min_solubility_pct": 0,
        "above_max_solubility_pct": 0,
        "failed_atmospheric_requirement": 0,
        "unknown_boiling_point_for_atmospheric_requirement": 0,
        "below_min_boiling_point_margin_c": 0,
        "unknown_boiling_point_for_margin_requirement": 0,
        "failed_any_constraint": 0,
    }
    if red_active:
        exclusion_counts.update({
            "thermodynamic_cells_without_red": 0,
            "thermodynamic_cells_without_qualifying_red_source_record": 0,
            "red_source_record_pairs_below_min_red": 0,
            "red_source_record_pairs_above_max_red": 0,
        })
    qualified: list[dict[str, Any]] = []
    qualified_thermodynamic_cell_count = 0
    for row in evaluable_rows:
        failed = False
        if minimum is not None and row["solubility_pct"] < minimum:
            exclusion_counts["below_min_solubility_pct"] += 1
            failed = True
        if maximum is not None and row["solubility_pct"] > maximum:
            exclusion_counts["above_max_solubility_pct"] += 1
            failed = True
        if require_atmospheric and row["atmospheric_operation"] is not True:
            exclusion_counts["failed_atmospheric_requirement"] += 1
            if row["boiling_point_c"] is None:
                exclusion_counts[
                    "unknown_boiling_point_for_atmospheric_requirement"
                ] += 1
            failed = True
        if minimum_margin is not None and (
            row["boiling_point_margin_c"] is None
            or row["boiling_point_margin_c"] < minimum_margin
        ):
            exclusion_counts["below_min_boiling_point_margin_c"] += 1
            if row["boiling_point_margin_c"] is None:
                exclusion_counts[
                    "unknown_boiling_point_for_margin_requirement"
                ] += 1
            failed = True
        red_candidates: list[dict[str, Any]] = []
        qualifying_red_candidates: list[dict[str, Any]] = []
        if red_active:
            pair = (row["polymer"], row["solvent"])
            red_candidates = red_by_pair.get(pair, [])
            qualifying_red_candidates = qualifying_red_by_pair.get(pair, [])
            if not red_candidates:
                exclusion_counts["thermodynamic_cells_without_red"] += 1
                failed = True
            elif not qualifying_red_candidates:
                exclusion_counts[
                    "thermodynamic_cells_without_qualifying_red_source_record"
                ] += 1
                failed = True
            if minimum_red is not None:
                exclusion_counts["red_source_record_pairs_below_min_red"] += sum(
                    candidate["red"] < minimum_red for candidate in red_candidates
                )
            if maximum_red is not None:
                exclusion_counts["red_source_record_pairs_above_max_red"] += sum(
                    candidate["red"] > maximum_red for candidate in red_candidates
                )
        if failed:
            exclusion_counts["failed_any_constraint"] += 1
        elif red_active:
            qualified_thermodynamic_cell_count += 1
            qualified.extend(
                {**row, **candidate} for candidate in qualifying_red_candidates
            )
        else:
            qualified.append(row)

    total = len(qualified)
    if red_active:
        assert (
            qualified_thermodynamic_cell_count
            + exclusion_counts["failed_any_constraint"]
            == len(evaluable_rows)
        )
    else:
        assert total + exclusion_counts["failed_any_constraint"] == len(evaluable_rows)
    _sort_rows(qualified, _ORDER_FIELDS[ordering], descending)
    page = qualified[start:start + limit]
    returned = len(page)
    assert returned <= limit
    assert total >= returned
    has_more = start + returned < total

    measurement_rejected_count = sum(rejected_measurements.values())
    unavailable_cell_count = missing_cell_count + measurement_rejected_count
    assert selected_cell_count == len(evaluable_rows) + unavailable_cell_count

    constraints = {
        "min_solubility_pct": minimum,
        "max_solubility_pct": maximum,
        "require_atmospheric": require_atmospheric,
        "min_boiling_point_margin_c": minimum_margin,
    }
    red_response: dict[str, Any] = {}
    if red_active:
        constraints.update({"min_red": minimum_red, "max_red": maximum_red})
        solubility_pairs = {
            (row["polymer"], row["solvent"]) for row in evaluable_rows
        }
        solubility_solvents = {solvent for _, solvent in solubility_pairs}
        red_pairs = set(red_by_pair)
        red_solvents = {solvent for _, solvent in red_pairs}
        both_pairs = solubility_pairs & red_pairs
        both_solvents = {solvent for _, solvent in both_pairs}
        qualifying_red_pairs = {
            pair for pair, candidates in qualifying_red_by_pair.items() if candidates
        }
        qualifying_both_pairs = solubility_pairs & qualifying_red_pairs
        qualifying_both_solvents = {
            solvent for _, solvent in qualifying_both_pairs
        }
        result_solvents = {row["solvent"] for row in qualified}
        red_response = {
            "result_grain": "thermodynamic_cell_x_hsp_source_record_pair",
            "red_constraint_semantics": {
                "quantifier": "per_hsp_source_record",
                "bounds_are_inclusive": True,
                "distinct_solvent_inclusion_rule": (
                    "at_least_one_published_hsp_source_record_pair_satisfies_bounds"
                ),
                "scope_warning": (
                    "A qualifying solvent does not imply that every mapped HSP grade "
                    "satisfies the RED bounds."
                ),
            },
            "red_join_coverage": {
                "requested_solvent_count": len(selected_solvents),
                "solvents_with_red_count": len(red_solvents),
                "solvents_with_solubility_count": len(solubility_solvents),
                "solvents_with_both_count": len(both_solvents),
                "solvents_with_qualifying_red_and_solubility_count": len(
                    qualifying_both_solvents
                ),
                "requested_polymer_count": len(selected_polymers),
                "polymers_with_red_count": len({polymer for polymer, _ in red_pairs}),
                "requested_polymer_solvent_pair_count": (
                    len(selected_polymers) * len(selected_solvents)
                ),
                "pairs_with_red_count": len(red_pairs),
                "pairs_with_solubility_count": len(solubility_pairs),
                "pairs_with_both_count": len(both_pairs),
            },
            "hsp_catalog_coverage": {
                **hsp_catalog_coverage,
                "thermodynamic_polymer_count": len(polymer_universe),
                "grid_solvent_count": len(solvent_universe),
            },
            "qualified_thermodynamic_cell_count": qualified_thermodynamic_cell_count,
            "qualifying_joined_row_count": total,
            "distinct_qualifying_solvent_count": len(result_solvents),
            "red_unmatched_row_policy": "excluded_with_explicit_coverage_and_reason_counts",
            "red_unmatched_reason": "no_reviewed_hsp_identity_match",
            "hsp_units": {"red": "dimensionless", "ra": "MPa^0.5", "r0": "MPa^0.5"},
            "red_temperature_dependent": False,
            "red_evidence_class": "qualitative_hansen_compatibility",
            "exclusion_count_grains": {
                "thermodynamic_cells": [
                    "thermodynamic_cells_without_red",
                    "thermodynamic_cells_without_qualifying_red_source_record",
                    "failed_any_constraint",
                ],
                "hsp_source_record_pairs": [
                    "red_source_record_pairs_below_min_red",
                    "red_source_record_pairs_above_max_red",
                ],
            },
        }

    return tool_success(
        _TOOL,
        display=_display(page),
        results=page,
        total=total,
        offset=start,
        returned=returned,
        top_k=limit,
        has_more=has_more,
        next_offset=(start + returned if has_more else None),
        order_by=ordering,
        descending=descending,
        constraints=constraints,
        selection={
            "polymers": None if all_polymers else selected_polymers,
            "solvents": None if all_solvents else selected_solvents,
            "temperatures_c": None if all_temperatures else selected_temperatures,
            "polymer_count": len(selected_polymers),
            "solvent_count": len(selected_solvents),
            "temperature_count": len(selected_temperatures),
            "duplicate_polymers_removed": duplicate_polymers,
            "duplicate_solvents_removed": duplicate_solvents,
            "duplicate_temperatures_removed": duplicate_temperatures,
        },
        selected_cell_count=selected_cell_count,
        stored_cell_count=stored_cell_count,
        evaluable_cell_count=len(evaluable_rows),
        unavailable_cell_count=unavailable_cell_count,
        unavailable_counts={
            "off_grid_temperature": 0,
            "not_measured": missing_cell_count,
            "measurement_rejected": measurement_rejected_count,
            "measurement_rejected_by_reason": dict(sorted(rejected_measurements.items())),
        },
        exclusion_counts=exclusion_counts,
        exclusion_counts_are_independent_predicate_failures=True,
        solubility_unit="wt_pct_solution_concentration",
        **red_response,
        **solvent_scope_stamp(),
    )
