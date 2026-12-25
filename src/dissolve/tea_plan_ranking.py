"""The routes of one separation plan ranked again, by safety, greenness or solvent volume."""

from __future__ import annotations

import hashlib
import json
import math
import os
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .tea_handles import _load_plan
from .tea_results import _mark_ties
from .tea_schema import _ScenarioInputError, _key, _not_applicable_in_source


_PLANNER_SORT_OBJECTIVES = {
    "min_stage_g_score": "max",
    "bottleneck_selectivity_pct": "max",
    "peak_temperature_c": "min",
    "max_stage_chem21_safety": "min",
    "max_stage_chem21_worst": "min",
    "max_stage_specific_volume_l_per_kg": "min",
}
# "max_stage_chem21" is the default CHEM21 rerank: worst of S/H/E per stage,
# packed Table 6 band-then-max. Resolved to the canonical key before validation,
# so the direction map itself is unchanged and the alias is not a third objective.
_PLANNER_OBJECTIVE_ALIASES = {
    "max_stage_chem21": "max_stage_chem21_worst",
    "max_stage_specific_volume": "max_stage_specific_volume_l_per_kg",
}

# --- specific volume: a TEA *proxy*, never a cost. ----------------------------
# Evidence (TEA_RERANK_SPEC v1 §12.8 campaign, re-derived on the validated
# table): on one plant (LDPE / 120 C / C2, 56 priced solvents, 51 with an
# effective density) spearman(1/rho, MSP) = +0.9925, pairwise concordance 97.0%,
# tier-1-only rho +0.990 (n=41). Mechanism: at fixed mass throughput volumetric
# flow scales as 1/rho -> vessel size -> TCI -> MSP (spearman(1/rho, TCI) = +0.9937).
# NOT established on a second plant yet; the payload says so.
_DENSITY_TABLE_DEFAULT = Path(str(files("dissolve").joinpath("data/density_validated.duckdb")))
_DENSITY_TABLE_CONTENT_DIGEST = (
    "cc0374d44c6c7a595b83e7636c69416d8420523aa90b745a173a140d6f2b026d"
)
_SPECIFIC_VOLUME_AXIS = {
    "basis": "density_validated content_digest " + _DENSITY_TABLE_CONTENT_DIGEST[:16],
    "is_cost_metric": False,
    "quantity": "1000 / rho_liquid(298.15 K) in L/kg; route value = max over stages",
    "evidence_plant": "LDPE / 120 C / C2 / 20 kt-yr / 3 wt% (TEA_RERANK_SPEC.v1 s12.8)",
    "evidence_spearman_msp": 0.9925,
    "evidence_n": 51,
    "evidence_pairwise_concordance": 0.970,
    "evidence_tier1_only_spearman": 0.990,
    "second_plant": (
        "PS/80C/C1 runA measured 2026-08-30: rho(sv,MSP)=+0.881, rho(sv,TCI)=+0.930, "
        "concordance 86.5% on the n=29 BP>85C cohort (T-clip impossible) — BELOW the "
        "pre-registered 90% bar; 91.3% on all 49 incl. T-unverified low-boilers. "
        "Mechanism replicates; generalisation partial; screening-grade only."
    ),
    # table_coverage is DERIVED from the loaded table at stamp time (never
    # hardcoded): a codex crossed read caught the previous literal misclassifying
    # the two non-solid refusals. A stamp that can drift from its table is not
    # evidence.
    "weak_cohort": "predicted-tier (MMSNM0) densities carry ~3% error; 17.2% of solvent pairs are within that margin",
}


class DensityTableRefuse(_ScenarioInputError):
    """The validated density table is missing, or is not the one pinned here."""


@lru_cache(maxsize=1)
def _density_table() -> dict[str, Any]:
    """Load the validated density table, refusing unless its content digest
    re-derives to the pinned constant (a stored digest is not evidence)."""
    import duckdb
    path = Path(os.environ.get("DISSOLVE_DENSITY_TABLE") or _DENSITY_TABLE_DEFAULT)
    if not path.is_file():
        raise DensityTableRefuse(
            f"validated density table missing at {path}", error_code="density_table_missing", path=str(path),
        )
    con = duckdb.connect(str(path), read_only=True)
    try:
        cols = [c[0] for c in con.execute("DESCRIBE density_validated").fetchall()]
        rows = con.execute("SELECT * FROM density_validated ORDER BY interp_key").fetchall()
        meta = con.execute(
            "SELECT key, value FROM density_metadata WHERE key <> 'content_digest' ORDER BY key"
        ).fetchall()
    finally:
        con.close()
    digest = hashlib.sha256(json.dumps([rows, meta], default=str, sort_keys=True).encode()).hexdigest()
    if digest != _DENSITY_TABLE_CONTENT_DIGEST:
        raise DensityTableRefuse(
            "validated density table content digest mismatch", error_code="density_table_digest_mismatch",
            path=str(path), digest=digest, expected=_DENSITY_TABLE_CONTENT_DIGEST,
        )
    by_key: dict[str, dict[str, Any]] = {}
    by_cas: dict[str, dict[str, Any]] = {}
    for row in rows:
        rec = dict(zip(cols, row))
        by_key[str(rec["interp_key"])] = rec
        if rec.get("cas_number"):
            by_cas[str(rec["cas_number"]).strip()] = rec
    verdict_counts: dict[str, int] = {}
    verdict_idx = cols.index("verdict")
    effective_idx = cols.index("rho_effective_kg_m3")
    n_effective = 0
    for row in rows:
        verdict_counts[str(row[verdict_idx])] = verdict_counts.get(str(row[verdict_idx]), 0) + 1
        if row[effective_idx] is not None:
            n_effective += 1
    coverage = (
        f"{n_effective} of {len(rows)} admitted solvents; refused: "
        + ", ".join(f"{count} {name}" for name, count in sorted(verdict_counts.items())
                    if name not in ("validated", "predicted"))
    )
    return {"by_key": by_key, "by_cas": by_cas, "digest": digest,
            "coverage": coverage, "verdict_counts": verdict_counts}


def _density_row(solvent: Any) -> tuple[dict[str, Any] | None, str]:
    """(row, reason). reason is '' when a row with an effective density exists."""
    from .safety import _key, _local_properties
    table = _density_table()
    name = str(solvent or "").strip()
    if not name:
        return None, "solvent_unresolved"
    try:
        props = _local_properties(name) or {}
    except Exception:
        props = {}
    cas = str(props.get("cas_number") or "").strip()
    row = table["by_cas"].get(cas) if cas else None
    if row is None:
        row = table["by_key"].get(_key(name)) or table["by_key"].get(name.casefold())
    if row is None:
        return None, "density_not_in_validated_table"
    if row.get("rho_effective_kg_m3") is None:
        return row, f"density_unresolved:{row.get('verdict')}"
    return row, ""


def _stage_specific_volume(item: dict[str, Any]) -> float | None:
    raw = item.get("specific_volume_l_per_kg")
    if raw is None and item.get("solvent"):
        row, reason = _density_row(item.get("solvent"))
        raw = None if reason else row["specific_volume_l_per_kg"]
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def _planner_specific_volume_exclusions(routes: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for route in routes:
        for item in route.get("steps") or []:
            if not isinstance(item, dict) or item.get("specific_volume_l_per_kg") is not None:
                continue
            _row, reason = _density_row(item.get("solvent"))
            if reason:
                out.append({"route_rank": route.get("rank"), "solvent": item.get("solvent"), "reason": reason})
    return out

_PLANNER_PARETO_X = "bottleneck_selectivity_pct"
_PLANNER_PARETO_Y = "min_stage_g_score"
_PLANNER_PARETO_UNITS = {
    "bottleneck_selectivity_pct": "percentage_points",
    "min_stage_g_score": "dimensionless",
}


def _finite_or_none(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _stage_g_score(item: dict[str, Any]) -> float | None:
    return _finite_or_none(item.get("g_score"))


def _stage_chem21_safety(item: dict[str, Any]) -> float | None:
    raw = item.get("chem21_safety_score")
    if raw is None and item.get("solvent"):
        from .safety import score_chem21_she
        raw = score_chem21_she(str(item["solvent"])).get("chem21_safety_score")
    return _finite_or_none(raw)


def _stage_chem21_worst(item: dict[str, Any]) -> float | None:
    from .safety import _chem21_worst, score_chem21_she
    raw = item.get("chem21_worst")
    if raw is None:
        safety_score = item.get("chem21_safety_score")
        health = item.get("chem21_health_score")
        environment = item.get("chem21_environment_score")
        if None in (safety_score, health, environment):
            if item.get("solvent"):
                raw = _chem21_worst(score_chem21_she(str(item["solvent"])))
        else:
            try:
                raw = _chem21_worst({
                    "chem21_safety_score": safety_score,
                    "chem21_health_score": health,
                    "chem21_environment_score": environment,
                })
            except (TypeError, ValueError):
                raw = None
    return _finite_or_none(raw)


# The per-stage value behind each safety or greenness objective. A stage without one is unresolved: the route is
# then ranked after the routes whose every stage has a value, because a missing score never counts in an option's
# favour (an unscored solvent would otherwise make its route look safer or greener than it is).
_STAGE_VALUES = {
    "min_stage_g_score": _stage_g_score,
    "max_stage_chem21_safety": _stage_chem21_safety,
    "max_stage_chem21_worst": _stage_chem21_worst,
    "max_stage_specific_volume_l_per_kg": _stage_specific_volume,
}


def _stage_values(steps: Any, stage_value: Callable[[dict[str, Any]], float | None]) -> list[float]:
    """Every stage's value, or none when a stage has no value: a route is as safe or as green as its worst stage,
    and an unscored stage leaves that unknown (an aggregate over the scored stages alone would flatter the route)."""
    values = [stage_value(item) for item in steps or [] if isinstance(item, dict)]
    return [] if any(value is None for value in values) else values


def _route_step_summary(route: dict[str, Any]) -> dict[str, Any]:
    from .separation import route_step_summary  # imported here, as the stage helpers above import safety
    return route_step_summary(route)


def _route_least_safe_stage(route: dict[str, Any]) -> dict[str, Any]:
    """The CHEM21 band and worst score of the route's least safe stage. max_stage_chem21_worst is only the sort key
    (10 × band ordinal + the highest of Safety, Health and Environment), not a score to report."""
    from .safety import _CHEM21_BAND_ORDINAL
    keys = _stage_values(route.get("steps"), _stage_chem21_worst)
    if not keys:
        return {"chem21_least_safe_band": None, "chem21_least_safe_worst_score": None}
    key = int(max(keys))
    ordinal = (key - 1) // 10
    band = next(name for name, value in _CHEM21_BAND_ORDINAL.items() if value == ordinal)
    return {"chem21_least_safe_band": band, "chem21_least_safe_worst_score": key - 10 * ordinal}


def _planner_unresolved_stages(route: dict[str, Any], objective: str) -> int:
    """How many of the route's stages have no value for a safety or greenness objective (0 for other objectives)."""
    stage_value = _STAGE_VALUES.get(objective)
    if stage_value is None:
        return 0
    return sum(1 for item in route.get("steps") or [] if isinstance(item, dict) and stage_value(item) is None)


def _planner_route_metric(route: dict[str, Any], name: str) -> float | None:
    """The route's own value for an objective, else that of its worst stage (None when a stage has none)."""
    value = route.get(name)
    if value is None and name in _STAGE_VALUES:
        stages = _stage_values(route.get("steps"), _STAGE_VALUES[name])
        worst = min if _PLANNER_SORT_OBJECTIVES[name] == "max" else max
        value = worst(stages) if stages else None
    return _finite_or_none(value)


def _planner_pareto_quality(
    landscape: Sequence[dict[str, Any]],
    frontier: Sequence[dict[str, Any]],
    x_key: str,
    y_key: str,
) -> dict[str, Any]:
    """§9.2.2 quality block on planner_routes pareto. Both axes are thermo/greenness maxima (bottleneck selectivity,
    minimum stage G), so the x extreme is the best_x point (most selective), never a cost: nothing here is "cheapest"."""
    from .tea_ranking import axis_span

    n_landscape = len(landscape)
    n_frontier = len(frontier)
    fraction = (n_frontier / n_landscape) if n_landscape else None
    spans = (
        {
            x_key: axis_span([float(point[x_key]) for point in landscape]),
            y_key: axis_span([float(point[y_key]) for point in landscape]),
        }
        if landscape else {}
    )
    if not frontier:
        return {
            "frontier_fraction": fraction,
            "sparse_frontier": False,
            "best_x_equals_best_y": False,
            "axis_spans": spans,
            "best_x_point": None,
            "knee_status": "not_calculated_no_comparable_designs",
            "frontier_tradeoff": None,
        }
    best_x = max(frontier, key=lambda point: float(point[x_key]))
    best_y = max(frontier, key=lambda point: float(point[y_key]))
    equals = best_x is best_y or (
        float(best_x[x_key]) == float(best_y[x_key])
        and float(best_x[y_key]) == float(best_y[y_key])
    )
    knee_status = "interior_tradeoff" if n_frontier > 2 and not equals else "endpoint_only_no_interior_knee"
    tradeoff = None
    if n_frontier >= 2 and not equals:
        x_at_best_x = float(best_x[x_key])
        y_at_best_x = float(best_x[y_key])
        x_at_best_y = float(best_y[x_key])
        y_at_best_y = float(best_y[y_key])
        delta_y = y_at_best_y - y_at_best_x
        tradeoff = {
            "x_metric": x_key,
            "y_metric": y_key,
            "x_direction": "max",
            "y_direction": "max",
            "x_units": _PLANNER_PARETO_UNITS[x_key],
            "y_units": _PLANNER_PARETO_UNITS[y_key],
            "x_at_best_x": x_at_best_x,
            "y_at_best_x": y_at_best_x,
            "x_at_best_y": x_at_best_y,
            "y_at_best_y": y_at_best_y,
            "delta_x": x_at_best_y - x_at_best_x,
            "delta_y": delta_y,
            "delta_y_percent": (
                100.0 * delta_y / y_at_best_x if y_at_best_x else None
            ),
        }
        if x_at_best_x > 0:
            tradeoff["x_ratio"] = x_at_best_y / x_at_best_x
    return {
        "frontier_fraction": fraction,
        "sparse_frontier": n_frontier == 1 or equals,
        "best_x_equals_best_y": equals,
        "axis_spans": spans,
        "best_x_point": dict(best_x),
        "knee_status": knee_status,
        "frontier_tradeoff": tradeoff,
    }


def _planner_route_point(
    route: dict[str, Any],
    *,
    handle: str,
    original_rank: int,
    new_rank: int,
    objective: str | None,
    x_metric: str | None,
    y_metric: str | None,
) -> dict[str, Any]:
    point = {
        "original_thermo_rank": original_rank,
        "rank": new_rank,
        "row_id": original_rank,
        "handle": handle,
        "sequence": list(route.get("sequence") or []),
        "solvent_mapping": dict(route.get("solvent_mapping") or {}),
        "complete": bool(route.get("complete")),
        "bottleneck_selectivity_pct": route.get("bottleneck_selectivity_pct"),
        "min_stage_g_score": _planner_route_metric(route, "min_stage_g_score"),
        "peak_temperature_c": route.get("peak_temperature_c"),
        **_route_step_summary(route),
        "safety_standing": {"status": "not_requested"},
    }
    if objective is not None:
        point["objective"] = objective
        point["objective_direction"] = _PLANNER_SORT_OBJECTIVES[objective]
        point[objective] = _planner_route_metric(route, objective)
    if x_metric is not None:
        point["x_metric"] = x_metric
        point[x_metric] = _planner_route_metric(route, x_metric)
    if y_metric is not None:
        point["y_metric"] = y_metric
        point[y_metric] = _planner_route_metric(route, y_metric)
    if "max_stage_chem21_worst" in {objective, x_metric, y_metric}:
        point["chem21_ranking_rule"] = "table6_band_then_max"
        point.update(_route_least_safe_stage(route))
    if objective == "max_stage_specific_volume_l_per_kg":
        point["specific_volume_rule"] = "max_stage_1000_over_rho_25C"
        point["specific_volume_is_cost_metric"] = False
        # A stage without an effective density leaves the route's value unknown; it ranks after the routes whose
        # every stage has one, as a CHEM21 or G-score route with an unscored stage does.
        point["specific_volume_unresolved_stages"] = sum(
            1 for item in (route.get("steps") or [])
            if isinstance(item, dict) and item.get("specific_volume_l_per_kg") is None
            and _density_row(item.get("solvent"))[1]
        )
    return point


def _planner_grouping(exact: Mapping[str, Any]) -> dict[str, Any]:
    """Held identity of the plan. polymer_grouping stays process_rows-only."""
    grouping: dict[str, Any] = {
        "polymers": list(exact.get("polymers") or []),
        "breadth": exact.get("breadth"),
        "branch_rule": str(exact.get("branch_rule") or "count"),
    }
    fractions = exact.get("feed_mass_fractions")
    if isinstance(fractions, dict):
        grouping["feed_mass_fractions"] = dict(fractions)
    return grouping


def _check_planner_request(
    operation: str, objective: Any, x_metric: Any, y_metric: Any, process_row_fields: Mapping[str, Any],
) -> None:
    """Refuse what only the ranking of process rows takes, and the arguments of the other operation."""
    source = "planner_routes"
    inapplicable = [name for name, value in process_row_fields.items() if value not in (None, "", [])]
    if inapplicable:
        raise _not_applicable_in_source(
            source, "those fields are not applicable on source=planner_routes", inapplicable_fields=inapplicable,
        )
    if operation in {"optimum", "epsilon"}:
        raise _not_applicable_in_source(
            source, "optimum and epsilon are not legal on source=planner_routes", operation=operation,
        )
    if operation not in {"sort", "pareto_dominance"}:
        raise _not_applicable_in_source(
            source, "operation must be sort or pareto_dominance on planner_routes.", operation=operation,
        )
    if operation == "pareto_dominance" and objective is not None:
        raise _not_applicable_in_source(
            source, "objective is not applicable on source=planner_routes operation=pareto_dominance",
            operation=operation, inapplicable_fields=["objective"],
        )
    axes = [name for name, value in (("x_metric", x_metric), ("y_metric", y_metric)) if value is not None]
    if operation == "sort" and axes:
        raise _not_applicable_in_source(
            source, "x_metric and y_metric are not applicable on source=planner_routes operation=sort",
            operation=operation, inapplicable_fields=axes,
        )


def _planner_objective(objective: Any) -> str:
    if objective is None or str(objective).strip() == "":
        raise _ScenarioInputError(
            "source=planner_routes operation=sort requires objective",
            error_code="missing_objective", source="planner_routes",
        )
    name = str(objective).strip()
    name = _PLANNER_OBJECTIVE_ALIASES.get(name, name)
    if name not in _PLANNER_SORT_OBJECTIVES:
        raise _not_applicable_in_source(
            "planner_routes", "objective is not applicable on source=planner_routes", requested=name,
        )
    return name


def _sort_planner_routes(routes: list[dict[str, Any]], handle: str, objective: str) -> dict[str, Any]:
    direction = _PLANNER_SORT_OBJECTIVES[objective]
    density_fields: dict[str, Any] = {}
    if objective == "max_stage_specific_volume_l_per_kg":
        density_fields = {
            "specific_volume_axis": {**_SPECIFIC_VOLUME_AXIS, "table_coverage": _density_table()["coverage"]},
            "specific_volume_excluded_routes": _planner_specific_volume_exclusions(routes),
        }

    def sort_key(route: dict[str, Any]) -> tuple[Any, ...]:
        value = _planner_route_metric(route, objective)
        incomplete = _planner_unresolved_stages(route, objective) > 0
        original = int(route.get("rank") or 0)
        if value is None:
            return (True, incomplete, 0.0, original)
        return (False, incomplete, -value if direction == "max" else value, original)

    ranked = sorted(routes, key=sort_key)
    points = [
        _planner_route_point(
            route,
            handle=handle,
            original_rank=int(route.get("rank") or index),
            new_rank=index,
            objective=objective,
            x_metric=None,
            y_metric=None,
        )
        for index, route in enumerate(ranked, 1)
    ]
    if objective in _STAGE_VALUES:
        for route, point in zip(ranked, points):
            point["unresolved_stages"] = _planner_unresolved_stages(route, objective)
        _mark_ties(points, objective)
    return {
        "analysis_type": "planner_routes_landscape",
        "source": "planner_routes",
        "operation": "sort",
        "objective": objective,
        "objective_direction": direction,
        "landscape_points": points,
        "n_landscape_points": len(points),
        "n_returned": len(points),
        **density_fields,
    }


def _planner_pareto_axes(x_metric: Any, y_metric: Any) -> tuple[str, str]:
    x_axis = str(x_metric).strip() if x_metric is not None else _PLANNER_PARETO_X
    y_axis = str(y_metric).strip() if y_metric is not None else _PLANNER_PARETO_Y
    if {x_axis, y_axis} != {_PLANNER_PARETO_X, _PLANNER_PARETO_Y}:
        raise _not_applicable_in_source(
            "planner_routes",
            "pareto axes on source=planner_routes are bottleneck_selectivity_pct and min_stage_g_score",
            x_metric=x_axis, y_metric=y_axis,
        )
    return x_axis, y_axis


def _excluded_planner_route(route: dict[str, Any], missing_axes: list[str]) -> dict[str, Any]:
    return {
        "original_rank": int(route.get("rank") or 0),
        "missing_axes": missing_axes,
        "unresolved_stages": {name: _planner_unresolved_stages(route, name) for name in missing_axes},
        "reason": "no value on " + " and ".join(missing_axes) + ": the route cannot be placed on the frontier",
    }


def _planner_route_frontier(
    routes: list[dict[str, Any]], handle: str, exact: dict[str, Any], x_axis: str, y_axis: str,
) -> dict[str, Any]:
    usable = []
    excluded = []
    for route in routes:
        values = {name: _planner_route_metric(route, name) for name in (x_axis, y_axis)}
        missing = [name for name, value in values.items() if value is None]
        if missing:
            excluded.append(_excluded_planner_route(route, missing))
        else:
            usable.append((route, values[x_axis], values[y_axis]))

    def dominated(item: tuple[Any, float, float]) -> bool:
        return any(
            x >= item[1] and y >= item[2] and (x > item[1] or y > item[2])
            for _route, x, y in usable
        )

    landscape = []
    ordered = sorted(usable, key=lambda item: (-item[1], -item[2], int(item[0].get("rank") or 0)))
    for index, item in enumerate(ordered, 1):
        route = item[0]
        point = _planner_route_point(
            route,
            handle=handle,
            original_rank=int(route.get("rank") or index),
            new_rank=index,
            objective=None,
            x_metric=x_axis,
            y_metric=y_axis,
        )
        point["is_frontier"] = not dominated(item)
        landscape.append(point)
    frontier = [point for point in landscape if point["is_frontier"]]
    return {
        "analysis_type": "planner_routes_landscape",
        "source": "planner_routes",
        "operation": "pareto_dominance",
        "x_metric": x_axis,
        "y_metric": y_axis,
        "landscape_points": landscape,
        "frontier_points": frontier,
        "n_landscape_points": len(landscape),
        "n_frontier_points": len(frontier),
        "n_routes_considered": len(routes),
        "excluded_routes": excluded,
        "grouping": _planner_grouping(exact),
        **_planner_pareto_quality(landscape, frontier, x_axis, y_axis),
    }


def _rank_planner_routes(
    *, operation: str, handle: Any, objective: Any, x_metric: Any, y_metric: Any, process_row_fields: Mapping[str, Any],
) -> dict[str, Any]:
    """The answer to a rerank of the routes of a stored plan."""
    _check_planner_request(operation, objective, x_metric, y_metric, process_row_fields)
    token, exact, routes = _load_plan(handle)
    if operation == "sort":
        return _sort_planner_routes(routes, token, _planner_objective(objective))
    return _planner_route_frontier(routes, token, exact, *_planner_pareto_axes(x_metric, y_metric))
