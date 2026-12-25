"""Adaptive multi-stage separation capability and its isolated specialist."""

from __future__ import annotations

import math
from typing import Any, Literal, NamedTuple, Optional, Sequence

from . import contaminant_removal
from . import contaminant_workbook as contaminant_screens
from . import thermodynamics as thermo
from .contracts import tool_success
from .polymer_screens import ScreenRequest, TargetScreen, read_screen_request, screen_target
from .session import current_tool_session
from .thermodynamics import _atmospheric_exclusion_counts, _temperature_grid
from .tool_inputs import (
    _answers_refusals,
    _feed_names,
    _InputError,
    _temperature_scope,
    _with_solvent_scope,
    normalize_feed_composition,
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
