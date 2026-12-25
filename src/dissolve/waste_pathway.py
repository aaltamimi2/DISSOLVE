"""optimize_waste_pathway: the agent's tool for choosing how to process a mixed plastic feed.

The tool chains three engines. The thermodynamic screen says which solvents and temperatures take each polymer out of
the stream that is left; the TEA/LCA engine costs each such wash; the pathway MILP then picks the wash sequence and the
downstream technology for the residual by profit, emissions or MICRON circularity, or traces the trade-off between two
of them. See waste_pathway_milp.py for the formulation and waste_pathway_data.py for how washes become candidates.
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
from typing import Any, Callable, Literal, Optional

from . import tea, thermodynamics, waste_pathway_data as data_layer, waste_pathway_milp as milp
from . import waste_pathway_plot as plotting
from .contracts import tool_error, tool_success
from .figure_support import _open_file, draw_saved, save_snapshot

_SECONDS_PER_LIVE_STAGE = 15  # measured: a full 8,000 t/yr STRAP simulation takes 13 to 25 s
_FRONT_PAIRS = {name: (x, y) for name, x, y in plotting.PAIRS}  # the two metrics of each front, as its panel shows them
Fronts = dict[str, list[milp.Candidate]]  # each front's pathways, in the order of its first metric
Optima = dict[str, dict[str, Any]]  # what milp.optimize says for each objective
_ASSUMPTIONS = {
    "annualized_capital": "wash total capital investment x capital recovery factor at the plant's own finance rate and term",
    "recovered_mass": "the process model's own recovered share of the target polymer (97% when a result lacks it); "
                      "polymer a wash does not recover stays in the waste stream and goes downstream with the residual",
    "renewable_energy_share": "12% of each wash's energy, the published case study's grid mix",
    "waste_to_disposal": "every kilogram of wash waste generated goes to disposal",
    "emissions_boundary": "gate to gate: the washes' and the downstream technology's emissions, with no credit for recovered "
                          "resin replacing virgin resin or for recovered energy, as in the published case study",
    "circularity": "MICRON five-category index, equal weights; upper bounds are 1.5 times the candidate mean, and "
                   "substitutability runs from zero to the sales of recovering every polymer in the feed",
    "solvent_state": "a solvent whose melting point (PubChem) is above the process's cooling temperature is excluded; a "
                     "solvent with no melting point on file is not checked",
    "washes": "a wash dissolves one polymer; a wash qualifies only if the target reaches {min_solubility_pct:g} wt% in the "
              "solvent, every polymer left in the stream stays at or below {max_retained_pct:g} wt%, and the target falls to 1 "
              "wt% or less once cooled to the process's precipitation temperature (and is dissolved above it)",
    "purity": "the retention limit is a screening criterion: at the process model's solvent-to-polymer ratio it does not "
              "guarantee purity (see retained_pickup_upper_bound_pct_of_product); no product purity is predicted",
    "resale": "after at least one wash, a residual that is a single priced polymer can be sold as that resin (at "
              "residual_resale_price_fraction of the recovered-resin price, 1.0 by default) with no further processing cost; an "
              "unwashed feed is never resold; a result that depends on it carries resale_dependence",
    "circularity_and_solvents": "the MICRON index scales energy, emissions, water and waste by bounds taken over whole pathways, "
                                "so it barely changes with the solvent chosen for a wash (about 0.01 between solvents for the same "
                                "resin) and differs mostly between resins and downstream technologies; compare solvents on "
                                "wash_comparison (energy, emissions, cost, solvent make-up, boiling margin and hazard per kg of resin)",
    "downstream_revenue": "incineration and hydrogen gasification earn $110 per tonne of residual, energy-recovery gasification "
                          "$147.98, landfill and pyrolysis earn nothing (downstream_technologies lists them); incineration and "
                          "gasification have no operating cost in the recovered data",
    "downstream_capital": "only gasification for energy recovery has a recorded capital cost (scaled by residual mass to the power 0.6 "
                          "from 2,400 t); the two hydrogen routes, landfill, incineration and pyrolysis carry none in the recovered "
                          "data (capital_cost_recorded in downstream_technologies), which favors the hydrogen routes over energy "
                          "recovery gasification when they are compared",
    "shredding": "the film is shredded once, by a stand-alone shredder plant sized to the plant's throughput (include_shredder, on by "
                 "default): its minimum selling price is the first wash's feedstock price, a later wash gets feed that is already "
                 "bought and shredded (price zero), and the shredder's own energy and emissions are added to the first wash; with "
                 "include_shredder false every wash keeps the process model's default feedstock price of $0.01 per kg and no "
                 "shredding is costed",
    "multi_wash_costs": "each wash is simulated as a full stand-alone plant sized to its own stream and the pathway cost is the sum, as in "
                        "the published study; a later wash therefore repeats the flat labor charge ($120,000 x 1.9 with burden per "
                        "plant) and the utilities plant (boiler, cooling tower, chilled water: about 35% of a second wash's installed "
                        "equipment in one measured pathway), which one site would share, so multi-wash profits are conservative; "
                        "later_wash_labor_fraction and later_wash_shared_capital_fraction (both off by default) credit that sharing and "
                        "are assumptions when set",
    "transport": "$3.01 per tonne into every wash plus $0.07 per tonne-mile to each downstream site, as in the published case study",
}


def _feed(fractions: dict[str, float]) -> tuple[dict[str, float], dict[str, str]]:
    """Resolve polymer labels to the stored-grid identities and normalize percentages to fractions."""
    if not isinstance(fractions, dict) or not fractions:
        raise ValueError("feed_mass_fractions must name each polymer and its mass fraction")
    resolved: dict[str, float] = {}
    labels: dict[str, str] = {}
    for label, value in fractions.items():
        identity = thermodynamics.resolve_polymer(str(label))
        if identity is None:
            grades = thermodynamics.expand_polymer_identity(str(label))
            if len(grades) > 1:
                raise ValueError(f"{label!r} names several grades ({', '.join(grades)}); say which one")
            raise ValueError(f"polymer {label!r} is not in the thermodynamic grid")
        if identity in resolved:
            raise ValueError(f"{label!r} and another label both resolve to {identity}")
        resolved[identity] = float(value)
        labels[identity] = str(label)
    total = sum(resolved.values())
    if abs(total - 1.0) > 1e-4:
        if total <= 1.0:
            raise ValueError("feed fractions must sum to 1")
        if abs(total - 100.0) > 0.01:
            raise ValueError("feed fractions must sum to 1, or percentages to 100")
        resolved = {k: v / 100.0 for k, v in resolved.items()}
    if any(v <= 0 for v in resolved.values()):
        raise ValueError("every feed fraction must be positive")
    total = sum(resolved.values())
    return {k: v / total for k, v in resolved.items()}, labels  # rounding slack of up to 1e-4 is spread over the feed


def _candidate_row(cand: milp.Candidate) -> dict[str, Any]:
    return {
        "pathway": cand.label,
        "washes": [
            {"wash": i, "polymer": s.polymer, "solvent": s.solvent, "temperature_c": s.temperature_c,
             "capex_usd_per_yr": s.capex_usd_yr, "opex_usd_per_yr": s.opex_usd_yr,
             "gwp_t_co2e_per_yr": s.impacts.gwp_t, "energy_mj_per_yr": s.impacts.energy_mj,
             "recovered_fraction": s.recovered_fraction}
            for i, s in enumerate(cand.pathway.stages, 1)
        ],
        "downstream": {"key": cand.technology.key, "label": cand.technology.label,
                       "residual_t_per_yr": cand.residual_t, "distance_mile": cand.technology.distance_mile},
        "profit_usd_per_yr": cand.profit_usd, "emissions_t_co2e_per_yr": cand.emissions_t,
        "circularity_index": cand.circularity, "circularity_scores": dict(cand.scores),
        "sales_usd_per_yr": cand.sales_usd, "capex_usd_per_yr": cand.capex_usd, "opex_usd_per_yr": cand.opex_usd,
        "transport_usd_per_yr": cand.transport_usd,
    }


def _save_figure_data(problem: milp.PathwayProblem, fronts: Fronts, optima: Optima, common: dict[str, Any],
                      limits: dict[str, Any], selected: milp.Candidate | None, selected_for: str) -> str | None:
    """Write every candidate pathway and the three exact fronts of this request, for scripts/plot_pareto.py.

    The file is the plain result of the request being answered (all candidates, not just the top few), so a user or the
    agent can have the fronts drawn without rerunning anything. Returns the path, or None when the file cannot be written
    (a plotting aid must never fail the optimization).
    """
    def point(c: milp.Candidate) -> dict[str, Any]:
        return {"label": c.label, "washes": [{"polymer": s.polymer, "solvent": s.solvent, "temperature_c": s.temperature_c}
                                              for s in c.pathway.stages],
                "downstream": c.technology.label, "downstream_key": c.technology.key,
                "profit_usd_per_yr": c.profit_usd, "emissions_t_co2e_per_yr": c.emissions_t, "circularity_index": c.circularity}

    return save_snapshot("pathways", "latest.json", {
        "schema": "dissolve.waste-pathway-figure-data.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "request": selected_for,
        "feed": common["feed"], "plant": common["wash_plant"], "basis": common["basis"],
        "downstream_sites": common["downstream_sites_in_words"], "energy_case": common["energy_case"],
        "circularity_upper_bounds": common["circularity_upper_bounds"],
        "candidates": [point(c) for c in problem.candidates],
        "fronts": {name: [c.label for c in front] for name, front in fronts.items()},
        "optima": {name: optimum["candidate"].label for name, optimum in optima.items()},
        "selected": selected.label if selected else None,
        "work_summary": common.get("work_summary"),
        "wash_comparison": common.get("wash_comparison"),
        "warnings": common.get("warnings"),
        **({} if limits == plotting.DEFAULT_LIMITS else {"screen_limits": limits}),
    })


def _work_summary(table: data_layer.StageTable, problem: milp.PathwayProblem, fronts: Fronts, pool: list[str],
                  started: float) -> dict[str, Any]:
    """What the request cost in work, stage by stage: the solvent pool, what each screen let through, the simulations run or
    reused, the routes and candidates built, and the sizes of the three fronts. Counts only; nothing here is a result."""
    washes = table.washes.values()
    live = [wash for wash in washes if wash.engine_mode == "live"]
    shredder = table.shredder or {}
    routes = {cand.pathway.label: len(cand.pathway.stages) for cand in problem.candidates}
    by_washes = Counter(routes.values())
    by_destination = Counter(cand.technology.key for cand in problem.candidates)
    outside = data_layer.solvents_outside_scope()
    return {
        "solvent_pool": {"scope": thermodynamics.resolve_solvent_scope()[0], "costable_in_scope": len(pool),
                         "costable_outside_scope": len(outside)},
        "screens": [dict(item) for item in table.screen_log],
        "polymers_without_wash": sorted({item["polymer"] for item in table.no_option}),
        # live_simulations counts every live wash behind this answer; a repeat call reuses them, so reused_from_earlier_call and
        # simulation_seconds (each wash's own measured run time) keep the repeat from understating the work
        "simulations": {"washes_costed": len(washes), "shredder_runs": int(table.shredder is not None),
                        "live_simulations": len(live) + int(table.shredder is not None),
                        "simulated_in_this_call": sum(not wash.session_reused for wash in live)
                                                  + int(bool(shredder) and not shredder.get("session_reused")),
                        "stored_records": sum(wash.engine_mode == "cache" for wash in washes),
                        "reused_from_earlier_call": sum(wash.session_reused for wash in washes)
                                                    + int(bool(shredder.get("session_reused"))),
                        "failed": len(table.failed),
                        "simulation_seconds": round(sum(wash.wall_seconds for wash in live)
                                                    + float(shredder.get("wall_seconds") or 0.0), 1)},
        "routes": {"total": len(routes), "by_number_of_washes": {str(k): v for k, v in sorted(by_washes.items())}},
        "candidates": {"total": len(problem.candidates), "by_destination": dict(sorted(by_destination.items()))},
        "fronts": {name: len(front) for name, front in fronts.items()},
        "seconds": round(time.monotonic() - started, 1),
    }


def _render_figure(data_file: str | None, *, summary: bool = False) -> dict[str, Any]:
    """Draw the three fronts (or, with ``summary``, the work summary) of the saved request and open the figure for the user."""
    prefix = "summary_figure" if summary else "figure"
    figure, note = draw_saved(
        data_file, "_work.png" if summary else "_fronts.png", plotting.write_summary if summary else plotting.write,
        plotting.__file__, ["--summary"] if summary else [], by_hand=", or run python3 scripts/plot_pareto.py after installing it")
    if figure is None:
        return {f"{prefix}_file": None, f"{prefix}_note": note}
    out = {f"{prefix}_file": str(figure), f"{prefix}_opened": _open_file(figure)}
    if not summary:
        out["figure_table_file"] = str(figure.with_name(f"{figure.stem}.md"))
    return out


def _ranked_row(rank: int, cand: milp.Candidate) -> dict[str, Any]:
    """One line of a ranking: the pathway and its three metrics. The full detail of the winner is in ``selected``."""
    return {"rank": rank, "pathway": cand.label, "profit_usd_per_yr": cand.profit_usd,
            "emissions_t_co2e_per_yr": cand.emissions_t, "circularity_index": cand.circularity}


def _wash_screen(cand: milp.Candidate, table: data_layer.StageTable) -> list[dict[str, Any]]:
    """For each wash of a pathway: what the thermodynamic screen found and where its recovery came from."""
    out: list[dict[str, Any]] = []
    removed: frozenset[str] = frozenset()
    for stage in cand.pathway.stages:
        wash = table.washes[removed, stage.polymer, stage.solvent]
        out.append({"polymer": stage.polymer, "solvent": stage.solvent, **wash.spec.thermo,
                    "recovery_source": wash.recovery_source, "operating_temperature_c": stage.temperature_c,
                    "solvent_indicators": wash.indicators, "safety": data_layer.solvent_hazard(stage.solvent, stage.temperature_c),
                    **wash.qualifications})
        removed = removed | {stage.polymer}
    return out


def _wash_comparison(table: data_layer.StageTable) -> list[dict[str, Any]]:
    """Every costed wash with its solvent-specific figures per kg of recovered resin and its hazard, for comparing solvents.

    The circularity index barely moves with the solvent, so these figures are where solvents differ.
    """
    rows = []
    for wash in table.washes.values():
        stage = wash.stage
        rows.append({"polymer": stage.polymer, "solvent": stage.solvent, "temperature_c": stage.temperature_c,
                     "stream_without": sorted(wash.spec.removed_before), **wash.indicators, **wash.qualifications,
                     "safety": data_layer.solvent_hazard(stage.solvent, stage.temperature_c or 0.0)})
    return sorted(rows, key=lambda r: (r["polymer"], len(r["stream_without"]), r.get("gwp_kg_co2e_per_kg_resin") or 0.0))


def _basis(table: data_layer.StageTable) -> str:
    """What the answer rests on: the TEA basis of its washes, or the thermodynamic screen alone when none was costed."""
    if not table.washes:
        return "cosmo_rs_grid"  # no wash qualified: the answer is the screen plus the downstream technology table
    statuses = {wash.match_status for wash in table.washes.values()}
    modes = {wash.engine_mode for wash in table.washes.values()}
    if "surrogate" in statuses or "screening_estimate" in modes:
        return "tea_screening_analog"
    return "tea_live" if "live" in modes else "tea_cache_exact"


def _shredder_block(table: data_layer.StageTable, included: bool) -> dict[str, Any]:
    """What shredding the film cost, and the feedstock price each wash was run at."""
    if not included:
        return {"included": False, "feedstock_price_usd_per_kg": "the process model's default for every wash"}
    row = table.shredder
    if row is None:
        return {"included": True, "costed": False, "error": table.shredder_error}
    return {"included": True, "costed": True, "capacity_mt_per_yr": row["capacity_t_per_yr"],
            "msp_usd_per_kg_shredded_film": row["msp_usd_per_kg"], "capital_usd": row["tci_usd"],
            "operating_cost_usd_per_yr": row["aoc_usd_per_yr"], "energy_mj_per_kg": row.get("total_energy_mj_per_kg"),
            "gwp_kg_co2e_per_kg": row.get("gwp_kg_co2e_per_kg"),
            "feedstock_price_first_wash_usd_per_kg": row["msp_usd_per_kg"], "feedstock_price_later_washes_usd_per_kg": 0.0}


def _pending_payload(table: data_layer.StageTable) -> list[dict[str, Any]]:
    items = [
        {"removed_before": sorted(s.removed_before), "polymer": s.polymer, "solvent": s.solvent,
         "dissolution_temperature_c": s.temperature_c, "processing_capacity_mt_per_yr": round(s.plant_capacity_t or s.mass_in_t, 3),
         "stream_mass_mt_per_yr": round(s.mass_in_t, 3),
         "target_mass_percent": round(s.target_mass_percent, 3)}
        for s in table.pending
    ]
    if table.shredder_pending:
        items.insert(0, {"removed_before": [], "polymer": "the whole film", "solvent": "(shredding, no solvent)", "shredder": True})
    return items


def _solvent_pool(named: list[str] | None) -> tuple[list[str], list[str]]:
    """The solvents a wash may use (all costable ones, or those of them the caller named) and a note on each name left out."""
    in_scope = data_layer.admitted_solvents()
    if not named:
        return in_scope, []
    notes: list[str] = []
    wanted: dict[str, str] = {}
    for name in named:
        identity = thermodynamics.resolve_solvent(str(name))
        if identity is None:
            notes.append(f"solvent {name!r} is not recognized and was ignored")
        else:
            wanted.setdefault(identity, str(name))
    in_scope_ids = {thermodynamics.resolve_solvent(n): n for n in in_scope}
    pool = [in_scope_ids[i] for i in wanted if i in in_scope_ids]
    notes += [f"solvent {name!r} cannot be costed (no price or life-cycle record, or outside the solvent scope) "
              "and was left out" for i, name in wanted.items() if i not in in_scope_ids]
    if not pool:
        raise data_layer.Refusal("none of the named solvents can be costed in the active solvent scope", "no_costable_solvents",
                       notes=notes, solvents_outside_scope=data_layer.solvents_outside_scope())
    return pool, notes


def _distances(location_scenario: str, given: dict[str, float] | None) -> dict[str, float]:
    """Miles to each downstream technology: the scenario's, replaced by those the caller gave under any name of the site."""
    distances = dict(data_layer.LOCATION_SCENARIOS[location_scenario])
    try:
        for name, miles in (given or {}).items():
            key = data_layer.DISTANCE_KEYS.get(str(name).strip().casefold().replace(" ", "_"))
            if key is None:
                raise ValueError(f"unknown downstream site {name!r}; use {sorted(data_layer.DISTANCE_KEYS)}")
            if float(miles) < 0:
                raise ValueError("distances cannot be negative")
            distances[key] = float(miles)
    except (TypeError, ValueError) as error:
        raise data_layer.Refusal(str(error)) from error
    return distances


def _upper_bounds(given: dict[str, float] | None) -> milp.CircularityBounds | None:
    """The circularity scale the caller fixed, or None: then it follows from this call's own pathways."""
    if not given:
        return None
    try:
        bounds = milp.CircularityBounds(
            energy_mj=float(given["energy_mj"]), ghg_t=float(given["ghg_t_co2e"]),
            water_m3=float(given["water_m3"]), waste_kg=float(given["waste_kg"]),
            sales_low_usd=float(given.get("sales_low_usd", 0.0)),
            sales_high_usd=float(given.get("sales_high_usd", milp.SUBSTITUTABILITY_NORM_USD)))
        if min(bounds.energy_mj, bounds.ghg_t, bounds.water_m3, bounds.waste_kg) <= 0 or \
                bounds.sales_high_usd <= bounds.sales_low_usd:
            raise ValueError("upper bounds must be positive and sales_high_usd above sales_low_usd")
    except (KeyError, TypeError, ValueError) as error:
        raise data_layer.Refusal("circularity_upper_bounds needs positive energy_mj, ghg_t_co2e, water_m3 and waste_kg "
                       f"({error})") from error
    return bounds


def _costed_table(build: Callable[..., data_layer.StageTable], confirmed: bool) -> data_layer.StageTable:
    """The table of costed washes; a refusal when a screen failed, simulations are not confirmed or too many, or the TEA engine
    is not available."""
    limit = data_layer.live_run_limit()
    # under a live-run limit the washes are counted first, so a request over the limit starts no simulation at all
    table = build(confirm_live_tea=confirmed and limit is None)
    if limit is not None and table.simulations_needed > limit:
        raise data_layer.Refusal(
            data_layer.live_run_limit_message(
                table.simulations_needed, limit, "Narrow it: name one or two solvents (solvents), lower max_washes or "
                "max_solvents_per_stage, or ask about fewer polymers."),
            "live_tea_run_limit", simulations_needed=table.simulations_needed, simulations_allowed=limit,
            pending_stages=_pending_payload(table), stages_costed=len(table.washes))
    if limit is not None and confirmed and table.simulations_needed:
        table = build(confirm_live_tea=True)
    broken = [item for item in table.failed if item.get("reason") == "thermodynamic_screen_failed"]
    if broken:
        raise data_layer.Refusal(f"the thermodynamic screen failed: {broken[0]['detail']}", "thermodynamic_screen_failed", detail=broken[:3])
    if table.simulations_needed:
        shredder_note = " (one of them shreds the film)" if table.shredder_pending else ""
        raise data_layer.Refusal(
            f"{table.simulations_needed} live BioSTEAM simulation(s) are needed{shredder_note} (about "
            f"{_SECONDS_PER_LIVE_STAGE * table.simulations_needed} s in all). Run again with confirm_live_tea=true to simulate them.",
            "live_tea_cost_confirmation_required",
            pending_stages=_pending_payload(table), stages_costed=len(table.washes), simulations_needed=table.simulations_needed)
    engine_down = next((item for item in table.failed if item["reason"] == "live_tea_unavailable"), None)
    # a wash costed in this call shows that the engine works; without one an answer would only be the best pathway without a wash
    if engine_down and all(wash.session_reused for wash in table.washes.values()):
        raise data_layer.Refusal(engine_down["detail"], "live_tea_unavailable", **{
            key: engine_down[key] for key in data_layer.ENGINE_REFUSAL_FIELDS if key in engine_down})
    return table


def _table_warnings(table: data_layer.StageTable, feed: milp.Feed, labels: dict[str, str], economics: milp.Economics,
                    include_shredder: bool) -> list[str]:
    """What the reader must know about the feed and its costed washes, whichever pathway is chosen."""
    warnings: list[str] = []
    coverage_warning = data_layer.partial_gwp_warning([
        (f"{polymer}/{solvent} after {', '.join(sorted(before)) or 'no prior wash'}", wash.qualifications)
        for (before, polymer, solvent), wash in table.washes.items()
    ])
    if coverage_warning:
        warnings.append(coverage_warning)
    for polymer in sorted({f["polymer"] for f in table.failed}):
        why = next(f["detail"] for f in table.failed if f["polymer"] == polymer)
        warnings.append(f"washes of {polymer} could not be simulated ({str(why)[:140]}); {polymer} is left in the residual")
    for identity, given in labels.items():
        # a family label that DISSOLVE resolves to one grade by default (PE, polyethylene -> LDPE) is a guess; an alias for the
        # polymer itself (polystyrene, ldpe) is not
        if thermodynamics.resolve_polymer_identity(given) != identity:
            warnings.append(f"read the polymer {given!r} as {identity}; name the grade (LDPE, HDPE, ...) if that is not what you meant")
    if len(feed.fractions) == 1:
        warnings.append("the feed is a single polymer, so there is nothing to separate by washing; only its downstream "
                        "destination is optimized")
    if include_shredder and table.shredder_error:
        warnings.append(f"the shredder could not be costed ({table.shredder_error}): the first wash used the process model's default "
                        "feedstock price of $0.01 per kg, so shredding is missing from every pathway that washes")
    unpriced = data_layer.polymers_without_price(feed, economics)
    if unpriced:
        warnings.append(f"no price for {', '.join(unpriced)}: recovering them earns nothing, so no wash of them can pay; "
                        "pass polymer_prices_usd_per_t to value them")
    assumed = sorted({wash.spec.polymer for wash in table.washes.values() if wash.recovery_source == "assumed"})
    if assumed:
        warnings.append(f"the simulation reported no usable recovery for {', '.join(assumed)} washes; 97% was assumed")
    return warnings


def _resale_dependence(best: milp.Candidate, problem: milp.PathwayProblem, paths: list[milp.Pathway],
                       technologies: list[milp.Technology]) -> dict[str, Any] | None:
    """How much of the answer rests on selling the washed residual as resin; None when it does not sell it."""
    if best.technology.key != "resale":
        return None
    economics = problem.economics
    sensitivity = []
    for fraction in (1.0, 0.5, 0.0):
        at = milp.PathwayProblem.build(paths, technologies, problem.feed, replace(economics, residual_resale_fraction=fraction),
                                       bounds=problem.bounds)
        pick = milp.optimize(at, "max_profit")["candidate"]
        sensitivity.append({"residual_sold_at_share_of_resin_price": fraction, "best_pathway": pick.label,
                            "profit_usd_per_yr": pick.profit_usd})
    return {
        "resale_share_of_sales_pct": 100.0 * best.technology.revenue_usd_per_t * best.residual_t / best.sales_usd if best.sales_usd else None,
        "residual_price_assumed": f"{economics.residual_resale_fraction:.0%} of the recovered-resin price",
        "sensitivity_max_profit": sensitivity,
    }


def _selection_warnings(best: milp.Candidate, problem: milp.PathwayProblem, resale: dict[str, Any] | None,
                        screen: list[dict[str, Any]]) -> list[str]:
    """What the reader must check about the selected pathway: a residual that is one clean polymer, and its washes' solvents."""
    warnings: list[str] = []
    left = sorted(milp.residual_polymers(best.pathway, problem.feed))
    if resale:
        warnings.append(f"the selected pathway sells the washed {left[0]} residual as resin ({resale['resale_share_of_sales_pct']:.0f}% of "
                        "its sales) with no further processing cost; its profit depends on that residual being clean enough to sell "
                        "(see resale_dependence for the result at half the price and at none)")
    elif len(left) == 1 and best.pathway.stages:  # a feed of one polymer, sent on unwashed, has its own warning
        if problem.economics.polymer_price_usd_per_t.get(left[0], 0.0) <= 0:
            warnings.append(f"the selected pathway leaves pure {left[0]}, which has no price, so it cannot be valued as resin")
        else:
            warnings.append(f"the selected pathway leaves pure {left[0]} but another destination earns more than selling it as resin")
    dangerous = [f"{w['solvent']} at {w['operating_temperature_c']:g} C" for w in screen
                 if (w.get("safety") or {}).get("ghs_signal_word") == "Danger"]
    if dangerous:
        warnings.append("the selected washes use solvents with the GHS Danger signal word: " + "; ".join(dangerous)
                        + ". Pass avoid_danger_solvents=true to keep them out (the tool does not otherwise screen solvent hazard)")
    risky = [f"{w['solvent']} ({', '.join((w['safety'].get('heating_flags') or [])) or 'see safety'})" for w in screen
             if (w.get("safety") or {}).get("heating_risk") in ("high", "critical")]
    if risky:
        warnings.append("heating risk is high or critical at the operating temperature for " + "; ".join(risky))
    unchecked = sorted({w["solvent"] for w in screen if w.get("solvent_melting_point_c") is None})
    if unchecked:
        warnings.append(f"no melting point is on file for {', '.join(unchecked)}, so it was not checked that the solvent stays liquid when "
                        "the process cools")
    if any((w.get("retained_pickup_upper_bound_pct_of_product") or 0.0) > 10.0 for w in screen):
        warnings.append("at the process model's solvent-to-polymer ratio a wash could take up a sizable share of the retained "
                        "polymers (retained_pickup_upper_bound_pct_of_product): the screen does not establish purity")
    return warnings


def _technology_row(tech: milp.Technology) -> dict[str, Any]:
    return {"key": tech.key, "label": tech.label, "distance_mile": tech.distance_mile,
            "revenue_usd_per_t_of_residual": tech.revenue_usd_per_t, "operating_cost_usd_per_t": tech.opex_usd_per_t,
            "capital_cost_recorded": tech.capex_ref_usd_yr > 0.0, "gwp_t_co2e_per_t": tech.impacts_per_t.gwp_t,
            "cannot_take": sorted(tech.excluded_polymers)}


def _unwashed_options(problem: milp.PathwayProblem) -> list[dict[str, Any]]:
    """The feed sent whole to each destination, the most profitable first."""
    unwashed = sorted((c for c in problem.candidates if not c.pathway.stages), key=lambda c: -c.profit_usd)
    return [{"destination": c.technology.label, "key": c.technology.key, "profit_usd_per_yr": c.profit_usd,
             "emissions_t_co2e_per_yr": c.emissions_t, "circularity_index": c.circularity} for c in unwashed]


def _front_answer(problem: milp.PathwayProblem, front: list[milp.Candidate], pareto: str, figure_file: str | None) -> dict[str, Any]:
    """One trade-off: the exact front, and whether the epsilon-constraint sweep of the MILP finds the same points."""
    bounded, primary = _FRONT_PAIRS[pareto]  # the sweep holds the first metric to a limit and optimizes the second
    sweep, sweep_agrees = milp.epsilon_front(problem, primary=primary, bounded=bounded, steps=30)
    return {
        "display": (f"Pareto front ({pareto.replace('_', ' ')}): {len(front)} non-dominated pathways."
                    + (f" Plot: {figure_file}" if figure_file else "")),
        "analysis_type": "waste_pathway_pareto", "pareto": pareto,
        "frontier_points": [_candidate_row(c) for c in front],
        "epsilon_sweep_agrees_with_enumeration": sweep_agrees,
        "epsilon_sweep_distinct_points": len(sweep),
    }


def _optimum_answer(problem: milp.PathwayProblem, optima: Optima, objective: str, screen: list[dict[str, Any]],
                    resale: dict[str, Any] | None, technologies: list[milp.Technology]) -> dict[str, Any]:
    """The pathway that is best by ``objective``, what it rests on, and the pathways it was chosen over."""
    best = optima[objective]["candidate"]
    metric, highest_first = milp.OBJECTIVES[objective]
    ranked = sorted(problem.candidates, key=lambda c: c.metric(metric), reverse=highest_first)[:5]
    return {
        "display": f"{objective}: {best.label} (profit ${best.profit_usd:,.0f}/yr, {best.emissions_t:,.1f} t CO2e/yr, "
                   f"circularity {best.circularity:.3f}).",
        "analysis_type": "waste_pathway_optimum", "objective": objective, "selected": _candidate_row(best),
        "selected_wash_screen": screen, "resale_dependence": resale,
        "downstream_technologies": [_technology_row(t) for t in technologies],
        "unwashed_feed_options": _unwashed_options(problem),
        "ranked_candidates": [_ranked_row(i, c) for i, c in enumerate(ranked, 1)],
        # the other objectives cost nothing once the washes are costed, so every answer carries all three optima, its own first
        "optima_by_objective": {name: _candidate_row(optima[name]["candidate"])
                                for name in sorted(milp.OBJECTIVES, key=lambda name: name != objective)},
        "solver": optima[objective]["solver"], "milp_agrees_with_enumeration": optima[objective]["agrees_with_enumeration"],
    }


@tea.one_live_check()
def optimize_waste_pathway(
    feed_mass_fractions: dict[str, float],
    feed_tonnes_per_year: float,
    objective: Literal["max_profit", "min_emissions", "max_circularity"] = "max_profit",
    pareto: Optional[Literal["emissions_vs_profit", "circularity_vs_profit", "emissions_vs_circularity"]] = None,
    max_washes: int = 2,
    max_solvents_per_stage: int = 3,
    location_scenario: Literal["A", "B"] = "A",
    energy_case: Literal["C1", "C2", "C3"] = "C1",
    confirm_live_tea: Optional[bool] = None,
    polymer_prices_usd_per_t: Optional[dict[str, float]] = None,
    min_solubility_pct: float = data_layer.MIN_SOLUBILITY_PCT,
    max_retained_pct: float = data_layer.MAX_RETAINED_PCT,
    solvents: Optional[list[str]] = None,
    shared_plant_capacity_mt_per_yr: Optional[float] = None,
    circularity_upper_bounds: Optional[dict[str, float]] = None,
    downstream_distances_mile: Optional[dict[str, float]] = None,
    residual_resale_price_fraction: float = 1.0,
    avoid_danger_solvents: bool = False,
    include_shredder: bool = True,
    later_wash_labor_fraction: float = 1.0,
    later_wash_shared_capital_fraction: float = 0.0,
    draw_plot: bool = False,
    draw_summary: bool = False,
) -> str:
    """Choose the solvent-wash sequence and downstream technology for a mixed plastic feed by profit, emissions or circularity. Call it only when the user has given the feed: the polymers, their mass fractions or percentages, and the amount per year. Never assume or invent a feed, a composition or a tonnage, and never split a generic name such as nylon or PE into grades yourself; if something is missing or unclear, ask. If the percentages do not add up to 100, ask which one is wrong instead of correcting it. Do not use it for a question about one solvent, a solubility, a solvent's price, safety or hazard, or the economics of one specified process: the screening, safety and process tools answer those. Use it when the user asks how a mixed or multilayer plastic stream should be processed: which polymers to recover by solvent washes, with which solvents, and where the rest should go (landfill, incineration, pyrolysis, three gasification routes, or selling a clean single-polymer residual as resin). feed_mass_fractions maps polymer names to fractions (or percentages summing to 100) and feed_tonnes_per_year is the annual amount (convert per-day or per-month amounts and say so). objective picks one answer and every result also carries the other two optima; pareto instead traces the trade-off between two metrics. Each wash is costed from stored records or a live BioSTEAM simulation; live simulations take about 15 seconds each and run only when confirm_live_tea is true, otherwise the tool lists how many it still needs and stops. Only solvents with a price and a life-cycle record can be costed; solvents limits the pool to the named ones, in any common spelling. A wash qualifies only if the target reaches min_solubility_pct in the solvent, every polymer left in the stream stays at or below max_retained_pct, and the target falls out of solution on cooling. Washes cap at max_washes per sequence and max_solvents_per_stage solvents are costed per polymer and stream. shared_plant_capacity_mt_per_yr sizes the wash plant for a larger shared facility (at least the feed) and charges the feed only its throughput share; omit it for a plant just for this feed. downstream_distances_mile gives miles from the plant to each downstream site (landfill, incineration, pyrolysis, gasification_energy, gasification_hydrogen, gasification_hydrogen_ccs); ones not given keep the published study's defaults (landfill 9.2, incineration 151, pyrolysis 1,034, hydrogen gasification 2,036, energy gasification on site); location_scenario B moves pyrolysis and hydrogen gasification to 76.1 miles. Ask the user for their distances or say which you assumed, in miles, not by scenario letter. polymer_prices_usd_per_t overrides recovered-resin prices (a polymer without a price earns nothing: the result warns). Revenue comes only from recovered resin and the downstream_technologies table in the result (incineration and hydrogen gasification earn a small amount per tonne, landfill and pyrolysis earn nothing): never say a technology earns nothing without checking that table, and answer a burn-or-recycle question from unwashed_feed_options (the feed sent whole to each destination) next to the washed pathways. residual_resale_price_fraction (default 1.0) sets the price of the washed residual sold as resin relative to recovered resin; when the answer sells it, the result carries resale_dependence (profit at full, half and no resale price), so say how much of the profit rests on that assumption. The thermodynamic screen does not judge solvent hazard, but each selected wash carries safety data and the result warns about GHS Danger solvents and high heating risk: report those warnings, and set avoid_danger_solvents to true when the user wants safer solvents. The circularity index barely changes with the solvent (about 0.01 between solvents for one resin), so to compare solvents or answer which solvent is best for a resin use wash_comparison, which gives each costed wash's energy, emissions, cost, solvent make-up, boiling margin, solvent life-cycle factor and hazard per kg of recovered resin, and say that the index does not separate them. Every result is also saved with all its candidate pathways and the three exact fronts (figure_data_file). Set draw_plot to true when the user asks to see, plot or draw the trade-off or Pareto front: the tool then draws emissions against profit, circularity against profit and emissions against circularity, with the numbered routes listed under each panel, and opens the figure in the user's image viewer (figure_file; the terminal cannot show it inline, so give the user the path and say it has opened, or if figure_note says it could not be drawn, say why). Every result carries work_summary (the solvent pool, what each screen let through, the simulations run or reused, the routes and candidates built, the front sizes): when the user asks what was done, how much work it took, how many options were considered or why there are that many candidates, answer from it and set draw_summary to true to draw it as a figure and open it (summary_figure_file; repeating a request in the same session costs no new simulations). later_wash_labor_fraction (default 1, the published convention) and later_wash_shared_capital_fraction (default 0) are assumptions that credit a later wash for the labor crew and utilities plant it would share with the first wash on one site; say so when you set them, and that by default multi-wash costs are conservative because every wash is costed as a full stand-alone plant. include_shredder (default true) costs shredding the film once, with a stand-alone shredder plant: its price per kg becomes the first wash's feedstock price, a later wash gets feed that is already bought (price zero), and the result's shredder block reports it, so say that shredding is included (it adds roughly $0.2 per kg of film to every pathway that washes) or, when false, that it is not. circularity_upper_bounds takes the bounds an earlier answer reported, to compare scenarios of one feed on one scale. A prediction is not a plant result: circularity is a screening index, the retention limit does not guarantee purity, and the downstream-technology data are partly recovered; read the warnings in the result and report them."""
    tool = "optimize_waste_pathway"
    started = time.monotonic()
    try:
        fractions, labels = _feed(feed_mass_fractions)
        tonnes = float(feed_tonnes_per_year)
        if tonnes <= 0:
            raise ValueError("feed_tonnes_per_year must be positive")
        if not 0 <= int(max_washes) <= 4:
            raise ValueError("max_washes must be 0 to 4 (0: no washing, only the downstream destination is chosen)")
        if not 1 <= int(max_solvents_per_stage) <= 6:
            raise ValueError("max_solvents_per_stage must be 1 to 6")
        feed = milp.Feed(tonnes, fractions)
        pool, solvent_notes = _solvent_pool(solvents)
        economics = data_layer.default_economics(feed, polymer_prices_usd_per_t,
                                                 residual_resale_fraction=float(residual_resale_price_fraction))
        distances = _distances(location_scenario, downstream_distances_mile)
        bounds = _upper_bounds(circularity_upper_bounds)
        limits = {"min_solubility_pct": float(min_solubility_pct), "max_retained_pct": float(max_retained_pct),
                  "max_solvents_per_stage": int(max_solvents_per_stage)}
        table = _costed_table(partial(
            data_layer.build_stage_table, feed, max_washes=int(max_washes), max_options=limits["max_solvents_per_stage"], solvents=pool,
            energy_case=energy_case, min_solubility_pct=limits["min_solubility_pct"], max_retained_pct=limits["max_retained_pct"],
            plant_capacity_t=float(shared_plant_capacity_mt_per_yr) if shared_plant_capacity_mt_per_yr else None,
            avoid_danger_solvents=bool(avoid_danger_solvents), include_shredder=bool(include_shredder),
            later_wash_labor_fraction=float(later_wash_labor_fraction),
            later_wash_shared_capital_fraction=float(later_wash_shared_capital_fraction),
        ), bool(confirm_live_tea))
    except data_layer.Refusal as refusal:
        return tool_error(tool, str(refusal), error_code=refusal.error_code, **refusal.details)
    except ValueError as error:
        return tool_error(tool, str(error), error_code="invalid_input")

    technologies = milp.with_location(data_layer.DOWNSTREAM_TECHNOLOGIES, distances)
    paths = data_layer.pathways_from_table(table, feed, int(max_washes))
    problem = milp.PathwayProblem.build(paths, technologies, feed, economics, bounds=bounds)
    if not pareto and objective not in milp.OBJECTIVES:
        raise ValueError(f"objective must be one of {sorted(milp.OBJECTIVES)}")
    fronts = {name: milp.pareto_front(problem.candidates, *pair) for name, pair in _FRONT_PAIRS.items()}
    optima = {name: milp.optimize(problem, name) for name in milp.OBJECTIVES}
    warnings = solvent_notes + _table_warnings(table, feed, labels, economics, include_shredder)
    common: dict[str, Any] = {
        "source_basis_note": "cosmo_rs_grid screen, then TEA/LCA process model per wash, then the pathway MILP",
        "basis": _basis(table),
        "feed": {"tonnes_per_year": tonnes, "mass_fractions": fractions, "labels_as_given": labels},
        "downstream_distances_mile": distances,
        "downstream_sites_in_words": data_layer.describe_distances(distances),
        "downstream_sites_origin": ("the distances the caller gave, the rest the published study's defaults"
                                    if downstream_distances_mile else "the published study's sites (the default)"),
        "energy_case": energy_case,
        "wash_plant": ({"shared_capacity_mt_per_yr": float(shared_plant_capacity_mt_per_yr),
                        "cost_basis": "each wash pays its throughput share of the plant"}
                       if shared_plant_capacity_mt_per_yr else {"cost_basis": "plant dedicated to this feed"}),
        "washes_costed": len(table.washes), "stage_engine_modes": sorted({wash.engine_mode for wash in table.washes.values()}),
        "shredder": _shredder_block(table, include_shredder),
        "site_sharing": {"later_wash_labor_fraction": float(later_wash_labor_fraction),
                         "later_wash_shared_capital_fraction": float(later_wash_shared_capital_fraction),
                         "convention": ("published: every wash is a full stand-alone plant"
                                        if float(later_wash_labor_fraction) == 1.0 and float(later_wash_shared_capital_fraction) == 0.0
                                        else "assumed: a later wash shares part of the first wash's site (set by the caller)")},
        "wash_comparison": _wash_comparison(table),
        "work_summary": _work_summary(table, problem, fronts, pool, started),
        "candidates_considered": len(problem.candidates),
        "circularity_upper_bounds": {"energy_mj": problem.bounds.energy_mj, "ghg_t_co2e": problem.bounds.ghg_t,
                                     "water_m3": problem.bounds.water_m3, "waste_kg": problem.bounds.waste_kg,
                                     "sales_low_usd": problem.bounds.sales_low_usd,
                                     "sales_high_usd": problem.bounds.sales_high_usd},
        "circularity_bounds_origin": "supplied by the caller" if bounds else "1.5 times the mean over this call's pathways",
        "thermodynamic_limits": {"min_solubility_pct": min_solubility_pct, "max_retained_pct": max_retained_pct},
        "polymer_prices_usd_per_t": dict(economics.polymer_price_usd_per_t),
        "solvents_without_cost_records": "excluded: only solvents with a price and a life-cycle record are costed",
        "solvent_pool": {"scope": thermodynamics.resolve_solvent_scope()[0], "costable_solvents_in_scope": len(pool),
                         "costable_solvents_outside_scope": data_layer.solvents_outside_scope()},
        "polymers_with_no_admissible_wash": sorted({item["polymer"] for item in table.no_option}),
        "washes_that_failed": table.failed, "warnings": warnings,
        "assumptions": {**_ASSUMPTIONS, "washes": _ASSUMPTIONS["washes"].format(**limits)},
        "downstream_data_notes": data_layer.DOWNSTREAM_NOTES,
        "seconds": round(time.monotonic() - started, 1),
    }
    front = fronts[pareto] if pareto else None
    best = None if pareto else optima[objective]["candidate"]
    if best is None and not pareto:
        return tool_error(tool, "no feasible pathway", error_code="no_feasible_pathway", **common)
    common["figure_data_file"] = _save_figure_data(problem, fronts, optima, common, limits, best,
                                                   f"pareto={pareto}" if pareto else f"objective={objective}")
    if draw_plot:
        common.update(_render_figure(common["figure_data_file"]))
    if draw_summary:
        common.update(_render_figure(common["figure_data_file"], summary=True))
    if pareto:
        return tool_success(tool, **_front_answer(problem, front, pareto, common.get("figure_file")), **common)
    screen = _wash_screen(best, table)
    resale = _resale_dependence(best, problem, paths, technologies)
    common["warnings"] = warnings + _selection_warnings(best, problem, resale, screen)
    return tool_success(tool, **_optimum_answer(problem, optima, objective, screen, resale, technologies), **common)
