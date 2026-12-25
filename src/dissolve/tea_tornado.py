"""tea_tornado: one-at-a-time sensitivity of a solvent wash's TEA/LCA results, drawn as a tornado plot.

For one polymer washed in one solvent, each chosen parameter is moved to a low and to a high value while the others stay at
the base, the process is simulated at every point (BioSTEAM, with the project's life-cycle factors), and the change in the
minimum selling price, global warming potential and the other TEA/LCA metrics is ranked by size. The agent or the user picks
the parameters and may give their ranges; otherwise a standard set is moved over default ranges that the result states.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

from . import tea, tea_schema, tea_tornado_plot as plotting, thermodynamics, waste_pathway_data as data_layer
from .contracts import tool_error, tool_success
from .figure_support import _open_file, draw_saved, save_snapshot

SCHEMA = plotting.SCHEMA
_SECONDS_PER_LIVE_RUN = 12  # measured: a BioSTEAM wash simulation takes about 11 to 15 s

METRICS = {  # key in a costed row: (label, unit)
    "msp_usd_per_kg": ("Minimum selling price", "$/kg of recovered polymer"),
    "gwp_kg_co2e_per_kg": ("Global warming potential", "kg CO2e/kg of recovered polymer"),
    "tci_usd": ("Total capital investment", "$"),
    "aoc_usd_per_yr": ("Annual operating cost", "$/yr"),
    "total_energy_mj_per_kg": ("Energy", "MJ/kg of recovered polymer"),
}
DEFAULT_METRICS = ("msp_usd_per_kg", "gwp_kg_co2e_per_kg")


@dataclass(frozen=True)
class Parameter:
    label: str
    unit: str
    group: str  # process or economic
    rule: tuple  # ("rel", fraction) | ("abs", delta) | ("span", low, high): the default range when none is given


PARAMETERS: dict[str, Parameter] = {
    "solvent_price_usd_per_kg": Parameter("Solvent price", "$/kg", "economic", ("rel", 0.3)),
    "solvent_loss_pct": Parameter("Solvent loss per pass", "%", "process", ("span", 0.01, 1.0)),  # the process model's range
    "dissolution_capacity": Parameter("Polymer loading in solvent", "wt/vol %", "process", ("rel", 0.5)),
    "processing_capacity_mt_per_yr": Parameter("Plant capacity", "t/yr", "process", ("rel", 0.5)),
    "dissolution_temperature_c": Parameter("Dissolution temperature", "°C", "process", ("abs", 10.0)),
    "precipitation_temperature_c": Parameter("Precipitation temperature", "°C", "process", ("abs", 5.0)),
    "feedstock_distance_km": Parameter("Feedstock transport distance", "km", "process", ("span", 0.0, 500.0)),
    "centrifuged_plastic_solvent_content_pct": Parameter("Solvent left in centrifuged polymer", "wt%", "process", ("rel", 0.3)),
    "target_mass_percent": Parameter("Target polymer share of the feed", "wt%", "process", ("rel", 0.2)),
    "labor_cost_usd_per_employee_yr": Parameter("Labor cost", "$/employee/yr", "economic", ("rel", 0.2)),
    "irr": Parameter("Internal rate of return", "fraction", "economic", ("rel", 0.3)),
    "operating_days": Parameter("Operating days per year", "days", "economic", ("rel", 0.1)),
    "feedstock_price_usd_per_kg": Parameter("Feedstock price", "$/kg", "economic", ("span", 0.0, 0.1)),
    "natural_gas_price_usd_per_m3": Parameter("Natural gas price", "$/m3", "economic", ("rel", 0.3)),
    "maintenance": Parameter("Maintenance (share of capital)", "fraction", "economic", ("rel", 0.3)),
    "contingency": Parameter("Contingency (share of capital)", "fraction", "economic", ("rel", 0.25)),
    "income_tax": Parameter("Income tax rate", "fraction", "economic", ("abs", 0.05)),
}
DEFAULT_PARAMETERS = ("solvent_price_usd_per_kg", "solvent_loss_pct", "dissolution_capacity", "processing_capacity_mt_per_yr",
                      "dissolution_temperature_c", "precipitation_temperature_c", "labor_cost_usd_per_employee_yr", "irr")
_IDENTITY_FIELDS = {"target_polymer", "solvent", "energy_case"}


def _numeric_public_defaults(energy_case: str) -> dict[str, float]:
    defaults = tea.first_run_sheet_defaults(energy_case=energy_case)
    return {name: float(defaults[name]) for name in tea.public_process_field_names(energy_case=energy_case)
            if isinstance(defaults.get(name), (int, float)) and not isinstance(defaults.get(name), bool)}


def default_range(name: str, base: float, relative_range: float | None) -> tuple[float, float] | None:
    """Low and high values of a parameter: a fraction of the base when the caller set one, else the parameter's own default rule
    (None when no sensible default exists, so the caller must give a range)."""
    if relative_range is not None:
        return (base * (1.0 - relative_range), base * (1.0 + relative_range)) if base else None
    rule = PARAMETERS[name].rule if name in PARAMETERS else None
    if rule is None:
        return None
    if rule[0] == "rel":
        return (base * (1.0 - rule[1]), base * (1.0 + rule[1])) if base else None
    if rule[0] == "abs":
        return (base - rule[1], base + rule[1])
    return (min(rule[1], base), max(rule[2], base))


def _accepted(name: str, value: float) -> float:
    """The end of a range as it is if the check of a process_config lets it through, else the last value that it does (99% where
    it refuses 100% and more)."""
    if name in tea_schema._FRACTIONS_BELOW_ONE:
        return 0.99 if value >= 1 else max(value, 0.0)
    if name == "target_mass_percent":
        return 99.0 if value >= 100 else max(value, 0.0)
    highest = 1.0 if name in tea_schema._FRACTION_EXAMPLES else {
        "operating_days": tea_schema._MAX_OPERATING_DAYS, "centrifuged_plastic_solvent_content_pct": 100.0, "startup_months": 12.0}.get(name)
    return value if highest is None else min(max(value, 0.0), highest)


def _base_config(polymer: str, solvent: str, *, target_mass_percent: float, capacity: float, temperature: float,
                 price: float, energy_case: str, overrides: dict[str, float]) -> dict[str, Any]:
    spec = data_layer.StageSpec(frozenset(), polymer, solvent, float(temperature), float(capacity), float(target_mass_percent))
    # one wash plant of the given size and target share, with every other field at the project's first-run default
    config = data_layer.process_config(spec, energy_case=energy_case)
    config.update({"processing_capacity_mt_per_yr": float(capacity), "target_mass_percent": float(target_mass_percent),
                   "solvent_price_usd_per_kg": float(price)})
    config.update({k: float(v) for k, v in overrides.items()})
    return config


@dataclass(frozen=True)
class Move:
    """One parameter taken from its base to a low and to a high value, everything else at the base."""

    name: str
    base: float
    low: float
    high: float
    range_note: str | None = None  # why the range is not the usual one

    def config(self, base_config: dict[str, Any], value: float) -> dict[str, Any]:
        return base_config if value == self.base else {**base_config, self.name: value}


def _run_key(config: dict[str, Any]) -> str:
    return json.dumps(config, sort_keys=True, default=str)


def _parameter_names(asked: list[str] | None, numeric: dict[str, float]) -> list[str]:
    names = list(asked) if asked else list(DEFAULT_PARAMETERS)
    if len(set(names)) != len(names):
        raise data_layer.Refusal("a parameter is listed twice")
    allowed = set(PARAMETERS) | set(numeric)
    unknown = [n for n in names if n not in allowed or n in _IDENTITY_FIELDS]
    if unknown:
        raise data_layer.Refusal(f"unknown or non-numeric parameters: {unknown}", "unsupported_parameter",
                                 supported_parameters=sorted(allowed - _IDENTITY_FIELDS))
    if len(names) > 12:
        raise data_layer.Refusal("at most 12 parameters per tornado (each needs two simulations)", "too_many_parameters")
    return names


def _move(name: str, base_value: float | None, explicit: Any, relative_range: float | None) -> Move:
    """Where a parameter goes: the caller's range for it, or a default range about its base."""
    if base_value is None:
        raise data_layer.Refusal(f"{name} has no base value: set it in process_overrides")
    note = None
    if explicit is not None:
        if not isinstance(explicit, (list, tuple)) or len(explicit) != 2 or not all(isinstance(v, (int, float)) for v in explicit):
            raise data_layer.Refusal(f"ranges[{name!r}] must be [low, high] in the parameter's own units")
        low, high = sorted(float(v) for v in explicit)
    else:
        found = default_range(name, float(base_value), relative_range)
        if found is None:
            raise data_layer.Refusal(f"{name} needs a range (its base is {base_value}, so no default range applies): give ranges[{name!r}]",
                                     "range_required")
        low, high = min(_accepted(name, found[0]), base_value), max(_accepted(name, found[1]), base_value)
        if (low, high) != found:
            note = f"{found[0]:g} to {found[1]:g}, cut to the values the process model accepts"
    if low == high or (low == float(base_value) and high == float(base_value)):
        raise data_layer.Refusal(f"the range of {name} is empty")
    return Move(name, float(base_value), float(low), float(high), note)


def _run_all(configs: dict[str, dict[str, Any]], confirmed: bool, asked: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """The costed row of every plant that ran and the reason of every one that did not. The plants that need a simulation are
    counted before any runs; a refusal when they are not confirmed or more than the deployment allows."""
    rows: dict[str, dict[str, Any]] = {}
    failures: dict[str, str] = {}
    pending: list[tuple[str, dict[str, Any]]] = []
    for key, config in configs.items():
        try:
            rows[key] = data_layer.run_process_config(config, confirm_live_tea=False)
        except data_layer.StageUnavailable as error:
            if error.kind == "live_tea_cost_confirmation_required":
                pending.append((key, config))
            else:
                failures[key] = f"{error.kind}: {error.detail}"
    limit = data_layer.live_run_limit()
    if limit is not None and len(pending) > limit:
        raise data_layer.Refusal(
            data_layer.live_run_limit_message(
                len(pending), limit, "A tornado needs one simulation of the base plant and up to two for each parameter."),
            "live_tea_run_limit", simulations_needed=len(pending), simulations_allowed=limit, **asked)
    if pending and not confirmed:
        seconds = len(pending) * _SECONDS_PER_LIVE_RUN
        raise data_layer.Refusal(
            f"this tornado needs {len(pending)} live BioSTEAM simulations (about {_SECONDS_PER_LIVE_RUN} s each, roughly "
            f"{seconds // 60} min {seconds % 60} s); say so and call again with confirm_live_tea=true once the user agrees",
            "live_tea_cost_confirmation_required", simulations_needed=len(pending), **asked)
    for key, config in pending:
        try:
            rows[key] = data_layer.run_process_config(config, confirm_live_tea=True)
        except data_layer.StageUnavailable as error:
            failures[key] = f"{error.kind}: {error.detail}"
    return rows, failures


def _metric_values(row: dict[str, Any], metrics: tuple[str, ...]) -> dict[str, float | None]:
    return {m: (None if row.get(m) is None else float(row[m])) for m in metrics}


def _sensitivity_row(move: Move, base: dict[str, float], at_low: dict[str, float | None], at_high: dict[str, float | None],
                     errors: dict[str, str]) -> dict[str, Any]:
    """How far one parameter moves each metric; a side that did not run has no values and is named in ``errors``."""
    metrics: dict[str, Any] = {}
    for m, base_m in base.items():
        reached = [v for v in (at_low.get(m), at_high.get(m)) if v is not None] + [base_m]
        swing = max(reached) - min(reached) if len(reached) > 1 else None
        metrics[m] = {"base": base_m, "at_low": at_low.get(m), "at_high": at_high.get(m), "swing": swing,
                      "swing_pct_of_base": swing / abs(base_m) * 100.0 if swing is not None and base_m else None}
    known = PARAMETERS.get(move.name) or Parameter(move.name, "", "process", ())
    return {"parameter": move.name, "label": known.label, "unit": known.unit, "group": known.group, "base_value": move.base,
            "low_value": move.low, "high_value": move.high, "metrics": metrics, "failed_runs": errors,
            **({"range_note": move.range_note} if move.range_note else {})}


def _sensitivities(plan: list[Move], base: dict[str, Any], base_values: dict[str, float], rows: dict[str, dict[str, Any]],
                   failures: dict[str, str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The tornado's rows in the order the parameters were asked, and what qualifies each run behind them."""
    sens_rows = []
    qualifications = {"base": data_layer.row_qualifications(rows[_run_key(base)])}
    for move in plan:
        sides: dict[str, dict[str, float | None]] = {"low": {}, "high": {}}
        errors: dict[str, str] = {}
        for side, value in (("low", move.low), ("high", move.high)):
            key = _run_key(move.config(base, value))
            if key in rows:
                sides[side] = _metric_values(rows[key], tuple(base_values))
                qualifications[f"{move.name}:{side}"] = data_layer.row_qualifications(rows[key])
            else:
                errors[side] = failures.get(key, "not run")
        sens_rows.append(_sensitivity_row(move, base_values, sides["low"], sides["high"], errors))
    return sens_rows, qualifications


def _warnings(sens_rows: list[dict[str, Any]], primary: str, default_ranges: list[str], failures: dict[str, str],
              run_qualifications: dict[str, Any]) -> list[str]:
    warnings = [
        "One parameter is moved at a time, so interactions between parameters are not shown, and the ranking depends on the ranges "
        "chosen (the ranges used are in each row).",
        "Results describe one simulated wash plant, gate to gate, per kg of recovered polymer: they are not a pathway's profit and "
        "not a plant measurement.",
    ]
    coverage_warning = data_layer.partial_gwp_warning(list(run_qualifications.items()))
    if coverage_warning:
        warnings.append(coverage_warning)
    if default_ranges:
        warnings.append("These parameters used the tool's default ranges, not ranges the user gave: " + ", ".join(default_ranges))
    flat = [r["label"] for r in sens_rows if (r["metrics"][primary]["swing_pct_of_base"] or 0.0) < 0.05
            and r["metrics"][primary]["swing"] is not None]
    if flat:
        warnings.append(f"No measurable change in {METRICS[primary][0].lower()} from: {', '.join(flat)}. That is a property of this base "
                        "plant, not a missing input (for example solvent price acts only through make-up solvent, which is tiny at "
                        "the default 0.01% solvent loss), so a different base or range could change it.")
    if failures:
        warnings.append(f"{len(failures)} simulation(s) failed (a parameter value outside what the process model accepts); those "
                        "bars show only the side that ran: " + "; ".join(sorted(set(failures.values()))))
    return warnings


def _render(data_file: str | None) -> dict[str, Any]:
    """Draw the tornado of the saved result, write its table, and open the figure for the user."""
    figure, note = draw_saved(data_file, ".png", plotting.write, plotting.__file__)
    if figure is None:
        return {"figure_file": None, "figure_note": note}
    return {"figure_file": str(figure), "figure_table_file": str(figure.with_name(f"{figure.stem}.md")),
            "figure_opened": _open_file(figure)}


@tea.one_live_check()
def tea_tornado(
    polymer: str,
    solvent: str,
    parameters: Optional[list[str]] = None,
    ranges: Optional[dict[str, list[float]]] = None,
    relative_range: Optional[float] = None,
    metrics: Optional[list[str]] = None,
    target_mass_percent: Optional[float] = None,
    processing_capacity_mt_per_yr: Optional[float] = None,
    dissolution_temperature_c: Optional[float] = None,
    energy_case: str = "C1",
    process_overrides: Optional[dict[str, float]] = None,
    confirm_live_tea: bool = False,
    draw_plot: bool = False,
) -> str:
    """Rank which process and economic parameters move the TEA/LCA results of one solvent wash most, as a tornado plot. Use it when the user asks for a sensitivity or tornado analysis of the cost, capital, operating cost, energy or global warming potential of washing one polymer with one solvent, or which parameters matter most; for a mixed feed or a choice of pathway use optimize_waste_pathway instead, and for a single parameter swept over many values use analyze_tea_sensitivity. polymer and solvent name the wash (LDPE, HDPE, PET, PC or EVOH, and a solvent with a price and a life-cycle record); target_mass_percent (default 60 when omitted) and processing_capacity_mt_per_yr (default 20,000 when omitted) size the base plant and dissolution_temperature_c defaults to the solvent's recorded process temperature, so state the base you used. parameters lists what to vary: solvent_price_usd_per_kg, solvent_loss_pct, dissolution_capacity, processing_capacity_mt_per_yr, dissolution_temperature_c, precipitation_temperature_c, feedstock_distance_km, centrifuged_plastic_solvent_content_pct, target_mass_percent, labor_cost_usd_per_employee_yr, irr, operating_days, feedstock_price_usd_per_kg, natural_gas_price_usd_per_m3, maintenance, contingency or income_tax (omit it for the default set: solvent price, solvent loss, polymer loading, plant capacity, both temperatures, labor cost and irr), or any other numeric process field given a range. ranges maps a parameter to [low, high] in its own units and relative_range (for example 0.2) moves every parameter by plus and minus that fraction of its base; without either, each parameter takes the default range the result reports, so ask the user for ranges they care about. metrics picks what to rank: msp_usd_per_kg, gwp_kg_co2e_per_kg, tci_usd, aoc_usd_per_yr and total_energy_mj_per_kg (default the first two). process_overrides sets other base fields. Every parameter needs two simulations (about 12 seconds each, run only when confirm_live_tea is true; otherwise the tool says how many it needs and stops), and one parameter is moved at a time, so interactions are not shown. Set draw_plot to true to draw the tornado figure with a table of the values and open it in the user's image viewer (figure_file; if figure_note says it could not be drawn, say why). The results describe one simulated wash plant, gate to gate, not a pathway's profit and not a plant measurement.
    """
    tool = "tea_tornado"
    started = time.monotonic()
    try:
        polymer_id = thermodynamics.resolve_polymer(str(polymer))
    except Exception:
        polymer_id = None
    if polymer_id is None:
        return tool_error(tool, f"polymer {polymer!r} is not in the thermodynamic grid", error_code="invalid_input")
    assumption = tea._solvent_assumption(str(solvent))
    if assumption is None or assumption.get("price_usd_per_kg") is None:
        return tool_error(tool, f"{solvent!r} has no price and life-cycle record, so it cannot be costed", error_code="no_costable_solvent")
    solvent_name = str(solvent).strip()  # as the user wrote it; the process model resolves any common spelling
    chosen_metrics = tuple(metrics) if metrics else DEFAULT_METRICS
    if any(m not in METRICS for m in chosen_metrics) or len(set(chosen_metrics)) != len(chosen_metrics):
        return tool_error(tool, f"metrics must be distinct names from {sorted(METRICS)}; got {list(chosen_metrics)}",
                          error_code="invalid_input", supported_metrics=sorted(METRICS))
    temperature = dissolution_temperature_c if dissolution_temperature_c is not None else assumption.get("hot_process_temperature_c")
    if temperature is None:
        return tool_error(tool, f"{solvent_name} has no recorded process temperature: give dissolution_temperature_c",
                          error_code="invalid_input")
    share = 60.0 if target_mass_percent is None else target_mass_percent
    capacity = 20000.0 if processing_capacity_mt_per_yr is None else processing_capacity_mt_per_yr
    try:
        if not float(share) > 0 or float(share) > 100 or not float(capacity) > 0:
            raise ValueError
        if relative_range is not None and not 0 < float(relative_range) < 1:
            raise ValueError("relative_range must be between 0 and 1")
        base = _base_config(polymer_id, solvent_name, target_mass_percent=float(share),
                            capacity=float(capacity), temperature=float(temperature),
                            price=float(assumption["price_usd_per_kg"]), energy_case=energy_case,
                            overrides=dict(process_overrides or {}))
    except (TypeError, ValueError) as error:
        return tool_error(tool, str(error) or "target_mass_percent must be in (0, 100] and the capacity positive", error_code="invalid_input")
    try:
        numeric = _numeric_public_defaults(energy_case)
        names = _parameter_names(parameters, numeric)
        given = ranges or {}
        unused = [name for name, value in given.items() if value is not None and name not in names]
        if unused:
            raise data_layer.Refusal(f"ranges are given for {unused}, but only {names} are varied: add them to parameters")
        plan = [_move(name, base.get(name, numeric.get(name)), given.get(name), relative_range) for name in names]
        # every distinct simulation: the base plant and each parameter moved to its low and high value
        wanted = [base] + [move.config(base, value) for move in plan for value in (move.low, move.high)]
        configs = {_run_key(config): config for config in wanted}
        rows, failures = _run_all(configs, confirm_live_tea, {
            "parameters_requested": names, "base": {"polymer": polymer_id, "solvent": solvent_name}})
    except data_layer.Refusal as refusal:
        return tool_error(tool, str(refusal), error_code=refusal.error_code, **refusal.details)
    base_row = rows.get(_run_key(base))
    if base_row is None:
        return tool_error(tool, f"the base wash could not be simulated: {failures.get(_run_key(base))}", error_code="base_run_failed",
                          failed_runs=list(failures.values()))
    base_values = _metric_values(base_row, chosen_metrics)
    if any(v is None for v in base_values.values()):
        return tool_error(tool, "the base wash returned no value for some requested metric", error_code="base_run_failed",
                          base_metrics=base_values)
    sens_rows, run_qualifications = _sensitivities(plan, base, base_values, rows, failures)
    by_swing = {m: sorted(sens_rows, key=lambda r: -(r["metrics"][m]["swing"] or 0.0)) for m in chosen_metrics}
    ranking = {m: [r["parameter"] for r in ranked] for m, ranked in by_swing.items()}
    primary = chosen_metrics[0]
    top = [f"{r['label']} ({r['metrics'][primary]['swing_pct_of_base']:.0f}%)" for r in by_swing[primary][:3]
           if r["metrics"][primary]["swing_pct_of_base"] is not None]
    live = sum(1 for r in rows.values() if str(r.get("engine_mode")) == "live")
    basis = "tea_live" if live else "tea_cache_exact"
    default_ranges = [name for name in names if not given.get(name) and relative_range is None]
    warnings = _warnings(sens_rows, primary, default_ranges, failures, run_qualifications)
    base_echo = {
        "polymer": polymer_id, "solvent": solvent_name, "energy_case": energy_case, "target_mass_percent": base["target_mass_percent"],
        "processing_capacity_mt_per_yr": base["processing_capacity_mt_per_yr"],
        "dissolution_temperature_c": base["dissolution_temperature_c"], "solvent_price_usd_per_kg": base["solvent_price_usd_per_kg"],
        "assumed_by_default": [n for n, value in (("target_mass_percent", target_mass_percent),
                                                  ("processing_capacity_mt_per_yr", processing_capacity_mt_per_yr),
                                                  ("dissolution_temperature_c", dissolution_temperature_c))
                               if value is None and n not in (process_overrides or {})],
        "metrics": base_values, **run_qualifications["base"],
    }
    metric_labels = [{"metric": m, "label": METRICS[m][0], "unit": METRICS[m][1]} for m in chosen_metrics]
    saved = save_snapshot("tornado", "latest_tornado.json", {
        "schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "polymer": polymer_id,
        "solvent": solvent_name, "basis": basis, "base": base_echo, "metrics": metric_labels, "rows": sens_rows, "ranking": ranking,
        "run_qualifications": run_qualifications, "warnings": warnings})
    extra: dict[str, Any] = {"figure_data_file": saved}
    if draw_plot:
        extra.update(_render(saved))
    return tool_success(
        tool, display=(f"Tornado for {polymer_id} washed in {solvent_name}: largest drivers of {METRICS[primary][0].lower()}: "
                       + ", ".join(top) + "." + (f" Plot: {extra['figure_file']}" if extra.get("figure_file") else "")),
        analysis_type="tea_tornado", basis=basis, base=base_echo, metrics=metric_labels,
        sensitivity_rows=sens_rows, ranking=ranking, run_qualifications=run_qualifications,
        simulations={"distinct_runs": len(configs), "live": live, "stored_or_reused": len(rows) - live, "failed": len(failures)},
        warnings=warnings, seconds=round(time.monotonic() - started, 1), **extra,
    )
