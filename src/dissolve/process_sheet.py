"""The process confirmation sheet: the person sees and edits a plant before its cost and impact are computed."""

from __future__ import annotations

import copy
import json
import math
from typing import Any, Callable, Mapping

from rich.console import Console
from rich.markup import escape
from rich.prompt import Prompt

from dissolve import tea
from dissolve.terminal_picker import _interactive_stdin

_PROCESS_SHEET_HEADER = """\
[bold]Process confirmation[/]

This pane is every TEA/LCA public process variable the agent can vary.
Accept or edit; the dict you submit is what runs. Chemistry (τ, ρ, Cp,
Tm, Tb, oligomer, precipitation solubility) lives in
src/dissolve/tea_polymer_parameters.py and is expert_surface_only.
Recovery is not a knob. facilities/turbogenerator are derived from
energy_case. Commented-out setters are field_not_adjustable.

[dim]Enter to accept a value. field=value to edit. blank line or run to
submit. abort / q discards this buffer and does not run.[/]
"""
_BOOL_PROCESS_FIELDS = frozenset({
    "sell_leftover_plastic", "burn_leftover_plastic",
})
_TEXT_PROCESS_FIELDS = frozenset({
    "precipitation_temperature_format", "precipitation_configuration",
    "target_polymer", "solvent", "depreciation", "steam_power_depreciation",
})
# Fields entered as a fraction, with the example their refusal gives.
_FRACTION_EXAMPLES = {
    "irr": "0.10 is 10 percent",
    "income_tax": "0.21 is 21 percent",
    "finance_interest": "0.08 is 8 percent",
    "finance_fraction": "0.4 is 40 percent",
    "startup_FOCfrac": "1 is 100 percent",
    "startup_VOCfrac": "0.75 is 75 percent",
    "startup_salesfrac": "0.5 is 50 percent",
    "WC_over_FCI": "0.05 is 5 percent",
    "warehouse": "0.04 is 4 percent",
    "site_development": "0.09 is 9 percent",
    "additional_piping": "0.045 is 4.5 percent",
    "proratable_costs": "0.10 is 10 percent",
    "field_expenses": "0.10 is 10 percent",
    "construction": "0.20 is 20 percent",
    "contingency": "0.4 is 40 percent",
    "other_indirect_costs": "0.10 is 10 percent",
    "property_insurance": "0.007 is 0.7 percent",
    "maintenance": "0.03 is 3 percent",
}
_BELOW_ONE_FIELDS = frozenset({"irr", "income_tax", "finance_interest"})  # for these 1 itself is refused too


def _typed_list(text: str) -> list[Any]:
    """The items of a list typed as JSON, or with commas or semicolons between them."""
    if text.startswith("["):
        return json.loads(text)
    return [part.strip() for part in text.replace(";", ",").split(",") if part.strip()]


def _finite_number(field: str, value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _coerce_process_sheet_value(field: str, raw: str) -> Any:
    text = str(raw).strip()
    if field in _BOOL_PROCESS_FIELDS:
        token = text.casefold()
        if token in {"true", "yes", "1"}:
            return True
        if token in {"false", "no", "0"}:
            return False
        raise ValueError(f"{field} must be true or false")
    if field == "energy_case":
        case = text.upper()
        if case not in tea._ENERGY_CASES:
            raise ValueError("energy_case must be C1, C2, or C3")
        return case
    if field == "duration":
        years = _typed_list(text)
        if len(years) != 2:
            raise ValueError("duration must be two years, for example 2025, 2055")
        return (int(years[0]), int(years[1]))
    if field == "construction_schedule":
        fractions = _typed_list(text)
        if not fractions:
            raise ValueError("construction_schedule must be investment fractions, for example 0.08, 0.60, 0.32")
        return tuple(_finite_number(field, item) for item in fractions)
    if field in _TEXT_PROCESS_FIELDS:
        return text
    if field == "lang_factor" and not text:
        return None
    number = _finite_number(field, text)
    if field in _FRACTION_EXAMPLES and (number > 1 or (number == 1 and field in _BELOW_ONE_FIELDS)):
        raise ValueError(f"{field} is a fraction ({_FRACTION_EXAMPLES[field]})")
    return number


def _format_sheet_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (list, tuple)) and not isinstance(value, (str, bytes)):
        return ", ".join(_format_sheet_value(item) for item in value)
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e12:
            return str(int(value)) if abs(value) >= 1 else f"{value:g}"
        return f"{value:g}"
    if value is None:
        return ""
    return str(value)


# What a process call may name its plant with, besides the handle and row of a stored route.
_PLANT_ARGUMENTS = ("process_config", "process_configs", "screening_shortlist", "held_process_basis")


def _run_confirmed(original: Callable[..., Any], name: str, kwargs: dict[str, Any]) -> Any:
    """Run a process tool whose plant a person confirmed on the sheet; its result says so."""
    token = tea.PROCESS_CONFIRMATION.set("confirmed_on_sheet")
    try:
        return original(name, **kwargs)
    finally:
        tea.PROCESS_CONFIRMATION.reset(token)


def _overlay_on_sheet(sheet: Mapping[str, Any], scenario: Mapping[str, Any]) -> dict[str, Any]:
    """The confirmed sheet with each plant value the model names put in its public field."""
    proposed = copy.deepcopy(dict(sheet))
    for key, value in scenario.items():
        if value is None or str(key).startswith("_") or key == "label":
            continue
        public = tea._process_config_public_name(str(key)) or str(key)
        proposed[public] = tea._energy_case_token(value) if public == "energy_case" else value
    return proposed


def _agrees_with_sheet(config: Mapping[str, Any], sheet: Mapping[str, Any]) -> bool:
    """Every plant value the model names equals the confirmed sheet's (aliases and solvent names resolved)."""
    for key, value in config.items():
        if value is None or str(key).startswith("_") or key == "label":
            continue
        public = tea._process_config_public_name(str(key)) or str(key)
        if public not in sheet or not tea._process_config_values_equivalent(public, sheet[public], value):
            return False
    return True


def _process_request_plant(kwargs: Mapping[str, Any]) -> str:
    """The plant a process tool call names (its configs, screening handoff, or route handle), as one comparable
    string; the mode and sweep arguments are left out, so a sensitivity run on a confirmed plant stays bound."""
    plant = {
        key: kwargs[key]
        for key in (*_PLANT_ARGUMENTS, "handle", "row_id")
        if kwargs.get(key) is not None
    }
    return json.dumps(plant, sort_keys=True, default=str)


def _call_mode(kwargs: Mapping[str, Any]) -> str:
    return str(kwargs.get("mode") or "").strip().casefold()


def _needs_confirmation(name: str, kwargs: Mapping[str, Any]) -> bool:
    return name in tea.PROCESS_CONFIRM_TOOLS and _call_mode(kwargs) in {"evaluate", "sensitivity", "route"}


def _first_shortlisted(shortlist: Any) -> dict[str, Any] | None:
    items = shortlist.get("items") if isinstance(shortlist, dict) else None
    return next((item for item in items if isinstance(item, dict)), None) if isinstance(items, list) else None


def _handoff_plant(item: dict[str, Any] | None, held: Any) -> dict[str, Any] | None:
    """The plant a screening result hands over: the held basis with the first shortlisted candidate on top."""
    plant = dict(held) if isinstance(held, dict) else {}
    item = dict(item or {})
    if (
        "temperature_c" in item
        and not item.get("dissolution_temperature_c")
        and not item.get("dissolution_temp_c")
    ):
        item["dissolution_temperature_c"] = item.pop("temperature_c")
    for key in ("target_polymer", "target_plastic", "solvent", "dissolution_temperature_c", "dissolution_temp_c"):
        if key in item:
            plant[key] = item[key]
    return plant or None


def _named_plant(kwargs: Mapping[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """The plant a call names, and what tells the sheet where its values came from: the caller, or a screening result.
    Raises tea's scenario error on a field no plant has."""
    configs = list(kwargs.get("process_configs") or [])
    config, held = kwargs.get("process_config"), kwargs.get("held_process_basis")
    by_caller = isinstance(config, dict) or bool(configs)
    plant = config if isinstance(config, dict) else configs[0] if configs else None
    item = _first_shortlisted(kwargs.get("screening_shortlist"))
    if not isinstance(plant, dict):
        plant = _handoff_plant(item, held)
    for given in (config, *configs):
        if isinstance(given, dict):
            tea._refuse_process_config_ingest(given)
    if by_caller and plant is not None:
        return plant, {"caller_keys": list(plant)}
    return plant, {"screening_item": item, "held_keys": list(held) if isinstance(held, dict) else []}


def _fields_of(plant: Mapping[str, Any]) -> tuple[str, ...]:
    """The fields the plant's energy case has: C2, without a boiler, has two fewer."""
    return tea.public_process_field_names(energy_case=str(plant.get("energy_case") or "C1"))


def _sheet_rows(plant: dict[str, Any], origin: dict[str, str] | None) -> list[tuple[str, str, str, str]]:
    rows: list[tuple[str, str, str, str]] = []
    for field in _fields_of(plant):
        shown = _format_sheet_value(plant.get(field))
        if field == "irr" and plant.get("irr") is not None:
            shown = f"{plant['irr']} ({float(plant['irr']) * 100:g}%)"
        rows.append((
            field, shown, tea.confirmation_sheet_row_units(field, plant),
            tea.confirmation_sheet_row_origin(field, plant, origin=origin),
        ))
    for field, value in tea.confirmation_sheet_derived_energy_case_rows(plant):
        rows.append((field, _format_sheet_value(value), "", tea.confirmation_sheet_derived_energy_case_label()))
    for field in tea.confirmation_sheet_not_on_this_instance(plant):
        rows.append((field, tea.confirmation_sheet_not_on_this_instance_label(plant), "", ""))
    return rows


def _standing_line(plant: dict[str, Any]) -> str:
    preview = tea.sheet_standing_preview(plant)
    badge = preview.get("badge")
    if badge == "validated":
        return "[green]standing:[/] VALIDATED-process"
    if badge == "provisional":
        extra = ", ".join(preview.get("provisional_parameters") or [])
        return "[yellow]standing:[/] provisional" + (f" ({extra})" if extra else "")
    if badge == "unavailable":
        return f"[dim]standing:[/] unavailable/unverifiable ({preview.get('reason') or 'unverifiable'})"
    return "[dim]standing:[/] incomplete (need polymer and solvent)"


def _fit_fields_to_energy_case(plant: dict[str, Any]) -> None:
    """Drop the two fields that C2 does not have, or give them their defaults under C1 and C3."""
    if str(plant["energy_case"]) == "C2":
        plant.pop("natural_gas_price_usd_per_m3", None)
        plant.pop("steam_power_depreciation", None)
    else:
        plant.setdefault("natural_gas_price_usd_per_m3", tea._NATURAL_GAS_PRICE_USD_PER_M3)
        plant.setdefault("steam_power_depreciation", tea._STEAM_POWER_DEPRECIATION_DEFAULT)


class ProcessSheet:
    """The pane on which a person confirms a plant before a tool costs it, and the plant they confirmed last."""

    def __init__(self, console: Console, *, quiet: bool = False):
        self.console = console
        self.quiet = quiet
        self.clear()

    def clear(self) -> None:
        self.plant: dict[str, Any] | None = None  # as submitted; later process calls run on it
        self.field_origin: dict[str, str] | None = None
        self.confirmed = False  # for a tool call, not only edited with /process
        self.confirmed_request: str | None = None  # the plant that call named

    def open(self) -> None:
        """/process: edit the plant that the next process call will start from."""
        seed = self.plant or tea.seed_public_process_config()
        submitted = self.edit(seed, require_submit=False, origin=self.field_origin)
        if submitted is None:
            self.console.print("[dim]Process sheet discarded.[/]")
            return
        self.plant = submitted
        self.field_origin = tea.confirmation_sheet_field_origin_after_edit(
            submitted, snapshot=seed, previous=self.field_origin,
        )
        self.console.print("[dim]Process sheet kept in this session buffer.[/]")

    def dispatch(self, original: Callable[..., Any], name: str, kwargs: dict[str, Any]) -> Any:
        """``original(name, **kwargs)``. A call that costs a plant runs on the one the person confirmed: the sheet opens
        the first time, and again when a call contradicts it."""
        if not (_needs_confirmation(name, kwargs) and _interactive_stdin(quiet=self.quiet)):
            return original(name, **kwargs)
        if not (self.confirmed and self._same_plant(kwargs)):
            try:
                confirmed = self._confirm(kwargs)
            except tea._ScenarioInputError as error:
                return {"success": False, "error": str(error), "error_code": error.error_code, **error.details}
            if not confirmed:
                return {
                    "success": False,
                    "error": "Process confirmation aborted; the model args did not run.",
                    "error_code": "process_confirmation_aborted",
                }
        return self._stamp_field_origin(_run_confirmed(original, name, self._on_confirmed_plant(kwargs)))

    def _confirm(self, kwargs: dict[str, Any]) -> bool:
        """Open the sheet on the plant a call names; False when the person aborts."""
        requested = _process_request_plant(kwargs)
        plant, named_by = (None, {}) if _call_mode(kwargs) == "route" else _named_plant(kwargs)
        seed = self._seed(plant)
        submitted = self.edit(seed, origin=tea.confirmation_sheet_field_origin(seed, snapshot=seed, **named_by))
        if submitted is None:
            return False
        self.plant = submitted
        self.field_origin = tea.confirmation_sheet_field_origin(submitted, snapshot=seed, **named_by)
        self.confirmed, self.confirmed_request = True, requested
        return True

    def _seed(self, plant: dict[str, Any] | None) -> dict[str, Any]:
        """Prefer the sheet the person already filled in. The model's values never go on it, except when they contradict
        a plant the person confirmed: then the sheet shows the confirmed plant with the model's named values in place,
        so the person sees exactly what would change."""
        if self.plant is None:
            return tea.seed_public_process_config(plant)
        if self.confirmed and plant is not None:
            return _overlay_on_sheet(self.plant, plant)
        return self.plant

    def _on_confirmed_plant(self, kwargs: dict[str, Any]) -> dict[str, Any]:
        """The call's arguments with the confirmed plant in place of the one the model named. A stored route stays named
        by its handle and row; the sheet fills in only the three fields a route call may set."""
        out = dict(kwargs)
        if _call_mode(kwargs) != "route":
            out["process_config"] = self.plant
            for key in _PLANT_ARGUMENTS[1:]:
                out.pop(key, None)
            return out
        for key in _PLANT_ARGUMENTS:
            out.pop(key, None)
        for field in ("processing_capacity_mt_per_yr", "energy_case", "precipitation_temperature_c"):
            if field not in out and self.plant.get(field) is not None:
                out[field] = self.plant[field]
        return out

    def _same_plant(self, kwargs: dict[str, Any]) -> bool:
        """Whether a later process call stays on the plant the person confirmed. It does when it repeats the call made
        at confirmation, or when every value it names agrees with the confirmed sheet (a bare {"target_polymer":
        "LDPE"} leans on the sheet for the rest). A value that contradicts the sheet (PS in toluene after a
        confirmed PET in THF, or irr 0.15 against a confirmed 0.10) opens the sheet again: the person sees the change
        instead of the confirmed plant running silently under the new question."""
        if _process_request_plant(kwargs) == self.confirmed_request:
            return True
        if kwargs.get("handle") is not None or kwargs.get("row_id") is not None:
            return False  # another stored route: its capacity, energy case and precipitation are confirmed afresh
        plants = [kwargs.get("process_config"), *(kwargs.get("process_configs") or []), kwargs.get("held_process_basis")]
        named = [plant for plant in plants if isinstance(plant, dict)]
        shortlist = kwargs.get("screening_shortlist")
        for item in (shortlist.get("items") or []) if isinstance(shortlist, dict) else []:
            if isinstance(item, dict):
                named.append({
                    "target_polymer": item.get("target_polymer") or item.get("target_plastic"),
                    "solvent": item.get("solvent"),
                    "dissolution_temperature_c": next(
                        (item[key] for key in ("dissolution_temperature_c", "dissolution_temp_c", "temperature_c")
                         if item.get(key) is not None),
                        None,
                    ),
                })
        return all(_agrees_with_sheet(item, self.plant or {}) for item in named)

    def _stamp_field_origin(self, result: Any) -> Any:
        """The result with, on every plant row that lacks it, where each confirmed value came from."""
        origin = self.field_origin
        if not origin or not isinstance(result, dict):
            return result
        payload = result["data"] if isinstance(result.get("data"), dict) else result
        rows = [
            row for key in ("comparison_rows", "sensitivity_rows") if isinstance(payload.get(key), list)
            for row in payload[key] if isinstance(row, dict)
        ]
        for holder in (*rows, payload) if rows else ():
            holder.setdefault("field_origin", dict(origin))
        return result

    def show(self, plant: dict[str, Any], origin: dict[str, str] | None = None) -> None:
        self.console.print(_PROCESS_SHEET_HEADER)
        rows = _sheet_rows(plant, origin)
        widths = tea.confirmation_sheet_column_widths(rows)
        line_width = max(int(self.console.width), 1)
        for row in (("field", "value", "units", "origin"), *rows):
            for visual in tea.confirmation_sheet_format_row(*row, widths, line_width=line_width).splitlines():
                self.console.print(visual)
        missing = tea.missing_public_process_fields(plant)
        if missing:
            self.console.print(f"[yellow]missing:[/] {', '.join(missing)}")
        self.console.print(_standing_line(plant))

    def _set_field(self, plant: dict[str, Any], field: str, raw: str) -> None:
        """One typed edit, with what follows from it; a value that cannot be read is refused and changes nothing."""
        try:
            plant[field] = _coerce_process_sheet_value(field, raw)
        except ValueError as error:
            self.console.print(f"[red]{escape(str(error))}[/]")
            return
        if field == "energy_case":
            _fit_fields_to_energy_case(plant)

    def edit(
        self,
        plant: dict[str, Any],
        *,
        require_submit: bool = True,
        prompt_fn: Callable[..., str] | None = None,
        origin: dict[str, str] | None = None,
    ) -> dict[str, Any] | None:
        """Ask for each field, then for field=value changes. Returns an edited copy, or None on abort."""
        ask = prompt_fn or Prompt.ask
        plant = copy.deepcopy(plant)
        self.show(plant, origin=origin)
        for field in tea.public_process_field_names():
            if field not in _fields_of(plant):  # looked up at each field: an edit of energy_case changes them
                continue
            default = _format_sheet_value(plant.get(field))
            try:
                raw = str(ask(field, default=default) or "").strip()
            except (EOFError, KeyboardInterrupt):
                return None
            if not raw or raw == default:
                continue
            if raw.casefold() in {"abort", "q"}:
                return None
            if raw.casefold() == "run":
                break
            self._set_field(plant, field, raw)
        while True:
            try:
                line = str(ask("edit field=value, run, or abort", default="") or "").strip()
            except (EOFError, KeyboardInterrupt):
                return None
            if not line or line.casefold() == "run":
                missing = tea.missing_public_process_fields(plant)
                if missing:
                    self.console.print(f"[red]incomplete_process_config:[/] {', '.join(missing)}")
                    if require_submit:
                        continue
                return plant
            if line.casefold() in {"abort", "q"}:
                return None
            if "=" not in line:
                self.console.print("[yellow]Use field=value, run, or abort.[/]")
                continue
            field, _, raw = line.partition("=")
            field = field.strip()
            if field not in _fields_of(plant):
                self.console.print(f"[yellow]unknown_process_field:[/] {escape(field)}")
                continue
            self._set_field(plant, field, raw)
