"""The process sheet a person confirms before a live run: its rows, units, value origins and layout."""

from __future__ import annotations

import textwrap
from typing import Any, Optional, Sequence

from . import tea_polymer_parameters, tea_worker
from .tea_process_config import _SHEET_REQUIRED_FIELDS, first_run_sheet_defaults
from .tea_schema import (
    _BOILER_COEFFICIENT_DEFAULTS, _COEFFICIENTS, _FLOWSHEET_SWITCH_DEFAULTS, public_process_field_names,
    _scenario_value_present, _sheet_values_match,
)


_STANDING_PREVIEW_SETPOINTS = (
    "dissolution_temperature_c",
    "precipitation_temperature_c",
    "dissolution_capacity",
)


def _sheet_standing_unavailable(
    reason: str, *, plastics_root: Optional[str] = None,
) -> dict[str, Any]:
    return {
        "badge": "unavailable",
        "can_cite_as_validated_process": False,
        "reason": reason,
        "plastics_root": plastics_root,
        "passed_plastics_root": False,
    }


def sheet_standing_preview(buffer: dict[str, Any]) -> dict[str, Any]:
    """Standing badge for the confirmation sheet. Not an MSP preview.

    Always inspects the resolved plastics root. Calling
    ``live_parameter_standing_payload`` with only row/solvent/config
    skips package inspection and would cite PE/Toluene 95/35/3 as
    validated on that thin path.
    """
    polymer = str(buffer.get("target_polymer") or "").strip()
    solvent = str(buffer.get("solvent") or "").strip()
    if not polymer or not solvent:
        missing = [
            name for name, value in (
                ("target_polymer", polymer),
                ("solvent", solvent),
            )
            if not value
        ]
        return {
            "badge": "incomplete",
            "can_cite_as_validated_process": False,
            "reason": "incomplete_process_config",
            "missing": missing,
            "plastics_root": None,
            "passed_plastics_root": False,
        }
    row = tea_polymer_parameters.polymer_row(polymer)
    if row is None:
        return _sheet_standing_unavailable(
            "unsupported_live_target", plastics_root=None,
        )
    root = tea_polymer_parameters.resolve_plastics_path()
    if root is None:
        return _sheet_standing_unavailable("missing_plastics_root")
    layout = tea_polymer_parameters.plastics_layout_diagnosis(root)
    if layout["layout"] == "unrecognised":
        return _sheet_standing_unavailable(
            "missing_package", plastics_root=str(root),
        )
    setpoints = {
        key: buffer[key]
        for key in _STANDING_PREVIEW_SETPOINTS
        if key in buffer and buffer[key] is not None
    }
    try:
        tea_polymer_parameters.inspect_cited_strap_sources(root)
        disagreements = tea_polymer_parameters.surface_package_disagreements(
            row, solvent, root,
        )
    except tea_polymer_parameters.PackageInspectionError as error:
        return _sheet_standing_unavailable(
            error.diagnostic_reason, plastics_root=str(root),
        )
    payload = tea_polymer_parameters.live_parameter_standing_payload(
        row,
        solvent=solvent,
        config=setpoints,
        package_disagreements=disagreements,
        plastics_root=root,
    )
    standing = dict(payload.get("live_parameter_standing") or {})
    validated = bool(payload.get("can_cite_as_validated_process"))
    return {
        "badge": "validated" if validated else "provisional",
        "can_cite_as_validated_process": validated,
        "reason": None if validated else "provisional_process",
        "plastics_root": str(root),
        "passed_plastics_root": True,
        "live_parameter_standing": standing,
        "provisional_parameters": list(
            standing.get("provisional_parameters") or [],
        ),
    }


def _screening_origin_fields(item: Any) -> dict[str, Any]:
    """The three from_screen keys on a shortlist item. Not a held fill."""
    if not isinstance(item, dict):
        return {}
    mapped = dict(item)
    if (
        "temperature_c" in mapped
        and not _scenario_value_present(mapped.get("dissolution_temperature_c"))
        and not _scenario_value_present(mapped.get("dissolution_temp_c"))
    ):
        mapped["dissolution_temperature_c"] = mapped.get("temperature_c")
    polymer = mapped.get("target_polymer") or mapped.get("target_plastic")
    temperature = mapped.get("dissolution_temperature_c")
    if temperature is None:
        temperature = mapped.get("dissolution_temp_c")
    fields: dict[str, Any] = {}
    if _scenario_value_present(polymer):
        fields["target_polymer"] = polymer
    if _scenario_value_present(mapped.get("solvent")):
        fields["solvent"] = mapped["solvent"]
    if _scenario_value_present(temperature):
        fields["dissolution_temperature_c"] = temperature
    return fields


def confirmation_sheet_field_origin(
    submitted: dict[str, Any],
    *,
    snapshot: dict[str, Any] | None = None,
    screening_item: Any = None,
    caller_keys: Sequence[str] = (),
    held_keys: Sequence[str] = (),
) -> dict[str, str]:
    """Origin map after a seen-and-submitted confirmation sheet.

    ``default`` is also legal on the evaluate payload via
    ``evaluate_caller_field_origin``. Silent ``_scenario_config`` fill
    still cannot mint ``default``.
    """
    energy = str(submitted.get("energy_case") or "C1")
    defaults = first_run_sheet_defaults(energy_case=energy)
    names = public_process_field_names(energy_case=energy)
    screen = _screening_origin_fields(screening_item)
    caller = {str(key) for key in caller_keys}
    held = {str(key) for key in held_keys}
    origin: dict[str, str] = {}
    for field in names:
        if field not in submitted:
            continue
        value = submitted.get(field)
        if field in _SHEET_REQUIRED_FIELDS and not _scenario_value_present(value):
            continue
        if snapshot is not None and field in snapshot:
            if not _sheet_values_match(value, snapshot.get(field)):
                origin[field] = "supplied"
                continue
        if field in screen and _sheet_values_match(value, screen[field]):
            origin[field] = "from_screen"
            continue
        if field in caller or field in held:
            origin[field] = "supplied"
            continue
        if field in defaults and _sheet_values_match(value, defaults[field]):
            origin[field] = "default"
            continue
        origin[field] = "supplied"
    return origin


def confirmation_sheet_field_origin_after_edit(
    submitted: dict[str, Any],
    *,
    snapshot: dict[str, Any] | None = None,
    previous: dict[str, str] | None = None,
) -> dict[str, str]:
    """Refresh origin after a later ``/process`` submit.

    Typed ``field=value`` edits become ``supplied``. Unedited
    ``from_screen`` / ``default`` tokens stay. Not a first-run fill.
    """
    if not previous:
        return confirmation_sheet_field_origin(submitted, snapshot=snapshot)
    origin = dict(previous)
    energy = str(submitted.get("energy_case") or "C1")
    names = public_process_field_names(energy_case=energy)
    defaults = first_run_sheet_defaults(energy_case=energy)
    for field in list(origin):
        if field not in names:
            origin.pop(field, None)
    for field in names:
        if field not in submitted:
            origin.pop(field, None)
            continue
        value = submitted.get(field)
        if field in _SHEET_REQUIRED_FIELDS and not _scenario_value_present(value):
            origin.pop(field, None)
            continue
        if snapshot is not None and field in snapshot:
            if not _sheet_values_match(value, snapshot.get(field)):
                origin[field] = "supplied"
                continue
        if field not in origin:
            if field in defaults and _sheet_values_match(value, defaults[field]):
                origin[field] = "default"
            else:
                origin[field] = "supplied"
    return origin


_SHEET_ORIGIN_TOKENS = (
    "supplied", "inherited", "from_screen", "default", "missing",
)


def confirmation_sheet_row_origin(
    field: str,
    buffer: dict[str, Any],
    *,
    origin: dict[str, str] | None = None,
) -> str:
    """Origin token printed on one confirmation-sheet row.

    A recorded map wins. Without a map this does not mint
    ``from_screen`` or ``inherited``. Not a ranking.
    """
    name = str(field)
    if isinstance(origin, dict) and name in origin:
        token = str(origin[name])
        if token in _SHEET_ORIGIN_TOKENS:
            return token
        return "missing"
    energy = str(buffer.get("energy_case") or "C1")
    names = public_process_field_names(energy_case=energy)
    if name not in names:
        return "missing"
    if name not in buffer:
        return "missing"
    value = buffer.get(name)
    if name in _SHEET_REQUIRED_FIELDS and not _scenario_value_present(value):
        return "missing"
    defaults = first_run_sheet_defaults(energy_case=energy)
    if name in defaults and _sheet_values_match(value, defaults[name]):
        return "default"
    if _scenario_value_present(value):
        return "supplied"
    return "missing"


_SHEET_FIELD_UNITS = {
    "target_polymer": "",
    "solvent": "",
    "target_mass_percent": "wt%",
    "processing_capacity_mt_per_yr": "MT/yr",
    "energy_case": "",
    "dissolution_temperature_c": "°C",
    "precipitation_temperature_c": "°C",
    "solvent_price_usd_per_kg": "USD/kg",
    "solvent_loss_pct": "%",
    "feedstock_distance_km": "km",
    "dissolution_capacity": "wt/vol %",
    "labor_cost_usd_per_employee_yr": "USD/employee/yr",
    **dict.fromkeys(_FLOWSHEET_SWITCH_DEFAULTS, ""),
    **{name: unit for name, (_default, unit) in _COEFFICIENTS.items()},
    "natural_gas_price_usd_per_m3": "USD/m3",
    "steam_power_depreciation": "",
}


def confirmation_sheet_row_units(
    field: str,
    buffer: dict[str, Any] | None = None,
) -> str:
    """Units printed on one confirmation-sheet row.

    Identity, enum, and boolean rows are blank. Not a ranking.
    """
    name = str(field)
    energy = str((buffer or {}).get("energy_case") or "C1")
    if name not in public_process_field_names(energy_case=energy):
        return ""
    return _SHEET_FIELD_UNITS.get(name, "")


def confirmation_sheet_not_on_this_instance(
    buffer: dict[str, Any] | None = None,
) -> tuple[str, ...]:
    """Knobs that exist on C1/C3 but not this instance.

    Omitted from the editable public name list, not missing required
    fields. Not a ranking.
    """
    energy = str((buffer or {}).get("energy_case") or "C1").upper()
    if energy in {"C1", "C3"}:
        return ()
    return tuple(_BOILER_COEFFICIENT_DEFAULTS)


def confirmation_sheet_not_on_this_instance_label(
    buffer: dict[str, Any] | None = None,
) -> str:
    energy = str((buffer or {}).get("energy_case") or "C2")
    if not str(energy).strip():
        energy = "C2"
    return f"not on this instance (energy_case={energy})"


_DERIVED_FROM_ENERGY_CASE = "derived from energy_case"


def confirmation_sheet_derived_energy_case_rows(
    buffer: dict[str, Any] | None = None,
) -> tuple[tuple[str, bool], ...]:
    """facilities / turbogenerator as bundled from energy_case.

    Not independent knobs. Not a ranking.
    """
    energy = str((buffer or {}).get("energy_case") or "C1").upper()
    bundle = tea_worker._ENERGY.get(energy)
    if bundle is None:
        return ()
    return (
        ("facilities", bundle["facilities"]),
        ("turbogenerator", bundle["turbogenerator"]),
    )


def confirmation_sheet_derived_energy_case_label() -> str:
    return _DERIVED_FROM_ENERGY_CASE


def confirmation_sheet_column_widths(
    rows: Sequence[tuple[str, str, str, str]],
) -> tuple[int, int, int, int]:
    """Min widths for field / value / units / origin on the confirmation sheet.

    Empty units and empty origin still occupy their slots. Origin pad
    is a display width, not a fifth closed origin token. Not a ranking.
    """
    field_width = len("field")
    value_width = len("value")
    units_width = len("units")
    origin_width = len("origin")
    for field, value, units, origin in rows:
        field_width = max(field_width, len(field))
        value_width = max(value_width, len(value))
        units_width = max(units_width, len(units))
        origin_width = max(origin_width, len(origin))
    return field_width, value_width, units_width, origin_width


_SHEET_LINE_WIDTH = 80
_SHEET_COL_SEP = 2


def _sheet_wrap_cell(text: str, width: int) -> list[str]:
    raw = str(text)
    if not raw:
        return [""]
    width = max(int(width), 1)
    wrapped = textwrap.wrap(
        raw,
        width=width,
        break_long_words=True,
        break_on_hyphens=False,
    )
    lines: list[str] = []
    for piece in wrapped or [raw]:
        if len(piece) <= width:
            lines.append(piece)
        else:
            lines.extend(
                piece[i:i + width] for i in range(0, len(piece), width)
            )
    return lines or [""]


def confirmation_sheet_format_row(
    field: str,
    value: str,
    units: str,
    origin: str,
    widths: tuple[int, int, int, int],
    *,
    line_width: int = _SHEET_LINE_WIDTH,
) -> str:
    """One four-slot confirmation-sheet row, columns padded.

    Empty units still occupy the units slot so origin stays in the
    origin column. When the padded row misses line_width, value stays
    on the field line and units/origin share a continuation. If the
    name slot leaves no value budget, the public name stays on its
    own line. Origin is sized from the right so derived from
    energy_case stays one visual cell. An unbreakable cell still
    splits so visual lines stay inside line_width; this is not an
    ellipsis. Public names stay contiguous. Origin pad is not a
    fifth closed origin token. Not a ranking.
    """
    field_width, value_width, units_width, origin_width = widths
    line_width = max(int(line_width), 1)
    padded = (
        f"{field:<{field_width}}  "
        f"{value:<{value_width}}  "
        f"{units:<{units_width}}  "
        f"{origin:<{origin_width}}"
    )
    if len(padded) <= line_width:
        return padded
    units_width = max(int(units_width), len("units"))
    origin_width = max(int(origin_width), len("origin"))
    value_budget = line_width - field_width - _SHEET_COL_SEP
    origin_col = max(line_width - origin_width, 0)
    units_start = origin_col - _SHEET_COL_SEP - units_width
    if units_start < 0:
        units_start = 0
        units_width = max(origin_col - _SHEET_COL_SEP, 1)
        origin_col = units_start + units_width + _SHEET_COL_SEP
    origin_budget = max(line_width - origin_col, 1)
    if value_budget < 1:
        rendered = [str(field)]
        wrap_width = max(line_width - 1, 1)
        if value:
            for extra in _sheet_wrap_cell(value, wrap_width):
                rendered.append(f" {extra}")
    else:
        value_lines = _sheet_wrap_cell(value, value_budget)
        rendered = [f"{field:<{field_width}}  {value_lines[0]}"]
        for extra in value_lines[1:]:
            rendered.append(f"{'':<{field_width}}  {extra}")
    if not units and not origin:
        return "\n".join(rendered)
    origin_lines = _sheet_wrap_cell(origin, origin_budget)
    units_cell = f"{units:<{units_width}}"
    rendered.append(
        f"{'':<{units_start}}{units_cell}  {origin_lines[0]}"
    )
    for extra in origin_lines[1:]:
        rendered.append(f"{'':<{origin_col}}{extra}")
    return "\n".join(rendered)
