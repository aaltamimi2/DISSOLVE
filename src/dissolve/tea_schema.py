"""The fields of a TEA plant: their names and other spellings, units, defaults and the checks of their values."""

from __future__ import annotations

import math
import re
from typing import Any, Collection, Literal, Mapping, Sequence

from . import tea_worker
from .contracts import tool_error
from .tool_inputs import _InputError


# The names the stored-record lookup and the energy case go by, each with the other spellings it is recognised by.
_SENSITIVITY_AXIS_ALIASES = {
    "solvent_price": ("price", "solvent_cost"),
    "plant_scale": ("scale", "capacity", "processing_capacity", "plant capacity", "plant size"),
    "solvent_loss": ("loss", "solvent_makeup"),
    "dissolution_temperature": ("dissolution_temp", "dissolution"),
    "precipitation_temperature": ("precipitation_temp", "precipitation"),
    "feedstock_distance": ("distance", "transport_distance"),
    "feed_composition": ("feed", "target_fraction", "target plastic fraction"),
}
_LEVEL_SELECTOR_ALIASES = {
    "low_high": ("lows and highs", "low and high", "low high pair", "extremes"),
}
_RECORD_FORM_ALIASES = {
    "per_record": ("individual records", "recordwise"),
    "grouped_comparison": ("aggregate", "comparison", "aggregate comparison", "grouped"),
}
_ENERGY_CASE_ALIASES = {
    "C1": ("case 1", "CHP", "onsite CHP", "on site boiler and turbogenerator", "combined heat and power"),
    "C2": ("case 2", "grid electricity", "grid power", "grid only"),
    "C3": ("case 3", "hybrid", "grid plus onsite boiler"),
}

TeaSensitivityAxis = Literal[*_SENSITIVITY_AXIS_ALIASES]
TeaSensitivityLevelSelector = Literal[*_LEVEL_SELECTOR_ALIASES]
TeaRecordForm = Literal[*_RECORD_FORM_ALIASES]


def normalize_tea_vocabulary(value: object) -> str:
    """Normalize case and separators without interpreting request prose."""
    return "_".join(re.findall(r"[^\W_]+", str(value or "").casefold()))


def _name_by_spelling(aliases: Mapping[str, tuple[str, ...]]) -> dict[str, str]:
    return {
        normalize_tea_vocabulary(spelling): name
        for name, others in aliases.items()
        for spelling in (name, *others)
    }


_AXIS_BY_SPELLING = _name_by_spelling(_SENSITIVITY_AXIS_ALIASES)
_LEVEL_SELECTOR_BY_SPELLING = _name_by_spelling(_LEVEL_SELECTOR_ALIASES)
_RECORD_FORM_BY_SPELLING = _name_by_spelling(_RECORD_FORM_ALIASES)
_ENERGY_CASE_BY_SPELLING = _name_by_spelling(_ENERGY_CASE_ALIASES)


def _canonical_name(value: object, name_by_spelling: Mapping[str, str]) -> str:
    """The name for any of its spellings; other text comes back as it was given, for the caller to refuse."""
    return name_by_spelling.get(normalize_tea_vocabulary(value), str(value or ""))


def _energy_case_token(value: object) -> str:
    """C1, C2 or C3 for the case or any of its aliases ("CHP", "grid electricity", "case 3"). Other text comes back
    upper-cased, for the caller to refuse. Everything that reads an energy case reads it here, so "CHP" is the C1
    plant everywhere."""
    return _canonical_name(value, _ENERGY_CASE_BY_SPELLING).strip().upper()


# The twelve required fields of a plant: as the worker names them, then with the public name of each.
_CONFIG_FIELDS = (
    "solvent", "target_plastic", "target_plastic_percent",
    "processing_capacity", "energy_case", "dissolution_temperature_c",
    "precipitation_temperature_c", "solvent_price", "solvent_loss_pct",
    "feedstock_distance_km", "dissolution_capacity", "labor_cost",
)
# In field order, because the first bad number is the one a refusal names.
_NUMERIC_FIELDS = tuple(
    name for name in _CONFIG_FIELDS if name not in {"solvent", "target_plastic", "energy_case"}
)
_DESIGN_POINT_PUBLIC_FIELDS = (
    ("target_plastic", "target_polymer"),
    ("solvent", "solvent"),
    ("target_plastic_percent", "target_mass_percent"),
    ("processing_capacity", "processing_capacity_mt_per_yr"),
    ("energy_case", "energy_case"),
    ("dissolution_temperature_c", "dissolution_temperature_c"),
    ("precipitation_temperature_c", "precipitation_temperature_c"),
    ("solvent_price", "solvent_price_usd_per_kg"),
    ("solvent_loss_pct", "solvent_loss_pct"),
    ("feedstock_distance_km", "feedstock_distance_km"),
    ("dissolution_capacity", "dissolution_capacity"),
    ("labor_cost", "labor_cost_usd_per_employee_yr"),
)
_PUBLIC_BY_INTERNAL = dict(_DESIGN_POINT_PUBLIC_FIELDS)
_SCENARIO_ALIASES = {
    "target_mass_percent": "target_plastic_percent",
    "processing_capacity_mt_per_yr": "processing_capacity",
    "dissolution_temp_c": "dissolution_temperature_c",
    "precipitation_temp_c": "precipitation_temperature_c",
    "solvent_price_usd_per_kg": "solvent_price",
    "labor_cost_usd_per_employee_yr": "labor_cost",
}
_PUBLIC_REQUIRED_FIELDS = tuple(
    public for _internal, public in _DESIGN_POINT_PUBLIC_FIELDS
)
_ROUTE_REMAINDER_PUBLIC_FIELDS = _PUBLIC_REQUIRED_FIELDS[7:]
_FROM_SCREEN_FIELDS = (
    "target_polymer", "solvent", "dissolution_temperature_c",
)
_NINE_HELD_PUBLIC_FIELDS = tuple(
    name for name in _PUBLIC_REQUIRED_FIELDS
    if name not in _FROM_SCREEN_FIELDS
)
_PUBLIC_FIELD_SOURCE_KEYS = {
    public: frozenset({
        public,
        internal,
        *(
            alias
            for alias, target in _SCENARIO_ALIASES.items()
            if target == internal
        ),
        *(("target_plastic",) if public == "target_polymer" else ()),
    })
    for internal, public in _DESIGN_POINT_PUBLIC_FIELDS
}
# The switches that change the flowsheet, or what happens to the leftover plastic. They are not among the required
# fields, but they are part of the key a stored plant is found by. A stored plant that lacks them ran at these values.
_FLOWSHEET_SWITCH_DEFAULTS = {
    "sell_leftover_plastic": False,
    "burn_leftover_plastic": False,
    "precipitation_temperature_format": "constant",
    "precipitation_configuration": "integrated heat transfer",
}
_PRECIPITATION_FORMATS = frozenset({"constant", "drop"})
_PRECIPITATION_CONFIGURATIONS = frozenset({
    "integrated heat transfer", "solvent mixing",
})
_MAX_OPERATING_DAYS = 366.0
_DEPRECIATION_SCHEDULE_PREFIXES = ("MACRS", "SL", "DDB", "SYD")
# BioSTEAM TEA.depreciation_schedules MACRS keys (U.S. IRS Pub 946).
_MACRS_IMPLEMENTED_YEARS = frozenset({3, 5, 7, 10, 15, 20})
# The financial and operating coefficients, in the order the sheet and the result rows list them: the value the worker
# runs each at when none is given, and its unit. Each of them moves the selling price, so each is part of the serve key;
# a stored plant that lacks them ran at these values.
_COEFFICIENTS = {
    "irr": (tea_worker._IRR_DEFAULT, "fraction"),
    "income_tax": (tea_worker._INCOME_TAX_DEFAULT, "fraction"),
    "operating_days": (tea_worker._OPERATING_DAYS_DEFAULT, "days"),
    "labor_burden": (tea_worker._LABOR_BURDEN_DEFAULT, "fraction"),
    "finance_interest": (tea_worker._FINANCE_INTEREST_DEFAULT, "fraction"),
    "finance_years": (tea_worker._FINANCE_YEARS_DEFAULT, "years"),
    "finance_fraction": (tea_worker._FINANCE_FRACTION_DEFAULT, "fraction"),
    "startup_months": (tea_worker._STARTUP_MONTHS_DEFAULT, "months"),
    "startup_FOCfrac": (tea_worker._STARTUP_FOCFRAC_DEFAULT, "fraction"),
    "startup_VOCfrac": (tea_worker._STARTUP_VOCFRAC_DEFAULT, "fraction"),
    "startup_salesfrac": (tea_worker._STARTUP_SALESFRAC_DEFAULT, "fraction"),
    "WC_over_FCI": (tea_worker._WC_OVER_FCI_DEFAULT, "fraction"),
    "warehouse": (tea_worker._WAREHOUSE_DEFAULT, "fraction"),
    "site_development": (tea_worker._SITE_DEVELOPMENT_DEFAULT, "fraction"),
    "additional_piping": (tea_worker._ADDITIONAL_PIPING_DEFAULT, "fraction"),
    "proratable_costs": (tea_worker._PRORATABLE_COSTS_DEFAULT, "fraction"),
    "field_expenses": (tea_worker._FIELD_EXPENSES_DEFAULT, "fraction"),
    "construction": (tea_worker._CONSTRUCTION_DEFAULT, "fraction"),
    "contingency": (tea_worker._CONTINGENCY_DEFAULT, "fraction"),
    "other_indirect_costs": (tea_worker._OTHER_INDIRECT_COSTS_DEFAULT, "fraction"),
    "property_insurance": (tea_worker._PROPERTY_INSURANCE_DEFAULT, "fraction"),
    "maintenance": (tea_worker._MAINTENANCE_DEFAULT, "fraction"),
    "duration": (tea_worker._DURATION_DEFAULT, "year"),
    "depreciation": (tea_worker._DEPRECIATION_DEFAULT, ""),
    "construction_schedule": (tea_worker._CONSTRUCTION_SCHEDULE_DEFAULT, "fraction"),
    "lang_factor": (tea_worker._LANG_FACTOR_DEFAULT, ""),
    "feedstock_price_usd_per_kg": (tea_worker._FEEDSTOCK_PRICE_USD_PER_KG, "USD/kg"),
    "centrifuged_plastic_solvent_content_pct": (tea_worker._CENTRIFUGED_PLASTIC_SOLVENT_CONTENT_PCT, "%"),
}
# The ones checked as plain numbers, in the order they are checked: every one before the venture's years.
_PLANT_NUMBER_COEFFICIENTS = tuple(_COEFFICIENTS)[:tuple(_COEFFICIENTS).index("duration")]
# The coefficients given as a fraction, with the example shown to a caller who sent a percentage.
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
# Most fractions may be the whole (1); these three may not.
_FRACTIONS_BELOW_ONE = {
    "irr": "between 0 and 1 exclusive", "income_tax": "in [0, 1)", "finance_interest": "in [0, 1)",
}
# The two more that a plant with an on-site boiler (C1 and C3) has.
_NATURAL_GAS_PRICE_USD_PER_M3 = tea_worker._NATURAL_GAS_PRICE_USD_PER_M3
_STEAM_POWER_DEPRECIATION_DEFAULT = tea_worker._STEAM_POWER_DEPRECIATION_DEFAULT
_BOILER_COEFFICIENT_DEFAULTS = {
    "natural_gas_price_usd_per_m3": _NATURAL_GAS_PRICE_USD_PER_M3,
    "steam_power_depreciation": _STEAM_POWER_DEPRECIATION_DEFAULT,
}
_COEFFICIENT_DEFAULTS = {name: default for name, (default, _unit) in _COEFFICIENTS.items()}
# Every plant field beyond the twelve required ones.
_INHERIT_OPTIONAL_KEYS = (*_FLOWSHEET_SWITCH_DEFAULTS, *_COEFFICIENT_DEFAULTS, *_BOILER_COEFFICIENT_DEFAULTS)
_PLANT_FIELDS = frozenset({*_PUBLIC_REQUIRED_FIELDS, *_INHERIT_OPTIONAL_KEYS})
_SCENARIO_ALLOWED_KEYS = frozenset({
    *_PUBLIC_REQUIRED_FIELDS,
    *_CONFIG_FIELDS,
    *_SCENARIO_ALIASES,
    *_INHERIT_OPTIONAL_KEYS,
    "facilities",
    "turbogenerator",
    "lca_cfs",
    "label",
})

_ORIGINAL_THERMO_RANK_KEY = "_original_thermo_rank"

_FIELD_NOT_ADJUSTABLE_NAMES = frozenset({
    "centrifuged_precipitate_solvent_content",
    "set_centrifuged_precipitate_solvent_content",
    "screw_press_solvent_content",
    "set_screw_press_solvent_content",
    "boiling_point",
    "set_boiling_point",
})
_FIELD_NOT_IN_MODEL_NAMES = frozenset({
    "recovery", "recovery_fraction", "set_recovery",
})
_EXPERT_SURFACE_ONLY_NAMES = frozenset({
    "tau_h", "dissolution_tau_h", "precipitation_tau_h",
    "rho_kg_m3", "cp_j_per_g_k", "tm_k", "tb_k",
    "oligomer", "precipitation_solubility_wt_wt",
    "precipitation_solubility",
})

_LCA_CF_FIELDS = frozenset(
    f"{contributor}_{metric}"
    for contributor in ("natural_gas", "solvent", "water", "electricity")
    for metric in ("gwp", "htc", "htnc", "etox")
)
_ENERGY_CASES = {
    "C1": "on-site boiler and turbogenerator (CHP)",
    "C2": "grid electricity with no on-site utilities",
    "C3": "grid electricity plus on-site boiler",
}
_REQUESTED_METRIC_ALIASES = {
    "minimum_selling_price": "msp", "capital_cost": "tci",
    "total_capital_investment": "tci", "capex": "tci",
    "operating_cost": "aoc", "annual_operating_cost": "aoc", "opex": "aoc",
    "cost_per_kg": "msp", "capital": "tci",
}


def _finite(value: Any, field: str) -> float:
    if isinstance(value, bool):  # float(True) is 1.0: operating_days=true would cost a plant that runs one day a year
        raise ValueError(f"{field} must be a finite number, not true or false")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field} must be a finite number") from error
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _key(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _validated_lca_cfs(value: Any) -> dict[str, float]:
    """Validate an explicit live-run override without silently filling it."""
    if not isinstance(value, dict):
        raise ValueError("lca_cfs must be an object of characterization factors")
    unknown = sorted(set(value) - _LCA_CF_FIELDS)
    if unknown:
        raise ValueError("Unsupported lca_cfs fields: " + ", ".join(unknown))
    return {key: _finite(raw, f"lca_cfs.{key}") for key, raw in value.items()}


def public_process_field_names(*, energy_case: str = "C1") -> tuple[str, ...]:
    """Public process_config names the confirmation sheet can edit."""
    names = (*_PUBLIC_REQUIRED_FIELDS, *_FLOWSHEET_SWITCH_DEFAULTS, *_COEFFICIENT_DEFAULTS)
    if _energy_case_token(energy_case or "C1") in {"C1", "C3"}:
        names += tuple(_BOILER_COEFFICIENT_DEFAULTS)
    return names


class _ScenarioInputError(ValueError):
    """A supplied value that cannot be costed, with the error code and the details of its refusal."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str,
        **details: Any,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.details = details


def _refusal(tool: str, error: Exception, error_code: str = "", **more: Any) -> str:
    """The tool's answer to a refused input: the error's own code and details, or error_code when it has none."""
    if isinstance(error, _InputError):
        return tool_error(tool, str(error), error_code=error.code, **error.detail, **more)
    if hasattr(error, "error_code"):
        return tool_error(tool, str(error), error_code=error.error_code, **error.details, **more)
    return tool_error(tool, str(error), error_code=error_code, **more)


def _invalid_field(field: str, message: str, supplied: Any) -> _ScenarioInputError:
    """The error for one field whose supplied value the plant cannot run."""
    return _ScenarioInputError(message, error_code="invalid_scenario", field=field, supplied=supplied)


class _MissingScenarioBasis(_ScenarioInputError):
    """A route stage lacks an input that nobody supplied, such as the price of its solvent."""


def _coefficient_defaults_for(config: dict[str, Any]) -> dict[str, Any]:
    has_boiler = str(config.get("energy_case") or "").upper() in {"C1", "C3"}
    return {**_COEFFICIENT_DEFAULTS, **(_BOILER_COEFFICIENT_DEFAULTS if has_boiler else {})}


def _project_coefficients(config: dict[str, Any]) -> dict[str, Any]:
    """The coefficients of a plant, with the default for each one it does not give."""
    projected: dict[str, Any] = {}
    for key, default in _coefficient_defaults_for(config).items():
        value = config.get(key)
        if value is None:
            projected[key] = default
        elif value == "" and (
            default is None or isinstance(default, (str, tuple, list))
        ):
            projected[key] = default
        elif default is None:
            projected[key] = value
        elif isinstance(default, str):
            projected[key] = str(value)
        elif key == "duration":
            projected[key] = tuple(int(item) for item in value)
        elif isinstance(default, (tuple, list)):
            projected[key] = tuple(round(float(item), 10) for item in value)
        else:
            projected[key] = float(value)
    return projected


def _depreciation_schedule_token(value: Any, field: str = "depreciation") -> str:
    """The schedule by BioSTEAM's name for it: the method, then its number of years."""
    token = value.strip() if isinstance(value, str) else ""
    if not token:
        raise _invalid_field(field, f"{field} must be a BioSTEAM schedule name such as MACRS7.", value)
    for prefix in _DEPRECIATION_SCHEDULE_PREFIXES:
        if not token.startswith(prefix):
            continue
        years = token[len(prefix):]
        if years == "":
            if prefix == "MACRS":  # BioSTEAM has MACRS tables for 3-20 years only; a bare MACRS fails at run time
                raise _invalid_field(field, f"{field} MACRS needs a recovery period, such as MACRS7.", value)
            return token  # SL, DDB and SYD without years run over the venture's years
        try:
            count = int(years)
        except ValueError:
            break
        if count <= 0:
            break
        if prefix == "MACRS" and count not in _MACRS_IMPLEMENTED_YEARS:
            raise _invalid_field(
                field,
                f"{field} name has a valid format, but that MACRS schedule is not implemented in BioSTEAM.",
                value,
            )
        return f"{prefix}{count}"  # "MACRS07" runs as MACRS7 in BioSTEAM; one name keeps one serve key
    raise _invalid_field(
        field,
        f"{field} must have format '{{schedule}}{{years}}', where schedule is MACRS, SL, DDB, or SYD.",
        value,
    )


def _duration_year(value: Any, supplied: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise _invalid_field("duration", "duration years must be integers.", supplied)


def _duration_pair(value: Any) -> tuple[int, int]:
    """The first and the last year of the venture, as BioSTEAM takes them. A number of years is refused."""
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise _invalid_field(
            "duration", "duration must be a two-year (start, end) pair such as (2025, 2055).", value,
        )
    start, end = (_duration_year(year, value) for year in value)
    if end <= start:
        raise _invalid_field("duration", "duration end year must be after the start year.", value)
    return (start, end)


def _construction_schedule(value: Any) -> tuple[float, ...]:
    """The share of the fixed capital spent in each construction year.

    BioSTEAM multiplies the capital by each share without normalizing, so the shares must lie in [0, 1] and add up to 1:
    [0.08, 0.60] would leave 32 % of the capital unspent and the selling price too low.
    """
    field = "construction_schedule"
    if not isinstance(value, (list, tuple)) or not value:
        raise _invalid_field(
            field, f"{field} must be a sequence of investment fractions such as (0.08, 0.60, 0.32).", value,
        )
    fractions: list[float] = []
    for item in value:
        if isinstance(item, bool):
            raise _invalid_field(field, f"{field} fractions must be numbers.", value)
        try:
            fraction = round(_finite(item, field), 10)
        except ValueError:
            raise _invalid_field(field, f"{field} fractions must be finite numbers.", value) from None
        if fraction < 0:
            raise _invalid_field(field, f"{field} fractions must be nonnegative.", value)
        fractions.append(fraction)
    if any(fraction > 1 for fraction in fractions) or abs(sum(fractions) - 1.0) > 1e-6:
        raise _invalid_field(
            field,
            f"{field} fractions must each be at most 1 and sum to 1 "
            f"(these sum to {sum(fractions):g}), such as (0.08, 0.60, 0.32).",
            value,
        )
    return tuple(fractions)


def _refuse_reserved_process_fields(supplied: dict[str, Any]) -> None:
    for key in supplied:
        name = str(key)
        if name in _FIELD_NOT_ADJUSTABLE_NAMES:
            raise _ScenarioInputError(
                f"{name} is commented out on BaselineSTRAPProcess; it is "
                "not a setter on this instance.",
                error_code="field_not_adjustable",
                field=name,
            )
        if name in _FIELD_NOT_IN_MODEL_NAMES:
            raise _ScenarioInputError(
                "Recovery is an output of the unit operations, not an "
                "input; there is no set_recovery on the governed model.",
                error_code="field_not_in_model",
                field=name,
            )
        if name in _EXPERT_SURFACE_ONLY_NAMES:
            raise _ScenarioInputError(
                f"{name} lives on the expert surface "
                "src/dissolve/tea_polymer_parameters.py, not the process "
                "sheet.",
                error_code="expert_surface_only",
                field=name,
                expert_surface="src/dissolve/tea_polymer_parameters.py",
            )
        if name == "polymer_ratio":
            raise _ScenarioInputError(
                "polymer_ratio is registered only on a multistep instance; "
                "pair TEA is single-step.",
                error_code="field_not_on_this_instance",
                field="polymer_ratio",
            )
        if name == "precipitation_temperature_drop_pct":
            raise _ScenarioInputError(
                "precipitation_temperature_drop_pct exists only when "
                "precipitation_temperature_format is 'drop'.",
                error_code="field_not_on_this_instance",
                field="precipitation_temperature_drop_pct",
            )


def _coefficient_refusal(field: str, value: float) -> str | None:
    """Why the plant cannot run this coefficient at this number; None when it can."""
    if field in _FRACTION_EXAMPLES:
        allowed = _FRACTIONS_BELOW_ONE.get(field, "in [0, 1]")
        if value > 1 or (value == 1 and field in _FRACTIONS_BELOW_ONE):
            return f"{field} is a fraction ({_FRACTION_EXAMPLES[field]}), not a percent integer."
        if value < 0 or (value == 0 and field == "irr"):
            return f"{field} must be a fraction {allowed}."
    elif field == "operating_days":
        if not 0 < value <= _MAX_OPERATING_DAYS:
            return f"operating_days must be above 0 and at most {_MAX_OPERATING_DAYS:g} (days in a year)."
    elif field == "finance_years":
        if value <= 0:
            return "finance_years must be positive."
        if not value.is_integer():
            return "finance_years must be a whole number of years."
    elif field == "centrifuged_plastic_solvent_content_pct":
        if not 0 <= value <= 100:
            return "centrifuged_plastic_solvent_content_pct must be between 0 and 100."
    elif field in ("feedstock_price_usd_per_kg", "natural_gas_price_usd_per_m3"):
        if value < 0:
            return f"{field} must be nonnegative"
    elif value < 0:
        return f"{field} must be nonnegative."
    elif field == "startup_months" and value > 12:
        return "startup_months must be at most 12."
    return None


def _number_coefficient(supplied: dict[str, Any], field: str) -> float:
    value = _finite(supplied[field], field)
    refusal = _coefficient_refusal(field, value)
    if refusal:
        raise _invalid_field(field, refusal, supplied[field])
    return value


def _validated_boiler_coefficients(supplied: dict[str, Any], energy_case: str) -> dict[str, Any]:
    """The two coefficients of a plant with its own boiler (C1 and C3)."""
    given = [
        field for field in _BOILER_COEFFICIENT_DEFAULTS
        if field in supplied and (field == "natural_gas_price_usd_per_m3" or supplied[field] not in (None, ""))
    ]
    if energy_case == "C2":
        if given:
            raise _ScenarioInputError(
                f"{given[0]} is not on this instance; energy_case C2 has no boiler.",
                error_code="energy_case_contract",
                field=given[0],
                energy_case=energy_case,
            )
        return {}
    coefficients = dict(_BOILER_COEFFICIENT_DEFAULTS)
    if "natural_gas_price_usd_per_m3" in given:
        coefficients["natural_gas_price_usd_per_m3"] = _number_coefficient(supplied, "natural_gas_price_usd_per_m3")
    if "steam_power_depreciation" in given:
        coefficients["steam_power_depreciation"] = _depreciation_schedule_token(
            supplied["steam_power_depreciation"], "steam_power_depreciation",
        )
    return coefficients


def _validated_coefficients(
    supplied: dict[str, Any], *, energy_case: str,
) -> dict[str, Any]:
    """Every coefficient of the plant: the supplied value where there is one, else the default.

    With several bad values the first one checked is reported, so the order of the checks is part of the answer."""
    coefficients = dict(_COEFFICIENT_DEFAULTS)
    for field in _PLANT_NUMBER_COEFFICIENTS:
        if field in supplied:
            coefficients[field] = _number_coefficient(supplied, field)
    for field, read in (
        ("depreciation", _depreciation_schedule_token),
        ("duration", _duration_pair),
        ("construction_schedule", _construction_schedule),
    ):
        if supplied.get(field) not in (None, ""):
            coefficients[field] = read(supplied[field])
    for field in ("feedstock_price_usd_per_kg", "centrifuged_plastic_solvent_content_pct"):
        if field in supplied:
            coefficients[field] = _number_coefficient(supplied, field)
    coefficients.update(_validated_boiler_coefficients(supplied, energy_case))
    if supplied.get("lang_factor") not in (None, ""):
        raise _invalid_field(
            "lang_factor",
            "lang_factor is None on create_baseline_tea; CellulosicEthanolTEA raises NotImplementedError when a "
            "Lang factor is present.",
            supplied["lang_factor"],
        )
    return coefficients


def _project_flowsheet_switches(config: dict[str, Any]) -> dict[str, Any]:
    """The flowsheet switches of a plant, with the default for each one it does not give.

    A stored plant that lacks them ran at the defaults. A switch set to another value makes another plant.
    """
    projected = {}
    for key, default in _FLOWSHEET_SWITCH_DEFAULTS.items():
        value = config.get(key)
        projected[key] = default if value is None else value
    return projected


def _coerce_flowsheet_bool(value: Any, field: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        token = value.strip().casefold()
        if token in {"true", "yes"}:
            return True
        if token in {"false", "no"}:
            return False
    raise _invalid_field(field, f"{field} must be a boolean", value)


def _validated_flowsheet_switches(
    supplied: dict[str, Any], *, energy_case: str,
) -> dict[str, Any]:
    if "facilities" in supplied or "turbogenerator" in supplied:
        raise _ScenarioInputError(
            "facilities and turbogenerator are derived from energy_case; "
            "they are not independent knobs.",
            error_code="energy_case_contract",
            energy_case=energy_case,
            energy_case_map=dict(_ENERGY_CASES),
        )
    switches = dict(_FLOWSHEET_SWITCH_DEFAULTS)
    for field in ("sell_leftover_plastic", "burn_leftover_plastic"):
        if field in supplied:
            switches[field] = _coerce_flowsheet_bool(supplied[field], field)
    if "precipitation_temperature_format" in supplied:
        fmt = str(supplied["precipitation_temperature_format"] or "").strip()
        if fmt not in _PRECIPITATION_FORMATS:
            raise _invalid_field(
                "precipitation_temperature_format",
                "precipitation_temperature_format must be 'constant' or 'drop'",
                supplied["precipitation_temperature_format"],
            )
        if fmt == "drop":
            raise _ScenarioInputError(
                "precipitation_temperature_format='drop' registers "
                "set_precipitation_temperature_drop instead of "
                "set_precipitation_temperature; this slice accepts 'constant' "
                "only.",
                error_code="field_not_on_this_instance",
                field="precipitation_temperature_format",
                requested="drop",
            )
        switches["precipitation_temperature_format"] = fmt
    if "precipitation_configuration" in supplied:
        configuration = str(supplied["precipitation_configuration"] or "").strip()
        if configuration not in _PRECIPITATION_CONFIGURATIONS:
            raise _invalid_field(
                "precipitation_configuration",
                "precipitation_configuration must be 'integrated heat transfer' or 'solvent mixing'",
                supplied["precipitation_configuration"],
            )
        switches["precipitation_configuration"] = configuration
    if (
        switches["sell_leftover_plastic"]
        and switches["burn_leftover_plastic"]
    ):
        raise _ScenarioInputError(
            "sell_leftover_plastic and burn_leftover_plastic cannot both "
            "be true; leftover cannot be sold and burned.",
            error_code="leftover_disposition_conflict",
            sell_leftover_plastic=True,
            burn_leftover_plastic=True,
        )
    if switches["burn_leftover_plastic"] and energy_case == "C2":
        raise _ScenarioInputError(
            "burn_leftover_plastic requires on-site facilities; energy_case "
            "C2 has no boiler.",
            error_code="burn_requires_facilities",
            energy_case=energy_case,
            burn_leftover_plastic=True,
        )
    return switches


def _scenario_value_present(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def _missing_public_fields(
    given: Mapping[str, Any], fields: Sequence[str] = _PUBLIC_REQUIRED_FIELDS,
) -> list[str]:
    """The fields that no accepted name gives a value for."""
    return [
        public for public in fields
        if not any(_scenario_value_present(given.get(name)) for name in _PUBLIC_FIELD_SOURCE_KEYS[public])
    ]


def _sheet_values_match(left: Any, right: Any) -> bool:
    if left is right:
        return True
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return tuple(left) == tuple(right)
    try:
        return abs(float(left) - float(right)) <= 1e-12
    except (TypeError, ValueError):
        return left == right


def _refuse_unknown_keys(supplied: Mapping[str, Any], allowed: Collection[str], **where: Any) -> None:
    unknown = sorted(str(key) for key in supplied if str(key) not in allowed)
    if unknown:
        raise _ScenarioInputError(
            "unknown extra process field: " + ", ".join(unknown),
            error_code="unknown_process_field",
            extra_keys=unknown,
            **where,
        )


def _scenario_has_complete_twelve(scenario: Any) -> bool:
    return (
        isinstance(scenario, dict)
        and not _missing_public_fields(scenario)
    )


def _plant_columns(config: Mapping[str, Any], fallback: Mapping[str, Any]) -> dict[str, Any]:
    """The twelve required fields as a result row lists them. The polymer stands under both of its names; it, the
    solvent and the energy case come from the answer when the plant does not name them."""
    polymer, solvent, energy_case = (
        config.get(name) or fallback.get(name) for name in ("target_plastic", "solvent", "energy_case")
    )
    return {
        "polymer": polymer, "target_polymer": polymer, "solvent": solvent, "energy_case": energy_case,
        **{
            public: config.get(internal) for internal, public in _DESIGN_POINT_PUBLIC_FIELDS
            if public not in {"target_polymer", "solvent", "energy_case"}
        },
    }


def _not_applicable_in_source(source: str, message: str, **details: Any) -> _ScenarioInputError:
    return _ScenarioInputError(message, error_code="not_applicable_in_source", source=source, **details)
