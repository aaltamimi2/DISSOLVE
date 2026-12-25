"""Registered TEA campaigns: the registry that names them, what each one held fixed, and lookups in their process rows."""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
from importlib.resources import files
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

from . import tea
from . import thermodynamics as thermo

# --- campaign_basis: campaign_basis.v1 — project a v2 run definition onto public held roles.
#
# A v2 campaign has no field_role object. Absence of leftover/precipitation
# switches from JSONL is not incompleteness: those plants ran at the worker
# production hardcodes. Ranking burn=True against that slice is a held-field
# mismatch, not a leftover-to-CHP landscape.

CAMPAIGN_BASIS_PROJECTION = "campaign_basis.v1"
CAMPAIGN_DEFINITION_SCHEMA_V2 = "dissolve.process_campaign_definition.v2"
_DERIVED_PUBLIC = frozenset({
    "dissolution_temperature_c", "solvent_price_usd_per_kg",
})
_IDENTITY_PUBLIC = frozenset({"target_polymer", "solvent"})
_DERIVED_RULES = {
    "dissolution_temperature_c": (
        "setpoint_rule: lowest stored 25-160 C grid node with "
        "solubility >= 5 wt%"
    ),
    "solvent_price_usd_per_kg": (
        "solvent census price_usd_per_kg for that pair's solvent identity"
    ),
}


class CampaignBasisIncomplete(Exception):
    """The run definition cannot support campaign_basis.v1."""

    error_code = "campaign_basis_incomplete"

    def __init__(self, message: str, **details: Any) -> None:
        super().__init__(message)
        self.details = details


def _held_switch_or_coefficient(
    fixed_fields: Mapping[str, Any], field: str, production_value: Any,
) -> dict[str, Any]:
    """Declared fixed_fields win. JSONL-absent switches stay worker production."""
    if field in fixed_fields:
        return {
            "role": "held",
            "value": fixed_fields[field],
            "projection": "fixed_fields",
        }
    return {
        "role": "held",
        "value": production_value,
        "projection": "worker_production",
    }


def _held_values_equal(field: str, campaign: Any, requested: Any) -> bool:
    if campaign is requested:
        return True
    if field == "energy_case":
        campaign_s = str(campaign or "").upper()
        if isinstance(requested, (list, tuple)):
            return bool(requested) and all(
                str(item or "").upper() == campaign_s for item in requested
            )
        return campaign_s == str(requested or "").upper()
    if field == "lang_factor":
        return campaign in (None, "") and requested in (None, "")
    if isinstance(campaign, (list, tuple)) or isinstance(requested, (list, tuple)):
        try:
            left = tuple(campaign)
            right = tuple(requested)
        except TypeError:
            return False
        if len(left) != len(right):
            return False
        try:
            if all(
                isinstance(item, int) and not isinstance(item, bool)
                for item in (*left, *right)
            ):
                return left == right
            return all(
                round(float(a), 10) == round(float(b), 10)
                for a, b in zip(left, right)
            )
        except (TypeError, ValueError):
            return False
    if isinstance(campaign, bool) or isinstance(requested, bool):
        return bool(campaign) is bool(requested)
    if isinstance(campaign, (int, float)) and not isinstance(campaign, bool):
        try:
            return round(float(campaign), 10) == round(float(requested), 10)
        except (TypeError, ValueError):
            return False
    return campaign == requested


def _delta(field: str, campaign: Any, requested: Any) -> dict[str, Any]:
    numeric = isinstance(campaign, (int, float)) and not isinstance(campaign, bool)
    try:
        requested_number = float(requested)
        numeric = numeric or not isinstance(requested, bool)
    except (TypeError, ValueError):
        requested_number = None
        numeric = False
    payload: dict[str, Any] = {
        "field": field,
        "campaign_value": campaign,
        "requested_value": requested,
    }
    if numeric and requested_number is not None:
        try:
            payload["delta"] = requested_number - float(campaign)
        except (TypeError, ValueError):
            payload["delta"] = None
    else:
        payload["delta"] = {
            "campaign": campaign,
            "requested": requested,
        }
    return payload


def project_campaign_basis_v1(run_definition: Mapping[str, Any]) -> dict[str, Any]:
    """Project dissolve.process_campaign_definition.v2 onto campaign_basis.v1.

    D-8 overlay names stay the twelve. Public extras that change the plant
    (flowsheet switches and B coefficients) join as held at the production
    values the v12 worker actually ran, even when JSONL omitted them.
    """
    if not isinstance(run_definition, Mapping):
        raise CampaignBasisIncomplete(
            "run definition must be an object",
            missing=["schema", "fixed_fields", "setpoint_rule", "pair_definitions"],
        )
    missing: list[str] = []
    schema = run_definition.get("schema")
    if schema != CAMPAIGN_DEFINITION_SCHEMA_V2:
        missing.append("schema")
    fixed_fields = run_definition.get("fixed_fields")
    if not isinstance(fixed_fields, Mapping):
        missing.append("fixed_fields")
    setpoint_rule = run_definition.get("setpoint_rule")
    if not isinstance(setpoint_rule, Mapping):
        missing.append("setpoint_rule")
    pair_definitions = run_definition.get("pair_definitions")
    if not isinstance(pair_definitions, list) or not pair_definitions:
        missing.append("pair_definitions")
    if missing:
        raise CampaignBasisIncomplete(
            "run definition cannot support campaign_basis.v1",
            missing=missing,
            schema=schema,
        )

    field_role: dict[str, Any] = {}
    unassigned: list[str] = []
    for worker, public in tea._DESIGN_POINT_PUBLIC_FIELDS:
        if worker in fixed_fields:
            field_role[public] = {
                "role": "held",
                "value": fixed_fields[worker],
                "projection": "fixed_fields",
            }
        elif public in _DERIVED_PUBLIC:
            rule = setpoint_rule.get(public) or _DERIVED_RULES[public]
            field_role[public] = {
                "role": "derived",
                "rule": rule,
                "values_vary": True,
            }
        elif public in _IDENTITY_PUBLIC:
            field_role[public] = {"role": "varied", "axis": "identity"}
        else:
            unassigned.append(public)
    if unassigned:
        raise CampaignBasisIncomplete(
            "twelve public fields could not each be assigned a closed role",
            missing=unassigned,
        )

    for field, value in tea._FLOWSHEET_SWITCH_DEFAULTS.items():
        field_role[field] = _held_switch_or_coefficient(fixed_fields, field, value)
    energy = str(
        (field_role.get("energy_case") or {}).get("value") or "C1"
    ).upper()
    for field, value in tea._COEFFICIENT_DEFAULTS.items():
        field_role[field] = _held_switch_or_coefficient(fixed_fields, field, value)
    if energy in {"C1", "C3"}:
        field_role["natural_gas_price_usd_per_m3"] = _held_switch_or_coefficient(
            fixed_fields,
            "natural_gas_price_usd_per_m3",
            tea._NATURAL_GAS_PRICE_USD_PER_M3,
        )
        field_role["steam_power_depreciation"] = _held_switch_or_coefficient(
            fixed_fields,
            "steam_power_depreciation",
            tea._STEAM_POWER_DEPRECIATION_DEFAULT,
        )

    return {
        "campaign_basis_projection": CAMPAIGN_BASIS_PROJECTION,
        "campaign_definition_schema": CAMPAIGN_DEFINITION_SCHEMA_V2,
        "campaign_basis": {
            "field_role": field_role,
            "n_pairs": len(pair_definitions),
            "complete": True,
        },
    }


def _rerun_quote(n_pairs: int | None, seconds_per_pair: float | None) -> dict[str, Any]:
    """How long running every pair of a campaign again would take; empty when its run times are not on record."""
    if n_pairs is None or seconds_per_pair is None:
        return {}
    return {"live_rerun_quote": {
        "n_pairs": n_pairs,
        "seconds_per_pair": seconds_per_pair,
        "estimated_wall_seconds": float(n_pairs) * float(seconds_per_pair),
    }}


def held_field_mismatches(
    basis: Mapping[str, Any],
    requested: Mapping[str, Any] | None,
    *,
    seconds_per_pair: float | None = None,
) -> dict[str, Any]:
    """Compare requested public fields against projected HELD roles only.

    Absent keys are unconstrained. Varied and derived fields are not a
    held mismatch. 55 / 20000 / C1 is not hardcoded here.
    """
    campaign_basis = dict(basis.get("campaign_basis") or basis)
    field_role = dict(campaign_basis.get("field_role") or {})
    supplied = dict(requested or {})
    mismatches: list[dict[str, Any]] = []
    for field, spec in field_role.items():
        if spec.get("role") != "held":
            continue
        if field not in supplied or supplied[field] is None:
            continue
        campaign_value = spec.get("value")
        if _held_values_equal(field, campaign_value, supplied[field]):
            continue
        mismatches.append(_delta(field, campaign_value, supplied[field]))
    payload: dict[str, Any] = {
        "mismatches": mismatches,
        "n_held_mismatches": len(mismatches),
    }
    if mismatches:
        payload["error_code"] = "campaign_basis_mismatch"
        payload.update(_rerun_quote(campaign_basis.get("n_pairs"), seconds_per_pair))
    return payload


# --- campaign_consume: Locate and integrity-bind a registered campaign. Do not ingest JSONL into cache.

REGISTRY_ENV = "DISSOLVE_CAMPAIGN_REGISTRY"
#: The sealed polymer-solvent TEA/LCA campaign (462 rows) ships with the package and is the registry
#: when DISSOLVE_CAMPAIGN_REGISTRY is unset. Its manifest pins the two consumed artifacts by sha256.
SHIPPED_CAMPAIGN = Path(str(files("dissolve").joinpath("data/campaign")))
_SHIPPED_REGISTRY = {
    "ef62efb3a708d782ce58cac3295cc9de71b0a7e8d076f6ca79f1ba5830a29636": {
        "manifest_path": str(SHIPPED_CAMPAIGN / "manifest.json"),
        "manifest_sha256": "763c3b52306bda21653749b2378d4b17da9ba394b6683d1055a838e1fa5ec347",
        "append_log_aliases": ["8b11ee68ce9948418872d892076bf275cb8b0dc1f95e72b0af80bbd2ac1eee3a"],
    },
}
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_ARTIFACT_FILES = (
    ("run_definition.json", "run_definition_json"),
    ("process_rows.jsonl", "process_rows_jsonl"),
)


class CampaignConsumeError(Exception):
    def __init__(self, message: str, *, error_code: str, **details: Any) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.details = details


def canonical_json_digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"),
    ).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _duplicate_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    seen: dict[str, Any] = {}
    for key, value in pairs:
        if key in seen:
            raise CampaignConsumeError(
                "campaign registry has a duplicate key",
                error_code="ambiguous_campaign_registry",
                duplicate_key=key,
            )
        seen[str(key)] = value
    return seen


def load_campaign_registry(path: str | None = None) -> dict[str, Any]:
    raw = str(
        path if path is not None else os.getenv(REGISTRY_ENV) or ""
    ).strip()
    registry_path = Path(raw).expanduser()
    try:
        parsed = (
            json.loads(registry_path.read_text(encoding="utf-8"), object_pairs_hook=_duplicate_object)
            if raw else _SHIPPED_REGISTRY
        )
    except CampaignConsumeError:
        raise
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CampaignConsumeError(
            "campaign registry is unreadable",
            error_code="campaign_registry_unreadable",
            path=str(registry_path),
            reason=type(error).__name__,
        ) from error
    if not isinstance(parsed, dict):
        raise CampaignConsumeError(
            "campaign registry must be a JSON object",
            error_code="ambiguous_campaign_registry",
        )
    aliases: dict[str, str] = {}
    entries: dict[str, Any] = {}
    for canonical, entry in parsed.items():
        token = str(canonical).strip().casefold()
        if not _HEX64.match(token) or not isinstance(entry, Mapping):
            raise CampaignConsumeError(
                "campaign registry entry is not a canonical digest object",
                error_code="ambiguous_campaign_registry",
                canonical=canonical,
            )
        if token in entries:
            raise CampaignConsumeError(
                "campaign registry maps one canonical digest twice",
                error_code="ambiguous_campaign_registry",
                canonical=token,
            )
        entries[token] = dict(entry)
        for alias in entry.get("append_log_aliases") or []:
            alias_token = str(alias).strip().casefold()
            if not _HEX64.match(alias_token):
                continue
            owner = aliases.get(alias_token)
            if owner is not None and owner != token:
                raise CampaignConsumeError(
                    "one append-log alias is claimed by two canonicals",
                    error_code="ambiguous_campaign_registry",
                    alias=alias_token,
                    canonicals=[owner, token],
                )
            aliases[alias_token] = token
    return {
        "entries": entries,
        "n_registered": len(entries),
        "aliases": aliases,
    }


def classify_campaign_fingerprint(
    fingerprint: str | None, registry: Mapping[str, Any],
) -> dict[str, Any]:
    supplied = str(fingerprint or "").strip().casefold()
    if not supplied:
        raise CampaignConsumeError(
            "source=campaign requires campaign_fingerprint",
            error_code="missing_campaign_fingerprint",
        )
    n_registered = int(registry.get("n_registered") or 0)
    if not _HEX64.match(supplied):
        raise CampaignConsumeError(
            "campaign_fingerprint must be a 64-hex digest",
            error_code="campaign_not_registered",
            supplied=supplied,
            n_registered=n_registered,
        )
    entries = dict(registry.get("entries") or {})
    aliases = dict(registry.get("aliases") or {})
    if supplied in aliases:
        canonical = aliases[supplied]
        raise CampaignConsumeError(
            "campaign_fingerprint is append-log provenance, not consume identity",
            error_code="campaign_fingerprint_mismatch",
            supplied=supplied,
            canonical=canonical,
            note="append-log",
        )
    if supplied not in entries:
        raise CampaignConsumeError(
            "campaign_fingerprint is not registered",
            error_code="campaign_not_registered",
            supplied=supplied,
            n_registered=n_registered,
        )
    return {"canonical": supplied, "entry": dict(entries[supplied])}


def _seconds_per_pair(manifest: Mapping[str, Any]) -> float | None:
    wall = manifest.get("aggregate_pair_wall_seconds")
    attempted = (manifest.get("counts") or {}).get("attempted")
    try:
        if wall is None or not attempted:
            return None
        return float(wall) / float(attempted)
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def bind_registered_campaign(
    canonical: str,
    entry: Mapping[str, Any],
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    manifest_path = Path(str(entry.get("manifest_path") or "")).expanduser()
    expected_manifest = str(entry.get("manifest_sha256") or "").strip().casefold()
    if not manifest_path.is_file():
        raise CampaignConsumeError(
            "registered campaign manifest is missing or unreadable",
            error_code="campaign_manifest_unreadable",
            manifest_path=str(manifest_path),
        )
    try:
        observed_manifest = file_sha256(manifest_path)
    except OSError as error:
        raise CampaignConsumeError(
            "registered campaign manifest is missing or unreadable",
            error_code="campaign_manifest_unreadable",
            manifest_path=str(manifest_path),
        ) from error
    if not expected_manifest or observed_manifest != expected_manifest:
        raise CampaignConsumeError(
            "on-disk manifest.json does not match the registry digest",
            error_code="campaign_manifest_integrity_mismatch",
            expected=expected_manifest or None,
            observed=observed_manifest,
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CampaignConsumeError(
            "registered campaign manifest is missing or unreadable",
            error_code="campaign_manifest_unreadable",
            manifest_path=str(manifest_path),
        ) from error
    if not isinstance(manifest, dict):
        raise CampaignConsumeError(
            "registered campaign manifest is missing or unreadable",
            error_code="campaign_manifest_unreadable",
            manifest_path=str(manifest_path),
        )
    root = manifest_path.parent
    artifacts = dict(manifest.get("artifact_sha256") or {})
    bound: dict[str, Path] = {}
    for filename, artifact_key in _ARTIFACT_FILES:
        path = root / filename
        if not path.is_file():
            raise CampaignConsumeError(
                "campaign artifact is missing",
                error_code="campaign_artifact_integrity_mismatch",
                artifact=filename,
                expected=artifacts.get(artifact_key),
                observed=None,
            )
        observed = file_sha256(path)
        expected = str(artifacts.get(artifact_key) or "").strip().casefold()
        if not expected or observed != expected:
            raise CampaignConsumeError(
                "on-disk campaign artifact does not match the manifest digest",
                error_code="campaign_artifact_integrity_mismatch",
                artifact=filename,
                expected=expected or None,
                observed=observed,
            )
        bound[filename] = path
    run_definition = json.loads(
        bound["run_definition.json"].read_text(encoding="utf-8"),
    )
    computed = canonical_json_digest(run_definition)
    manifest_fingerprint = str(
        manifest.get("campaign_fingerprint") or ""
    ).strip().casefold()
    if computed != canonical or (
        manifest_fingerprint and computed != manifest_fingerprint
    ):
        raise CampaignConsumeError(
            "recomputed run-definition digest disagrees with the consume identity",
            error_code="campaign_fingerprint_mismatch",
            supplied=canonical,
            computed=computed,
            manifest=manifest_fingerprint or None,
        )
    if manifest.get("complete") is not True and not allow_partial:
        counts = dict(manifest.get("counts") or {})
        raise CampaignConsumeError(
            "campaign is not complete",
            error_code="campaign_incomplete",
            recorded_pairs=counts.get("attempted"),
            expected_pairs=(
                (manifest.get("census") or {}).get("pair_count")
            ),
        )
    try:
        projected = project_campaign_basis_v1(run_definition)
    except CampaignBasisIncomplete as error:
        raise CampaignConsumeError(
            str(error),
            error_code=error.error_code,
            **error.details,
        ) from error
    return {
        "canonical": canonical,
        "append_log_fingerprint": manifest.get("append_log_fingerprint"),
        "manifest": manifest,
        "run_definition": run_definition,
        "process_rows_path": bound["process_rows.jsonl"],
        "projected": projected,
        "seconds_per_pair": _seconds_per_pair(manifest),
    }


_CAMPAIGN_NEXT_STEP = (
    "Stored campaign rows are read by naming the campaign: call again with campaign_fingerprint set to one of "
    "registered_campaigns (evaluate_process: inside lookup_filter with source='campaign'). Its rows were run at "
    "held_basis, not at any other configuration."
)


#: The held fields a caller can ask for by name. A campaign also holds flowsheet switches and financial coefficients
#: at their first-run defaults; a call that names one still gets the held-mismatch refusal with its value.
_PUBLIC_HELD_FIELDS = frozenset({
    "target_mass_percent", "processing_capacity_mt_per_yr", "energy_case", "dissolution_temperature_c",
    "precipitation_temperature_c", "solvent_price_usd_per_kg", "solvent_loss_pct", "feedstock_distance_km",
    "dissolution_capacity", "labor_cost_usd_per_employee_yr",
})


@functools.lru_cache(maxsize=8)
def _campaign_coverage(path: str, mtime_ns: int) -> dict[str, Any]:
    polymers: dict[str, int] = {}
    successful = 0
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            polymer = str(row.get("polymer") or "").strip()
            polymers[polymer] = polymers.get(polymer, 0) + 1
            successful += row.get("outcome") == "success"
    return {"rows": sum(polymers.values()), "successful": successful, "polymers": polymers}


def describe_registered_campaigns(
    registry_path: str | None = None, *, polymers: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """What a caller needs to name a registered campaign: fingerprint, held basis and coverage. No file paths.

    The fingerprint is still what consumes a campaign. This is how a caller that was not handed one finds it:
    before it, the only place the shipped campaign's fingerprint could be read was the source.
    """
    try:
        registry = load_campaign_registry(registry_path)
    except CampaignConsumeError:
        return []
    wanted = {_key(item) for item in (polymers or []) if item}
    out: list[dict[str, Any]] = []
    for canonical, entry in sorted(dict(registry.get("entries") or {}).items()):
        try:
            bound = bind_registered_campaign(canonical, entry)
            rows_path = Path(bound["process_rows_path"])
            coverage = _campaign_coverage(str(rows_path), rows_path.stat().st_mtime_ns)
        except (CampaignConsumeError, OSError, ValueError):
            continue
        if wanted and not wanted & {_key(name) for name in coverage["polymers"]}:
            continue
        roles = dict((bound["projected"].get("campaign_basis") or {}).get("field_role") or {})
        out.append({
            "campaign": bound["manifest"].get("campaign"),
            "campaign_fingerprint": canonical,
            "rows": coverage["rows"],
            "successful_rows": coverage["successful"],
            "rows_by_polymer": dict(coverage["polymers"]),
            "held_basis": {
                field: spec.get("value") for field, spec in roles.items()
                if isinstance(spec, dict) and spec.get("role") == "held" and field in _PUBLIC_HELD_FIELDS
            },
            "varies_by_row": sorted(
                field for field, spec in roles.items()
                if isinstance(spec, dict) and spec.get("role") in {"varied", "derived"}
            ),
        })
    return out


def campaign_discovery(
    registry_path: str | None = None, *, polymers: Sequence[str] | None = None,
) -> dict[str, Any]:
    """The fields a refusal carries so the caller can name a campaign on its next call; {} when none is registered."""
    campaigns = describe_registered_campaigns(registry_path, polymers=polymers)
    if not campaigns:
        return {}
    return {"registered_campaigns": campaigns, "next_step": _CAMPAIGN_NEXT_STEP}


def publicize_requested_fields(requested: Mapping[str, Any] | None) -> dict[str, Any]:
    """Map worker and alias names onto public campaign_basis fields."""
    out: dict[str, Any] = {}
    named_by: dict[str, str] = {}
    internal_to_public = dict(tea._DESIGN_POINT_PUBLIC_FIELDS)
    aliases = dict(tea._SCENARIO_ALIASES)
    for key, value in dict(requested or {}).items():
        if value is None:
            continue
        if key in internal_to_public:
            public = internal_to_public[key]
        elif key in aliases:
            internal = aliases[key]
            public = internal_to_public.get(internal, key)
        else:
            public = key
        if public in out and not tea._process_config_values_equivalent(public, out[public], value):
            raise CampaignConsumeError(
                f"conflicting requested keys for {public}: {named_by[public]}={out[public]!r} vs {key}={value!r}",
                error_code="conflicting_process_field",
                collisions=[{"public": public, "keys": [named_by[public], key], "values": [out[public], value]}],
            )
        out[public] = value
        named_by[public] = key
    cases = out.pop("energy_cases", None)
    if cases is not None:
        if isinstance(cases, (list, tuple)):
            cleaned = [
                str(item).strip().upper()
                for item in cases
                if str(item or "").strip()
            ]
            if len(cleaned) == 1:
                out["energy_case"] = cleaned[0]
            elif cleaned:
                out["energy_case"] = cleaned
        else:
            out["energy_case"] = cases
    return out


def _derived_temperature_mismatch(
    run_definition: Mapping[str, Any], requested_t: Any,
) -> dict[str, Any] | None:
    """A requested temperature that none of the campaign's rows was run at. The rows' temperatures follow a rule, so it
    has no single campaign value."""
    if requested_t is None:
        return None
    produced: set[float] = set()
    for pair in run_definition.get("pair_definitions") or []:
        config = dict(pair.get("config_sent") or {})
        try:
            produced.add(round(float(config.get("dissolution_temperature_c")), 10))
        except (TypeError, ValueError):
            continue
    try:
        if round(float(requested_t), 10) in produced:
            return None
    except (TypeError, ValueError):
        pass
    return {
        "field": "dissolution_temperature_c",
        "campaign_value": "setpoint_rule",
        "requested_value": requested_t,
        "delta": {"campaign": "setpoint_rule", "requested": requested_t},
    }


def _solvent_identities(name: str) -> set[str]:
    labels = thermo.solvent_identity_labels(name)
    if labels:
        return {str(item) for item in labels if item}
    canonical = str(thermo.canonical_solvent_name(name) or "").strip()
    supplied = str(name or "").strip()
    return {item for item in (canonical, supplied) if item}


def _solvent_matcher(requested: str | None) -> Callable[[str], bool] | None:
    """A test for the requested solvent under any registered name, or None when no solvent was asked for. A campaign
    repeats each solvent on many rows, so every name is looked up once."""
    supplied = str(requested or "").strip()
    if not supplied:
        return None
    wanted = _solvent_identities(supplied)
    return functools.cache(lambda public_identity: bool(wanted & _solvent_identities(public_identity)))


def _row_filter(polymers: Sequence[str] | None, solvent: str | None) -> Callable[[Any, Any], bool] | None:
    """A test of a row's polymer and solvent against the ones asked for, or None when neither was asked for."""
    wanted_polymers = {_key(item) for item in (polymers or []) if item}
    same_solvent = _solvent_matcher(solvent)
    if not wanted_polymers and same_solvent is None:
        return None
    return lambda row_polymer, row_solvent: (
        (not wanted_polymers or _key(row_polymer) in wanted_polymers)
        and (same_solvent is None or same_solvent(str(row_solvent or "")))
    )


def _campaign_rows(path: Path, canonical: str) -> Iterator[dict[str, Any]]:
    """Every process row of a campaign; refuses at the first row that names another campaign."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            fingerprint = str(row.get("campaign_fingerprint") or "").strip().casefold()
            if fingerprint != canonical:
                raise CampaignConsumeError(
                    "process_rows.jsonl campaign_fingerprint disagrees",
                    error_code="campaign_fingerprint_mismatch",
                    supplied=canonical,
                    computed=fingerprint or None,
                    pair_id=row.get("pair_id"),
                )
            yield row


def load_filtered_rows(
    path: Path,
    canonical: str,
    *,
    polymers: list[str] | None = None,
    solvent: str | None = None,
) -> list[dict[str, Any]]:
    keep = _row_filter(polymers, solvent)
    return [row for row in _campaign_rows(path, canonical)
            if keep is None or keep(row.get("polymer"), row.get("solvent_public_identity"))]


def _key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def prepare_registered_campaign(
    *,
    fingerprint: str | None,
    requested: Mapping[str, Any] | None = None,
    registry_path: str | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Locate, integrity-bind, and refuse held mismatch. Does not stream rows."""
    if not str(fingerprint or "").strip():
        raise CampaignConsumeError(
            "source=campaign requires campaign_fingerprint",
            error_code="missing_campaign_fingerprint",
            **campaign_discovery(registry_path),
        )
    registry = load_campaign_registry(registry_path)
    located = classify_campaign_fingerprint(fingerprint, registry)
    bound = bind_registered_campaign(
        located["canonical"],
        located["entry"],
        allow_partial=allow_partial,
    )
    public_requested = publicize_requested_fields(requested)
    mismatches = held_field_mismatches(bound["projected"], public_requested)["mismatches"]
    derived = _derived_temperature_mismatch(
        bound["run_definition"], public_requested.get("dissolution_temperature_c"),
    )
    if derived is not None:
        mismatches.append(derived)
    if mismatches:
        raise CampaignConsumeError(
            "requested held fields disagree with the campaign basis",
            error_code="campaign_basis_mismatch",
            mismatches=mismatches,
            n_held_mismatches=len(mismatches),
            **_rerun_quote(bound["projected"]["campaign_basis"]["n_pairs"], bound["seconds_per_pair"]),
        )
    return bound


def consume_campaign_lookup(
    *,
    fingerprint: str | None,
    requested: Mapping[str, Any] | None = None,
    polymers: list[str] | None = None,
    solvent: str | None = None,
    registry_path: str | None = None,
    allow_partial: bool = False,
) -> dict[str, Any]:
    bound = prepare_registered_campaign(
        fingerprint=fingerprint,
        requested=requested,
        registry_path=registry_path,
        allow_partial=allow_partial,
    )
    rows = list(_campaign_rows(bound["process_rows_path"], bound["canonical"]))
    keep = _row_filter(polymers, solvent)
    matching = rows if keep is None else [
        row for row in rows if keep(row.get("polymer"), row.get("solvent_public_identity"))
    ]
    payload = {
        "source": "campaign",
        "campaign_fingerprint": bound["canonical"],
        "append_log_fingerprint": bound["append_log_fingerprint"],
        "campaign_definition_schema": CAMPAIGN_DEFINITION_SCHEMA_V2,
        **bound["projected"],
        "n_rows_consumed": len(rows),
        "comparison_rows": [
            {field: value for field, value in row.items() if field != "engine_envelope"} for row in matching
        ],
        "ingested_into_admitted_cache": False,
    }
    if keep is not None:
        payload["matching_row_count"] = len(matching)
    return payload
