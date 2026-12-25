"""`dissolve doctor`: what is installed and configured, and how many solvents each hazard score source serves."""

from __future__ import annotations

import hashlib
import os
import shutil
from collections import Counter
from pathlib import Path
from types import MappingProxyType
from typing import Any

import duckdb
from rich.console import Console
from rich.table import Table

from dissolve import agent, analysis, contaminants, safety, tea, thermodynamics
from dissolve.models import DEFAULT_MODEL, MODELS, resolve_model
from dissolve.session_store import _home_dir

# What HAZARD_METHODS.v1.json published. The G-score lookup finds more now, so the counts it serves are read from the data.
PUBLISHED_HAZARD_METHODS_COPY = MappingProxyType({
    "published_sha": "5ec2521",
    "measured_on_builder_sha": "1d97a737c231357f87041e42f43ec18de99db869",
    "enumerating_function": "get_available_solvents",
    "scope_token": "all",
    "scope_origin": "built_in",
    "n": 990,
    "served_gsk": 130,
    "served_green": 840,
    "served_neither": 20,
    "both_table_hits": 128,
    "leftover": (
        ("1,2-dimethoxyethane", "110-71-4"),
        ("cis-decalin", "493-01-6"),
    ),
    "mae_2dp": 0.3,
    "signed_mean_2dp": 0.01,
    "default_minimum_g_score": 6.0,
})


# How many grid solvents each G-score source is known to serve. Other counts mean that the data or the lookup changed.
_SERVED_GSCORES = {"n": 990, "served_gsk": 130, "served_green": 846, "served_neither": 14}


def served_gscore_counts() -> dict[str, int]:
    """How many grid solvents get their G-score from each source, counted in the data."""
    solvents = thermodynamics.get_available_solvents()
    sources = Counter(safety._grid_gscore(solvent).get("source") for solvent in solvents)
    return {
        "n": len(solvents), "served_gsk": sources["GSK_dataset.csv"],
        "served_green": sources["GreenSolventDB_10k.csv"], "served_neither": sources[None],
    }


def _pubchem_default(tool: str) -> bool:
    """Whether the agent's calls of a tool look a solvent up in PubChem when the model does not say."""
    return agent.tool_schema_for(tool)["parameters"]["properties"]["include_pubchem"]["default"]


def format_published_hazard_methods_copy() -> str:
    """The text of /safety."""
    row = PUBLISHED_HAZARD_METHODS_COPY
    served = served_gscore_counts()
    leftover = ", ".join(f"{key} ({cas})" for key, cas in row["leftover"])
    route, card = "screen_route_solvent_substitutions", "get_solvent_safety_card"
    return (
        f"safety  published Methods {row['published_sha']}  measured {row['measured_on_builder_sha'][:7]}\n"
        f"enumerating_function={row['enumerating_function']}  "
        f"scope={row['scope_token']}  origin={row['scope_origin']}  n={served['n']}\n"
        f"served GSK={served['served_gsk']}  GreenSolventDB={served['served_green']}  "
        f"neither={served['served_neither']}  "
        f"(published: {row['served_gsk']}, {row['served_green']}, {row['served_neither']})\n"
        f"both_table={row['both_table_hits']}  leftover={leftover}\n"
        f"average MAE={row['mae_2dp']:.2f}  signed_mean={row['signed_mean_2dp']:+.2f}  "
        f"green_lookup=own name before CAS number\n"
        f"green_screen=screen_green_solvent_candidates  network=offline  "
        f"floor={row['default_minimum_g_score']} unsourced\n"
        f"route={route}  include_pubchem={_pubchem_default(route)} (default)\n"
        f"card={card}  include_pubchem={_pubchem_default(card)} (default)\n"
    )


_CENSUS_JSON_SHA256 = (
    "8540e6fe2f3ee780989ea15beb1b9ce0fe2aac2c81a073e271fd073997ecb150"
)


def published_hazard_methods_doctor_check(census_json_path: Path) -> dict[str, Any]:
    """The doctor row for the hazard scores: the counts the data serves are the known ones, and the published file is
    unchanged."""
    name, row = "Published hazard Methods", PUBLISHED_HAZARD_METHODS_COPY
    try:
        served = served_gscore_counts()
    except Exception as error:  # noqa: BLE001  a data file is missing or damaged
        return _check(name, "fail", f"the served G-scores could not be counted: {type(error).__name__}: {error}")
    census_json = (
        hashlib.sha256(census_json_path.read_bytes()).hexdigest() if census_json_path.is_file() else "not_shipped")
    problems = []
    if served != _SERVED_GSCORES:
        problems.append("expected " + "/".join(str(count) for count in _SERVED_GSCORES.values()))
    if census_json not in (_CENSUS_JSON_SHA256, "not_shipped"):
        problems.append(f"{census_json_path.name} changed")
    detail = (
        f"n={served['n']} GSK={served['served_gsk']} GreenSolventDB={served['served_green']} "
        f"neither={served['served_neither']} "
        f"(published {row['served_gsk']}/{row['served_green']}/{row['served_neither']}) both={row['both_table_hits']} MAE={row['mae_2dp']:.2f} signed={row['signed_mean_2dp']:+.2f} "
        f"floor={row['default_minimum_g_score']} unsourced"
    )
    return _check(
        name, "fail" if problems else "pass",
        f"census drift, {'; '.join(problems)}: {detail}" if problems else detail,
        **served,
        **{key: row[key] for key in (
            "both_table_hits", "mae_2dp", "signed_mean_2dp", "default_minimum_g_score", "measured_on_builder_sha")},
        census_json=census_json,
    )


def _check(name: str, status: str, detail: str, **facts: Any) -> dict[str, Any]:
    return {"name": name, "status": status, "detail": detail, **facts}


def _model_provider_check(model_alias: str | None) -> dict[str, Any]:
    alias, spec = resolve_model(model_alias or DEFAULT_MODEL)
    supported_keys = list(dict.fromkeys(known.env_var for known in MODELS.values()))
    available_keys = [name for name in supported_keys if os.getenv(name)]
    ready = bool(os.getenv(spec.env_var))
    if ready:
        detail = f"{spec.env_var} configured for selected model {alias} ({spec.label})"
    else:
        detail = f"{spec.env_var} is required for selected model {alias} ({spec.label}); " + (
            f"configured alternatives: {', '.join(available_keys)}" if available_keys else
            f"no provider keys are configured (supported: {', '.join(supported_keys)})")
    return _check(
        "Model provider", "pass" if ready else "fail", detail, configured_keys=available_keys,
        selected_model=alias, selected_model_id=spec.model, required_key=spec.env_var,
    )


def _asset_checks() -> list[dict[str, Any]]:
    """The scientific assets against their pinned hashes, and the counts of the hazard scores they serve."""
    modules = {
        "thermodynamics": thermodynamics, "safety": safety, "contaminants": contaminants, "analysis": analysis, "tea": tea,
    }
    digests = {
        name: hashlib.sha256(module._ASSET.read_bytes()).hexdigest() if module._ASSET.is_file() else None
        for name, module in modules.items()
    }
    bad = [name for name, module in modules.items() if digests[name] != module._ASSET_SHA256]
    return [
        _check(
            "Scientific assets", "pass" if not bad else "fail",
            f"{len(modules)} checksums verified" if not bad else "mismatch/missing: " + ", ".join(bad),
            checked=len(modules), failures=bad,
        ),
        published_hazard_methods_doctor_check(Path(__file__).with_name("data") / "HAZARD_METHODS.v1.json"),
    ]


def _registry_check() -> dict[str, Any]:
    registered, names = len(agent.REGISTRY), len(agent.BY_NAME)
    detail = f"{registered} registered names"
    if registered != names:
        detail += f"; REGISTRY {registered} != BY_NAME {names}"
    return _check("Tool registry", "pass" if registered == names else "fail", detail, registered=registered)


def _session_store_check(home: str | Path | None) -> dict[str, Any]:
    folder = _home_dir(home) / "sessions"
    probe = folder / f".doctor-{os.getpid()}"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe.write_text("dissolve-doctor", encoding="utf-8")
        healthy = probe.read_text(encoding="utf-8") == "dissolve-doctor"
        probe.unlink(missing_ok=True)
    except OSError as error:
        return _check("Session store", "fail", f"{folder}: {error}", path=str(folder))
    return _check("Session store", "pass" if healthy else "fail", str(folder), path=str(folder))


def _live_tea_check() -> dict[str, Any]:
    live = tea.live_environment_report()
    execution_path = live.get("execution_path") or tea.LIVE_TEA_EXECUTION_PATH
    if live.get("available"):
        detail = (
            f"live TEA ready via DISSOLVE_TEA_PYTHON subprocess of tea_worker.py "
            f"(child handshake {tea.LIVE_CHILD_HANDSHAKE_TARGET} {live.get('child_handshake_error_type') or 'missing'}); "
            f"admitted {', '.join(live['admitted_live_targets'])}; "
            f"parameters in {live['parameter_surface']}. {execution_path}"
        )
    else:
        why = live.get("why_unavailable") or live.get("detail") or live.get("reason")
        detail = f"unavailable because {why} (parameters {live['parameter_surface']}). {execution_path}"
    facts = {key: live.get(key) for key in (
        "available", "reason", "why_unavailable", "unavailable_reasons", "parent_python", "DISSOLVE_TEA_PYTHON",
        "DISSOLVE_PLASTICS_PATH", "admitted_live_targets", "refused_grid_targets", "parameter_surface", "plastics_layout",
    )}
    return _check("Live TEA", live["check_status"], detail.strip(), **facts, execution_path=execution_path)


def _cosmo_tools_check() -> dict[str, Any]:
    """What new solute or solvent COSMO surfaces need, and where to get it."""
    from dissolve import cosmo_logp

    tools = {
        "ORCA 6": (bool(os.getenv("ORCA_BIN") or shutil.which("orca")),
                   "https://orcaforum.kofo.mpg.de, free for academic use; `orca` on PATH or ORCA_BIN"),
        "openCOSMO-RS": (cosmo_logp._cosmo_python().is_file(),
                         f"https://github.com/TUHH-TVT/opencosmorspy in the Python named by {cosmo_logp.COSMO_PYTHON_ENV}"),
        "Open Babel": (bool(shutil.which("obabel")), "`obabel` on PATH"),
    }
    missing = [f"{name} ({where})" for name, (found, where) in tools.items() if not found]
    return _check(
        "New COSMO simulations", "not_required" if missing else "pass",
        "optional: new COSMO surfaces need " + "; ".join(missing) + ". Stored results and lookups work without them."
        if missing else "ORCA, openCOSMO-RS and Open Babel found",
        found={name: found for name, (found, _where) in tools.items()},
    )


def doctor_report(home: str | Path | None = None, *, model_alias: str | None = None) -> dict[str, Any]:
    checks = [
        _model_provider_check(model_alias),
        *_asset_checks(),
        _registry_check(),
        safety.snapshot_doctor_facts(),
        _check("duckdb", "pass", duckdb.__version__),
        _session_store_check(home),
        _live_tea_check(),
        _cosmo_tools_check(),
    ]
    return {
        "schema": "dissolve.doctor.v1",
        "ready": not any(item["status"] == "fail" for item in checks),
        "remote_calls": 0,
        "checks": checks,
    }


def print_doctor(report: dict[str, Any], console: Console) -> None:
    table = Table(title="DISSOLVE environment doctor", box=None)
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details")
    styles = {"pass": "green", "warn": "yellow", "fail": "red", "not_required": "dim"}
    for item in report["checks"]:
        status = str(item["status"])
        table.add_row(str(item["name"]), f"[{styles.get(status, 'white')}]{status.upper()}[/]", str(item["detail"]))
    console.print(table)
    console.print("[green]Ready[/]" if report["ready"] else "[red]Not ready[/]")
