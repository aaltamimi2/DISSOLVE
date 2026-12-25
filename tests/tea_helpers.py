"""What the TEA tests share: a stored plant in each form the tools take it, and how the tests ask the tools."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from dissolve import tea, tea_campaigns
from dissolve.session import bind_tool_session, new_session, store_handle

CANONICAL = "ef62efb3a708d782ce58cac3295cc9de71b0a7e8d076f6ca79f1ba5830a29636"  # the shipped campaign's fingerprint
APPEND_LOG = "8b11ee68ce9948418872d892076bf275cb8b0dc1f95e72b0af80bbd2ac1eee3a"


@pytest.fixture
def session():
    """The session that every tool call of the test runs in."""
    session = new_session()
    with bind_tool_session(session):
        yield session


def data_of(raw: str) -> dict:
    envelope = json.loads(raw)
    assert set(envelope) == {"display", "data"}
    assert isinstance(envelope["data"], dict)
    return envelope["data"]


def ask(mode: str, **args) -> dict:
    return data_of(tea.evaluate_process(mode=mode, **args))


def store_rows(session, payload: dict, tool: str = "evaluate_process") -> str:
    """The handle of an answer, for the calls that start from one."""
    return store_handle(session, tool=tool, source_basis="tea_cache_exact", data=payload)


def stored_plant(label: str = "ldpe-route-c1") -> dict:
    return next(record for record in tea._records() if record["label"].casefold() == label)


def item_of(record: dict, **changes) -> dict:
    """A stored plant as a screen hands it over: polymer, solvent and dissolution temperature."""
    config = record["config"]
    return {
        "target_polymer": config["target_plastic"],
        "solvent": config["solvent"],
        "dissolution_temperature_c": config["dissolution_temperature_c"],
        **changes,
    }


def held_of(record: dict, **changes) -> dict:
    """The other nine fields of a stored plant."""
    config = record["config"]
    return {
        "target_mass_percent": config["target_plastic_percent"],
        "processing_capacity_mt_per_yr": config["processing_capacity"],
        "energy_case": config["energy_case"],
        "precipitation_temperature_c": config["precipitation_temperature_c"],
        "solvent_price_usd_per_kg": config["solvent_price"],
        "solvent_loss_pct": config["solvent_loss_pct"],
        "feedstock_distance_km": config["feedstock_distance_km"],
        "dissolution_capacity": config["dissolution_capacity"],
        "labor_cost_usd_per_employee_yr": config["labor_cost"],
        **changes,
    }


def plant_of(record: dict, **changes) -> dict:
    """All twelve fields of a stored plant."""
    return {**item_of(record), **held_of(record), **changes}


def shortlist_of(*items) -> dict:
    return {"source": "explicit", "items": list(items)}


def write_registry(tmp_path: Path, entries: dict) -> Path:
    path = tmp_path / "campaign_registry.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def sealed_entry() -> dict:
    """The shipped campaign, as a registry lists it."""
    manifest = tea_campaigns.SHIPPED_CAMPAIGN / "manifest.json"
    return {
        "manifest_path": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "append_log_aliases": [APPEND_LOG],
    }


def nonnull(prop: dict):
    """The type of an argument in a schema. Every optional one also admits null (null means not given): its type is
    [T, "null"] and its enum ends with None."""
    kinds = prop.get("type")
    rest = [kind for kind in kinds if kind != "null"] if isinstance(kinds, list) else [kinds]
    return rest[0] if len(rest) == 1 else rest


def enum_of(prop: dict) -> list:
    return [value for value in prop.get("enum") or [] if value is not None]
