"""Merged solvent-safety tools, terminal artifacts, and isolated specialist."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import textwrap
import threading
from datetime import datetime, timezone
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Literal, Mapping, Optional

import duckdb

from . import thermodynamics as thermo
from .chem21 import _chem21_score_from_inputs, _chem21_worst, _signal_words_agree
from .contracts import tool_error, tool_success
from .pubchem_readers import _HEADINGS, _key, _number, _pubchem
from .session import candidate_evidence, current_tool_session, resolve_candidate_argument

_ASSET = Path(str(files("dissolve").joinpath("data/safety.duckdb")))
_ASSET_SHA256 = "88ce0d09ac28de17045702a8a283de6610b5fe1ab33aa5f90bf6e98edfd75a74"
_LOCAL = threading.local()
# v3 (2026-09-25, rebuilt 2026-09-26): the same 2026-08-28 PubChem pull with the corrected readers, the peroxide-former
# table, stored CHEM21 scores, and the EU classification v2 (every lead-registrant record for the substance itself)
# plus the lower-only closed-cup flash point (python -m dissolve.safety_snapshot build). Its content digest is
# ebc5303cddbf2c7ce8a152a4ad530c8345be7265485fd8b7ceb5cdee103f3303.
_SNAPSHOT_SHA256 = (
    "320a77f59c33ea5cc2b50be2d9308382bab404c40c9eae981a1ef438207a930f"
)
_SNAPSHOT_DEFAULT = Path(str(files("dissolve").joinpath("data/pubchem_safety_snapshot.v3.duckdb")))


class SafetySnapshotRefuse(Exception):
    """Named snapshot bind/miss refuse; tools convert this to tool_error."""

    def __init__(self, error_code: str, message: str, **data: Any) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.data = data


def snapshot_bind_path() -> Path:
    raw = os.environ.get("DISSOLVE_SAFETY_SNAPSHOT")
    if raw:
        return Path(raw).expanduser()
    return _SNAPSHOT_DEFAULT


def snapshot_doctor_facts() -> dict[str, Any]:
    path = snapshot_bind_path()
    digest = (
        hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    )
    ok = digest == _SNAPSHOT_SHA256
    return {
        "name": "PubChem safety snapshot",
        "status": "pass" if ok else "fail",
        "detail": f"{path} sha256={digest or 'missing'}",
        "path": str(path),
        "digest": digest,
        "expected": _SNAPSHOT_SHA256,
    }


def _refuse_snapshot(tool: str, error: SafetySnapshotRefuse) -> str:
    return tool_error(
        tool, error.message, error_code=error.error_code, **error.data,
    )


# Preserve source positions for the remaining identity-ratcheted regex sites.


def _connection() -> duckdb.DuckDBPyConnection:
    connection = getattr(_LOCAL, "safety_connection", None)
    if connection is None:
        connection = duckdb.connect(str(_ASSET), read_only=True)
        _LOCAL.safety_connection = connection
    return connection


def _round_sig(value: Any, significant: int = 5) -> Optional[float]:
    number = _number(value)
    if number is None or number == 0:
        return number
    places = significant - 1 - int(math.floor(math.log10(abs(number))))
    return round(number, places)


def _fold(label: Any) -> str:
    """Lower-case a label for a table lookup, with "İ" as a plain "i"."""
    return str(label).replace("İ", "i").lower()


@lru_cache(maxsize=1)
def _property_rows() -> dict[str, tuple[Any, ...]]:
    """The solvent_data rows by name, COSMObase name and CAS number; the first row in source order keeps a label."""
    index: dict[str, tuple[Any, ...]] = {}
    for row in thermo.get_connection().execute(
        "SELECT solvent_name, cosmobase_name, cas_number, cid, boiling_point_c, "
        "hazard_temperature_c, logp, heat_capacity_j_g_k, energy_j_g "
        "FROM solvent_data ORDER BY source_row"
    ).fetchall():
        for label in row[:3]:
            if label is not None:
                index.setdefault(_fold(label), row)
    return index


def _local_properties(query: str) -> dict[str, Any]:
    candidates = [query]
    alias = thermo._aliases().get(_fold(query))
    if alias:
        candidates.extend(alias[key] for key in ("property_name", "interp_key", "bp_db_key", "cas_number"))
    for candidate in dict.fromkeys(str(value).strip() for value in candidates if value):
        row = _property_rows().get(_fold(candidate))
        if row:
            result = dict(zip((
                "name", "cosmobase_name", "cas_number", "cid", "boiling_point_c",
                "catalog_hazard_reference_c", "logp", "heat_capacity_j_g_k", "energy_j_g",
            ), row))
            admission = thermo.get_solvent_admission_record(query)
            if admission:
                result["cas_number"] = (
                    result.get("cas_number") or admission.get("cas_number")
                )
                result["cid"] = result.get("cid") or admission.get("cid")
                result["boiling_point_c"] = (
                    result.get("boiling_point_c")
                    if _number(result.get("boiling_point_c")) is not None
                    else admission.get("boiling_point_c")
                )
            return result
    resolved = thermo.resolve_solvent(query)  # the grid's resolver knows spelled-out names and abbreviations
    if resolved and resolved.casefold() != str(query).strip().casefold():
        alias = thermo._aliases().get(resolved, {})
        for label in (alias.get("property_name"), alias.get("cas_number")):
            if label:
                found = _local_properties(str(label))
                if found.get("cas_number") or found.get("cid"):
                    return found
    return {"name": query}


@lru_cache(maxsize=1)
def _gscore_rows() -> tuple[dict[tuple[str, str], tuple[Any, ...]], ...]:
    """The GSK and GreenSolventDB rows by ("name", lowered name) and by ("cas", CAS number); the first row in source
    order keeps a label. A row starts with its source_row, name and CAS number."""
    tables = []
    for query in (
        "SELECT source_row, common_name, cas_number, classification, g_score, smiles "
        "FROM gsk_safety ORDER BY source_row",
        "SELECT source_row, name, cas_number, g_score, uncertainty, data_quality, smiles "
        "FROM green_solvent ORDER BY source_row",
    ):
        index: dict[tuple[str, str], tuple[Any, ...]] = {}
        for row in _connection().execute(query).fetchall():
            index.setdefault(("name", _fold(row[1])), row)
            index.setdefault(("cas", row[2]), row)
        tables.append(index)
    return tuple(tables)


def _first_gscore_row(
    index: Mapping[tuple[str, str], tuple[Any, ...]], name: str, cas_number: str,
) -> Optional[tuple[Any, ...]]:
    """The first row in source order that has this name or, when one is given, this CAS number."""
    found = [index.get(("name", _fold(name))), index.get(("cas", cas_number)) if cas_number else None]
    return min((row for row in found if row), key=lambda row: row[0], default=None)


def _gscore(name: str, cas_number: str = "") -> dict[str, Any]:
    gsk, green = _gscore_rows()
    row = _first_gscore_row(gsk, name, cas_number)
    if row:
        return {
            "name": row[1], "classification": row[3], "cas_number": row[2],
            "g_score": row[4], "smiles": row[5], "ml_predicted": False,
            "source": "GSK_dataset.csv",
        }
    row = _first_gscore_row(green, name, cas_number)
    return ({
        "name": row[1], "cas_number": row[2], "g_score": row[3],
        "uncertainty": row[4], "data_quality": row[5], "smiles": row[6],
        "ml_predicted": True, "source": "GreenSolventDB_10k.csv",
    } if row else {})


# Published GreenSolventDB rows (green_solvent.source_row) for grid solvents that the name/CAS lookup cannot find:
# the source lists them under another name, or with a CAS field that is wrong or was converted to a date. Each row's
# structure was checked against the grid entry's COSMO geometry (2026-12-01). The pins apply only where the lookup
# finds nothing, so no score it finds is ever replaced.
_REVIEWED_GSCORE_ROWS: dict[str, tuple[int, str]] = {
    "n-hexadecane": (5710, "published as n-Hexadecane; its CAS field (15716-08-2) belongs to hexadecane-d34"),
    "1,8-cineole": (3670, "published as Eucalyptol, the same bicyclic ether; its CAS field differs from the catalog's"),
    "camphor": (3642, "published as d-Camphor, the enantiomer of the computed geometry; the DL row has the same score"),
    "propyleneglycolmonophenylether": (8233, "published as 2-Phenoxy-1-propanol; its CAS field became a date"),
    "trans-2-methyl-2-butenal": (3600, "published as Tiglic Aldehyde, the E isomer the geometry has"),
}


@lru_cache(maxsize=None)
def _reviewed_gscore(solvent_key: str) -> dict[str, Any]:
    """The reviewed published row for one grid solvent the name/CAS lookup misses, or {} when there is none."""
    reviewed = _REVIEWED_GSCORE_ROWS.get(str(solvent_key))
    if reviewed is None:
        return {}
    source_row, basis = reviewed
    row = _connection().execute(
        "SELECT name, cas_number, g_score, uncertainty, data_quality, smiles "
        f"FROM green_solvent WHERE source_row={source_row:d}"  # not a bound value: see _snapshot_pubchem
    ).fetchone()
    return ({
        "name": row[0], "cas_number": row[1], "g_score": row[2],
        "uncertainty": row[3], "data_quality": row[4], "smiles": row[5],
        "ml_predicted": True, "source": "GreenSolventDB_10k.csv",
        "source_row": source_row, "match_basis": f"reviewed structure match: {basis}",
    } if row else {})


def _grid_gscore(solvent_key: str) -> dict[str, Any]:
    """One grid solvent's G-score: its catalog name or CAS number in either source, else its reviewed source row."""
    properties = _local_properties(solvent_key)
    return _gscore(
        str(properties.get("name") or solvent_key),
        str(properties.get("cas_number") or ""),
    ) or _reviewed_gscore(solvent_key)


@lru_cache(maxsize=1)
def _curated_rows() -> tuple[dict[str, Any], ...]:
    cursor = _connection().execute("SELECT * FROM curated_safety")
    columns = [item[0] for item in cursor.description]
    return tuple(dict(zip(columns, row)) for row in cursor.fetchall())


def _curated(name: str, cas_number: str = "") -> dict[str, Any]:
    target = {_key(name), _key(cas_number)} - {""}
    for row in _curated_rows():
        aliases = str(row.get("aliases") or "").split("|")
        keys = {_key(row.get("canonical_name")), _key(row.get("cas_number")), *map(_key, aliases)}
        if target & keys:
            return dict(row)
    return {}


def _json_field(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, dict)):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return value


def _load_snapshot() -> dict[str, Any]:
    cached = getattr(_LOCAL, "snapshot", None)
    path = snapshot_bind_path()
    if cached is not None and cached["path"] == path:
        return cached
    digest = (
        hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    )
    if digest != _SNAPSHOT_SHA256:
        raise SafetySnapshotRefuse(
            "snapshot_digest_mismatch",
            f"PubChem safety snapshot digest mismatch at {path}.",
            path=str(path),
            digest=digest,
            expected=_SNAPSHOT_SHA256,
        )
    connection = duckdb.connect(str(path), read_only=True)
    metadata = dict(
        connection.execute("SELECT key, value FROM snapshot_metadata").fetchall()
    )
    columns = [
        item[0] for item in connection.execute("DESCRIBE pubchem_safety").fetchall()
    ]
    loaded = {
        "path": path,
        "connection": connection,
        "digest": digest,
        "fetched_at": metadata.get("fetched_at_utc"),
        "columns": columns,
    }
    _LOCAL.snapshot = loaded
    return loaded


def _snapshot_pubchem(cid: int) -> dict[str, Any]:
    loaded = _load_snapshot()
    connection = loaded["connection"]
    # The first query with a bound value makes DuckDB import pandas (0.2 s), so the number is written into the query.
    row = connection.execute(f"SELECT * FROM pubchem_safety WHERE cid = {cid:d}").fetchone()
    if row is None:
        raise SafetySnapshotRefuse(
            "safety_snapshot_miss",
            f"PubChem CID {cid} is not in the safety snapshot.",
            cid=cid,
        )
    record = dict(zip(loaded["columns"], row))
    heading_rows = connection.execute(
        f"SELECT heading, ok, failure_class FROM pubchem_heading_raw WHERE cid = {cid:d}"
    ).fetchall()
    by_heading = {str(name): (bool(ok), failure) for name, ok, failure in heading_rows}
    failed = [
        name for name in _HEADINGS
        if name in by_heading and not by_heading[name][0]
    ]
    heading_errors = {
        name: {"failure_class": by_heading[name][1]}
        for name in failed
        if by_heading[name][1]
    }
    pictograms = _json_field(record.get("ghs_pictograms")) or []
    statements = _json_field(record.get("ghs_hazard_statements")) or []
    limits = _json_field(record.get("occupational_exposure_limits")) or []
    ld50 = _json_field(record.get("ld50_values")) or []
    lc50 = _json_field(record.get("lc50_values")) or []
    biodegradation = _json_field(record.get("biodegradation")) or []
    if isinstance(biodegradation, str):
        biodegradation = [biodegradation]
    origin = {"source": "snapshot", "fetched_at": loaded["fetched_at"]}
    return {
        "flash_point_c": record.get("flash_point_c"),
        "autoignition_c": record.get("autoignition_c"),
        "vapor_pressure_kpa": record.get("vapor_pressure_kpa"),
        "vapor_pressure_temp_c": record.get("vapor_pressure_temp_c"),
        "ghs": {
            "signal_word": record.get("ghs_signal_word"),
            "pictograms": pictograms if isinstance(pictograms, list) else [],
            "hazard_statements": statements if isinstance(statements, list) else [],
        },
        "ld50_values": ld50 if isinstance(ld50, list) else [],
        "lc50_values": lc50 if isinstance(lc50, list) else [],
        "biodegradation": biodegradation if isinstance(biodegradation, list) else [],
        "occupational_exposure_limits": limits if isinstance(limits, list) else [],
        "failed_headings": failed,
        "heading_errors": heading_errors,
        "_origin": origin,
        "ghs_basis": record.get("ghs_basis"),
        "ghs_nonbasis_severe": _json_field(record.get("ghs_nonbasis_severe")) or [],
        "flash_point_basis": record.get("flash_point_basis"),
        "nonflammable": bool(record.get("nonflammable")),
        "flammable_gas": bool(record.get("flammable_gas")),
        "explodes": bool(record.get("explodes")),
        "vapor_pressure_basis": record.get("vapor_pressure_basis"),
        "reach_registered": record.get("reach_registered"),
        "eu_code_sources": _json_field(record.get("eu_code_sources")) or {},
    }


_PEROXIDE_CLASS_LABELS = {
    "A": "Class A: forms explosive peroxides on storage without being concentrated",
    "B": "Class B: peroxide hazard when concentrated (distilling, evaporating)",
    "C": "Class C: peroxides can start a runaway polymerization",
    "D": "Class D: may form peroxides; not clearly placed in classes A to C",
    "disputed": "the peroxide-former lists disagree on this solvent",
    "not listed": ("not in the peroxide-former lists checked (VUMC, Prudent Practices 2011, Illinois DRS, EU EUH019); "
                   "these lists publish no negatives, so this is not a finding that it cannot form peroxides"),
}


@lru_cache(maxsize=1)
def _chem21_payloads(digest: str) -> dict[int, str]:
    """The stored CHEM21 scores, as JSON text by PubChem CID, of the snapshot with this digest."""
    return dict(_load_snapshot()["connection"].execute("SELECT cid, payload FROM chem21_scores").fetchall())


def _snapshot_chem21(cid: Optional[int]) -> Optional[dict[str, Any]]:
    """The CHEM21 scores the snapshot build computed for this compound, or None when it holds none."""
    if cid is None:
        return None
    payload = _chem21_payloads(_load_snapshot()["digest"]).get(int(cid))
    return json.loads(payload) if payload else None


@lru_cache(maxsize=1)
def _peroxide_records(digest: str) -> tuple[tuple[frozenset[int], str, dict[str, Any]], ...]:
    """(PubChem CIDs, CAS number, row) for every peroxide former of the snapshot with this digest."""
    cursor = _load_snapshot()["connection"].execute("SELECT * FROM peroxide_formers")
    columns = [item[0] for item in cursor.description]
    records = [dict(zip(columns, row)) for row in cursor.fetchall()]
    return tuple(
        (frozenset(_json_field(record["pubchem_cids"]) or []), str(record["cas"] or "").strip(), record)
        for record in records
    )


def _snapshot_peroxide(cid: Optional[int], cas_number: Optional[str]) -> dict[str, Any]:
    """The peroxide-former row for this compound (by CID, else CAS), or {} when no list names it."""
    for cids, cas, record in _peroxide_records(_load_snapshot()["digest"]):
        if (cid is not None and int(cid) in cids) or (cas_number and cas == str(cas_number).strip()):
            return dict(record)
    return {}


def _origin_stamps(pubchem: dict[str, Any]) -> dict[str, Any]:
    origin = pubchem.get("_origin")
    if not isinstance(origin, dict):
        return {}
    stamp = {"source": origin.get("source"), "fetched_at": origin.get("fetched_at")}
    ghs = pubchem.get("ghs") or {}
    served = {
        "flash_point_c": pubchem.get("flash_point_c") is not None,
        "autoignition_c": pubchem.get("autoignition_c") is not None,
        "vapor_pressure_kpa": pubchem.get("vapor_pressure_kpa") is not None,
        "ghs": bool(
            ghs.get("signal_word") or ghs.get("pictograms") or ghs.get("hazard_statements")
        ),
        "occupational_exposure_limits": bool(pubchem.get("occupational_exposure_limits")),
        "biodegradation": bool(pubchem.get("biodegradation")),
        "ld50_values": bool(pubchem.get("ld50_values")),
    }
    return {key: dict(stamp) for key, present in served.items() if present}


def _volatility(value: Optional[float]) -> str:
    if value is None:
        return "unknown"
    return "very high" if value >= 50 else "high" if value >= 10 else "moderate" if value >= 1 else "low"


def _physical_properties(local: Mapping[str, Any], pubchem: Mapping[str, Any]) -> dict[str, Any]:
    vapor = _number(pubchem.get("vapor_pressure_kpa"))
    return {
        "boiling_point_c": _number(local.get("boiling_point_c")),
        "flash_point_c": _number(pubchem.get("flash_point_c")),
        "autoignition_c": _number(pubchem.get("autoignition_c")),
        "vapor_pressure_kpa": vapor,
        "vapor_pressure_temp_c": _number(pubchem.get("vapor_pressure_temp_c")),
        "volatility_class": _volatility(vapor),
        "logp": _number(local.get("logp")),
    }


def _toxicity(pubchem: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "ld50_values": pubchem.get("ld50_values") or [],
        "lc50_values": pubchem.get("lc50_values") or [],
        "biodegradation": pubchem.get("biodegradation") or [],
    }


def _assessment(operating: Optional[float], physical: Mapping[str, Any]) -> dict[str, Any]:
    """What heating the solvent to the operating temperature means, against its boiling point, flash point,
    autoignition temperature and vapor pressure."""
    boiling, flash, autoignition = (
        physical[key] for key in ("boiling_point_c", "flash_point_c", "autoignition_c")
    )
    vapor, vapor_temp = physical["vapor_pressure_kpa"], physical["vapor_pressure_temp_c"]
    flags: list[str] = []
    boiling_margin = None if operating is None or boiling is None else boiling - operating
    auto_margin = None if operating is None or autoignition is None else autoignition - operating
    if operating is not None and boiling_margin is not None:
        if boiling_margin <= 0:
            flags.append("at_or_above_normal_boiling_point")
        elif boiling_margin <= 10:
            flags.append("near_normal_boiling_point")
    if operating is not None and flash is not None and operating >= flash:
        flags.append("above_flash_point")
    if operating is not None and auto_margin is not None:
        if auto_margin <= 0:
            flags.append("at_or_above_autoignition")
        elif auto_margin <= 50:
            flags.append("low_autoignition_margin")
    if autoignition is not None and boiling is not None and autoignition - boiling <= 75:
        flags.append("autoignition_close_to_boiling_point")
    volatility = physical["volatility_class"]
    vapor_matches_operating = (
        operating is not None and vapor is not None and vapor_temp is not None
        and abs(operating - vapor_temp) <= 10.0
    )
    if operating is not None and vapor is not None and not vapor_matches_operating:
        flags.append("vapor_pressure_not_at_operating_temperature")
    elif vapor_matches_operating and volatility in {"high", "very high"}:
        flags.append(volatility.replace(" ", "_") + "_volatility")
    if operating is None:
        risk = "not_assessed"
    elif {"at_or_above_normal_boiling_point", "at_or_above_autoignition"} & set(flags):
        risk = "critical"
    elif {"near_normal_boiling_point", "above_flash_point", "low_autoignition_margin", "very_high_volatility"} & set(flags):
        risk = "high"
    elif flash is None or autoignition is None:
        risk = "incomplete"
    elif flags:
        risk = "moderate"
    else:
        risk = "low"
    return {
        "operating_temp_c": operating, "risk_level": risk, "flags": flags,
        "boiling_margin_c": boiling_margin, "autoignition_margin_c": auto_margin,
        "atmospheric_feasible": None if operating is None or boiling is None else operating < boiling,
        "operating_at_or_above_flash_point": None if operating is None or flash is None else operating >= flash,
    }


def _with_admission_signal(scores: dict[str, Any], solvent: str) -> dict[str, Any]:
    """Stored scores plus whether the solvent table's signal word agrees with the snapshot's."""
    admission = str(thermo.get_solvent_admission_record(solvent).get("ghs_signal_word") or "").strip() or None
    return {**scores, "chem21_admission_signal_word": admission,
            "chem21_signal_word_agreement": _signal_words_agree(admission, scores.get("chem21_snapshot_signal_word"))}


def score_chem21_she(
    solvent: str,
    *,
    inputs: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Published CHEM21 Safety / Health / Environment scores. Higher is worse. Without inputs, the scores the safety
    snapshot build stored for the solvent are served, so an answer never recomputes them."""
    if inputs is None:
        local, admission = _local_properties(solvent), thermo.get_solvent_admission_record(solvent)
        cid = _number(local.get("cid"))
        if cid is None:
            cid = _number(admission.get("cid"))
        stored, unavailable = None, "safety_snapshot_miss"
        try:
            stored = _snapshot_chem21(None if cid is None else int(cid))
        except SafetySnapshotRefuse as error:
            unavailable = error.error_code
        if stored is not None:
            return _with_admission_signal(stored, solvent)
        # The snapshot stores scores for every compound it holds, so only the catalog's own fields are left here.
        boiling = _number(local.get("boiling_point_c"))
        inputs = {
            "boiling_point_c": admission.get("boiling_point_c") if boiling is None else boiling,
            "cas_number": local.get("cas_number") or admission.get("cas_number"),
            "admission_signal_word": admission.get("ghs_signal_word"),
            "n_ghs_statements": admission.get("n_ghs_statements"),
            "unavailable_reason": unavailable,
        }
    return _chem21_score_from_inputs(str(solvent), inputs)


def build_safety_profile(
    solvent_name: str, operating_temp_c: Optional[float] = None, include_pubchem: bool = True,
) -> dict[str, Any]:
    local = _local_properties(solvent_name)
    resolved = thermo.resolve_solvent(solvent_name)
    name = (
        thermo.canonical_solvent_name(resolved)
        if resolved else str(local.get("name") or solvent_name)
    )
    cas = str(local.get("cas_number") or "")
    cid = int(local["cid"]) if _number(local.get("cid")) is not None else None
    pubchem = _snapshot_pubchem(cid) if include_pubchem and cid is not None else {}
    # A grid solvent the card's name misses (H2S is published as Hydrogen Sulfide) gets what the screen finds.
    gscore = _gscore(name, cas) or (_grid_gscore(resolved) if resolved else {})
    curated = _curated(name, cas)
    operating = _number(operating_temp_c)
    physical = _physical_properties(local, pubchem)
    assessment = _assessment(operating, physical)
    gaps = [field for field in ("flash_point_c", "autoignition_c", "vapor_pressure_kpa") if physical[field] is None]
    if "vapor_pressure_not_at_operating_temperature" in assessment["flags"]:
        physical["volatility_class"] += " at reported temperature; unknown at operating temperature"
        gaps.append("vapor_pressure_at_operating_temp")
    if not gscore:
        gaps.append("g_score")
    if not curated and not (include_pubchem and pubchem):
        gaps.append("peroxide_former_class")
    if not pubchem.get("ld50_values"):
        gaps.append("ld50_values")
    if not pubchem.get("occupational_exposure_limits"):
        gaps.append("occupational_exposure_limits")
    peroxide = _snapshot_peroxide(cid, cas or None) if include_pubchem and pubchem else {}
    peroxide_class = str(
        peroxide.get("peroxide_class") or curated.get("peroxide_former_class")
        or ("not listed" if include_pubchem and pubchem else "unknown")
    )
    if include_pubchem and pubchem:
        # Every compound with a snapshot row has stored scores.
        chem21 = _with_admission_signal(_snapshot_chem21(cid), name)
        if chem21.get("chem21_safety_score") is None:
            gaps.append("chem21_safety_score")
    else:
        chem21 = {}
    # A solvent CHEM21 scores as non-flammable has no flash point value; say why. Only the sources' own "does not
    # burn" means there is none: without a flammability statement a liquid may still have a flash point above 60 °C
    # (combustible, not classified), so then the value stays a gap.
    inputs = chem21.get("chem21_inputs") or {}
    if physical["flash_point_c"] is None and inputs.get("nonflammable"):
        if pubchem.get("nonflammable"):
            physical["flash_point_note"] = "none: its sources say it does not burn"
            gaps = [gap for gap in gaps if gap != "flash_point_c"]
        else:
            physical["flash_point_note"] = "not in the sources; not classified as flammable (no flammability hazard statement)"
    return {
        "identity": {"name": name, "cas_number": cas or None, "pubchem_cid": cid},
        "physical_properties": physical,
        "gscore": gscore,
        "ghs": pubchem.get("ghs") or {},
        "toxicity": _toxicity(pubchem),
        "occupational_exposure_limits": pubchem.get("occupational_exposure_limits") or [],
        "peroxide_risk": {
            "peroxide_former_class": peroxide_class,
            "peroxide_former_label": _PEROXIDE_CLASS_LABELS.get(peroxide_class) or curated.get("peroxide_former_label"),
            "peroxide_notes": (
                f"{peroxide.get('class_basis')}; confidence {peroxide.get('confidence')}"
                + ("; EU harmonized EUH019" if peroxide.get("eu_euh019") else "")
                + ("; the lists disagree" if peroxide.get("lists_disagree") else "")
                if peroxide else curated.get("peroxide_notes")
            ),
            "peroxide_sources": {
                "VUMC": peroxide.get("vumc"), "Prudent Practices 2011": peroxide.get("prudent_practices_2011"),
                "Illinois DRS": peroxide.get("illinois_drs"),
            } if peroxide else {},
            "sds_storage_category": curated.get("sds_storage_category"),
        },
        "process_temperature_assessment": assessment,
        "data_gaps": gaps,
        "field_origin": _origin_stamps(pubchem),
        "provenance": {
            "local_properties": "thermodynamics.duckdb:solvent_data (V12-0 Solvent_Data.csv snapshot)",
            "g_score": gscore.get("source"),
            "pubchem": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}" if cid else None,
            "pubchem_source": (pubchem.get("_origin") or {}).get("source"),
            "pubchem_fetched_at": (pubchem.get("_origin") or {}).get("fetched_at"),
            "pubchem_temperature_basis": (
                "flash point: the lowest value a second PubChem source confirms within 3 °C, else the median; "
                "autoignition: the lowest stated value; vapour pressure: the value nearest 25 °C" if pubchem else None
            ),
            "pubchem_failed_headings": pubchem.get("failed_headings") or [],
            "pubchem_heading_errors": pubchem.get("heading_errors") or {},
            "curated_peroxide": curated.get("source_url"),
            "peroxide_formers": (
                "peroxide_formers.v1: VUMC, Prudent Practices 2011, Illinois DRS and EU CLP Annex VI EUH019"
                if include_pubchem and pubchem else None
            ),
        },
        **chem21,
    }


_HEALTH_HAZARD_CODE = re.compile(
    r"\bH(?:30[45]|334|34[01]|35[01][A-Z]*|36[0-2][A-Z]*|37[0-3])\b",
    re.I,
)
_HEALTH_HAZARD_CLASSES = (
    "aspiration hazard",
    "carcinogenicity",
    "germ cell mutagenicity",
    "reproductive toxicity",
    "respiratory sensitization",
    "specific target organ toxicity",
)


def _project_pictograms_with_statement_basis(
    pictograms: list[Any], hazard_statements: list[Any],
) -> tuple[list[Any], list[Any]]:
    """Project GHS08 only when the collected GHS taxonomy assigns it."""
    statement_text = " ".join(
        str(item).casefold() for item in hazard_statements
    )
    health_hazard_is_assigned = bool(
        _HEALTH_HAZARD_CODE.search(statement_text)
    ) or any(
        hazard_class in statement_text
        for hazard_class in _HEALTH_HAZARD_CLASSES
    )
    retained: list[Any] = []
    omitted: list[Any] = []
    for pictogram in pictograms:
        if (
            str(pictogram).casefold() != "health hazard"
            or health_hazard_is_assigned
        ):
            retained.append(pictogram)
        else:
            omitted.append(pictogram)
    return retained, omitted


def _row(profile: dict[str, Any]) -> dict[str, Any]:
    identity, physical = profile["identity"], profile["physical_properties"]
    assessment, gscore = profile["process_temperature_assessment"], profile["gscore"]
    hazard_statements = list(profile["ghs"].get("hazard_statements", []))
    pictograms, pictograms_without_statement = (
        _project_pictograms_with_statement_basis(
            list(profile["ghs"].get("pictograms", [])),
            hazard_statements,
        )
    )
    return {
        "solvent": identity["name"], "operating_temp_c": _round_sig(assessment["operating_temp_c"]),
        "heating_risk_level": assessment["risk_level"], "heating_flags": assessment["flags"],
        "boiling_point_c": _round_sig(physical["boiling_point_c"]),
        "boiling_margin_c": _round_sig(assessment["boiling_margin_c"]),
        "atmospheric_feasible": assessment["atmospheric_feasible"],
        "flash_point_c": _round_sig(physical["flash_point_c"]),
        **({"flash_point_note": physical["flash_point_note"]} if physical.get("flash_point_note") else {}),
        "operating_at_or_above_flash_point": assessment["operating_at_or_above_flash_point"],
        "autoignition_c": _round_sig(physical["autoignition_c"]),
        "autoignition_margin_c": _round_sig(assessment["autoignition_margin_c"]),
        "vapor_pressure_kpa": _round_sig(physical["vapor_pressure_kpa"]),
        "vapor_pressure_temp_c": _round_sig(physical["vapor_pressure_temp_c"]),
        "volatility_class": physical["volatility_class"], "g_score": _round_sig(gscore.get("g_score")),
        "g_score_is_ml_predicted": gscore.get("ml_predicted"), "logp": _round_sig(physical["logp"]),
        "ghs_signal_word": profile["ghs"].get("signal_word"),
        "ghs_pictograms": pictograms,
        "ghs_pictograms_without_retained_statement": (
            pictograms_without_statement
        ),
        # Collection is already bounded at the PubChem adapter.  Do not create
        # three contradictory safety cards by slicing those bounded facts again
        # in reporter/insertion order: that order is not hazard importance.
        "key_hazard_statements": hazard_statements,
        "occupational_exposure_limits": list(
            profile.get("occupational_exposure_limits", []),
        ),
        "ld50_values": list(profile["toxicity"].get("ld50_values", [])),
        "biodegradation": list(
            profile["toxicity"].get("biodegradation", []),
        ),
        "peroxide_former_class": profile["peroxide_risk"].get("peroxide_former_class"),
        "sds_storage_category": profile["peroxide_risk"].get("sds_storage_category"),
        "data_gaps": profile["data_gaps"], "provenance": profile["provenance"],
        "field_origin": profile.get("field_origin") or {},
        "chem21_safety_score": profile.get("chem21_safety_score"),
        "chem21_health_score": profile.get("chem21_health_score"),
        "chem21_environment_score": profile.get("chem21_environment_score"),
        "chem21_default_ranking": profile.get("chem21_default_ranking"),
        "chem21_safety_band": profile.get("chem21_safety_band"),
    }


def condition_operability(
    solvent_key: str, operating_temp_c: float,
) -> dict[str, Any]:
    """Return the offline safety facts available for one modeled condition."""
    profile = build_safety_profile(
        solvent_key, operating_temp_c, include_pubchem=False,
    )
    row = _row(profile)
    local = _local_properties(solvent_key)
    return {
        key: row.get(key) for key in (
            "heating_risk_level", "heating_flags", "boiling_point_c",
            "atmospheric_feasible", "g_score", "peroxide_former_class",
            "flash_point_c",
            "operating_at_or_above_flash_point",
        )
    } | {
        "boiling_point_margin_c": row.get("boiling_margin_c"),
        "catalog_hazard_reference_c": _round_sig(
            local.get("catalog_hazard_reference_c")
        ),
        "flash_point_available": row.get("flash_point_c") is not None,
        "safety_source": "local",
    }


def typed_solvent_safety_evidence(
    solvent_key: str, *, ghs_signal_word: object,
    ghs_source: str = "local",
) -> list[dict[str, Any]]:
    """Label independent safety metrics without turning one into another.

    G-score is a green-chemistry metric, not a GHS hazard verdict.  A missing
    GSK or peroxide match stays explicit instead of being read as evidence of
    no hazard.
    """
    profile = build_safety_profile(
        solvent_key, operating_temp_c=None, include_pubchem=False,
    )
    gscore = profile.get("gscore") or {}
    peroxide = profile.get("peroxide_risk") or {}
    gsk_classification = (
        gscore.get("classification")
        if gscore.get("source") == "GSK_dataset.csv"
        else None
    )
    gscore_value = _round_sig(gscore.get("g_score"))
    return [
        {
            "metric_type": "GHS signal word",
            "value": str(ghs_signal_word or "unknown"),
            "source": (
                "CAS/PubChem hazard lookup"
                if ghs_source == "pubchem"
                else "local NIH PubChem-derived admission snapshot"
            ),
        },
        {
            "metric_type": "G-score (green chemistry; not a hazard verdict)",
            "value": (
                gscore_value if gscore_value is not None else "unavailable"
            ),
            "source": gscore.get("source") or "unavailable",
        },
        {
            "metric_type": "GSK solvent class",
            "value": gsk_classification or "unavailable",
            "source": "GSK_dataset.csv",
        },
        {
            "metric_type": "peroxide-former class",
            "value": peroxide.get("peroxide_former_class") or "unknown",
            "source": "curated peroxide reference",
        },
    ]


_LOWER_HAZARD_DISCLOSURE_LIMIT = 3


def attach_lower_hazard_disclosure(
    recommendation: Optional[dict[str, Any]],
    qualifying_candidates: list[dict[str, Any]],
    *,
    top_k: int,
    value_key: str,
    unit: str,
    named_cost_key: Optional[str] = None,
) -> Optional[dict[str, Any]]:
    """Attach one common, ranking-neutral Danger-choice disclosure.

    The hazard framing comes from the locally admitted snapshot.  It does not
    imply that PubChem was queried during this tool call.  Warning choices are
    searched in the complete qualifying decision set before the public
    shortlist is sliced; unknown signals are never treated as lower hazard.
    ``value_key`` is the field the screen ranks by. With ``named_cost_key`` an
    alternative also carries its value and cost under the screen's own names.
    """
    if not recommendation:
        return recommendation
    if str(recommendation.get("ghs_signal_word") or "").casefold() != "danger":
        return recommendation

    recommendation["typed_safety_evidence"] = typed_solvent_safety_evidence(
        str(recommendation.get("solvent") or ""),
        ghs_signal_word=recommendation.get("ghs_signal_word"),
        ghs_source=str(recommendation.get("safety_source") or "local"),
    )
    recommendation_value = recommendation.get(value_key)
    if not isinstance(recommendation_value, (int, float)):
        raise ValueError(
            f"Danger recommendation lacks numeric {value_key!r}."
        )

    alternatives: list[dict[str, Any]] = []
    for rank, candidate in enumerate(qualifying_candidates):
        if str(candidate.get("ghs_signal_word") or "").casefold() != "warning":
            continue
        candidate_value = candidate.get(value_key)
        if not isinstance(candidate_value, (int, float)):
            continue
        value = float(candidate_value)
        cost = round(float(recommendation_value) - value, 6)
        alternative: dict[str, Any] = {
            "solvent": candidate.get("solvent"),
            "ghs_signal_word": candidate.get("ghs_signal_word"),
            "ghs_evidence_source": (
                "local NIH PubChem-derived admission snapshot"
            ),
            "qualifying_rank": rank,
            "decision_metric": value_key,
            "decision_value": value,
            "decision_cost": cost,
            "decision_unit": unit,
            "outside_top_k": rank >= top_k,
        }
        if named_cost_key:
            alternative[value_key] = value
            alternative[named_cost_key] = cost
        alternatives.append(alternative)

    disclosed = alternatives[:_LOWER_HAZARD_DISCLOSURE_LIMIT]
    recommendation.update({
        "lower_hazard_search_scope": "full_qualifying_set_before_top_k",
        "lower_hazard_alternative_count": len(alternatives),
        "lower_hazard_alternatives": disclosed,
        "ghs_danger_unavoidable": not bool(alternatives),
    })
    if len(disclosed) < len(alternatives):
        recommendation["lower_hazard_alternatives_truncated"] = True
    return recommendation


def merge_condition_operability(
    target: dict[str, Any], evidence: dict[str, Any],
) -> dict[str, Any]:
    """Attach safety evidence without rounding existing thermodynamic facts."""
    preserved = {
        key: target[key]
        for key in (
            "boiling_point_c", "boiling_point_margin_c",
            "atmospheric_feasible",
        )
        if target.get(key) is not None
    }
    target.update(evidence)
    target.update(preserved)
    return target


def recommended_condition_operability(
    solvent_key: str,
    operating_temp_c: float,
    *,
    include_pubchem: bool = False,
) -> dict[str, Any]:
    """Resolve flash for one selected condition while keeping offline defaults."""
    local = condition_operability(solvent_key, operating_temp_c)
    if not include_pubchem:
        return local
    try:
        row = _row(build_safety_profile(
            solvent_key, operating_temp_c, include_pubchem=True,
        ))
    except SafetySnapshotRefuse:
        return local
    if row.get("flash_point_c") is None:
        return local
    return local | {
        "flash_point_c": row["flash_point_c"],
        "flash_point_available": True,
        "operating_at_or_above_flash_point": row[
            "operating_at_or_above_flash_point"
        ],
        "ghs_signal_word": row.get("ghs_signal_word"),
        "safety_source": "pubchem",
    }


def _model_source_families(row: dict[str, Any]) -> list[str]:
    """Keep exact source identifiers in artifacts while giving prose safe labels."""
    labels: list[str] = []
    for key, source in row.get("provenance", {}).items():
        if key in {
            "pubchem_temperature_basis", "pubchem_failed_headings",
            "pubchem_heading_errors", "pubchem_source", "pubchem_fetched_at",
            "persisted",
        }:
            continue
        if not source or isinstance(source, list):
            continue
        source = str(source)
        if source.startswith("thermodynamics.duckdb:solvent_data"):
            label = "thermodynamics database solvent-property snapshot"
        elif source.startswith("https://pubchem.ncbi.nlm.nih.gov/compound/"):
            label = "PubChem compound database"
        elif source == "GSK_dataset.csv":
            label = "GSK solvent guide"
        elif source == "GreenSolventDB_10k.csv":
            label = "GreenSolventDB"
        elif key == "curated_peroxide" and source.startswith(("http://", "https://")):
            label = "curated peroxide-former reference"
        else:
            label = source
        if label not in labels:
            labels.append(label)
    return labels


def _model_row(row: dict[str, Any]) -> dict[str, Any]:
    compact = dict(row)
    compact.pop("provenance", None)
    compact["source_families"] = _model_source_families(row)
    # Hazard statements and toxicity values are already collection-bounded.
    # Preserve them in full; first-seen PubChem order is reporter frequency,
    # not severity.  Biodegradation is a different evidence class, so keep its
    # historical display bound with explicit cardinality instead of reusing a
    # hazard policy for it.
    compact["key_hazard_statements"] = [
        str(value) for value in compact.get("key_hazard_statements", [])
    ]
    compact["ld50_values"] = [
        str(value) for value in compact.get("ld50_values", [])
    ]
    biodegradation = list(compact.get("biodegradation", []))
    compact["biodegradation"] = [
        str(value)[:180] for value in biodegradation[:2]
    ]
    if len(biodegradation) > len(compact["biodegradation"]):
        compact["biodegradation_total"] = len(biodegradation)
        compact["biodegradation_truncated"] = True
    compact["occupational_exposure_limits"] = [
        {
            key: value for key, value in item.items()
            if key in {"authority", "ppm", "mg_m3", "basis", "skin"}
            and value is not None
        }
        for item in compact.get("occupational_exposure_limits", [])
    ]
    return compact


def _exposure_lines(row: dict[str, Any]) -> list[str]:
    limits = row.get("occupational_exposure_limits") or []
    if not limits:
        return ["not available in current sources"]
    lines: list[str] = []
    for item in limits:
        values = []
        if item.get("ppm") is not None:
            values.append(f"{float(item['ppm']):g} ppm")
        if item.get("mg_m3") is not None:
            values.append(f"{float(item['mg_m3']):g} mg/m3")
        basis = f" ({item['basis']})" if item.get("basis") else ""
        skin = "; skin notation" if item.get("skin") else ""
        lines.append(
            f"{item.get('authority') or 'reported limit'}{basis}: "
            f"{' / '.join(values) or 'value not parsed'}{skin}"
        )
    return lines


def _box(title: str, lines: list[str], width: int = 100) -> str:
    label = f" {title} "[: width - 2]
    top = "╭" + "─" * ((width - 2 - len(label)) // 2) + label
    top += "─" * (width - 1 - len(top)) + "╮"
    output = [top]
    for line in lines:
        wrapped = textwrap.wrap(str(line), width=width - 4, break_long_words=False) or [""]
        output.extend(f"│ {item:<{width - 4}} │" for item in wrapped)
    output.append("╰" + "─" * (width - 2) + "╯")
    return "\n".join(output)


def format_safety_card(profile: dict[str, Any]) -> str:
    row, identity = _row(profile), profile["identity"]
    value = lambda item, digits=1: "not available" if item is None else f"{float(item):.{digits}f}"
    lines = [
        f"{identity['name']}  |  HEATING RISK: {str(row['heating_risk_level']).upper()}",
        f"CAS: {identity.get('cas_number') or 'not available'}  |  PubChem CID: {identity.get('pubchem_cid') or 'not available'}",
        f"G-score: {value(row.get('g_score'), 2)}  |  LogP: {value(row.get('logp'), 2)}",
        "THERMAL / VOLATILITY",
        f"BP: {value(row.get('boiling_point_c'))} C  |  Flash: "
        f"{row.get('flash_point_note') or value(row.get('flash_point_c')) + ' C'}  |  Autoignition: {value(row.get('autoignition_c'))} C",
        f"Vapor pressure: {value(row.get('vapor_pressure_kpa'), 2)} kPa @ {value(row.get('vapor_pressure_temp_c'))} C  |  Volatility: {row.get('volatility_class')}",
    ]
    if profile.get("chem21_recipe"):
        lines.insert(3, (
            "CHEM21 Safety (1–10, higher = more hazardous): "
            + (
                "not available"
                if row.get("chem21_safety_score") is None
                else str(int(row["chem21_safety_score"]))
            )
            + "  |  ranking: "
            + str(row.get("chem21_default_ranking") or "not available")
        ))
    if row.get("operating_temp_c") is not None:
        lines.extend([
            "PROCESS TEMPERATURE",
            f"Operating: {value(row['operating_temp_c'])} C  |  BP margin: {value(row.get('boiling_margin_c'))} C  |  Autoignition margin: {value(row.get('autoignition_margin_c'))} C",
            "Flags: " + (", ".join(str(flag).replace("_", " ") for flag in row.get("heating_flags") or []) or "none"),
        ])
    lines.extend([
        "PEROXIDE / STORAGE",
        f"Class: {row.get('peroxide_former_class') or 'unknown'}  |  Storage: {row.get('sds_storage_category') or 'not available'}",
        "GHS / TOXICITY",
        f"Signal: {row.get('ghs_signal_word') or 'not available'}  |  Pictograms: {', '.join(row.get('ghs_pictograms') or []) or 'not available'}",
    ])
    if row.get("ghs_pictograms_without_retained_statement"):
        lines.append(
            "Source pictograms without a retained assigning statement: "
            + ", ".join(
                row["ghs_pictograms_without_retained_statement"],
            )
        )
    lines.extend("• " + value for value in row.get("key_hazard_statements", []))
    lines.extend([
        "OCCUPATIONAL EXPOSURE LIMITS",
        *("• " + value for value in _exposure_lines(row)),
    ])
    lines.append("Data gaps: " + (", ".join(row.get("data_gaps") or []) or "none identified in current sources"))
    origin = row.get("field_origin") or {}
    if origin:
        lines.append("FIELD ORIGIN")
        for key, stamp in origin.items():
            if not isinstance(stamp, dict):
                continue
            lines.append(
                f"• {key}: source={stamp.get('source')} fetched_at={stamp.get('fetched_at')}"
            )
    sources = [
        str(value) for value in row["provenance"].values()
        if value and not isinstance(value, (list, dict))
    ]
    lines.extend(["SOURCES", *('• ' + value for value in sources)])
    return _box("DISSOLVE SAFETY CARD", lines)


def format_safety_comparison(rows: list[dict[str, Any]], ranked_by: Optional[str] = None) -> str:
    lines = [
        f"Candidate-specific setpoints; ranked by {ranked_by}." if ranked_by
        else "Candidate-specific setpoints; input order preserved.",
        f"{'Solvent':<20} {'Set C':>6} {'BP C':>6} {'BP Δ':>6} {'Flash':>6} {'AI Δ':>6} {'G':>5} {'GHS':<7} {'Risk':<10}",
        "─" * 96,
    ]
    value = lambda item: "—" if item is None else f"{float(item):.1f}"
    for row in rows:
        display_name = re.sub(r"\s*\([^()]{0,24}\)\s*$", "", str(row["solvent"]))
        lines.append(
            f"{display_name[:20]:<20} {value(row['operating_temp_c']):>6} "
            f"{value(row['boiling_point_c']):>6} {value(row['boiling_margin_c']):>6} "
            f"{'none' if str(row.get('flash_point_note') or '').startswith('none') else value(row['flash_point_c']):>6} "
            f"{value(row['autoignition_margin_c']):>6} "
            f"{value(row['g_score']):>5} {str(row.get('ghs_signal_word') or '—')[:7]:<7} "
            f"{str(row['heating_risk_level']):<10}"
        )
    for row in rows:
        lines.append(
            f"Exposure · {row['solvent']}: " + "; ".join(_exposure_lines(row))
        )
    for row in rows:
        gaps = ", ".join(row.get("data_gaps") or []) or "none identified"
        lines.append(f"Data gaps · {row['solvent']}: {gaps}")
    sources = sorted({
        str(source) for row in rows for source in row.get("provenance", {}).values()
        if source and not isinstance(source, list)
    })
    lines.extend([
        "", "Normal-BP margin is an atmospheric operability check, not a complete safety assessment.",
        "Sources: " + "; ".join(sources),
    ])
    return _box("DISSOLVE SAFETY COMPARISON", lines)


def get_solvent_safety_card(
    solvent_name: str, operating_temp_c: Optional[float] = None, include_pubchem: bool = True,
) -> str:
    """Build one merged solvent safety card and terminal artifact."""
    name = str(solvent_name or "").strip()
    if not name:
        return tool_error("get_solvent_safety_card", "A solvent name is required.", error_code="missing_solvent")
    operating = _number(operating_temp_c)
    if operating_temp_c is not None and operating is None:
        return tool_error("get_solvent_safety_card", "Operating temperature must be finite.", error_code="invalid_temperature")
    try:
        profile = build_safety_profile(name, operating, bool(include_pubchem))
    except SafetySnapshotRefuse as error:
        return _refuse_snapshot("get_solvent_safety_card", error)
    row = _row(profile)
    display = format_safety_card(profile)
    return tool_success(
        "get_solvent_safety_card", display=display, solvent_name=profile["identity"]["name"],
        operating_temp_c=operating, include_pubchem=bool(include_pubchem), safety_profile=profile,
        comparison_rows=[_model_row(row)],
        provenance={"source_families": _model_source_families(row)},
        field_origin=profile.get("field_origin") or {},
        artifact={"kind": "safety_card", "format": "text", "title": f"Safety card · {profile['identity']['name']}"},
        warnings=["Normal-boiling-point margin is an atmospheric operability check, not a complete safety assessment."],
    )


def fetch_solvent_safety_by_cid(cid: Any = None) -> str:
    """Fetch eight PubChem headings for an explicit CID. Default is fetch-and-serve."""
    tool = "fetch_solvent_safety_by_cid"
    if cid is None or (isinstance(cid, str) and not str(cid).strip()):
        return tool_error(tool, "A PubChem CID is required.", error_code="missing_cid")
    try:
        cid_int = int(cid)
    except (TypeError, ValueError):
        return tool_error(tool, "PubChem CID must be an integer.", error_code="invalid_cid")
    if cid_int <= 0:
        return tool_error(tool, "PubChem CID must be a positive integer.", error_code="invalid_cid")
    fetched_at = datetime.now(timezone.utc).isoformat()
    pubchem = dict(_pubchem(cid_int))
    pubchem["_origin"] = {"source": "live", "fetched_at": fetched_at}
    physical = _physical_properties({}, pubchem)
    profile = {
        "identity": {
            "name": f"CID {cid_int}",
            "cas_number": None,
            "pubchem_cid": cid_int,
        },
        "physical_properties": physical,
        "gscore": {},
        "ghs": pubchem.get("ghs") or {},
        "toxicity": _toxicity(pubchem),
        "occupational_exposure_limits": pubchem.get("occupational_exposure_limits") or [],
        "peroxide_risk": {
            "peroxide_former_class": "unknown",
            "peroxide_former_label": None,
            "peroxide_notes": None,
            "sds_storage_category": None,
        },
        "process_temperature_assessment": _assessment(None, physical),
        "data_gaps": [
            field for field in ("flash_point_c", "autoignition_c", "vapor_pressure_kpa")
            if physical[field] is None
        ],
        "field_origin": _origin_stamps(pubchem),
        "provenance": {
            "pubchem": f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid_int}",
            "pubchem_source": "live",
            "pubchem_fetched_at": fetched_at,
            "pubchem_failed_headings": pubchem.get("failed_headings") or [],
            "pubchem_heading_errors": pubchem.get("heading_errors") or {},
            "persisted": False,
        },
    }
    row = _row(profile)
    display = format_safety_card(profile)
    return tool_success(
        tool, display=display, cid=cid_int, persisted=False,
        include_pubchem=True, safety_profile=profile,
        comparison_rows=[_model_row(row)],
        field_origin=profile["field_origin"],
        provenance=profile["provenance"],
        artifact={
            "kind": "safety_card",
            "format": "text",
            "title": f"Safety card · CID {cid_int}",
        },
        warnings=[
            "Live PubChem values are excluded from any reproducibility claim until persisted as a new snapshot version.",
        ],
    )


def _normalize_safety_candidate(candidate: Any) -> Any:
    """Copy one candidate and expose its supplied identity canonically."""
    if not isinstance(candidate, dict):
        return candidate
    normalized = dict(candidate)
    normalized["solvent_name"] = next((
        str(candidate.get(key) or "").strip()
        for key in ("solvent_name", "solvent", "name")
        if str(candidate.get(key) or "").strip()
    ), "")
    return normalized


_RANK_CANDIDATE_CAP = 40
_RANK_RULES = {
    "chem21": ("min", "CHEM21 worst of Safety/Health/Environment, the published band (recommended, problematic, "
                      "hazardous) first, then the highest score; lower is safer"),
    "chem21_safety": ("min", "CHEM21 Safety score alone; lower is safer"),
    "g_score": ("max", "GSK G score; higher is greener"),
}


def _rank_value(profile: dict[str, Any], rank_by: str) -> Optional[float]:
    if rank_by == "chem21":
        return _number(_chem21_worst(profile))
    if rank_by == "chem21_safety":
        return _number(profile.get("chem21_safety_score"))
    return _number((profile.get("gscore") or {}).get("g_score"))


def compare_solvent_safety_at_conditions(
    candidates: list[dict[str, Any]] | None = None,
    include_pubchem: bool = True,
    limit: int = 6,
    rank_by: Optional[Literal["chem21", "chem21_safety", "g_score"]] = None,
) -> str:
    """Compare process solvents at their own temperatures; rank_by (chem21, chem21_safety, g_score) ranks every candidate, ties shared and missing scores last.

    Without rank_by the candidates keep their given order and at most `limit` are compared. With rank_by, up to 40
    candidates (named, or inherited from the screen just run) are ranked by that criterion: `ranking` lists every one
    with its rank, value, and whether it ties or lacks the score, and `comparison_rows` gives the full safety detail of
    the first `limit`. A missing score never counts in a candidate's favour: it ranks after every scored one. A CHEM21
    ranking reads the snapshot's fields whatever include_pubchem says. A screen's handle that holds only its default
    shortlist is refused for ranking; the refusal names the top_k that screens every qualifying solvent.
    """
    tool = "compare_solvent_safety_at_conditions"
    if rank_by is not None and rank_by not in _RANK_RULES:
        return tool_error(tool, f"rank_by must be one of {sorted(_RANK_RULES)}.", error_code="invalid_rank_by")
    if candidates is not None and not isinstance(candidates, list):
        return tool_error(tool, "Candidates must be a list.", error_code="invalid_candidates")
    if candidates is not None:
        candidates = [_normalize_safety_candidate(item) for item in candidates]
    stored_rows, candidate_source = candidate_evidence(current_tool_session())
    inherited_candidates: list[dict[str, Any]] = []
    seen_inherited: set[tuple[str, Optional[float]]] = set()
    for item in stored_rows:
        name = str(item.get("solvent") or "").strip()
        if not name:
            continue
        temperature = _number(
            item.get("dissolution_temperature_c")
            if item.get("dissolution_temperature_c") is not None
            else item.get("temperature_c")
        )
        key = (thermo.resolve_solvent(name) or _key(name), temperature)
        if key not in seen_inherited:
            inherited_candidates.append({
                "solvent_name": name,
                "operating_temp_c": temperature,
            })
            seen_inherited.add(key)
    candidates, inherited = resolve_candidate_argument(
        candidates, inherited_candidates,
    )
    if not candidates:
        return tool_error(tool, "At least one candidate object is required.", error_code="missing_candidates")
    # Ranking a screen's default shortlist would rank only its most soluble rows, not every solvent that qualified.
    shortlist = (candidate_source or {}).get("shortlist") if inherited and rank_by else None
    if shortlist and max(shortlist["qualifying_total_by_target"].values(), default=0) > shortlist["per_target"]:
        qualifying = max(shortlist["qualifying_total_by_target"].values())
        return tool_error(
            tool,
            f"This handle holds the screen's default shortlist ({shortlist['per_target']} per target), not all "
            f"{qualifying} solvents that qualified.",
            error_code="shortlist_handle",
            qualifying_total_by_target=shortlist["qualifying_total_by_target"],
            shortlist_per_target=shortlist["per_target"],
            remedy=(f"Run the same screen again with top_k={min(qualifying, _RANK_CANDIDATE_CAP)} and rank that "
                    "handle, so every qualifying solvent is ranked."),
        )
    try:
        bounded = max(1, min(int(limit), 10))
    except (TypeError, ValueError):
        return tool_error(tool, "limit must be an integer.", error_code="invalid_limit")
    normalized: list[dict[str, Any]] = []
    seen: set[tuple[str, Optional[float]]] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict) or not str(candidate.get("solvent_name") or "").strip():
            return tool_error(tool, "Every candidate requires solvent_name.", error_code="missing_solvent")
        name = str(candidate["solvent_name"]).strip()
        operating = _number(candidate.get("operating_temp_c"))
        if candidate.get("operating_temp_c") is not None and operating is None:
            return tool_error(tool, f"Invalid temperature for {name}.", error_code="invalid_temperature")
        key = (name.casefold(), operating)
        if key not in seen:
            normalized.append({"solvent_name": name, "operating_temp_c": operating})
            seen.add(key)
        if len(normalized) >= (_RANK_CANDIDATE_CAP if rank_by else bounded):
            break
    # CHEM21 scores come from the snapshot's fields, so a CHEM21 ranking reads them whatever include_pubchem says.
    use_pubchem = bool(include_pubchem) or rank_by in ("chem21", "chem21_safety")
    try:
        profiles = [
            build_safety_profile(item["solvent_name"], item["operating_temp_c"], use_pubchem)
            for item in normalized
        ]
    except SafetySnapshotRefuse as error:
        return _refuse_snapshot(tool, error)
    rows = [_row(profile) for profile in profiles]
    ranking: list[dict[str, Any]] = []
    if rank_by:
        direction = _RANK_RULES[rank_by][0]
        values = [_rank_value(profile, rank_by) for profile in profiles]
        order = sorted(range(len(rows)), key=lambda i: (
            values[i] is None, (values[i] if direction == "min" else -values[i]) if values[i] is not None else 0.0, i))
        scored = [values[i] for i in order if values[i] is not None]
        for i in order:
            value = values[i]
            better = sum(1 for other in scored if (other < value if direction == "min" else other > value)) \
                if value is not None else None
            entry = {
                "rank": None if value is None else better + 1,
                "solvent": rows[i]["solvent"],
                "operating_temp_c": rows[i]["operating_temp_c"],
                "tied": value is not None and scored.count(value) > 1,
                "missing": None if value is not None else ("G score" if rank_by == "g_score" else "CHEM21 score"),
            }
            if rank_by == "g_score":
                entry.update(g_score=rows[i]["g_score"], g_score_is_ml_predicted=rows[i]["g_score_is_ml_predicted"])
            else:
                entry.update({key: profiles[i].get(key) for key in (
                    "chem21_safety_score", "chem21_health_score", "chem21_environment_score", "chem21_default_ranking")})
            ranking.append(entry)
        rows = [rows[i] for i in order][:bounded]
    inherited_scope = candidate_source if inherited else None
    source_families = list(dict.fromkeys(
        source for row in rows for source in _model_source_families(row)
    ))
    risk_order = {"critical": 5, "high": 4, "moderate": 3, "low": 2, "incomplete": 1, "not_assessed": 0}
    highest = max((row["heating_risk_level"] for row in rows), key=lambda value: risk_order.get(value, 0))
    display = format_safety_comparison(rows, _RANK_RULES[rank_by][1] if rank_by else None)
    ranked_fields: dict[str, Any] = {}
    if rank_by:
        ranked_fields = {
            "rank_by": rank_by, "rank_rule": _RANK_RULES[rank_by][1], "ranking": ranking,
            "ranked_total": len(ranking), "ranked_missing": sum(1 for entry in ranking if entry["rank"] is None),
        }
        display = "Ranked by " + _RANK_RULES[rank_by][1] + ": " + "; ".join(
            f"{entry['rank'] or 'unranked'} {entry['solvent']}" + (" (tie)" if entry["tied"] else "")
            + (f" (no {entry['missing']})" if entry["missing"] else "") for entry in ranking) + "\n\n" + display
    return tool_success(
        tool, display=display, comparison_mode="candidate_specific_temperature", **ranked_fields,
        candidate_count=len(rows), candidate_conditions=normalized,
        candidate_scope_stored_count=(
            len(stored_rows) if inherited_scope else None
        ),
        candidate_scope_count_total=(
            inherited_scope.get("candidate_count_total") if inherited_scope else None
        ),
        candidate_scope_truncated=(
            bool(inherited_scope.get("truncated")) if inherited_scope else False
        ),
        comparison_rows=[_model_row(row) for row in rows],
        highest_heating_risk_level=highest,
        highest_heating_risk_solvents=[row["solvent"] for row in rows if row["heating_risk_level"] == highest],
        all_atmospheric_feasible=(
            None if any(row["atmospheric_feasible"] is None for row in rows)
            else all(row["atmospheric_feasible"] for row in rows)
        ),
        all_at_or_above_flash_point=(
            None if any(row["operating_at_or_above_flash_point"] is None for row in rows)
            else all(row["operating_at_or_above_flash_point"] for row in rows)
        ),
        artifact={"kind": "safety_comparison", "format": "text", "title": "Candidate-specific safety comparison"},
        warnings=[
            "Normal-boiling-point feasibility is an atmospheric operability check, not a complete safety assessment.",
            "Missing safety fields remain explicit data gaps and must not be inferred.",
        ],
        provenance={"tool": tool, "source_families": source_families},
        source_records=[row["provenance"] for row in rows],
        safety_profiles=profiles,
    )


