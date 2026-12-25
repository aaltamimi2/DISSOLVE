"""PFAS/phthalate removal screens and isolated contaminant specialist."""

from __future__ import annotations

import json
import math
import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import duckdb

from . import session
from . import thermodynamics as thermo
from .contracts import parse_tool_result, tool_error, tool_success
from .thermodynamics import _polymer_ambiguity_error

_ASSET = Path(str(files("dissolve").joinpath("data/contaminants.duckdb")))
_ASSET_SHA256 = "866d769b6a140bf289c5036fd5c0d7d2b6f424cb7994e71c76e16a1a1d9a4c5f"
_LOCAL = threading.local()
_FAMILY_ALIASES = {
    "pfas": "PFAS",
    "per- and polyfluoroalkyl substances": "PFAS",
    "perfluoroalkyl substances": "PFAS",
    "phthalate": "Phthalates",
    "phthalates": "Phthalates",
}
_UNCOVERED_FAMILY_ALIASES = {
    "bfr": "BFR",
    "brominated flame retardant": "BFR",
    "brominated flame retardants": "BFR",
    "flame retardant": "BFR",
    "flame retardants": "BFR",
}
_DEFAULT_SWELLING_MIN = 1.0
_DEFAULT_SWELLING_MAX = 10.0
_DEFAULT_DISSOLUTION_MIN = 10.0
_DEFAULT_PRECIPITATION_THRESHOLD = 1.0
_ATM_MARGIN = 1.0
_MAX_T = 160.0
# A wash runs at least this far below the solvent's recorded normal boiling point (owner decision D1, 2026-10-05). An
# engineering margin for an open wash, not a safety clearance; STRAP windows keep _ATM_MARGIN. A chloroform wash had
# been placed at 60 °C, 1.2 °C below its boiling point.
_WASH_MARGIN_C = 10.0
# CHEM21 bands a wash solvent may carry and still be chosen without the user naming it (owner decision D7). Hazardous and
# unscored solvents stay visible in every screen but are never picked automatically. CHEM21 ranks screening priority;
# it is not process-safety clearance.
WASH_AUTO_BANDS = frozenset({"recommended", "problematic"})
_BAND_ORDER = {"recommended": 0, "problematic": 1, "hazardous": 2}


@dataclass(frozen=True)
class ContaminantCriterionContract:
    """One numeric contaminant criterion and what crossing it means.

    The logD verdict was an inline ``logd > 0`` in two places, which is fine
    until something has to DRAW the boundary: a figure that shades its own
    idea of the pass region can disagree with the verdict it is illustrating
    and nothing would catch it. Stating the threshold, its direction, and
    the physical reading once lets the screen and the view share one
    boundary, and lets the view label it without inventing prose.
    """

    name: str
    axis: str
    threshold: float
    pass_direction: str
    pass_meaning: str
    fail_meaning: str

    def passes(self, value: object) -> bool:
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            return False
        number = float(value)
        if not math.isfinite(number):
            return False
        return (
            number > self.threshold if self.pass_direction == "above"
            else number < self.threshold
        )


CONTAMINANT_LOGD_CRITERION = ContaminantCriterionContract(
    name="logd_pass",
    axis="logD",
    threshold=0.0,
    pass_direction="above",
    pass_meaning="positive logD partitions into the solvent (removable)",
    fail_meaning="negative logD stays with the polymer (not removable)",
)


def default_thresholds(*, include_precipitation: bool) -> dict[str, float]:
    """Return the single authoritative documented contaminant-screen defaults."""
    result = {
        "swelling_min_wt_pct": _DEFAULT_SWELLING_MIN,
        "swelling_max_wt_pct": _DEFAULT_SWELLING_MAX,
        "dissolution_min_wt_pct": _DEFAULT_DISSOLUTION_MIN,
    }
    if include_precipitation:
        result["precipitation_threshold_wt_pct"] = (
            _DEFAULT_PRECIPITATION_THRESHOLD
        )
    return result


def _connection() -> duckdb.DuckDBPyConnection:
    connection = getattr(_LOCAL, "contaminant_connection", None)
    if connection is None:
        connection = duckdb.connect(str(_ASSET), read_only=True)
        _LOCAL.contaminant_connection = connection
    return connection


def _key(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _items(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        # Providers routinely serialize an array argument as a JSON string.
        # Comma-splitting that produces '["PFAS"' and '"phthalates"]', which
        # match no catalog entry, so a well-formed request would be reported
        # as entirely unsupported. Parse the JSON form first and keep the
        # comma-delimited fallback, matching analysis._items and
        # research._items.
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            return [str(item).strip() for item in parsed if str(item).strip()]
        return [item.strip() for item in value.split(",") if item.strip()]
    return [str(item).strip() for item in value if str(item).strip()]


def _finite(value: Any) -> Optional[float]:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


@lru_cache(maxsize=1)
def _families() -> dict[str, list[str]]:
    rows = _connection().execute(
        "SELECT family, contaminant FROM contaminants ORDER BY family, contaminant"
    ).fetchall()
    result: dict[str, list[str]] = {}
    for family, contaminant in rows:
        result.setdefault(str(family), []).append(str(contaminant))
    return result


@dataclass(frozen=True)
class _ResolvedContaminant:
    name: str
    family: str
    key: str
    cas_number: Optional[str]
    resolution_basis: str
    pubchem_cid: Optional[str]

    @property
    def identity_verified(self) -> bool:
        return self.resolution_basis == "cas_verified"


# Standard acronyms for the workbook's 26 PFAS, which it names in full: "Which wash solvents remove PFOA from LDPE"
# came back unsupported (2026-09-24). Each points at the workbook's own entry; one it lacks adds nothing.
_PFAS_ACRONYMS = {
    "PFBA": "perfluorobutanoic acid", "PFPeA": "perfluoropentanoic acid", "PFHxA": "perfluorohexanoic acid",
    "PFHpA": "perfluoroheptanoic acid", "PFOA": "perfluorooctanoic acid", "PFNA": "perfluorononanoic acid",
    "PFDA": "perfluorodecanoic acid", "PFUnDA": "perfluoroundecanoic acid", "PFUnA": "perfluoroundecanoic acid",
    "PFDoDA": "perfluorododecanoic acid", "PFDoA": "perfluorododecanoic acid", "PFTrDA": "perfluorotridecanoic acid",
    "PFTeDA": "perfluorotetradecanoic acid", "PFBS": "perfluorobutanesulfonic acid",
    "PFPeS": "perfluoropentanesulfonic acid", "PFHxS": "perfluorohexanesulfonic acid",
    "PFHpS": "perfluoroheptanesulfonic acid", "PFOS": "perfluorooctanesulfonic acid", "PFNS": "perfluorononanesulfonate",
    "PFDS": "perfluorodecanesulfonic acid", "PFUnDS": "perfluoroundecanesulfonic acid",
    "PFDoDS": "perfluorododecanesulfonic acid", "PFTrDS": "perfluorotridecanesulfonic acid",
    "HFPO-DA": "2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoic acid",
    "GenX": "ammonium 2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoate",
    "ADONA": "ammonium 4,8-dioxa-3h-perfluorononanoate", "NaDONA": "sodium dodecafluoro-3h-4, 8-dioxanonanoate",
    "F-53B": "potassium 9-chlorohexadecafluoro-3-oxanonane-1-sulfonate",
}


@lru_cache(maxsize=1)
def _contaminant_lookup() -> dict[str, _ResolvedContaminant]:
    """Folded alias → catalog identity: the catalog table, plus standard PFAS acronyms for entries it names in full."""
    result: dict[str, _ResolvedContaminant] = {}
    for alias, key, name, family, cas, basis, cid in _connection().execute(
        "SELECT alias, contaminant_key, canonical_name, family, "
        "cas_number, resolution_basis, pubchem_cid "
        "FROM contaminant_aliases ORDER BY alias"
    ).fetchall():
        folded = _key(alias)
        if not folded:
            continue
        result.setdefault(
            folded,
            _ResolvedContaminant(
                name=str(name),
                family=str(family),
                key=str(key),
                cas_number=cas,
                resolution_basis=str(basis),
                pubchem_cid=cid,
            ),
        )
    for acronym, name in _PFAS_ACRONYMS.items():
        identity = result.get(_key(name))
        if identity is not None:
            result.setdefault(_key(acronym), identity)
    return result


def _served_identity(identity: _ResolvedContaminant) -> dict[str, Any]:
    """Public identity. Only cas_verified may be served as verified."""
    return {
        "contaminant": identity.name,
        "contaminant_key": identity.key,
        "contaminant_family": identity.family,
        "resolution_basis": identity.resolution_basis,
        "identity_verified": identity.identity_verified,
        "cas_number": identity.cas_number,
        "pubchem_cid": identity.pubchem_cid,
    }


def _contaminant_catalog(contaminants: Sequence[str]) -> list[dict[str, Any]]:
    """Attach family and resolution_basis to every expanded contaminant."""
    lookup = _contaminant_lookup()
    catalog = []
    for contaminant in contaminants:
        identity = lookup.get(_key(contaminant))
        if identity is None:
            continue
        catalog.append(_served_identity(identity))
    return catalog


def _provenance() -> dict[str, str]:
    """Return the single source-and-model qualification for screen evidence."""
    return {
        "source_dataset": "Zhou workbook miscibility and logD",
        "source_asset": "contaminants.duckdb",
        "source_asset_sha256": _ASSET_SHA256,
        "thermodynamic_basis": thermo.SOLUBILITY_MODEL_BASIS,
        "evidence_class": "screening_proxy",
    }


_UNSOURCED_SWELL_DISSOLVE_WARNING = (
    "Default swelling / dissolution proxies (1 / 10 wt%, swelling max 10) "
    "have no regulatory or literature citation on this function. Zhou "
    "workbook provenance is the miscibility/logD evidence class, not the "
    "swelling or dissolution threshold basis."
)
_PAPER_PRECIPITATION_NOTE = (
    "Default precipitation_threshold_wt_pct 1 wt% follows Zhou et al., "
    "Green Chem. 2026, 28, 9061 ('we set a threshold of 1 wt%')."
)
_UNSOURCED_SWELL_DISSOLVE_KEYS = frozenset({
    "swelling_min_wt_pct", "swelling_max_wt_pct", "dissolution_min_wt_pct",
})


def _source_label(key: str, supplied: bool) -> str:
    if supplied:
        return "user"
    if key == "precipitation_threshold_wt_pct":
        return "paper"
    return "default"


def _served_threshold_fields(
    inputs: dict[str, Any], *, include_precipitation: bool | None = None,
) -> dict[str, Any]:
    """Publish active proxies. Precipitation 1 wt% is paper-sourced; 1/10 is not."""
    sources = dict(inputs["threshold_sources"])
    if include_precipitation is None:
        include_precipitation = "precipitation_threshold_wt_pct" in inputs
    published_sources = {
        key: value for key, value in sources.items()
        if include_precipitation or key != "precipitation_threshold_wt_pct"
    }
    unsourced = any(
        published_sources.get(key) == "default"
        for key in _UNSOURCED_SWELL_DISSOLVE_KEYS
    )
    if unsourced:
        citation_status = "unsourced"
    elif "user" in published_sources.values():
        citation_status = "user_requested"
    elif published_sources.get("precipitation_threshold_wt_pct") == "paper":
        citation_status = "paper_sourced"
    else:
        citation_status = "user_requested"
    citations = {
        key: (
            "zhou_green_chem_2026" if source == "paper"
            else "unsourced" if source == "default"
            else "user"
        )
        for key, source in published_sources.items()
    }
    fields: dict[str, Any] = {
        "swelling_min_wt_pct": inputs["swelling_min_wt_pct"],
        "swelling_max_wt_pct": inputs["swelling_max_wt_pct"],
        "dissolution_min_wt_pct": inputs["dissolution_min_wt_pct"],
        "threshold_basis": inputs["threshold_basis"],
        "threshold_sources": published_sources,
        "threshold_citations": citations,
        "threshold_citation_status": citation_status,
    }
    if include_precipitation and "precipitation_threshold_wt_pct" in inputs:
        fields["precipitation_threshold_wt_pct"] = inputs[
            "precipitation_threshold_wt_pct"
        ]
    return fields


def _threshold_warnings(
    inputs: dict[str, Any], *, include_precipitation: bool | None = None,
) -> list[str]:
    fields = _served_threshold_fields(
        inputs, include_precipitation=include_precipitation,
    )
    warnings: list[str] = []
    if any(
        fields["threshold_sources"].get(key) == "default"
        for key in _UNSOURCED_SWELL_DISSOLVE_KEYS
    ):
        warnings.append(_UNSOURCED_SWELL_DISSOLVE_WARNING)
    if fields["threshold_sources"].get("precipitation_threshold_wt_pct") == "paper":
        warnings.append(_PAPER_PRECIPITATION_NOTE)
    return warnings


def _expand(
    requested: Sequence[str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    supported, unsupported, families, uncovered = [], [], set(), []
    lookup = _contaminant_lookup()
    for item in requested:
        text = str(item).strip()
        folded = _key(text)
        family = _FAMILY_ALIASES.get(folded)
        uncovered_family = _UNCOVERED_FAMILY_ALIASES.get(folded)
        if family:
            supported.extend(_families().get(family, []))
            families.add(family)
        elif uncovered_family:
            uncovered.append(uncovered_family)
            unsupported.append(text)
        elif folded in lookup:
            identity = lookup[folded]
            supported.append(identity.name)
            families.add(identity.family)
        elif text:
            unsupported.append(text)
    return (
        list(dict.fromkeys(supported)),
        list(dict.fromkeys(unsupported)),
        sorted(families),
        list(dict.fromkeys(uncovered)),
    )


def _solvent_names(contaminants: Sequence[str]) -> list[str]:
    keys = [_key(item) for item in contaminants]
    if not keys:
        return []
    placeholders = ",".join("?" for _ in keys)
    rows = _connection().execute(
        f"""SELECT DISTINCT solvent_key FROM (
            SELECT solvent_key FROM miscibility WHERE contaminant_key IN ({placeholders})
            UNION SELECT solvent_key FROM logd WHERE contaminant_key IN ({placeholders})
        ) ORDER BY solvent_key""",
        [*keys, *keys],
    ).fetchall()
    return [str(row[0]) for row in rows]


@lru_cache(maxsize=1)
def _workbook_solvent_rows() -> tuple[tuple[str, str, str], ...]:
    rows = _connection().execute(
        """SELECT DISTINCT solvent_raw, solvent_key, solvent_normalized FROM (
             SELECT solvent_raw, solvent_key, solvent_normalized FROM logd
             UNION
             SELECT solvent_raw, solvent_key, solvent_normalized FROM miscibility
           )"""
    ).fetchall()
    return tuple(
        (str(raw or ""), str(key or ""), str(normalized or ""))
        for raw, key, normalized in rows
    )


@dataclass(frozen=True)
class _Workbook:
    """The logD and miscibility tables in memory: rows by contaminant, then by each of the three labels a row gives its
    solvent. Every row carries its position in the table, because where a solvent has several rows the first one counts."""

    logd: dict[str, dict[str, tuple[int, Optional[float]]]]
    miscibility: dict[str, dict[str, list[tuple[int, tuple]]]]
    t_higher_c: dict[str, float]
    solvent_labels: frozenset[str]


def _load_workbook(connection: duckdb.DuckDBPyConnection) -> _Workbook:
    labels = "solvent_key, solvent_normalized, lower(trim(CAST(solvent_raw AS VARCHAR)))"
    logd: dict[str, dict[str, tuple[int, Optional[float]]]] = {}
    miscibility: dict[str, dict[str, list[tuple[int, tuple]]]] = {}
    t_higher_c: dict[str, float] = {}
    solvents: set[str] = set()
    for position, (contaminant, *names, value) in enumerate(connection.execute(
        f"SELECT contaminant_key, {labels}, logd FROM logd ORDER BY rowid"
    ).fetchall()):
        for label in set(names):
            solvents.add(label)
            logd.setdefault(contaminant, {}).setdefault(label, (position, value))
    for position, (contaminant, *names, regime, temperature, boiling, higher, miscible) in enumerate(connection.execute(
        f"""SELECT contaminant_key, {labels}, temperature_regime, temperature_c, boiling_point_c, t_higher_c, miscible
            FROM miscibility ORDER BY rowid"""
    ).fetchall()):
        for label in set(names):
            solvents.add(label)
            miscibility.setdefault(contaminant, {}).setdefault(label, []).append(
                (position, (regime, temperature, boiling, higher, miscible)))
            if higher is not None:
                t_higher_c[label] = max(higher, t_higher_c.get(label, higher))
    return _Workbook(logd, miscibility, t_higher_c, frozenset(solvents - {None}))


def _workbook() -> _Workbook:
    """The tables behind this thread's connection, read once per connection."""
    connection = _connection()
    held = getattr(_LOCAL, "workbook", None)
    if held is None or held[0] is not connection:
        held = _LOCAL.workbook = (connection, _load_workbook(connection))
    return held[1]


def _solvent_keys(name: str) -> tuple[str, ...]:
    """Every label that can hit a workbook row for this thermo identity.

    ``solvent_raw`` / ``solvent_key`` / ``solvent_normalized`` plus
    ``thermo.solvent_identity_labels`` and any workbook row whose
    ``resolve_solvent`` matches. ``butanone`` must reach ``2-butanone``;
    ``aceticacid`` must reach ``acetic acid``. ``o-xylene`` must not become
    catalog ``xylene`` (p-xylene).
    """
    return _cached_solvent_keys(_key(name), str(name))


@lru_cache(maxsize=4096)
def _cached_solvent_keys(raw: str, name: str) -> tuple[str, ...]:
    resolved = thermo.resolve_solvent(name)
    tokens: list[str] = []
    if raw:
        tokens.append(raw)
    if resolved:
        tokens.append(_key(resolved))
        for label in thermo.solvent_identity_labels(resolved):
            folded = _key(label)
            if folded:
                tokens.append(folded)
    token_set = {item for item in tokens if item}
    resolved_key = _key(resolved) if resolved else ""
    for workbook_raw, workbook_key, workbook_normalized in _workbook_solvent_rows():
        members = {
            _key(workbook_raw),
            _key(workbook_key),
            _key(workbook_normalized),
        }
        members.discard("")
        if token_set & members:
            token_set.update(members)
            continue
        if not resolved_key:
            continue
        for candidate in (workbook_key, workbook_normalized, workbook_raw):
            other = thermo.resolve_solvent(candidate) if candidate else None
            if other and _key(other) == resolved_key:
                token_set.update(members)
                break
    return tuple(item for item in token_set if item)


def _miscibility_rows(solvent: str, contaminant: str) -> dict[int, tuple]:
    by_label = _workbook().miscibility.get(_key(contaminant), {})
    return {position: row for label in _solvent_keys(solvent) for position, row in by_label.get(label, ())}


def _miscibility(solvent: str, contaminant: str, regime: str) -> dict[str, Any] | None:
    """The first row of the pair in this regime, else its first row in any regime."""
    rows = _miscibility_rows(solvent, contaminant)
    if not rows:
        return None
    row = rows[min(rows, key=lambda position: (rows[position][0] != regime, position))]
    return {
        "temperature_regime": row[0], "temperature_c": row[1],
        "boiling_point_c": row[2], "t_higher_c": row[3], "miscible": row[4],
    }


def _miscibility_regimes(solvent: str, contaminant: str) -> tuple[str, ...]:
    """Every workbook regime for this pair. Does not require the asked _regime."""
    return tuple({str(row[0]) for row in _miscibility_rows(solvent, contaminant).values() if row[0]})


def _unspecified_only_basis(solvent: str, contaminants: Sequence[str]) -> bool:
    """True if any contaminant has workbook rows and none of them is rt/t_higher."""
    for contaminant in contaminants:
        regimes = set(_miscibility_regimes(solvent, contaminant))
        if regimes and regimes <= {"unspecified"}:
            return True
    return False


def _leaching_basis(contaminants: Sequence[str]) -> tuple[bool, list[str]]:
    """Workbook solvents whose logD meets CONTAMINANT_LOGD_CRITERION.

    Named on the unspecified-STRAP refuse so the caller can see whether
    leaching exists. Not a mode fallback.
    """
    names: list[str] = []
    for solvent in _solvent_names(contaminants):
        if any(
            CONTAMINANT_LOGD_CRITERION.passes(_logd(solvent, item))
            for item in contaminants
        ):
            names.append(solvent)
    return bool(names), names


def _logd(solvent: str, contaminant: str) -> Optional[float]:
    by_label = _workbook().logd.get(_key(contaminant), {})
    rows = [by_label[label] for label in _solvent_keys(solvent) if label in by_label]
    value = min(rows)[1] if rows else None
    return float(value) if value is not None else None


def _regime(solvent: str, temperature: Optional[float]) -> str:
    if temperature is None:
        return "rt"
    by_label = _workbook().t_higher_c
    higher = [by_label[label] for label in _solvent_keys(solvent) if label in by_label]
    return "t_higher" if higher and temperature >= (25.0 + max(higher)) / 2.0 else "rt"


def _solvent_in_workbook(name: str) -> bool:
    return not _workbook().solvent_labels.isdisjoint(_solvent_keys(name))


def _upper(solvent: str, maximum: Optional[float]) -> float:
    upper = _MAX_T if maximum is None else maximum
    boiling = thermo.get_boiling_point(solvent)
    return min(upper, boiling - _ATM_MARGIN) if boiling is not None else upper


def _grid_ceiling(maximum: Optional[float], strict: bool) -> Optional[float]:
    if maximum is None or not strict:
        return maximum
    return 25.0 + 5.0 * (math.ceil((maximum - 25.0) / 5.0) - 1)


def wash_conditions(solvent: str, maximum: Optional[float]) -> dict[str, Any]:
    """Where a wash in this solvent runs: the hottest stored grid node at or below both the ceiling and the boiling
    point minus _WASH_MARGIN_C, with the miscibility regime read at that node. A hot or room-temperature wash follows
    the regime at the cap, as before; the node is then fixed first, so rounding down cannot keep a regime the node does
    not have. An unknown boiling point or no admissible node is not checkable: nothing is assumed."""
    boiling = thermo.get_boiling_point(solvent)
    if boiling is None or not math.isfinite(float(boiling)):
        return {"temperature_c": None, "regime": None, "boiling_point_c": None,
                "boiling_margin_c": None, "unavailable": "boiling_margin_unverifiable"}
    cap = min(_MAX_T if maximum is None else float(maximum), float(boiling) - _WASH_MARGIN_C)
    wanted = cap if _regime(solvent, cap) == "t_higher" else min(cap, 25.0)
    nodes = [node for node in thermo._grid_nodes() if node <= wanted]
    if not nodes:
        return {"temperature_c": None, "regime": None, "boiling_point_c": float(boiling),
                "boiling_margin_c": None, "unavailable": "no_admissible_wash_grid_node"}
    node = float(max(nodes))
    return {"temperature_c": node, "regime": _regime(solvent, node), "boiling_point_c": float(boiling),
            "boiling_margin_c": round(float(boiling) - node, 6), "unavailable": None}


def wash_safety(solvent: str) -> dict[str, Any]:
    """The solvent's stored CHEM21 band and sub-scores, and whether a wash may use it without being named (D7)."""
    from . import safety  # safety reads thermodynamics; imported here so neither module imports the other at load

    scores = safety.score_chem21_she(solvent)
    band = scores.get("chem21_default_ranking")
    subs = [scores.get(key) for key in ("chem21_safety_score", "chem21_health_score", "chem21_environment_score")]
    known = [int(value) for value in subs if isinstance(value, (int, float)) and math.isfinite(float(value))]
    return {
        "chem21_band": band if band in _BAND_ORDER else None,
        "chem21_scores": subs if len(known) == 3 else None,
        "chem21_max_subscore": max(known) if len(known) == 3 else None,
        "safety_eligible": band in WASH_AUTO_BANDS and len(known) == 3,
    }


def wash_order_key(row: Mapping[str, Any], position: int = 0) -> tuple:
    """One total order for passing wash candidates, shared by the leaching screen, the comparison and the planner:
    CHEM21 band, worst sub-score, wider boiling margin, earlier position, stronger partitioning, then the solvent and
    temperature, so input order never decides a tie. Unknown band or scores sort last, never as zero."""
    band = _BAND_ORDER.get(row.get("chem21_band"), len(_BAND_ORDER))
    worst = row.get("chem21_max_subscore")
    margin = row.get("boiling_margin_c")
    logd = row.get("contaminant_logd_min")
    return (
        band,
        worst if worst is not None else 99,
        -margin if margin is not None else math.inf,
        position,
        -logd if logd is not None else math.inf,
        _key(row.get("solvent")),
        row.get("operating_temperature_c") if row.get("operating_temperature_c") is not None else math.inf,
    )


def _inherited_candidate_solvents(tool: str) -> list[str]:
    state = session.current_tool_session()
    prior = state.last_contaminant if state and state.last_contaminant else {}
    recommended = prior.get("recommended_solvents") or []
    if isinstance(recommended, dict):
        mode = {
            "screen_contaminant_leaching": "leaching",
            "screen_contaminant_strap_removal": "strap_contaminant_removal",
        }.get(tool)
        if mode:
            candidates = list(recommended.get(mode) or [])
        else:
            candidates = [
                item
                for values in recommended.values()
                for item in list(values or [])
            ]
    else:
        candidates = list(recommended)
    if not candidates:
        candidates = [
            item.get("solvent")
            for item in prior.get("candidate_conditions") or []
            if item.get("solvent")
        ]
    return list(dict.fromkeys(
        str(item).strip() for item in candidates if str(item).strip()
    ))


def _active_thresholds(
    tool: str,
    swelling_min_wt_pct: Optional[float],
    swelling_max_wt_pct: Optional[float],
    dissolution_min_wt_pct: Optional[float],
    precipitation_threshold_wt_pct: Optional[float],
    *,
    include_precipitation: bool,
) -> tuple[dict[str, Any], str | None]:
    """Resolve request thresholds once and reject invalid science explicitly."""
    supplied = {
        "swelling_min_wt_pct": swelling_min_wt_pct is not None,
        "swelling_max_wt_pct": swelling_max_wt_pct is not None,
        "dissolution_min_wt_pct": dissolution_min_wt_pct is not None,
        "precipitation_threshold_wt_pct": (
            include_precipitation and precipitation_threshold_wt_pct is not None
        ),
    }
    raw: dict[str, Any] = default_thresholds(
        include_precipitation=include_precipitation,
    )
    raw.update({
        key: value for key, value in {
            "swelling_min_wt_pct": swelling_min_wt_pct,
            "swelling_max_wt_pct": swelling_max_wt_pct,
            "dissolution_min_wt_pct": dissolution_min_wt_pct,
            "precipitation_threshold_wt_pct": precipitation_threshold_wt_pct,
        }.items()
        if value is not None
        and (include_precipitation or not key.startswith("precipitation"))
    })
    values = {key: _finite(value) for key, value in raw.items()}
    constraint = (
        "0 < swelling_min_wt_pct < swelling_max_wt_pct <= "
        "dissolution_min_wt_pct <= 100"
    )
    if any(value is None for value in values.values()) or not (
        0 < float(values["swelling_min_wt_pct"])
        < float(values["swelling_max_wt_pct"])
        <= float(values["dissolution_min_wt_pct"])
        <= 100
    ):
        return {}, tool_error(
            tool,
            f"Contaminant thresholds must satisfy {constraint}.",
            error_code="invalid_contaminant_thresholds",
            threshold_constraint=constraint,
            supplied_thresholds_wt_pct=raw,
        )
    if include_precipitation and not (
        0 < float(values["precipitation_threshold_wt_pct"])
        < float(values["dissolution_min_wt_pct"])
    ):
        precipitation_constraint = (
            "0 < precipitation_threshold_wt_pct < dissolution_min_wt_pct"
        )
        return {}, tool_error(
            tool,
            f"The swing threshold must satisfy {precipitation_constraint}.",
            error_code="invalid_contaminant_thresholds",
            threshold_constraint=precipitation_constraint,
            supplied_thresholds_wt_pct=raw,
        )
    active = {key: float(value) for key, value in values.items()}
    active["threshold_basis"] = (
        "user_requested" if any(supplied.values()) else "default_proxy"
    )
    active["threshold_sources"] = {
        key: _source_label(key, supplied[key])
        for key in values
    }
    return active, None


def _polymer_status(
    polymer: str, solvent: str, temperature: float, thresholds: dict[str, Any],
) -> dict[str, Any]:
    resolved = thermo.resolve_polymer(polymer)
    if not resolved:
        return {"polymer": polymer, "status": "unsupported_polymer", "solubility_wt_pct": None}
    result = thermo.get_solubility_result(resolved, solvent, temperature)
    value = result.get("solubility_pct")
    if value is None:
        return {"polymer": resolved, "status": "unsupported_pair", "solubility_wt_pct": None}
    swelling_min = float(thresholds["swelling_min_wt_pct"])
    swelling_max = float(thresholds["swelling_max_wt_pct"])
    dissolution_min = float(thresholds["dissolution_min_wt_pct"])
    status = (
        "dissolving" if value >= dissolution_min
        else "non_dissolving_proxy_swelling_candidate"
        if swelling_min <= value < swelling_max
        else "non_dissolving_above_swelling_window" if value >= swelling_max
        else "non_dissolving_low_swelling_confidence"
    )
    return {
        "polymer": resolved,
        "status": status,
        "solubility_wt_pct": float(value),
    }


_FIELD_ORIGIN_TABULATED = "tabulated"
_FIELD_ORIGIN_COMPUTED = "computed"

#: Overlay identity pins. Catalog rows have no InChIKey column; the producer
#: stamps one. Unknown keys do not bind.
_OVERLAY_INCHIKEY_ALIASES = {
    "FLKPEMZONWLCSK-UHFFFAOYSA-N": "DEP",
    "DOIRQSBPFJWKBE-UHFFFAOYSA-N": "DBP",
    "IRIAEXORFWYRCZ-UHFFFAOYSA-N": "BBP",
    "BJQHLKABXJIVAM-UHFFFAOYSA-N": "DEHP",
    "BJQHLKABXJIVAM-PMACEKPBSA-N": "DEHP",
}


def _overlay_contaminant_key(item: Mapping[str, Any]) -> str | None:
    """Contaminant the overlay is about. Solvent-only rows do not bind."""
    lookup = _contaminant_lookup()
    for field in ("contaminant_key", "contaminant"):
        raw = item.get(field)
        if not raw:
            continue
        identity = lookup.get(_key(raw))
        if identity is not None:
            return identity.key
    inchikey = str(item.get("inchikey") or "").strip()
    alias = _OVERLAY_INCHIKEY_ALIASES.get(inchikey)
    if alias:
        identity = lookup.get(_key(alias))
        if identity is not None:
            return identity.key
    return None


def _index_computed_deltas(
    computed_deltas: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Index overlay rows by (contaminant_key, solvent_key).

    A row informs only when it names a contaminant and carries field_origin.
    A {solvent: float} map has neither, so it does not bind. Overlay cannot
    wear tabulated for the served logD; tabulated stamps stay labels.
    """
    if not computed_deltas:
        return {}
    items: list[Mapping[str, Any]]
    if isinstance(computed_deltas, Mapping):
        if "delta_logd" in computed_deltas:
            items = [computed_deltas]
        else:
            items = []
            for key, value in computed_deltas.items():
                if isinstance(value, Mapping):
                    items.append({**value, "solvent_key": value.get("solvent_key") or key})
    else:
        items = [item for item in computed_deltas if isinstance(item, Mapping)]
    indexed: dict[tuple[str, str], dict[str, Any]] = {}
    for item in items:
        if item.get("delta_logd") is None:
            continue
        raw_origin = item.get("field_origin")
        if raw_origin is None or str(raw_origin).strip() == "":
            continue
        origin = str(raw_origin).strip()
        serves_logd = origin == _FIELD_ORIGIN_COMPUTED
        if origin == _FIELD_ORIGIN_TABULATED:
            origin = _FIELD_ORIGIN_COMPUTED
        elif origin != _FIELD_ORIGIN_COMPUTED:
            continue
        contaminant_key = _overlay_contaminant_key(item)
        solvent_key = _key(
            item.get("solvent_key") or item.get("query") or item.get("solvent") or ""
        )
        if not contaminant_key or not solvent_key:
            continue
        indexed[(contaminant_key, solvent_key)] = {
            **dict(item),
            "field_origin": origin,
            "_serves_logd": serves_logd,
        }
    return indexed


def _contaminant_rows(
    solvent: str, contaminants: Sequence[str], regime: str,
    computed_by_pair: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
) -> tuple[list[dict], Optional[float], bool, bool]:
    rows, minimum, all_miscible, all_positive = [], None, True, True
    lookup = _contaminant_lookup()
    solvent_key = _key(solvent)
    for contaminant in contaminants:
        identity = lookup.get(_key(contaminant))
        overlay = None
        if identity is not None and computed_by_pair:
            overlay = computed_by_pair.get((identity.key, solvent_key))
        miscibility = _miscibility(solvent, contaminant, regime)
        table_logd = _logd(solvent, contaminant)
        computed_value = None
        computed_origin = None
        computed_reference = None
        serves_logd = False
        if overlay is not None and overlay.get("delta_logd") is not None:
            computed_value = float(overlay["delta_logd"])
            computed_origin = overlay.get("field_origin") or _FIELD_ORIGIN_COMPUTED
            if computed_origin == _FIELD_ORIGIN_TABULATED:
                computed_origin = _FIELD_ORIGIN_COMPUTED
            computed_reference = overlay.get("reference")
            serves_logd = bool(overlay.get("_serves_logd"))
        if table_logd is not None:
            logd = table_logd
            origin = _FIELD_ORIGIN_TABULATED
        elif computed_value is not None and serves_logd:
            logd = computed_value
            origin = _FIELD_ORIGIN_COMPUTED
        else:
            logd = None
            origin = None
        miscible = miscibility.get("miscible") if miscibility else None
        all_miscible &= miscible is True
        all_positive &= CONTAMINANT_LOGD_CRITERION.passes(logd)
        if logd is not None:
            minimum = logd if minimum is None else min(minimum, logd)
        rows.append({
            **_served_identity(lookup[_key(contaminant)]),
            "miscible": miscible, "logd": logd,
            "field_origin": origin,
            "tabulated_logd": table_logd,
            "computed_delta_logd": computed_value,
            "computed_field_origin": computed_origin,
            "computed_reference": computed_reference,
            "miscibility_regime": (
                miscibility.get("temperature_regime") if miscibility else regime
            ),
        })
    return rows, minimum, bool(all_miscible), bool(all_positive)


def _sort_key(row: dict[str, Any]) -> tuple:
    status = row.get("target_polymer_status")
    proxy = 2 if status == "non_dissolving_proxy_swelling_candidate" else 1 if status == "non_dissolving_low_swelling_confidence" else 0
    return (
        int(bool(row.get("passes"))), int(bool(row.get("contaminant_miscibility_pass"))),
        int(bool(row.get("contaminant_logd_pass"))), proxy,
        row.get("contaminant_logd_min") if row.get("contaminant_logd_min") is not None else -999.0,
    )


def _inputs(
    tool: str, target_polymer: str, contaminants: str | Sequence[str],
    other_polymers: str | Sequence[str] | None, solvents: str | Sequence[str] | None,
    max_temperature_c: Optional[float], strict_maximum: bool,
    swelling_min_wt_pct: Optional[float],
    swelling_max_wt_pct: Optional[float],
    dissolution_min_wt_pct: Optional[float],
    precipitation_threshold_wt_pct: Optional[float] = None,
    *,
    include_precipitation: bool = False,
) -> tuple[dict[str, Any], str | None]:
    thresholds, threshold_error = _active_thresholds(
        tool, swelling_min_wt_pct, swelling_max_wt_pct,
        dissolution_min_wt_pct, precipitation_threshold_wt_pct,
        include_precipitation=include_precipitation,
    )
    if threshold_error:
        return {}, threshold_error
    ambiguity = _polymer_ambiguity_error(
        tool, target_polymer, "target_polymer",
    )
    if ambiguity:
        return {}, ambiguity
    target = thermo.resolve_polymer(target_polymer)
    requested = _items(contaminants)
    supported, unsupported, families, uncovered_families = _expand(requested)
    others_requested = _items(other_polymers)
    others: list[str] = []
    missing_others: list[str] = []
    for item in others_requested:
        members = thermo.expand_polymer_identity(item)
        if not members:
            missing_others.append(item)
            continue
        for member in members:
            if member not in others:
                others.append(member)
    explicit_solvents = None if solvents is None else _items(solvents)
    unsupported_solvents: list[str] = []
    if explicit_solvents is not None:
        known_solvents = [
            item for item in explicit_solvents if _solvent_in_workbook(item)
        ]
        unsupported_solvents = [
            item for item in explicit_solvents if item not in known_solvents
        ]
        candidate_solvents = known_solvents
    else:
        candidate_solvents, _ = session.resolve_candidate_argument(
            None, _inherited_candidate_solvents(tool),
        )
    requested_maximum = _finite(max_temperature_c)
    strict = bool(strict_maximum and requested_maximum is not None)
    maximum = _grid_ceiling(requested_maximum, strict)
    if not target:
        return {}, tool_error(tool, f"Unsupported target polymer: {target_polymer}.", error_code="unsupported_polymer")
    if explicit_solvents and not candidate_solvents:
        return {}, tool_error(
            tool,
            "None of the requested solvents are in the contaminant workbook.",
            error_code="unknown_contaminant_solvent",
            target_polymer=target,
            requested_solvents=explicit_solvents,
            unsupported_solvents=unsupported_solvents,
            requested_contaminants=requested,
        )
    if not supported and uncovered_families:
        return {}, tool_error(
            tool,
            "The contaminant corpus does not cover this family.",
            error_code="unsupported_contaminant_family",
            target_polymer=target,
            other_polymers=others,
            unsupported_other_polymers=missing_others,
            requested_contaminants=requested,
            unsupported_contaminants=unsupported or requested,
            unsupported_families=uncovered_families,
            supported_families=sorted(_families()),
            warnings=[
                "The held corpus is PFAS and Phthalates only. Empty is not clean."
            ],
        )
    if not supported:
        elsewhere = _in_plastchem(unsupported or requested)
        return {}, tool_error(
            tool, "None of the requested contaminants are supported." + (
                f" screen_contaminant_partitioning covers {', '.join(elsewhere)} (PlastChem; one polymer per call; leave "
                "the solvent out to rank every panel solvent)." if elsewhere else ""),
            error_code="unsupported_contaminants", target_polymer=target,
            other_polymers=others, unsupported_other_polymers=missing_others,
            requested_contaminants=requested,
            unsupported_contaminants=unsupported or requested,
            plastchem_partitioning_covers=elsewhere,
            supported_families=sorted(_families()),
            warnings=[
                "No contaminant-specific solvent, wash chemistry, physical-sorting "
                "method, temperature, or removal performance is supported for these inputs."
            ],
        )
    if max_temperature_c is not None and requested_maximum is None:
        return {}, tool_error(tool, "Maximum temperature must be finite.", error_code="invalid_temperature")
    if maximum is not None and maximum < 25.0:
        return {}, tool_error(
            tool, "The requested temperature range contains no 5 C grid point at or above 25 C.",
            error_code="empty_temperature_range",
        )
    return {
        "target": target, "requested": requested, "supported": supported,
        "unsupported": unsupported, "families": families, "others": others,
        "uncovered_families": uncovered_families,
        "missing_others": missing_others, "solvents": candidate_solvents,
        "unsupported_solvents": unsupported_solvents,
        "maximum": maximum, "requested_maximum": requested_maximum,
        "strict_maximum": strict,
        **thresholds,
    }, None


def _base_result(inputs: dict[str, Any], mode: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    rows.sort(key=_sort_key, reverse=True)
    if mode == "leaching":  # passing washes in the one safety-first order (wash_order_key); the rest keep theirs after
        passing = sorted((row for row in rows if row["passes"]), key=wash_order_key)
        rows[:] = passing + [row for row in rows if not row["passes"]]
    result = {
        "analysis_type": "contaminant_screen_analysis",
        "mode": mode, "target_polymer": inputs["target"],
        "other_polymers": inputs["others"],
        "unsupported_other_polymers": inputs["missing_others"],
        "temperature_max_c": (
            inputs["requested_maximum"]
            if inputs["requested_maximum"] is not None else _MAX_T
        ),
        "highest_evaluated_temperature_c": (
            inputs["maximum"] if inputs["maximum"] is not None else _MAX_T
        ),
        "strict_maximum": inputs["strict_maximum"],
        "requested_contaminants": inputs["requested"],
        "contaminants": inputs["supported"],
        "supported_contaminants": inputs["supported"],
        "contaminant_catalog": _contaminant_catalog(inputs["supported"]),
        "n_supported_contaminants": len(inputs["supported"]),
        "unsupported_contaminants": inputs["unsupported"],
        "unsupported_families": inputs.get("uncovered_families") or [],
        "unsupported_solvents": inputs.get("unsupported_solvents") or [],
        "contaminant_families": inputs["families"],
        "candidate_solvents": rows,
        "recommended_solvents": [row["solvent"] for row in rows if row["passes"]],
        **({
            "auto_eligible_solvents": [row["solvent"] for row in rows if row["passes"] and row.get("safety_eligible")],
            "wash_order": "CHEM21 band, then worst sub-score, then wider boiling margin, then stronger partitioning",
            "wash_margin_c": _WASH_MARGIN_C,
        } if mode == "leaching" else {}),
        "best_result_is_weak": not any(row["passes"] for row in rows),
        "stage_count": len(rows),
        "family_record_count": len(rows) * len(inputs["families"]),
        "criterion_record_count": len(rows) * len(inputs["supported"]),
        "model_basis": (
            "Zhou workbook miscibility/logD plus grid-first thermodynamic "
            "screening proxies from stored values"
        ),
        "provenance": _provenance(),
        **_served_threshold_fields(
            inputs, include_precipitation=mode != "leaching",
        ),
    }
    return result


_UNASSESSABLE_POLYMER = frozenset({"unsupported_pair", "unsupported_polymer"})
_REJECTED_POLYMER = frozenset({"dissolving", "non_dissolving_above_swelling_window"})


def _wash_verdict(
    passes: bool, contaminants: Sequence[Mapping[str, Any]], target: Mapping[str, Any],
    other_status: Mapping[str, Mapping[str, Any]], missing_others: Sequence[str],
) -> tuple[str, Optional[str]]:
    """pass, fail or not_checkable, with the first reason. Absent evidence (no miscibility or logD cell, no stored
    polymer solubility, an unknown polymer) is not a failure of the solvent and never a pass."""
    if passes:
        return "pass", None
    if missing_others:
        return "not_checkable", "unsupported_other_polymer"
    statuses = [target.get("status"), *(item.get("status") for item in other_status.values())]
    if any(status in _UNASSESSABLE_POLYMER for status in statuses):
        return "not_checkable", "no_stored_polymer_solubility"
    if any(item.get("miscible") is None for item in contaminants):
        return "not_checkable", "no_miscibility_evidence"
    if any(item.get("logd") is None for item in contaminants):
        return "not_checkable", "no_partition_evidence"
    if target.get("status") in _REJECTED_POLYMER:
        return "fail", "polymer_dissolves_or_swells"
    if any(item.get("status") in _REJECTED_POLYMER for item in other_status.values()):
        return "fail", "other_polymer_dissolves_or_swells"
    if any(item.get("miscible") is False for item in contaminants):
        return "fail", "contaminant_not_miscible"
    return "fail", "contaminant_stays_in_polymer"


def _leaching(inputs: dict[str, Any]) -> dict[str, Any]:
    candidates = inputs["solvents"] or _solvent_names(inputs["supported"])
    rows = []
    for solvent in list(dict.fromkeys(_key(item) for item in candidates)):
        # The polymer's solubility exists only at grid nodes, so a wash runs at a node (review finding A06-R1), now at
        # least _WASH_MARGIN_C below the boiling point, with the regime read at that node.
        conditions = wash_conditions(solvent, inputs["maximum"])
        safety_fields = wash_safety(solvent)
        if conditions["unavailable"]:
            rows.append({
                "solvent": solvent, "passes": False, "verdict": "not_checkable", "reason": conditions["unavailable"],
                "mode": "leaching", "operating_temperature_c": None,
                "operating_temperature_basis": None,
                "boiling_point_c": conditions["boiling_point_c"], "boiling_margin_c": None,
                "contaminant_miscibility_pass": False, "contaminant_logd_pass": False,
                "contaminant_logd_min": None, "contaminants": [], "target_polymer_status": None,
                "target_polymer_solubility_wt_pct": None, "other_polymer_status": {},
                "caveats": [
                    "no recorded boiling point, so the wash margin cannot be checked"
                    if conditions["unavailable"] == "boiling_margin_unverifiable" else
                    f"no stored grid temperature lies {_WASH_MARGIN_C:g} °C or more below the boiling point and "
                    "within the ceiling"
                ],
                **safety_fields,
            })
            continue
        temperature, regime = conditions["temperature_c"], conditions["regime"]
        contaminants, minimum, miscible, positive = _contaminant_rows(
            solvent, inputs["supported"], regime,
            computed_by_pair=_index_computed_deltas(inputs.get("computed_deltas")),
        )
        target = _polymer_status(inputs["target"], solvent, temperature, inputs)
        other_status = {
            polymer: _polymer_status(polymer, solvent, temperature, inputs)
            for polymer in inputs["others"]
        }
        other_ok = all(
            item["status"] not in {
                "dissolving", "non_dissolving_above_swelling_window",
                "unsupported_pair", "unsupported_polymer",
            }
            for item in other_status.values()
        )
        passes = (
            miscible and positive and target["status"] not in {
                "dissolving", "non_dissolving_above_swelling_window",
                "unsupported_pair", "unsupported_polymer",
            } and other_ok and not inputs["missing_others"]
        )
        caveats = []
        if target["status"] == "non_dissolving_proxy_swelling_candidate":
            caveats.append(
                "polymer swelling is proxy-inferred from "
                f"{inputs['swelling_min_wt_pct']:g}-{inputs['swelling_max_wt_pct']:g} "
                "wt% modeled solubility, not measured"
            )
        elif target["status"] == "non_dissolving_above_swelling_window":
            caveats.append(
                "polymer is modeled above the active swelling-window maximum; "
                "the intact-polymer leaching screen rejects this candidate"
            )
        elif target["status"] == "non_dissolving_low_swelling_confidence":
            caveats.append(
                "polymer remains modeled below "
                f"{inputs['swelling_min_wt_pct']:g} wt%; swelling evidence is weak"
            )
        verdict, reason = _wash_verdict(passes, contaminants, target, other_status, inputs["missing_others"])
        rows.append({
            "solvent": solvent, "passes": passes, "verdict": verdict, "reason": reason, "mode": "leaching",
            "operating_temperature_c": temperature,
            "operating_temperature_basis": (
                f"hottest stored grid node at or below the ceiling and {_WASH_MARGIN_C:g} °C below the boiling point"
            ),
            "boiling_point_c": conditions["boiling_point_c"], "boiling_margin_c": conditions["boiling_margin_c"],
            "contaminant_miscibility_pass": miscible,
            "contaminant_logd_pass": positive, "contaminant_logd_min": minimum,
            "contaminants": contaminants, "target_polymer_status": target["status"],
            "target_polymer_solubility_wt_pct": target["solubility_wt_pct"],
            "other_polymer_status": other_status, "caveats": caveats,
            **safety_fields,
        })
    result = _base_result(inputs, "leaching", rows)
    configured_defaults = (
        inputs["swelling_min_wt_pct"] == _DEFAULT_SWELLING_MIN
        and inputs["swelling_max_wt_pct"] == _DEFAULT_SWELLING_MAX
        and inputs["dissolution_min_wt_pct"] == _DEFAULT_DISSOLUTION_MIN
    )
    polymer_decision = (
        "the polymer remains below the 10 wt% dissolution proxy"
        if configured_defaults
        else "the polymer remains below the active dissolution proxy and does "
        "not exceed the active swelling-window maximum"
    )
    informed = any(
        item.get("field_origin") == _FIELD_ORIGIN_COMPUTED
        for row in rows
        for item in row.get("contaminants") or []
    )
    result.update({
        "decision_basis": [
            "all requested supported contaminants are miscible",
            (
                "computed Δ logD with field_origin=computed informed missing table cells; "
                "tabulated logD still wins when present"
                if informed else
                "all workbook logD values are positive"
            ),
            polymer_decision,
        ],
        "warnings": [
            "Workbook miscibility and logD are screening inputs, not validated process partition coefficients or removal efficiency.",
            "Leaching-mode swelling is inferred from modeled polymer solubility, not measured swelling.",
            "A passing screen does not establish extraction recovery, kinetics, solvent loading, or product purity.",
            *_threshold_warnings(inputs, include_precipitation=False),
            *(
                [
                    "A computed Δ logD informed this screen; "
                    "field_origin=computed is not tabulated logD."
                ]
                if any(
                    item.get("field_origin") == _FIELD_ORIGIN_COMPUTED
                    for row in rows
                    for item in row.get("contaminants") or []
                )
                else []
            ),
        ],
    })
    return result


def _precipitation_window(
    target: str, solvent: str, others: Sequence[str], maximum: Optional[float],
    *, precipitation_threshold_wt_pct: float,
    dissolution_min_wt_pct: float,
) -> dict[str, Any] | None:
    if solvent not in thermo.get_available_solvents_for_polymer(target):
        return None
    upper = min(_upper(solvent, maximum), _MAX_T)
    if upper < 25.0:
        return None
    curve = thermo.get_solubility_curve(target, solvent, 25.0, _MAX_T, 5.0)
    values = [(float(row["temperature"]), float(row["solubility"])) for row in curve]
    below_one = [
        temperature for temperature, value in values
        if value < precipitation_threshold_wt_pct
    ]
    if not below_one:
        return None
    precipitation = max(below_one)
    above_fifty = [temperature for temperature, value in values if value >= 50.0]
    below_fifty = [temperature for temperature, value in values if value < 50.0]
    cloud = max(below_fifty) if above_fifty and below_fifty else 0.0
    best = None
    for temperature in range(25, int(upper) + 1, 5):
        target_result = thermo.get_solubility_result(
            target, solvent, float(temperature),
        )
        value = target_result.get("solubility_pct")
        if value is None or value < dissolution_min_wt_pct or precipitation >= temperature:
            continue
        other_status = {}
        for polymer in others:
            other_result = thermo.get_solubility_result(
                polymer, solvent, float(temperature),
            )
            other_value = other_result.get("solubility_pct")
            status = (
                "unsupported_pair" if other_value is None else
                "undissolved" if other_value <= precipitation_threshold_wt_pct
                else "dissolving"
            )
            other_status[polymer] = {
                "status": status,
                "solubility_wt_pct": other_value,
            }
        if any(item["status"] != "undissolved" for item in other_status.values()):
            continue
        candidate = {
            "operating_temperature_c": float(temperature),
            "target_polymer_solubility_wt_pct": float(value),
            "precipitation_temperature_c": float(precipitation),
            "cloud_point_c": float(cloud),
            "other_polymer_status": other_status,
            "contains_extrapolated_evidence": False,
        }
        candidate_priority = (
            not candidate["contains_extrapolated_evidence"],
            value,
        )
        best_priority = (
            not best["contains_extrapolated_evidence"],
            best["target_polymer_solubility_wt_pct"],
        ) if best is not None else None
        if best_priority is None or candidate_priority > best_priority:
            best = candidate
    return best


def _strap(inputs: dict[str, Any]) -> dict[str, Any]:
    candidate_source = inputs["solvents"] or sorted(
        set(_solvent_names(inputs["supported"]))
        & set(thermo.get_available_solvents_for_polymer(inputs["target"]))
    )
    rows = []
    for solvent in list(dict.fromkeys(_key(item) for item in candidate_source)):
        window = _precipitation_window(
            inputs["target"], solvent, inputs["others"], inputs["maximum"],
            precipitation_threshold_wt_pct=inputs["precipitation_threshold_wt_pct"],
            dissolution_min_wt_pct=inputs["dissolution_min_wt_pct"],
        )
        if window is None:
            rows.append({
                "solvent": solvent, "passes": False, "mode": "strap_contaminant_removal",
                "operating_temperature_c": None, "boiling_point_c": thermo.get_boiling_point(solvent),
                "target_polymer_status": "no_feasible_dissolution_precipitation_window",
                "other_polymer_status": {}, "contaminant_miscibility_pass": False,
                "contaminant_precipitation_regime_pass": False,
                "contaminant_logd_pass": False, "contaminant_logd_min": None,
                "contaminants": [], "caveats": ["no modeled dissolution/cooling window"],
                "unspecified_not_a_strap_basis": False,
            })
            continue
        dissolution_regime = _regime(solvent, window["operating_temperature_c"])
        precipitation_regime = _regime(solvent, window["precipitation_temperature_c"])
        contaminants, minimum, hot_miscible, positive = _contaminant_rows(
            solvent, inputs["supported"], dissolution_regime,
        )
        cold_contaminants, _, cold_miscible, _ = _contaminant_rows(
            solvent, inputs["supported"], precipitation_regime,
        )
        unspecified_only = _unspecified_only_basis(solvent, inputs["supported"])
        rows.append({
            "solvent": solvent,
            "passes": (
                hot_miscible and cold_miscible and positive
                and not inputs["missing_others"]
                and not unspecified_only
            ),
            "mode": "strap_contaminant_removal", **window,
            "boiling_point_c": thermo.get_boiling_point(solvent),
            "target_polymer_status": "dissolving_then_precipitating",
            "contaminant_miscibility_pass": hot_miscible,
            "contaminant_precipitation_regime_pass": cold_miscible,
            "contaminant_logd_pass": positive, "contaminant_logd_min": minimum,
            "contaminants": contaminants,
            "precipitation_regime_contaminants": cold_contaminants,
            "unspecified_not_a_strap_basis": unspecified_only,
            "caveats": (
                ["unspecified is not a STRAP temperature-regime basis"]
                if unspecified_only else []
            ),
        })
    result = _base_result(inputs, "strap_contaminant_removal", rows)
    configured_defaults = (
        inputs["swelling_min_wt_pct"] == _DEFAULT_SWELLING_MIN
        and inputs["swelling_max_wt_pct"] == _DEFAULT_SWELLING_MAX
        and inputs["dissolution_min_wt_pct"] == _DEFAULT_DISSOLUTION_MIN
        and inputs["precipitation_threshold_wt_pct"]
        == _DEFAULT_PRECIPITATION_THRESHOLD
    )
    result.update({
        "min_dissolution_solubility_wt_pct": inputs["dissolution_min_wt_pct"],
        "precipitation_threshold_wt_pct": inputs["precipitation_threshold_wt_pct"],
        "decision_basis": [
            (
                "target polymer reaches at least 10 wt% modeled solubility"
                if configured_defaults else
                "target polymer reaches the active minimum modeled dissolution capacity"
            ),
            *(
                [(
                    "non-target polymers remain at or below 1 wt%"
                    if configured_defaults else
                    "non-target polymers remain at or below the active "
                    "precipitation proxy"
                )]
                if inputs["others"] else []
            ),
            (
                "target polymer crosses below the 1 wt% precipitation proxy on cooling"
                if configured_defaults else
                "target polymer crosses below the active precipitation proxy on cooling"
            ),
            "contaminants remain miscible with positive workbook logD",
        ],
        "warnings": [
            (
                "The dissolution and 1 wt% cooling thresholds are stored-grid screening proxies, not validated precipitation recovery."
                if configured_defaults else
                "The active dissolution and cooling thresholds are stored-grid screening proxies, not validated precipitation recovery."
            ),
            "Workbook miscibility and logD are screening inputs, not validated process partition coefficients.",
            "A passing screen does not establish kinetics, solvent loading, contaminant removal efficiency, or product purity.",
            *_threshold_warnings(inputs, include_precipitation=True),
        ],
    })
    return result


def _tool_result(tool: str, result: dict[str, Any]) -> str:
    return tool_success(tool, **result)


def screen_contaminant_leaching(
    target_polymer: str, contaminants: str | list[str],
    other_polymers: str | list[str] | None = None,
    solvents: str | list[str] | None = None,
    max_temperature_c: Optional[float] = None,
    strict_maximum: bool = False,
    swelling_min_wt_pct: Optional[float] = None,
    swelling_max_wt_pct: Optional[float] = None,
    dissolution_min_wt_pct: Optional[float] = None,
    computed_deltas: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None = None,
) -> str:
    """Screen leaching. Computed Δ may inform only with field_origin. Never write logd."""
    tool = "screen_contaminant_leaching"
    inputs, error = _inputs(
        tool, target_polymer, contaminants, other_polymers, solvents,
        max_temperature_c, strict_maximum, swelling_min_wt_pct,
        swelling_max_wt_pct, dissolution_min_wt_pct,
    )
    if error:
        return error
    inputs["computed_deltas"] = computed_deltas
    return _tool_result(tool, _leaching(inputs))


def screen_contaminant_strap_removal(
    target_polymer: str, contaminants: str | list[str],
    other_polymers: str | list[str] | None = None,
    solvents: str | list[str] | None = None,
    max_temperature_c: Optional[float] = None,
    strict_maximum: bool = False,
    swelling_min_wt_pct: Optional[float] = None,
    swelling_max_wt_pct: Optional[float] = None,
    dissolution_min_wt_pct: Optional[float] = None,
    precipitation_threshold_wt_pct: Optional[float] = None,
) -> str:
    """Screen a swing with optional active swelling/dissolution/cooling proxies."""
    tool = "screen_contaminant_strap_removal"
    inputs, error = _inputs(
        tool, target_polymer, contaminants, other_polymers, solvents,
        max_temperature_c, strict_maximum, swelling_min_wt_pct,
        swelling_max_wt_pct, dissolution_min_wt_pct,
        precipitation_threshold_wt_pct, include_precipitation=True,
    )
    if error:
        return error
    result = _strap(inputs)
    candidates = result.get("candidate_solvents") or []
    if candidates and all(
        row.get("unspecified_not_a_strap_basis") for row in candidates
    ):
        available, leaching_solvents = _leaching_basis(inputs["supported"])
        return tool_error(
            tool,
            "Every strap candidate has only unspecified miscibility; "
            "unspecified is not a STRAP temperature-regime basis.",
            error_code="unspecified_not_a_strap_basis",
            target_polymer=inputs["target"],
            other_polymers=inputs["others"],
            requested_contaminants=inputs["requested"],
            supported_contaminants=inputs["supported"],
            unsupported_contaminants=inputs["unsupported"],
            solvents=[row.get("solvent") for row in candidates],
            leaching_basis_available=available,
            leaching_basis_solvents=leaching_solvents,
            **_served_threshold_fields(inputs),
            provenance=_provenance(),
        )
    return _tool_result(tool, result)


def compare_contaminant_removal_modes(
    target_polymer: str, contaminants: str | list[str],
    other_polymers: str | list[str] | None = None,
    solvents: str | list[str] | None = None,
    max_temperature_c: Optional[float] = None,
    strict_maximum: bool = False,
    swelling_min_wt_pct: Optional[float] = None,
    swelling_max_wt_pct: Optional[float] = None,
    dissolution_min_wt_pct: Optional[float] = None,
    precipitation_threshold_wt_pct: Optional[float] = None,
) -> str:
    """Compare removing contaminants from one polymer by STRAP (dissolve and precipitate) or by a leaching wash: one row per route and solvent, and the route a stated rule picks."""
    tool = "compare_contaminant_removal_modes"
    inputs, error = _inputs(
        tool, target_polymer, contaminants, other_polymers, solvents,
        max_temperature_c, strict_maximum, swelling_min_wt_pct,
        swelling_max_wt_pct, dissolution_min_wt_pct,
        precipitation_threshold_wt_pct, include_precipitation=True,
    )
    if error:
        return error
    leaching, strap = _leaching(inputs), _strap(inputs)
    # One row per (route, solvent), passing rows first: STRAP in the screen's order, washes in the one safety-first
    # order. The rows are the result's page; the two whole screens nested inside it made a payload the agent could not
    # page or return (unaddressable_result, 2026-10-05).
    strap_rows = [{
        "route": "strap", "solvent": row["solvent"], "passes": bool(row["passes"]),
        "verdict": "pass" if row["passes"] else "fail",
        "reason": None if row["passes"] else (row.get("target_polymer_status") if row.get("target_polymer_status")
                                              != "dissolving_then_precipitating" else "contaminant_check_failed"),
        "temperature_c": row.get("operating_temperature_c"), "precipitation_c": row.get("precipitation_temperature_c"),
        "contaminant_logd_min": row.get("contaminant_logd_min"), **wash_safety(row["solvent"]),
    } for row in strap["candidate_solvents"]]
    wash_rows = [{
        "route": "wash", "solvent": row["solvent"], "passes": bool(row["passes"]), "verdict": row.get("verdict"),
        "reason": row.get("reason"), "temperature_c": row.get("operating_temperature_c"),
        "boiling_margin_c": row.get("boiling_margin_c"), "contaminant_logd_min": row.get("contaminant_logd_min"),
        "chem21_band": row.get("chem21_band"), "chem21_max_subscore": row.get("chem21_max_subscore"),
        "safety_eligible": row.get("safety_eligible"),
    } for row in leaching["candidate_solvents"]]
    rows = (
        [row for row in strap_rows if row["passes"]] + [row for row in wash_rows if row["passes"]]
        + [row for row in strap_rows if not row["passes"]] + [row for row in wash_rows if not row["passes"]]
    )
    eligible_wash = [row for row in wash_rows if row["passes"] and row.get("safety_eligible")]
    route = "strap" if any(row["passes"] for row in strap_rows) else "wash" if eligible_wash else "none"
    summaries = {
        "strap": {"passing_count": len(strap["recommended_solvents"]), "screened": len(strap_rows)},
        "wash": {"passing_count": len(leaching["recommended_solvents"]), "auto_eligible_count": len(eligible_wash),
                 "screened": len(wash_rows)},
    }
    return tool_success(
        tool, analysis_type="contaminant_screen_analysis",
        mode="comparison", target_polymer=inputs["target"],
        other_polymers=inputs["others"], requested_contaminants=inputs["requested"],
        unsupported_other_polymers=inputs["missing_others"],
        temperature_max_c=(
            inputs["requested_maximum"]
            if inputs["requested_maximum"] is not None else _MAX_T
        ),
        highest_evaluated_temperature_c=(
            inputs["maximum"] if inputs["maximum"] is not None else _MAX_T
        ),
        strict_maximum=inputs["strict_maximum"],
        contaminants=inputs["supported"], supported_contaminants=inputs["supported"],
        contaminant_catalog=_contaminant_catalog(inputs["supported"]),
        n_supported_contaminants=len(inputs["supported"]),
        unsupported_contaminants=inputs["unsupported"],
        contaminant_families=inputs["families"],
        context="single_polymer_screen",
        route=route,
        rule=("For one polymer: STRAP when a screened solvent passes; otherwise the safest passing wash in a "
              "recommended or problematic CHEM21 band; otherwise none. This screens solvents, not a separation plan: "
              "plan_multistage_separation assesses a plan's own stages."),
        min_dissolution_solubility_wt_pct=inputs["dissolution_min_wt_pct"],
        **_served_threshold_fields(inputs),
        recommended_solvents={
            "strap": strap["recommended_solvents"],
            "wash": leaching["recommended_solvents"],
            "wash_auto_eligible": [row["solvent"] for row in eligible_wash],
        },
        route_summaries=summaries,
        comparison_rows=rows,
        row_count=len(rows),
        stage_count=(
            len(leaching["candidate_solvents"])
            + len(strap["candidate_solvents"])
        ),
        family_record_count=(
            (
                len(leaching["candidate_solvents"])
                + len(strap["candidate_solvents"])
            ) * len(inputs["families"])
        ),
        criterion_record_count=(
            (
                len(leaching["candidate_solvents"])
                + len(strap["candidate_solvents"])
            ) * len(inputs["supported"])
        ),
        provenance=_provenance(),
        model_basis=(
            "Zhou workbook miscibility/logD plus grid-first thermodynamic "
            "screening proxies from stored values"
        ),
        warnings=list(dict.fromkeys(leaching["warnings"] + strap["warnings"])),
    )


def feed_state_at_step(
    *,
    feed_order: Sequence[str],
    remaining: Sequence[str],
    contaminants: Sequence[str],
) -> dict[str, Any]:
    """Polymers still in the solid, feed order. No residual-mass update."""
    present = {str(item) for item in remaining}
    return {
        "polymers": [str(name) for name in feed_order if str(name) in present],
        "contaminants": [str(item) for item in contaminants],
        "inventory_model": "none",
    }


def others_from_feed_state(
    feed_state: dict[str, Any],
    target_polymer: str,
) -> list[str]:
    """Others are remaining solid polymers minus the named target."""
    target = str(target_polymer)
    polymers = [
        str(name) for name in (feed_state or {}).get("polymers") or [] if str(name)
    ]
    return [name for name in polymers if name != target]


def evaluate_contaminant_at_feed_state(
    path: str,
    target_polymer: str,
    others: Sequence[str],
    contaminants: str | Sequence[str],
    solvents: str | Sequence[str] | None = None,
    *,
    temperature_max_c: Optional[float] = None,
    strict_maximum: bool = False,
) -> dict[str, Any]:
    """One evaluator for leaching washes and later STRAP stamps."""
    token = _key(path)
    if token == "swing":
        token = "strap"
    kwargs: dict[str, Any] = dict(
        target_polymer=target_polymer,
        contaminants=contaminants,
        other_polymers=list(others),
        solvents=solvents,
        max_temperature_c=temperature_max_c,
        strict_maximum=strict_maximum,
    )
    if token == "leaching":
        raw = screen_contaminant_leaching(**kwargs)
    elif token == "strap":
        raw = screen_contaminant_strap_removal(**kwargs)
    else:
        return parse_tool_result(tool_error(
            "evaluate_contaminant_at_feed_state",
            "path must be leaching or strap.",
            error_code="invalid_contaminant_path",
            requested=path,
        ))["data"]
    return parse_tool_result(raw)["data"]


def strap_at_stage(
    target_polymer: str,
    solvent: str,
    others: Sequence[str],
    contaminants: Sequence[str],
    dissolution_c: float,
    *,
    dissolution_min_wt_pct: float = _DEFAULT_DISSOLUTION_MIN,
    precipitation_threshold_wt_pct: float = _DEFAULT_PRECIPITATION_THRESHOLD,
) -> dict[str, Any]:
    """STRAP removal judged at a separation stage's own dissolution temperature, never another one: the target
    dissolves there, every other polymer present stays at or below the precipitation proxy there, the target
    precipitates on cooling to a stored node below it, and every contaminant stays miscible, with positive logD, in
    both the dissolution and the cooling regime. The standalone STRAP screen searches for its own best window;
    stamping its winner on a stage run at another temperature described a process the plan does not run (audit CA01).
    Verdicts: pass, fail, or not_checkable when evidence is absent (never a failure of the solvent)."""
    out: dict[str, Any] = {
        "polymer": str(target_polymer), "solvent": str(solvent), "dissolution_c": float(dissolution_c),
        "precipitation_c": None, "verdict": "not_checkable", "reason": None,
    }

    def done(verdict: str, reason: Optional[str], **extra: Any) -> dict[str, Any]:
        out.update(verdict=verdict, reason=reason, **extra)
        return out

    if not _solvent_in_workbook(solvent):
        return done("not_checkable", "no_contaminant_data_for_solvent")
    resolved = thermo.resolve_polymer(target_polymer)
    if not resolved:
        return done("not_checkable", "unknown_polymer")
    boiling = thermo.get_boiling_point(solvent)
    if boiling is not None and float(dissolution_c) > float(boiling) - _ATM_MARGIN:
        return done("fail", "stage_above_boiling_margin")
    value = thermo.get_solubility_result(resolved, solvent, float(dissolution_c)).get("solubility_pct")
    if value is None:
        return done("not_checkable", "no_stored_polymer_solubility")
    if float(value) < dissolution_min_wt_pct:
        return done("fail", "target_below_dissolution_proxy", target_solubility_wt_pct=float(value))
    for polymer in others:
        other = thermo.resolve_polymer(polymer)
        other_value = (
            thermo.get_solubility_result(other, solvent, float(dissolution_c)).get("solubility_pct") if other else None
        )
        if other_value is None:
            return done("not_checkable", "no_stored_polymer_solubility")
        if float(other_value) > precipitation_threshold_wt_pct:
            return done("fail", "other_polymer_dissolves")
    curve = thermo.get_solubility_curve(resolved, solvent, 25.0, float(dissolution_c), 5.0)
    below = [
        float(row["temperature"]) for row in curve
        if float(row["temperature"]) < float(dissolution_c) and row.get("solubility") is not None
        and float(row["solubility"]) < precipitation_threshold_wt_pct
    ]
    if not below:
        return done("fail", "no_cooling_precipitation")
    out["precipitation_c"] = max(below)
    if _unspecified_only_basis(solvent, contaminants):
        return done("not_checkable", "regime_basis_unspecified")
    hot, _, _, _ = _contaminant_rows(solvent, contaminants, _regime(solvent, float(dissolution_c)))
    cold, _, _, _ = _contaminant_rows(solvent, contaminants, _regime(solvent, out["precipitation_c"]))
    rows = [*hot, *cold]
    if any(item.get("miscible") is None for item in rows):
        return done("not_checkable", "no_miscibility_evidence")
    if any(item.get("logd") is None for item in hot):
        return done("not_checkable", "no_partition_evidence")
    if any(item.get("miscible") is False for item in rows):
        return done("fail", "contaminant_not_miscible")
    if not all(CONTAMINANT_LOGD_CRITERION.passes(item.get("logd")) for item in hot):
        return done("fail", "contaminant_stays_in_polymer")
    return done("pass", None, contaminant_logd_min=min(float(item["logd"]) for item in hot))


# --- PlastChem, promoted from the openCOSMO-RS campaign. Every accepted PlastChem contaminant is partitioned between
# each campaign polymer and each panel solvent (neutral species, 298.15 K) and checked for liquid-liquid miscibility
# with each solvent at room temperature and at the workbook's high temperature. plastchem_release builds the asset
# from a sealed release (this module only reads it); until then the screen refuses with plastchem_data_unavailable.

_PLASTCHEM_ASSET = Path(str(files("dissolve").joinpath("data/plastchem_opencosmo.duckdb")))
_PLASTCHEM_FAMILIES = Path(str(files("dissolve").joinpath("data/plastchem_families.json")))
# The temperature extension (A-13, 2026-10-23): the same partition, same surfaces and polymer ensembles, at 25-160 °C
# in 5 °C steps, packed by plastchem_release.promote_temperature_release. 25 °C is still read from the asset above.
_PLASTCHEM_TEMPERATURE_ASSET = Path(str(files("dissolve").joinpath("data/plastchem_partition_by_temperature.parquet")))
_LOGP_GRID_C = tuple(range(25, 165, 5))
_NOT_AT_LISTED = 50  # contaminants named when the temperature extension lacks more; all are counted
_SERVED_CONVENTION = "normalized"  # owner, 2026-09-23 ("may revisit"); the existing convention is stored beside it
_MISCIBLE_BASIS = "15 wt%"  # the paper's cutoff; the owner set its basis to wt% (2026-09-23)
_PLASTCHEM_THRESHOLDS = {
    "swelling_min_wt_pct": _DEFAULT_SWELLING_MIN,
    "swelling_max_wt_pct": _DEFAULT_SWELLING_MAX,
    "dissolution_min_wt_pct": _DEFAULT_DISSOLUTION_MIN,
}


def _in_plastchem(names: Sequence[str]) -> list[str]:
    """The names the PlastChem screen computes, contaminants or families. A workbook screen that refuses them says so,
    so the agent can turn to it: "compare removal of bisphenol A from HDPE" stopped at the workbook's refusal
    (2026-09-24)."""
    con = _plastchem()
    if con is None:
        return []
    covered = []
    for name in names:
        family = _plastchem_family(name)
        if family is not None:
            hit = con.execute("SELECT 1 FROM contaminants WHERE computed AND inchikey IN (SELECT unnest(?)) LIMIT 1",
                              [family["members"]]).fetchone()
        else:
            hit = con.execute("SELECT 1 FROM aliases a JOIN contaminants c ON c.id = a.id WHERE a.alias = ? "
                              "AND c.computed LIMIT 1", [_key(name)]).fetchone()
        if hit:
            covered.append(str(name))
    return covered


@lru_cache(maxsize=1)
def _family_table() -> tuple[dict[str, Any], ...]:
    """The contaminant families a user can search by, built by `plastchem_release --families` from the PlastChem
    workbook: plain names ("bisphenols", "UV stabilizers"), aliases, and members by InChIKey, with the PlastChem
    entries the release lacks and why."""
    if not _PLASTCHEM_FAMILIES.is_file():
        return ()
    return tuple(json.loads(_PLASTCHEM_FAMILIES.read_text(encoding="utf-8"))["families"])


def _plastchem_family(name: Any) -> dict[str, Any] | None:
    """The family a name asks for, or None. "All bisphenols", "the bisphenol family" and "Bisphenols" are one."""
    key = _key(name)
    key = key.removeprefix("all ").removeprefix("the ")
    for suffix in (" family", " class", " group"):
        key = key.removesuffix(suffix)
    for family in _family_table():
        names = {_key(family["name"]), _key(family["term"]), *map(_key, family["aliases"])}
        if key in names:
            return family
    return None


def _cas_like(name: str) -> bool:
    """A bare CAS number, which PlastChem uses as the name of an entry PubChem did not name."""
    parts = name.split("-")
    return len(parts) == 3 and all(part.isdigit() for part in parts)


def _family_coverage(family: dict[str, Any], rows: list[dict[str, Any]],
                     not_computed: list[dict[str, Any]]) -> dict[str, Any]:
    """How much of a family a screen covered: members screened, members the campaign has not computed, and the
    PlastChem entries the release lacks, counted by reason, with a few named."""
    keys = set(family["members"])
    outside = family["outside_release"]
    reasons: dict[str, int] = {}
    for item in outside:
        reasons[item["reason"]] = reasons.get(item["reason"], 0) + 1
    named = sorted((item for item in outside if not _cas_like(item["name"])), key=lambda item: len(item["name"]))
    return {
        "family": family["name"], "description": family["description"], "basis": family["basis"],
        "screened": sum(row["inchikey"] in keys for row in rows),
        "not_computed": sum(item["inchikey"] in keys for item in not_computed),
        "outside_release": len(outside), "outside_release_by_reason": reasons,
        "outside_release_examples": [f"{item['name']} ({item['reason']})" for item in named[:5]],
    }


def contaminant_families() -> list[dict[str, Any]]:
    """The families a user can search contaminants by, for pickers: each PlastChem family with the members the release
    computed, then any workbook family the release has none of (PFAS), which the workbook screens serve."""
    con = _plastchem()
    out = []
    for family in _family_table():
        members = [name for (name,) in con.execute(
            "SELECT name FROM contaminants WHERE computed AND inchikey IN (SELECT unnest(?)) ORDER BY lower(name)",
            [family["members"]]).fetchall()] if con is not None else []
        out.append({"name": family["name"], "term": family["term"], "description": family["description"],
                    "aliases": family["aliases"], "examples": family["examples"], "count": len(members),
                    "members": members, "source": "plastchem"})
    covered = {_key(alias) for item in out for alias in (item["name"], item["term"], *item["aliases"])}
    for family, names in _families().items():
        if _key(family) not in covered:
            out.append({"name": family, "term": family, "aliases": [], "examples": names[:3], "count": len(names),
                        "description": "in the COSMOtherm workbook screens; the PlastChem release has none",
                        "members": names, "source": "workbook"})
    return out


def _plastchem() -> duckdb.DuckDBPyConnection | None:
    """The promoted asset, read-only; DISSOLVE_PLASTCHEM_ASSET points elsewhere (tests, a staged release)."""
    path = Path(os.environ.get("DISSOLVE_PLASTCHEM_ASSET") or _PLASTCHEM_ASSET)
    cached = getattr(_LOCAL, "plastchem", None)
    if cached and cached[0] == path:
        return cached[1]
    if not path.is_file():
        return None
    connection = duckdb.connect(str(path), read_only=True)
    _LOCAL.plastchem = (path, connection)
    return connection


def _logp_temperature(tool: str, temperature_c: Any) -> tuple[int | None, str | None]:
    """The grid temperature logP is served at, or a refusal. logP is tabulated at 25-160 °C in 5 °C steps and is never
    interpolated: 37 °C names 35 and 40 °C, 20 °C names 25 °C, so the answer says which temperature it used."""
    value = _finite(temperature_c)
    if value is None:
        return None, tool_error(tool, "Temperature must be a finite number of °C.", error_code="invalid_temperature")
    if value in _LOGP_GRID_C:
        return int(value), None
    nearest = [t for t in (max((t for t in _LOGP_GRID_C if t < value), default=None),
                           min((t for t in _LOGP_GRID_C if t > value), default=None)) if t is not None]
    return None, tool_error(
        tool, f"logP is tabulated at 25-160 °C in 5 °C steps and is not interpolated; {value:g} °C is not on that grid. "
              f"Nearest: {' and '.join(f'{t} °C' for t in nearest)}.",
        error_code="temperature_not_on_logp_grid", requested_temperature_c=value, nearest_grid_temperatures_c=nearest,
        logp_grid_c="25-160 °C in 5 °C steps")


@lru_cache(maxsize=4)
def _file_sha256(path: str, mtime_ns: int, size: int) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def _temperature_release(tool: str) -> tuple[tuple[Path, dict[str, str]] | None, str | None]:
    """The packed temperature extension and its metadata, or a refusal: none is packed, or it was packed against
    another release than the asset served (its contaminants and its 25 °C check refer to that one).
    DISSOLVE_PLASTCHEM_TEMPERATURE_ASSET points elsewhere (tests, a staged release)."""
    path = Path(os.environ.get("DISSOLVE_PLASTCHEM_TEMPERATURE_ASSET") or _PLASTCHEM_TEMPERATURE_ASSET)
    served = Path(os.environ.get("DISSOLVE_PLASTCHEM_ASSET") or _PLASTCHEM_ASSET)
    if not path.is_file():
        return None, tool_error(tool, "logP above 25 °C is not in DISSOLVE; only 25 °C is served.",
                                error_code="logp_temperature_unavailable")
    meta = {key.decode(): value.decode() for key, value in duckdb.connect().execute(
        "SELECT key, value FROM parquet_kv_metadata(?)", [str(path)]).fetchall()}
    stat = served.stat()
    if meta.get("served_db_sha256") != _file_sha256(str(served), stat.st_mtime_ns, stat.st_size):
        return None, tool_error(tool, "The temperature extension was packed against another PlastChem release than "
                                      "the one served; it has to be packed again before logP above 25 °C is served.",
                                error_code="logp_temperature_release_mismatch")
    return (path, meta), None


def _logp_at(con: duckdb.DuckDBPyConnection, release: tuple[Path, dict[str, str]], temperature_c: int,
             keys: Sequence[str], solvent: str | None = None, polymer: str | None = None,
             ) -> dict[tuple[str, str, str], float]:
    """logP(solvent/polymer) at one grid temperature, (InChIKey, solvent, polymer) -> value, the stored hundredths back in
    log units. Up to 500 contaminants are named in the query and the file is sorted by InChIKey, so only their row groups
    are read; more read the whole cell."""
    wanted = set(keys)
    if not wanted:
        return {}
    sql = "SELECT inchikey, solvent, polymer, logp_x100 FROM read_parquet(?) WHERE temperature_c = ?"
    params: list[Any] = [str(release[0]), temperature_c]
    for column, value in (("solvent", solvent), ("polymer", polymer)):
        if value is not None:
            sql += f" AND {column} = ?"
            params.append(value)
    if len(wanted) <= 500:
        sql += f" AND inchikey IN ({', '.join('?' * len(wanted))})"
        params += sorted(wanted)
    return {(key, s, p): x / 100 for key, s, p, x in con.execute(sql, params).fetchall() if key in wanted}


def _boiling_points(release: tuple[Path, dict[str, str]]) -> dict[str, float]:
    """The panel solvents' normal boiling points (°C) the cut was flagged with: the paper workbook's, which the served
    miscibility's high-temperature regime also uses."""
    return json.loads(release[1].get("solvent_boiling_points_c") or "{}")


def _pressure_fields(require_atmospheric: Optional[bool]) -> dict[str, Any]:
    """The pressure an answer above 25 °C assumed, in the solubility screens' words and policy names."""
    return {"require_atmospheric": require_atmospheric,
            "atmospheric_filter_policy": thermo._atmospheric_filter_policy_name(require_atmospheric),
            "pressure_basis": thermo.pressure_basis(require_atmospheric)}


def _boiling_refusal(tool: str, solvent: str, boiling: Optional[float], temperature_c: int,
                     require_atmospheric: Optional[bool]) -> str | None:
    """A one-solvent answer above 25 °C in a solvent the solubility screens would leave out at 1 atm: one boiling at or
    below the temperature, or (require_atmospheric true) one without a recorded boiling point. The refusal gives the
    boiling point, the highest grid temperature below it, and require_atmospheric false for the liquid under pressure
    (owner, 2026-10-23: rows past the boiling point only when the user asks)."""
    reason = thermo._atmospheric_exclusion_reason(boiling, temperature_c)
    if not thermo._atmospheric_exclusion_applies(reason, require_atmospheric):
        return None
    # no pressure_basis here: its "send require_atmospheric false" hint had the agent resend the call on its own
    policy = {"require_atmospheric": require_atmospheric,
              "atmospheric_filter_policy": thermo._atmospheric_filter_policy_name(require_atmospheric)}
    if boiling is None:
        return tool_error(tool, f"{solvent} has no recorded boiling point, so require_atmospheric true leaves it out; "
                                "leave require_atmospheric unset to keep it.",
                          error_code="solvent_boiling_point_unknown", solvent=solvent, temperature_c=temperature_c,
                          **policy)
    below = max((t for t in _LOGP_GRID_C if t < boiling), default=None)
    return tool_error(
        tool, f"{solvent} boils at {boiling:g} °C at 1 atm, at or below {temperature_c} °C, so it is not a liquid there "
              "at 1 atm. " + (f"The highest grid temperature below its boiling point is {below} °C. " if below else "")
              + "Values for the liquid under pressure (require_atmospheric false) are given only when the user "
                "mentions pressure or asks for them.",
        error_code="solvent_boils_below_temperature", solvent=solvent, solvent_normal_boiling_point_c=boiling,
        temperature_c=temperature_c, highest_grid_temperature_below_boiling_point_c=below, **policy)


def _temperature_fields(release: tuple[Path, dict[str, str]], temperature_c: int, solvent: str | None,
                        not_at: Sequence[Mapping[str, Any]], require_atmospheric: Optional[bool]) -> dict[str, Any]:
    """What an answer above 25 °C states besides the rows: the release behind the values, the pressure assumed, the
    contaminants the release lacks (named rather than given a 25 °C value; from the final release, with the reason),
    and for one solvent its boiling point, with a note when the values are for the liquid under pressure."""
    meta = release[1]
    fields: dict[str, Any] = {
        "logp_temperature_release": {
            "release": meta.get("release"), "status": meta.get("status"),
            "contaminants": int(meta.get("contaminants") or 0),
            "chunks_complete": meta.get("chunks_complete"), "chunks_total": meta.get("chunks_total"),
            "release_sha256": meta.get("release_sha256"),
            "basis": "openCOSMO-RS 24a at the stated temperature with the 25 °C surfaces, conformers and polymer "
                     "ensembles; logP stored to 0.01",
        },
        **_pressure_fields(require_atmospheric),
        # the count is a scalar, so it stays in the compact view the agent sees of a large screen, which drops lists
        # of rows: the 3,490 names of a full screen of release 2 never reached it, nor did how many there were
        "not_at_temperature_count": len(not_at),
        "not_at_temperature_contaminants": list(not_at)[:_NOT_AT_LISTED],
    }
    final = meta.get("status") == "final"
    if not_at and final:
        # what a final cut lacks is outside the run's structure set: 25 °C value and no other (release 4 lacked Acid
        # fuchsine FB; since v14 the packer refuses a final cut that lacks any). The cause comes first, in plain words:
        # "not in the structure set the run computed" came back from the model as "lacks high-temperature parameters"
        fields["not_at_temperature_reason"] = (
            "computed at 25 °C only: the temperature run computed " + (meta.get("structure_set") or "a structure set")
            + f", which does not include {'it' if len(not_at) == 1 else 'them'}.")
    if len(not_at) > _NOT_AT_LISTED:
        fields["not_at_temperature_note"] = (
            f"{len(not_at):,} of the contaminants asked about are "
            + (f"computed at 25 °C only (not in temperature release {meta.get('release')}, the final one)" if final
               else f"not in temperature release {meta.get('release')} yet")
            + f"; the first {_NOT_AT_LISTED} are named.")
    if solvent is not None:
        boiling = _boiling_points(release).get(solvent)
        fields["solvent_normal_boiling_point_c"] = boiling
        fields["at_or_above_solvent_boiling_point"] = None if boiling is None else temperature_c >= boiling
        if boiling is not None and temperature_c >= boiling:
            fields["boiling_point_note"] = (f"{solvent} boils at {boiling:g} °C at 1 atm; at {temperature_c} °C the "
                                            "logP holds for the liquid solvent under pressure.")
    return fields


def _not_in_extension(release: tuple[Path, dict[str, str]], count: int) -> str:
    """How a display line ends for the contaminants an answer above 25 °C has no value for: not in the extension yet
    while the release is partial; once it is final, computed at 25 °C only, since the final cut lacks for good what the
    run never had (release 4: Acid fuchsine FB, served by promotion-v13 but outside the v14 structure set the run
    computed; since v14 the packer refuses a final cut that lacks any)."""
    verb = "is" if count == 1 else "are"
    return (f"{verb} computed at 25 °C only." if release[1].get("status") == "final"
            else f"{verb} not in the temperature extension yet.")


def _require_atmospheric_refusal(tool: str, require_atmospheric: Any) -> str | None:
    if require_atmospheric is None or isinstance(require_atmospheric, bool):
        return None
    return tool_error(tool, "require_atmospheric must be true or false.", error_code="invalid_require_atmospheric",
                      supplied_value=require_atmospheric)


def _plastchem_coverage(meta: dict[str, Any]) -> str:
    """What the PlastChem release covers, from the elements the promotion recorded (C, H, N and O before the halogen
    tier, which added F, Cl, Br and I; the coverage campaign added S, P and Si) and whether it lists salts with their
    neutral parent (promotion-v4 onward)."""
    elements = [e for e in (meta.get("elements") or "C,H,N,O").split(",") if e]
    outside = [name for symbol, name in (("F", "fluorine"), ("Cl", "chlorine"), ("Br", "bromine"), ("I", "iodine"),
                                         ("S", "sulfur"), ("P", "phosphorus"), ("Si", "silicon"), ("B", "boron"))
               if symbol not in elements]
    built = ", ".join(elements[:-1]) + " and " + elements[-1]
    salts = (" A salt, ion or hydrate of a computed acid or base (sodium benzoate, say) is found as that neutral "
             "parent, and its row is the parent's." if int(meta.get("parent_aliases") or 0) else "")
    either = ", ".join(outside[:-1]) + " or " + outside[-1] if len(outside) > 1 else "".join(outside)
    return ("PlastChem compounds built from " + built + ", found by name, CAS number, InChIKey, common abbreviation or "
            "family (" + ", ".join(f["term"] for f in _family_table()) + ")." + salts
            + (" Additives containing " + either + " are outside it." if outside else "")
            + " The workbook screens cover 26 PFAS.")


LOG_DISPLAY_BOUND = 6.0


def bounded_log(value: Any, figures: int | None = 3) -> Any:
    """A log10 partition value as shown: past ±6 its bound, where the substance is effectively all in one phase;
    otherwise the value to `figures` significant figures (None keeps it). Significant figures, not decimals, keep a
    tiny positive value positive beside a strict-sign verdict."""
    if value is None or isinstance(value, (str, bool)):
        return value
    if value > LOG_DISPLAY_BOUND:
        return f"> {LOG_DISPLAY_BOUND:g}"
    if value < -LOG_DISPLAY_BOUND:
        return f"< -{LOG_DISPLAY_BOUND:g}"
    return value if figures is None else float(f"{value:.{figures}g}")


def _partition_coefficient(logp: Any) -> Any:
    """K = 10^logP to two significant figures, or its bound."""
    if logp is None:
        return None
    if abs(logp) > LOG_DISPLAY_BOUND:
        return f"{'>' if logp > 0 else '<'} 10^{'' if logp > 0 else '-'}{LOG_DISPLAY_BOUND:g}"
    return float(f"{10 ** logp:.2g}")


def _logp_range(values: list[Any]) -> dict[str, Any] | None:
    ordered = sorted(value for value in values if value is not None)
    if not ordered:
        return None
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return {"min": bounded_log(ordered[0]), "median": bounded_log(median), "max": bounded_log(ordered[-1]),
            "count": len(ordered)}


def _leaching_verdict(logp: Any, miscible: Any, polymer_status: str) -> str:
    if polymer_status == "dissolving":
        return "polymer dissolves"
    if logp is not None and logp <= 0:
        return "stays in polymer"
    if miscible is False:
        return "not miscible"
    if logp is None or miscible is None or polymer_status.startswith("unsupported"):
        return "undetermined"
    return "leaches"


def _plastchem_solvent(con: duckdb.DuckDBPyConnection, solvent: str, tool: str) -> tuple[str | None, str | None]:
    """The panel's key for a solvent, or a refusal that names the panel and its close relatives: "xylene" is mixed or
    p-xylene, and the panel computed o-xylene (2026-09-25)."""
    panel = [row[0] for row in con.execute("SELECT DISTINCT solvent FROM partition ORDER BY 1").fetchall()]
    keys = set(_solvent_keys(solvent)) | {_key(solvent)}
    solvent_key = next((key for key in panel if key in keys), None)
    if solvent_key is not None:
        return solvent_key, None
    def words(name: str) -> set[str]:
        return {word for word in name.replace("-", " ").replace(",", " ").split() if len(word) > 3}

    asked = words(_key(solvent))  # a word inside another counts: "xylenes" and "o-xylene", "propanol" and "isopropanol"
    close = [key for key in panel if any(a in w or w in a for a in asked for w in words(key))]
    detail = f" Close panel solvents: {', '.join(close)}." if close else ""
    return None, tool_error(tool, f"{solvent} is not in the {len(panel)}-solvent panel.{detail} "
                                  f"The panel: {', '.join(panel)}.",
                            error_code="solvent_not_in_panel", requested_solvent=solvent, panel_solvents=panel,
                            closest_panel_solvents=close)


def _requested(contaminants: str | list[str] | None) -> list[str]:
    requested = list(contaminants or []) if not isinstance(contaminants, str) else [contaminants]
    if isinstance(contaminants, str) and contaminants.lstrip().startswith("["):
        try:  # providers serialize arrays as JSON strings; names like "1,6-hexanediyl dioleate" are never comma-split
            requested = [str(item) for item in json.loads(contaminants)]
        except json.JSONDecodeError:
            pass
    return requested


def _resolve_plastchem(con: duckdb.DuckDBPyConnection, requested: Sequence[str]
                       ) -> tuple[list[int], list[dict[str, Any]], list[str], dict[str, list[str]]]:
    """Release ids for names, CAS numbers, InChIKeys, abbreviations and families; with the families asked for, the
    names nothing matched, and the names that match more than one contaminant."""
    chosen, families, unknown, ambiguous = [], [], [], {}
    for item in requested:
        family = _plastchem_family(item)
        if family is not None:  # every member the release holds; those it did not compute are listed as such
            families.append(family)
            chosen.extend(row[0] for row in con.execute(
                "SELECT id FROM contaminants WHERE inchikey IN (SELECT unnest(?))", [family["members"]]).fetchall())
            continue
        hits = [row[0] for row in con.execute("SELECT DISTINCT id FROM aliases WHERE alias = ?",
                                              [_key(item)]).fetchall()]
        if len(hits) > 1:
            ambiguous[str(item)] = [row[0] for row in con.execute(
                "SELECT name || ' (' || inchikey || ')' FROM contaminants WHERE id IN (SELECT unnest(?))", [hits]).fetchall()]
        elif hits:
            chosen.append(hits[0])
        else:
            unknown.append(str(item))
    return chosen, families, unknown, ambiguous


def lookup_plastchem_contaminants(contaminants: str | list[str], solvent: str | None = None,
                                  temperature_c: float = 25.0, require_atmospheric: Optional[bool] = None) -> str:
    """Look up PlastChem contaminants by name, CAS number, InChIKey, abbreviation or family (phthalates, antioxidants, ...): each one's name, CAS number, InChIKey, SMILES, molecular weight and families, and whether the openCOSMO-RS release computed it; with a solvent, also its miscibility with that solvent and its logP between the solvent and every polymer at temperature_c (25-160 °C in 5 °C steps, default 25; a solvent that boils at or below it is refused unless require_atmospheric is false, for the liquid under pressure), no polymer needed (to rank every solvent for one polymer at once, call screen_contaminant_partitioning without a solvent)."""
    tool = "lookup_plastchem_contaminants"
    con = _plastchem()
    if con is None:
        return tool_error(tool, "The PlastChem contaminant release has not been promoted into DISSOLVE yet.",
                          error_code="plastchem_data_unavailable")
    requested = _requested(contaminants)
    if not requested:
        return tool_error(tool, "Name at least one contaminant or family.", error_code="no_contaminants_named")
    refusal = _require_atmospheric_refusal(tool, require_atmospheric)
    if refusal is not None:
        return refusal
    solvent_key, logp_t, release = None, 25, None
    if solvent:
        solvent_key, refusal = _plastchem_solvent(con, solvent, tool)
        if refusal is not None:
            return refusal
        logp_t, refusal = _logp_temperature(tool, temperature_c)
        if refusal is None and logp_t != 25:
            release, refusal = _temperature_release(tool)
        if refusal is None and release is not None:
            refusal = _boiling_refusal(tool, solvent_key, _boiling_points(release).get(solvent_key), logp_t,
                                       require_atmospheric)
        if refusal is not None:
            return refusal
    chosen, families, unknown, ambiguous = _resolve_plastchem(con, requested)
    member_of: dict[str, list[str]] = {}
    for family in _family_table():
        for key in family["members"]:
            member_of.setdefault(key, []).append(family["name"])
    rows = [{"contaminant": name, "cas": cas, "inchikey": key, "smiles": smiles,
             "molecular_weight_g_mol": None if weight is None else round(weight, 2), "families": member_of.get(key, []),
             "computed": bool(computed), "campaign_status": status}
            for name, cas, key, smiles, weight, computed, status in con.execute(
                """SELECT name, cas, inchikey, smiles, molecular_weight, computed, status FROM contaminants
                   WHERE id IN (SELECT unnest(?)) ORDER BY lower(name)""", [sorted(set(chosen))]).fetchall()]
    done = [row for row in rows if row["computed"]]
    pending = [row for row in rows if not row["computed"]]
    coverage = [_family_coverage(family, done, pending) for family in families]
    solvent_fields: dict[str, Any] = {}
    if solvent_key is not None:
        not_at = _add_solvent_data(con, solvent_key, done, release, logp_t)
        solvent_fields = {
            "solvent": solvent_key,
            "solvent_method": "miscibility: the contaminant and the solvent alone, one liquid phase at 15 wt% or not, at "
                              "25 °C and at the solvent's high temperature, with the solubility in wt% where two phases "
                              "form. logP: log10 of the solvent/polymer concentration ratio for the neutral species at "
                              f"{logp_t} °C, positive favouring the solvent, one per polymer model; past ±6 the bound.",
        }
        if release is not None:
            solvent_fields.update(logp_temperature_c=float(logp_t),
                                  **_temperature_fields(release, logp_t, solvent_key, not_at, require_atmospheric))
    return tool_success(
        tool,
        display=f"{len(rows)} PlastChem contaminants found, {len(done)} computed"
                + (f"; in {solvent_key}" + (f" at {logp_t} °C" if release is not None else "") + "."
                   if solvent_key else ".")
                + (f" {solvent_fields['not_at_temperature_count']} "
                   + _not_in_extension(release, solvent_fields["not_at_temperature_count"])
                   if solvent_fields.get("not_at_temperature_count") else ""),
        rows=rows, found=len(rows), computed=len(done), unsupported_contaminants=unknown,
        ambiguous_contaminants=ambiguous, **({"family_coverage": coverage} if coverage else {}), **solvent_fields,
        identity_basis="PubChem's names, CAS numbers, InChIKeys and SMILES as the PlastChem release records them; "
                       "identities, not predictions",
    )


def _add_solvent_data(con: duckdb.DuckDBPyConnection, solvent_key: str, rows: list[dict[str, Any]],
                      release: tuple[Path, dict[str, str]] | None = None, temperature_c: int = 25,
                      ) -> list[dict[str, Any]]:
    """Give each computed row its miscibility with one solvent and its logP between that solvent and every polymer
    model, at 25 °C from the served table or at another grid temperature from the temperature extension (a row that
    has none there gets no logP and is returned, named). LDPE and HDPE share one polyethylene model, so they share a
    column."""
    labels: dict[str, list[str]] = {}
    for product, campaign in con.execute("SELECT product, campaign FROM polymers ORDER BY product").fetchall():
        labels.setdefault(campaign, []).append(product)
    label = {campaign: "/".join(products) for campaign, products in labels.items()}
    keys = [row["inchikey"] for row in rows]
    logp: dict[str, dict[str, Any]] = {}
    if release is None:
        values = con.execute(
            """SELECT c.inchikey, p.polymer, p.logp FROM partition p JOIN contaminants c ON c.id = p.id
               WHERE p.solvent = ? AND c.inchikey IN (SELECT unnest(?)) ORDER BY p.polymer""",
            [solvent_key, keys]).fetchall()
    else:
        values = sorted(((key, polymer, value) for (key, _, polymer), value in
                         _logp_at(con, release, temperature_c, keys, solvent=solvent_key).items()),
                        key=lambda item: item[1])
    for key, polymer, value in values:
        logp.setdefault(key, {})[label.get(polymer, polymer)] = bounded_log(value)
    miscibility: dict[str, list[dict[str, Any]]] = {}
    for key, regime, temperature, status, miscible, weight in con.execute(
            """SELECT c.inchikey, l.regime, l.temperature_c, l.status, l.miscible, l.wt_percent FROM lle l
               JOIN contaminants c ON c.id = l.id WHERE l.solvent = ? AND c.inchikey IN (SELECT unnest(?))
               ORDER BY l.temperature_c""", [solvent_key, keys]).fetchall():
        miscibility.setdefault(key, []).append({
            "temperature_c": round(temperature, 1), "miscible_at_15_wt_pct": miscible,
            "solubility_wt_pct": weight if status == "two_liquid_phases" else None, "state": status})
    for row in rows:
        row["in_solvent"] = {"miscibility": miscibility.get(row["inchikey"], []),
                             "logp_solvent_over_polymer": logp.get(row["inchikey"], {} if release is None else None)}
    return [{"contaminant": row["contaminant"], "inchikey": row["inchikey"]}
            for row in rows if release is not None and row["inchikey"] not in logp]


_VERDICT_ORDER = {"leaches": 0, "undetermined": 1, "not miscible": 2, "stays in polymer": 3, "polymer dissolves": 4}
_SWEEP_LIMIT = 60  # contaminants per all-solvent screen: 60 x 32 solvents keeps the table readable


#: What the release stores for one polymer and one solvent: each miscibility regime's temperature, a record per contaminant
#: (identity, logP at 25 °C, miscibility in the regime used), and above 25 °C the temperature extension's logP.
_Stored = tuple[dict[str, float], list[tuple], Optional[dict[tuple[str, str, str], float]]]


def _miscibility_regime(regimes: Mapping[str, float], temperature_c: float) -> str:
    high = regimes.get("high")
    return "high" if high is not None and temperature_c >= (25.0 + high) / 2.0 else "rt"


def _stored_partition(con: duckdb.DuckDBPyConnection, campaign: str, solvent_key: str, chosen: Sequence[int],
                      temperature_c: float, release: tuple[Path, dict[str, str]] | None) -> _Stored:
    regimes = dict(con.execute("SELECT regime, max(temperature_c) FROM lle WHERE solvent = ? GROUP BY 1",
                               [solvent_key]).fetchall())
    records = con.execute(
        """SELECT c.inchikey, c.name, c.cas, c.smiles, c.computed, c.status, c.reason, p.logp, p.status, l.miscible,
                  l.status, l.wt_percent
           FROM contaminants c
           LEFT JOIN partition p ON p.id = c.id AND p.solvent = ? AND p.polymer = ?
           LEFT JOIN lle l ON l.id = c.id AND l.solvent = ? AND l.regime = ?
           WHERE c.id IN (SELECT unnest(?))""",
        [solvent_key, campaign, solvent_key, _miscibility_regime(regimes, temperature_c), sorted(set(chosen))],
    ).fetchall()
    at = None if release is None else _logp_at(
        con, release, int(temperature_c), [record[0] for record in records if record[4]],
        solvent=solvent_key, polymer=campaign)
    return regimes, records, at


def _stored_partitions(con: duckdb.DuckDBPyConnection, campaign: str, solvents: Sequence[str], chosen: Sequence[int],
                       temperature_c: float, release: tuple[Path, dict[str, str]] | None) -> dict[str, _Stored]:
    """_stored_partition for several solvents, reading each table once: one query per solvent scanned the 2.8 million
    partition rows 32 times to rank the panel. Records come in the order the one-solvent query gives them: as the
    partition table lists the contaminants, then those it lacks."""
    if not solvents:
        return {}
    ids = sorted(set(chosen))
    regimes: dict[str, dict[str, float]] = {solvent: {} for solvent in solvents}
    for solvent, regime, highest in con.execute(
            "SELECT solvent, regime, max(temperature_c) FROM lle WHERE solvent IN (SELECT unnest(?)) GROUP BY 1, 2",
            [solvents]).fetchall():
        regimes[solvent][regime] = highest
    miscibility = {(cid, solvent, regime): values for cid, solvent, regime, *values in con.execute(
        """SELECT id, solvent, regime, miscible, status, wt_percent FROM lle
           WHERE id IN (SELECT unnest(?)) AND solvent IN (SELECT unnest(?))""", [ids, solvents]).fetchall()}
    joined = con.execute(
        """SELECT p.rowid, p.solvent, c.id, p.logp, p.status, c.inchikey, c.name, c.cas, c.smiles, c.computed, c.status,
                  c.reason
           FROM contaminants c
           LEFT JOIN partition p ON p.id = c.id AND p.polymer = ? AND p.solvent IN (SELECT unnest(?))
           WHERE c.id IN (SELECT unnest(?))""", [campaign, solvents, ids]).fetchall()
    joined.sort(key=lambda row: (row[0] is None, row[0]))
    identities: dict[int, list[Any]] = {}
    logp: dict[str, dict[int, tuple]] = {solvent: {} for solvent in solvents}
    for _, solvent, cid, value, status, *identity in joined:
        identities[cid] = identity
        if solvent is not None:
            logp[solvent][cid] = (value, status)
    at = None if release is None else _logp_at(
        con, release, int(temperature_c), [identity[0] for identity in identities.values() if identity[4]],
        polymer=campaign)
    stored: dict[str, _Stored] = {}
    for solvent in solvents:
        regime, held = _miscibility_regime(regimes[solvent], temperature_c), logp[solvent]
        order = [*held, *(cid for cid in identities if cid not in held)]
        stored[solvent] = regimes[solvent], [
            (*identities[cid], *held.get(cid, (None, None)), *miscibility.get((cid, solvent, regime), (None, None, None)))
            for cid in order], at
    return stored


def _partition_screen(product: str, campaign: str, solvent_key: str, stored: _Stored,
                      families: Sequence[Mapping[str, Any]], temperature_c: float,
                      ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str, list[dict[str, Any]]]:
    """One polymer into one solvent: a row per computed contaminant, the ones the release did not compute, the polymer's
    state in that solvent, the miscibility regime used, and, above 25 °C, the computed contaminants the temperature
    extension does not hold (they get no row: a 25 °C logP is not stood in for them)."""
    regimes, records, at = stored
    regime = _miscibility_regime(regimes, temperature_c)
    state = _polymer_status(product, solvent_key, temperature_c, _PLASTCHEM_THRESHOLDS)
    rows, not_computed, not_at = [], [], []
    for inchikey, name, cas, smiles, computed, status, reason, logp, logp_status, miscible, lle_status, wt in records:
        if not computed:
            not_computed.append({"contaminant": name, "inchikey": inchikey, "campaign_status": status,
                                 "reason": reason})
            continue
        if at is not None:
            logp = at.get((inchikey, solvent_key, campaign))
            if logp is None:
                not_at.append({"contaminant": name, "inchikey": inchikey})
                continue
        rows.append({
            "contaminant": name, "inchikey": inchikey, "cas": cas, "smiles": smiles,
            "logp_solvent_over_polymer": logp, "partition_coefficient_k": _partition_coefficient(logp),
            "partition_status": logp_status,
            "partitions_toward": None if logp is None else "solvent" if logp > 0 else "polymer",
            "miscible_at_15_wt_pct": miscible, "miscibility_state": lle_status,
            "contaminant_solubility_wt_pct": wt if lle_status == "two_liquid_phases" else None,
            "leaching_verdict": _leaching_verdict(logp, miscible, state["status"]),
        })
        if families:
            names = [family["name"] for family in families if inchikey in family["members"]]
            rows[-1]["family"] = ", ".join(names) or None
    return rows, not_computed, state, regime, sorted(not_at, key=lambda item: item["contaminant"].lower())


def _sort_by_verdict(rows: list[dict[str, Any]]) -> None:
    rows.sort(key=lambda row: (_VERDICT_ORDER[row["leaching_verdict"]], -(row["logp_solvent_over_polymer"] or -1e9)))


def _partition_sweep(con: duckdb.DuckDBPyConnection, tool: str, product: str, mapped: Sequence[Any],
                     solvents: list[str], contaminants: str | list[str] | None, temperature_c: float,
                     *, selection: Optional[set[int]] = None, structure_fields: Optional[dict[str, Any]] = None,
                     release: tuple[Path, dict[str, str]] | None = None,
                     require_atmospheric: Optional[bool] = None) -> str:
    """Every panel solvent, or the ones listed, for the named contaminants (or a structural class): which solvents
    pull them out of the polymer. "Which solvents separate bisphenol A from EVOH?" took 20 one-solvent calls and hit
    the 30-round limit with no answer (2026-10-05); this ranks the 32 panel solvents in one call. Above 25 °C a solvent
    the solubility screens would leave out at 1 atm is left out here too, and listed with its boiling point."""
    requested = _requested(contaminants)
    every = not requested or [_key(item) for item in requested] == ["all"]
    if every and selection is None:
        return tool_error(tool, "Name the contaminants or a family to rank solvents for them; to screen every "
                                "contaminant in the release, name one solvent.",
                          error_code="contaminants_needed_to_rank_solvents", polymer=product)
    if every:
        chosen, families, unknown, ambiguous = sorted(selection), [], [], {}
    else:
        chosen, families, unknown, ambiguous = _resolve_plastchem(con, requested)
        if selection is not None:
            chosen, families = [cid for cid in chosen if cid in selection], []
    panel = [row[0] for row in con.execute("SELECT DISTINCT solvent FROM partition ORDER BY 1").fetchall()]
    keys, unsupported_solvents = [], []
    if not solvents or any(_key(name) == "all" for name in solvents):
        keys = panel
    else:
        for name in solvents:
            key, refusal = _plastchem_solvent(con, name, tool)
            if refusal is not None:
                unsupported_solvents.append(name)
            elif key not in keys:
                keys.append(key)
        if not keys:
            return tool_error(tool, f"None of {', '.join(solvents)} is in the {len(panel)}-solvent panel: "
                                    f"{', '.join(panel)}.",
                              error_code="solvent_not_in_panel", requested_solvents=solvents, panel_solvents=panel)
    if len(set(chosen)) > _SWEEP_LIMIT:
        return tool_error(tool, f"{len(set(chosen))} contaminants are too many to rank every solvent for; name at most "
                                f"{_SWEEP_LIMIT}, or name one solvent to screen them all.",
                          error_code="too_many_contaminants_to_rank_solvents", contaminants_resolved=len(set(chosen)),
                          limit=_SWEEP_LIMIT)
    rows, not_computed, states, not_at = [], {}, {}, {}
    boiling = _boiling_points(release) if release is not None else {}
    screened, excluded, excluded_unknown = [], [], []
    for key in keys:
        if release is not None and thermo._atmospheric_exclusion_applies(
                thermo._atmospheric_exclusion_reason(boiling.get(key), temperature_c), require_atmospheric):
            if boiling.get(key) is None:
                excluded_unknown.append(key)
            else:
                excluded.append({"solvent": key, "normal_boiling_point_c": boiling[key]})
            continue
        screened.append(key)
    stored = _stored_partitions(con, mapped[0], screened, chosen, temperature_c, release)
    for key in screened:
        part, missing, state, regime, absent = _partition_screen(product, mapped[0], key, stored[key], families,
                                                                 temperature_c)
        states[key] = {"status": state["status"], "solubility_wt_pct": state.get("solubility_wt_pct"),
                       "miscibility_regime": regime}
        extra = {} if release is None else {
            "at_or_above_solvent_boiling_point": None if boiling.get(key) is None else temperature_c >= boiling[key]}
        rows.extend({"solvent": key, "polymer_state": state["status"], **row, **extra} for row in part)
        not_computed.update((item["inchikey"], item) for item in missing)
        not_at.update((item["inchikey"], item) for item in absent)
    _sort_by_verdict(rows)
    leaching: dict[str, list[str]] = {}
    for row in rows:
        if row["leaching_verdict"] == "leaches":
            leaching.setdefault(row["contaminant"], []).append(row["solvent"])
    verdicts = {name: sum(row["leaching_verdict"] == name for row in rows) for name in _VERDICT_ORDER}
    for row in rows:
        row["logp_solvent_over_polymer"] = bounded_log(row["logp_solvent_over_polymer"])
    named = sorted({row["contaminant"] for row in rows})
    best = {name: hits[0] for name, hits in leaching.items()}
    logp_t = 25 if release is None else int(temperature_c)
    temperature_fields: dict[str, Any] = {}
    if release is not None:
        hot = {key: boiling[key] for key in screened if boiling.get(key) is not None and logp_t >= boiling[key]}
        notes = [f"{len(excluded)} of the solvents boil at or below {logp_t} °C at 1 atm and are left out "
                 "(solvents_excluded_for_boiling_point); require_atmospheric false includes them, for the liquid "
                 "under pressure, when the user mentions pressure or asks for them."] if excluded else []
        notes += [f"{len(excluded_unknown)} solvents without a recorded boiling point are left out by "
                  "require_atmospheric true."] if excluded_unknown else []
        notes += ["Rows with at_or_above_solvent_boiling_point true hold for the liquid solvent under pressure."
                  ] if hot else []
        temperature_fields = {
            **_temperature_fields(release, logp_t, None, sorted(not_at.values(), key=lambda item: item["contaminant"].lower()),
                                  require_atmospheric),
            "solvents_excluded_for_boiling_point": excluded,
            **({"solvents_excluded_for_missing_boiling_point": excluded_unknown} if excluded_unknown else {}),
            "solvents_at_or_above_boiling_point": hot,
            **({"boiling_point_note": " ".join(notes)} if notes else {}),
        }
    return tool_success(
        tool,
        display=(f"{len(screened)} solvents for {len(named)} PlastChem contaminant(s) in {product}"
                 + (f" at {logp_t} °C" if release is not None else "") + ": "
                 f"{verdicts['leaches']} solvent-contaminant pairs leach"
                 + (f"; best {', '.join(f'{name}: {key}' for name, key in best.items())}" if best else "") + "."
                 + (f" {len(excluded)} solvents boiling at or below {logp_t} °C left out." if excluded else "")
                 + (f" {len(not_at)} more contaminant{'' if len(not_at) == 1 else 's'} "
                    + _not_in_extension(release, len(not_at)) if not_at else "")),
        mode="solvent_ranking", polymer=product,
        polymer_model=f"{mapped[0]} oligomer ensemble ({mapped[1]} conformers)",
        polymer_model_shared_with_other_materials=bool(mapped[2]),
        temperature_c=temperature_c, logp_temperature_c=float(logp_t), solvents_screened=len(screened),
        contaminants_screened=named, evaluated=len(rows), verdict_counts=verdicts,
        solvents_where_it_leaches=leaching,
        polymer_dissolves_in=[key for key in screened if states[key]["status"] == "dissolving"],
        polymer_state_by_solvent=states, polymer_state_basis="stored COSMO-RS polymer solubility grid (legacy)",
        rows=rows, unsupported_contaminants=unknown, ambiguous_contaminants=ambiguous,
        unsupported_solvents=unsupported_solvents, not_computed_contaminants=list(not_computed.values()),
        **temperature_fields,
        **(structure_fields or {}),
        method="Rows are ranked: solvents where the contaminant leaches first, highest logP(solvent/polymer) first. "
               "Leaches when logP(solvent/polymer) > 0, the contaminant is miscible with the solvent at 15 wt%, and "
               f"the polymer does not dissolve; logP is for the neutral species at {logp_t} °C and K = 10^logP. "
               "solvents_where_it_leaches lists them in that order. polymer_dissolves_in lists solvents that "
               "dissolve the polymer instead, the route for separating by dissolution and precipitation.",
    )


def screen_contaminant_partitioning(
    polymer: str, solvent: str | list[str] | None = None, contaminants: str | list[str] | None = None,
    temperature_c: float = 25.0,
    elements: str | list[str] | None = None,
    exclude_elements: str | list[str] | None = None,
    functional_groups: str | list[str] | None = None,
    mw_min_g_mol: Optional[float] = None,
    mw_max_g_mol: Optional[float] = None,
    require_atmospheric: Optional[bool] = None,
) -> str:
    """Screen PlastChem contaminants for leaching from one polymer: with one solvent, all of them, those named, whole families (phthalates, terephthalates, bisphenols, alkylphenols, antioxidants, UV stabilizers, benzophenones, aromatic amines, slip agents, salicylates, parabens, organophosphates, siloxanes and silanes, azo dyes, benzothiazoles), or a structural class by elements, functional groups or molecular weight; leave the solvent out (or list several) to rank every panel solvent for the named contaminants in one call; temperature_c (25-160 °C in 5 °C steps, default 25) sets the temperature of the logP, the miscibility regime and the polymer state, and above 25 °C solvents that boil at or below it are left out unless require_atmospheric is false (the liquid under pressure)."""
    from . import contaminant_search  # imports this module; loaded here, not at import time

    tool = "screen_contaminant_partitioning"
    con = _plastchem()
    if con is None:
        return tool_error(tool, "The PlastChem contaminant release has not been promoted into DISSOLVE yet.",
                          error_code="plastchem_data_unavailable")
    refusal = _require_atmospheric_refusal(tool, require_atmospheric)
    if refusal is not None:
        return refusal
    logp_t, refusal = _logp_temperature(tool, temperature_c)
    release = None
    if refusal is None and logp_t != 25:  # 25 °C stays on the served table, so those answers do not change
        release, refusal = _temperature_release(tool)
    if refusal is not None:
        return refusal
    structure, refusal = contaminant_search.structure_filters(
        elements, exclude_elements, functional_groups, mw_min_g_mol, mw_max_g_mol,
    )
    if refusal is not None:
        return tool_error(tool, refusal.get("detail") or refusal["error_code"].replace("_", " "), **refusal)
    selection = contaminant_search.select(structure) if structure else None
    reason = None if structure is None or selection else contaminant_search.empty_because(structure)
    note = contaminant_search.scope_note(structure) if structure else None
    structure_fields = {} if structure is None else {
        "structure_filter": contaminant_search.describe(structure), "structure_selected": len(selection or ()),
        **({"empty_because": reason} if reason else {}),
        **({"scope_note": note} if note else {}),
    }
    product = thermo.resolve_polymer(polymer) or str(polymer).strip().upper()
    mapped = con.execute("SELECT campaign, conformers, shared_model FROM polymers WHERE product = ?",
                         [product]).fetchone()
    if mapped is None:
        known = [row[0] for row in con.execute("SELECT product FROM polymers ORDER BY 1").fetchall()]
        return tool_error(tool, f"No PlastChem partitioning for {polymer}.", error_code="polymer_not_in_release",
                          requested_polymer=polymer, available_polymers=known)
    solvents = _requested(solvent)
    if not solvents or len(solvents) > 1 or _key(solvents[0]) == "all":
        return _partition_sweep(con, tool, product, mapped, solvents, contaminants, temperature_c,
                                selection=selection, structure_fields=structure_fields, release=release,
                                require_atmospheric=require_atmospheric)
    solvent_key, refusal = _plastchem_solvent(con, solvents[0], tool)
    if refusal is None and release is not None:
        refusal = _boiling_refusal(tool, solvent_key, _boiling_points(release).get(solvent_key), logp_t,
                                   require_atmospheric)
    if refusal is not None:
        return refusal
    requested = _requested(contaminants)
    if not requested or [_key(item) for item in requested] == ["all"]:
        chosen = [row[0] for row in con.execute("SELECT id FROM contaminants WHERE computed").fetchall()]
        families, unknown, ambiguous = [], [], {}
    else:
        chosen, families, unknown, ambiguous = _resolve_plastchem(con, requested)
    if selection is not None:  # a structural class: only its members, within any names or families given
        chosen = [cid for cid in chosen if cid in selection]
        families = []  # a narrowed family's coverage would read as missing members; the filter describes the set
    stored = _stored_partition(con, mapped[0], solvent_key, chosen, temperature_c, release)
    rows, not_computed, state, regime, not_at = _partition_screen(
        product, mapped[0], solvent_key, stored, families, temperature_c)
    order = _VERDICT_ORDER
    _sort_by_verdict(rows)
    verdicts = {name: sum(row["leaching_verdict"] == name for row in rows) for name in order}
    logps = [row["logp_solvent_over_polymer"] for row in rows]
    by_verdict = {name: _logp_range([row["logp_solvent_over_polymer"] for row in rows if row["leaching_verdict"] == name])
                  for name in order if verdicts[name]}
    near_even = sum(logp is not None and abs(logp) < 0.5 for logp in logps)
    for row in rows:
        row["logp_solvent_over_polymer"] = bounded_log(row["logp_solvent_over_polymer"])
    meta = dict(con.execute("SELECT key, value FROM metadata").fetchall())
    asked = f" ({', '.join(family['term'] for family in families)})" if families else ""
    coverage = [_family_coverage(family, rows, not_computed) for family in families]
    temperature_fields: dict[str, Any] = {}
    if release is not None:
        temperature_fields = _temperature_fields(release, logp_t, solvent_key, not_at, require_atmospheric)
        for item, family in zip(coverage, families):  # members held back above 25 °C are counted, not lost
            item["not_at_temperature"] = sum(entry["inchikey"] in family["members"] for entry in not_at)
    return tool_success(
        tool,
        display=(f"{len(rows)} PlastChem contaminants{asked}, {product} into {solvent_key}"
                 + (f" at {logp_t} °C" if release is not None else "") + f": {verdicts['leaches']} leach."
                 + (f" {len(not_at)} more " + _not_in_extension(release, len(not_at)) if not_at else "")),
        polymer=product, polymer_model=f"{mapped[0]} oligomer ensemble ({mapped[1]} conformers)",
        polymer_model_shared_with_other_materials=bool(mapped[2]),
        solvent=solvent_key, temperature_c=temperature_c, logp_temperature_c=float(logp_t), **temperature_fields,
        miscibility_regime=regime, miscibility_temperature_c=stored[0].get(regime), miscibility_basis=_MISCIBLE_BASIS,
        polymer_state=state, polymer_state_basis="stored COSMO-RS polymer solubility grid (legacy)",
        served_convention=meta.get("served_convention"), release_status=meta.get("release_status"),
        evaluated=len(rows), verdict_counts=verdicts,
        partitions_toward_solvent=sum(row["partitions_toward"] == "solvent" for row in rows),
        logp_range=_logp_range(logps), logp_range_by_verdict=by_verdict, near_even_count=near_even,
        rows=rows, unsupported_contaminants=unknown, ambiguous_contaminants=ambiguous,
        not_computed_contaminants=not_computed, **({"family_coverage": coverage} if coverage else {}),
        **structure_fields,
        coverage=_plastchem_coverage(meta),
        method="Leaches when logP(solvent/polymer) > 0, the contaminant is miscible with the solvent at 15 wt%, "
               f"and the polymer does not dissolve; logP is for the neutral species at {logp_t} °C. logP is log10 of the "
               "solvent/polymer concentration ratio and K = 10^logP. near_even_count counts |logP| < 0.5 "
               "(K 0.3-3), a nearly even split whatever the verdict. Past ±6 values are shown as bounds: "
               "effectively all in one phase.",
    )
