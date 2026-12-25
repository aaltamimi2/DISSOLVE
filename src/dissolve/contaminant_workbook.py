"""The curated workbook's removal screens: 26 PFAS and 8 phthalates, by a leaching wash or by STRAP (dissolve and
precipitate), from its miscibility and logD tables and the stored polymer solubilities. The tools of this module, the
wash rules the planner's removal assessment uses, and the checks of one separation stage."""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Mapping, Optional, Sequence

import duckdb

from . import thermodynamics as thermo
from .contaminants import (
    _ASSET_SHA256, _DEFAULT_DISSOLUTION_MIN, _DEFAULT_PRECIPITATION_THRESHOLD, _connection, _families, _finite,
    _polymer_status, _solvent_keys, default_thresholds,
)
from .contracts import parse_tool_result, tool_error, tool_success
from .plastchem_store import _in_plastchem, _key
from .thermodynamics import _polymer_ambiguity_error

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


def _logd_passes(logd: Optional[float]) -> bool:
    """A contaminant partitions into the solvent, and so can be removed, when its logD is above 0."""
    return logd is not None and math.isfinite(logd) and logd > 0


def _at_default_thresholds(inputs: Mapping[str, Any], *, include_precipitation: bool) -> bool:
    defaults = default_thresholds(include_precipitation=include_precipitation)
    return all(inputs[key] == value for key, value in defaults.items())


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
        "threshold_citation_status": "unsourced" if unsourced else "user_requested",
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
    by_contaminant = _workbook().solvent_keys
    return sorted(set().union(*(by_contaminant.get(_key(item), ()) for item in contaminants)))


@dataclass(frozen=True)
class _Workbook:
    """The logD and miscibility tables in memory: rows by contaminant, then by each of the three labels a row gives its
    solvent. Every row carries its position in the table, because where a solvent has several rows the first one counts."""

    logd: dict[str, dict[str, tuple[int, Optional[float]]]]
    miscibility: dict[str, dict[str, list[tuple[int, tuple]]]]
    t_higher_c: dict[str, float]
    solvent_keys: dict[str, set[str]]  # by contaminant
    solvent_labels: frozenset[str]


def _load_workbook(connection: duckdb.DuckDBPyConnection) -> _Workbook:
    labels = "solvent_key, solvent_normalized, lower(trim(CAST(solvent_raw AS VARCHAR)))"
    logd: dict[str, dict[str, tuple[int, Optional[float]]]] = {}
    miscibility: dict[str, dict[str, list[tuple[int, tuple]]]] = {}
    t_higher_c: dict[str, float] = {}
    solvent_keys: dict[str, set[str]] = {}
    solvents: set[str] = set()
    for position, (contaminant, *names, value) in enumerate(connection.execute(
        f"SELECT contaminant_key, {labels}, logd FROM logd ORDER BY rowid"
    ).fetchall()):
        solvent_keys.setdefault(contaminant, set()).add(names[0])
        for label in set(names):
            solvents.add(label)
            logd.setdefault(contaminant, {}).setdefault(label, (position, value))
    for position, (contaminant, *names, regime, temperature, boiling, higher, miscible) in enumerate(connection.execute(
        f"""SELECT contaminant_key, {labels}, temperature_regime, temperature_c, boiling_point_c, t_higher_c, miscible
            FROM miscibility ORDER BY rowid"""
    ).fetchall()):
        solvent_keys.setdefault(contaminant, set()).add(names[0])
        for label in set(names):
            solvents.add(label)
            miscibility.setdefault(contaminant, {}).setdefault(label, []).append(
                (position, (regime, temperature, boiling, higher, miscible)))
            if higher is not None:
                t_higher_c[label] = max(higher, t_higher_c.get(label, higher))
    return _Workbook(logd, miscibility, t_higher_c, solvent_keys, frozenset(solvents - {None}))


def _workbook() -> _Workbook:
    """The tables behind this thread's connection, read once per connection."""
    connection = _connection()
    held = getattr(_LOCAL, "workbook", None)
    if held is None or held[0] is not connection:
        held = _LOCAL.workbook = (connection, _load_workbook(connection))
    return held[1]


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
    """Workbook solvents that at least one of the contaminants partitions into.

    Named on the unspecified-STRAP refuse so the caller can see whether
    leaching exists. Not a mode fallback.
    """
    names: list[str] = []
    for solvent in _solvent_names(contaminants):
        if any(_logd_passes(_logd(solvent, item)) for item in contaminants):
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
        identity = lookup[_key(contaminant)]
        miscibility = _miscibility(solvent, contaminant, regime) or {}
        tabulated = _logd(solvent, contaminant)
        overlay = (computed_by_pair or {}).get((identity.key, solvent_key)) or {}
        computed = float(overlay["delta_logd"]) if overlay else None
        if tabulated is not None:
            logd, origin = tabulated, _FIELD_ORIGIN_TABULATED
        elif overlay.get("_serves_logd"):
            logd, origin = computed, _FIELD_ORIGIN_COMPUTED
        else:
            logd = origin = None
        miscible = miscibility.get("miscible")
        all_miscible &= miscible is True
        all_positive &= _logd_passes(logd)
        if logd is not None:
            minimum = logd if minimum is None else min(minimum, logd)
        rows.append({
            **_served_identity(identity),
            "miscible": miscible, "logd": logd,
            "field_origin": origin,
            "tabulated_logd": tabulated,
            "computed_delta_logd": computed,
            "computed_field_origin": overlay.get("field_origin"),
            "computed_reference": overlay.get("reference"),
            "miscibility_regime": miscibility.get("temperature_regime", regime),
        })
    return rows, minimum, all_miscible, all_positive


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
    candidate_solvents: list[str] = []
    unsupported_solvents: list[str] = []
    if explicit_solvents is not None:
        known_solvents = [
            item for item in explicit_solvents if _solvent_in_workbook(item)
        ]
        unsupported_solvents = [
            item for item in explicit_solvents if item not in known_solvents
        ]
        candidate_solvents = known_solvents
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


_MODEL_BASIS = "Zhou workbook miscibility/logD plus grid-first thermodynamic screening proxies from stored values"


def _temperature_range(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "temperature_max_c": _MAX_T if inputs["requested_maximum"] is None else inputs["requested_maximum"],
        "highest_evaluated_temperature_c": _MAX_T if inputs["maximum"] is None else inputs["maximum"],
        "strict_maximum": inputs["strict_maximum"],
    }


def _assessed_contaminants(inputs: dict[str, Any]) -> dict[str, Any]:
    return {
        "contaminants": inputs["supported"],
        "supported_contaminants": inputs["supported"],
        "contaminant_catalog": _contaminant_catalog(inputs["supported"]),
        "n_supported_contaminants": len(inputs["supported"]),
        "unsupported_contaminants": inputs["unsupported"],
    }


def _record_counts(inputs: dict[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    return {
        "stage_count": len(rows),
        "family_record_count": len(rows) * len(inputs["families"]),
        "criterion_record_count": len(rows) * len(inputs["supported"]),
    }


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
        **_temperature_range(inputs),
        "requested_contaminants": inputs["requested"],
        **_assessed_contaminants(inputs),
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
        **_record_counts(inputs, rows),
        "model_basis": _MODEL_BASIS,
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
    computed_by_pair = _index_computed_deltas(inputs.get("computed_deltas"))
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
            computed_by_pair=computed_by_pair,
        )
        target = _polymer_status(inputs["target"], solvent, temperature, inputs)
        other_status = {
            polymer: _polymer_status(polymer, solvent, temperature, inputs)
            for polymer in inputs["others"]
        }
        passes = (
            miscible and positive and not inputs["missing_others"]
            and all(item["status"] not in _UNASSESSABLE_POLYMER | _REJECTED_POLYMER
                    for item in (target, *other_status.values()))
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
    configured_defaults = _at_default_thresholds(inputs, include_precipitation=False)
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
            *(["A computed Δ logD informed this screen; field_origin=computed is not tabulated logD."]
              if informed else []),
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
        if best is None or value > best["target_polymer_solubility_wt_pct"]:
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
    configured_defaults = _at_default_thresholds(inputs, include_precipitation=True)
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
    return tool_success(tool, **_leaching(inputs))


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
    return tool_success(tool, **result)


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
        **_temperature_range(inputs),
        **_assessed_contaminants(inputs),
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
        **_record_counts(inputs, rows),
        provenance=_provenance(),
        model_basis=_MODEL_BASIS,
        warnings=list(dict.fromkeys(leaching["warnings"] + strap["warnings"])),
    )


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
    if not all(_logd_passes(item.get("logd")) for item in hot):
        return done("fail", "contaminant_stays_in_polymer")
    return done("pass", None, contaminant_logd_min=min(float(item["logd"]) for item in hot))
