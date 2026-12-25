"""Compact, deterministic thermodynamic kernel for DISSOLVE."""

from __future__ import annotations

import inspect
import math
import re
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache, wraps
from importlib.resources import files
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence

import duckdb

from .contracts import tool_error

GRID_EXACT = "grid_exact"
SOLUBILITY_MODEL_BASIS = (
    "stored pair-specific values at 5 C nodes from 25 to 160 C; exact lookup only"
)

FITTED_TEMP_MIN_C = 25.0
FITTED_TEMP_MAX_C = 160.0
SENSITIVITY_EXTRAPOLATION_MAX_C = 200.0
EXTENDED_ADMISSION_MIN_BOILING_POINT_C = 25.0


def polymer_label_key(value: str) -> str:
    """Normalize a polymer label only for identity lookup, never as evidence."""
    return re.sub(r"[^A-Z0-9]+", "", str(value).strip().upper())


# The sole cross-capability polymer identity registry. Evidence availability is
# intentionally separate: aliases identify a material; thermodynamic_members
# declares how a generic feed label expands against the stored grid.
POLYMER_IDENTITIES: dict[str, dict[str, tuple[str, ...] | str]] = {
    "ABS": {"aliases": ("acrylonitrile butadiene styrene",)},
    "EVOH": {"aliases": ("ethylene vinyl alcohol", "ethylene-vinyl alcohol")},
    "FEP": {"aliases": ("fluorinated ethylene propylene",)},
    "HDPE": {"aliases": ("high density polyethylene", "high-density polyethylene")},
    "LDPE": {"aliases": ("low density polyethylene", "low-density polyethylene")},
    "NYLON": {
        "aliases": ("nylon", "nylons", "polyamide", "polyamides"),
        "thermodynamic_members": ("NYLON6", "NYLON66"),
        "hsp_family": "polyamides",
    },
    "NYLON6": {
        "aliases": ("nylon 6", "nylon-6", "nylon6", "PA6", "polyamide 6", "polyamide-6"),
    },
    "NYLON11": {"aliases": ("nylon 11", "nylon-11", "nylon11", "PA11", "polyamide 11")},
    "NYLON66": {
        "aliases": (
            "nylon 66", "nylon-66", "nylon66", "nylon 6,6", "nylon-6,6",
            "PA66", "PA 66", "polyamide 66", "polyamide 6,6",
        ),
    },
    "PC": {"aliases": ("polycarbonate",)},
    "PE": {
        "aliases": ("polyethylene",),
        # Owner rule (2026-09-23): PE means LDPE across the whole agent unless the user names HDPE.
        "thermodynamic_members": ("LDPE",),
        "point_default": "LDPE",
    },
    "PEEK": {"aliases": ("polyether ether ketone", "polyetheretherketone")},
    "PES": {"aliases": ("polyethersulfone", "polyether sulfone")},
    "PET": {
        "aliases": (
            "polyethylene terephthalate", "poly(ethylene terephthalate)",
            "polyethylene-terephthalate",
        ),
    },
    "PETG": {"aliases": ("polyethylene terephthalate glycol", "glycol-modified PET")},
    "PLA": {"aliases": ("polylactic acid", "poly(lactic acid)", "polylactide")},
    "PCTFE": {"aliases": ("polychlorotrifluoroethylene",)},
    "PMMA": {"aliases": ("polymethyl methacrylate", "poly(methyl methacrylate)")},
    "POM": {"aliases": ("polyoxymethylene", "acetal")},
    "PP": {"aliases": ("polypropylene",)},
    "PS": {"aliases": ("polystyrene",)},
    "PSU": {"aliases": ("polysulfone",)},
    "PTFE": {"aliases": ("polytetrafluoroethylene",)},
    "PVAC": {"aliases": ("polyvinyl acetate", "poly(vinyl acetate)")},
    "PVDF": {"aliases": ("polyvinylidene fluoride", "poly(vinylidene fluoride)")},
    "PVC": {"aliases": ("polyvinyl chloride", "poly(vinyl chloride)")},
    "PVOH": {"aliases": ("polyvinyl alcohol", "poly(vinyl alcohol)")},
    "SAN": {"aliases": ("styrene acrylonitrile", "styrene-acrylonitrile")},
    # Family nouns resolve through the same authority as exact polymer names.
    # They intentionally have no thermodynamic_members: HSP family evidence is
    # qualitative and must never masquerade as measured solubility coverage.
    "POLYOLEFINS": {
        "aliases": ("polyolefin", "polyolefins"),
        "identity_kind": "family", "hsp_family": "polyolefins",
    },
    "POLYURETHANES": {
        # The grid stores one polyurethane row, labelled PU, with 78 solvents
        # against the other polymers' 990. Registering PU as this family's one
        # represented member keeps the family framing v11 chose while making the
        # stored values reachable; a PU answer is a thinner claim than an LDPE
        # answer and the coverage field says so.
        "aliases": ("polyurethane", "polyurethanes", "PU family", "PU"),
        "thermodynamic_members": ("PU",),
        "identity_kind": "family", "hsp_family": "polyurethanes",
    },
    "ACRYLICS": {
        "aliases": ("acrylic", "acrylics", "acrylic polymers"),
        "identity_kind": "family", "hsp_family": "acrylics",
    },
    "EPOXIES": {
        "aliases": ("epoxy", "epoxies", "epoxy resins"),
        "identity_kind": "family", "hsp_family": "epoxies",
    },
    "CELLULOSE_ESTERS": {
        "aliases": ("cellulose ester", "cellulose esters"),
        "identity_kind": "family", "hsp_family": "cellulose_esters",
    },
    "SILICONES": {
        "aliases": ("silicone", "silicones", "silicone polymers"),
        "identity_kind": "family", "hsp_family": "silicones",
    },
    "POLYESTERS": {
        "aliases": ("polyester", "polyesters"),
        "identity_kind": "family", "hsp_family": "polyesters",
    },
    "STYRENICS": {
        "aliases": ("styrenic", "styrenics", "styrenic polymers"),
        "identity_kind": "family", "hsp_family": "styrenics",
    },
    "VINYL_BARRIER_POLYMERS": {
        "aliases": ("vinyl polymers", "barrier polymers"),
        "identity_kind": "family", "hsp_family": "vinyl_barrier",
    },
    "ENGINEERING_POLYMERS": {
        "aliases": ("engineering polymers",),
        "identity_kind": "family", "hsp_family": "engineering",
    },
    "FLUOROPOLYMERS": {
        "aliases": ("fluoropolymer", "fluoropolymers"),
        "identity_kind": "family", "hsp_family": "fluoropolymers",
    },
}


def _identity_aliases(identity: str) -> tuple[str, ...]:
    record = POLYMER_IDENTITIES[identity]
    return (identity, *(str(item) for item in record.get("aliases", ())))


POLYMER_ALIASES = {
    polymer_label_key(alias): identity
    for identity in POLYMER_IDENTITIES
    for alias in _identity_aliases(identity)
}
# Source-system labels that identify an existing grid solvent but are not
# present in the V12-0 alias table. This label is used by the committed Zhou
# workbook and by the legacy GSK/BioSTEAM registry for methyl ethyl ketone.
SOURCE_SOLVENT_ALIASES = {"2-butanone": "butanone"}

_ASSET = Path(str(files("dissolve").joinpath("data/thermodynamics.duckdb")))
# 2026-12-01: dimethylmethylphosphonate's CAS corrected (765-79-6 -> 756-79-6); see thermodynamic_metadata.
_ASSET_SHA256 = "02a2f6ec8aa6845bf6016ee8e85f4f60120243e08352b0bd076990d37f366b69"
_LOCAL = threading.local()
_QUERY_SOLVENT_SCOPE: ContextVar[tuple[str, str] | None] = ContextVar(
    "dissolve_query_solvent_scope", default=None,
)
COMMON_INTERP_KEYS: frozenset[str] = frozenset((
    "1,2,4-trimethylbenzene", "1,2-dimethylbenzene", "1,3,5-trimethylbenzene",
    "1,3-dioxolan-2-one", "1,4-dimethylbenzene", "1,8-cineole", "1-heptanol",
    "1-hexanol", "1-methoxy-2-acetoxypropane", "1-methoxy2-propanol",
    "1-octanol", "1-pentanol", "2,3-dihydropyran", "2,6-dimethyl-4-heptanone",
    "2-butanol", "2-heptanone", "2-pentanol", "2-propanol", "4-methyl-2-pentanol",
    "4-oh-4-me-2-pentanone", "acetophenone", "acetylacetone", "anisole",
    "benzene", "benzylalcohol", "butanone", "ch2cl2", "chcl3", "chlorobenzene",
    "cyclohexane", "cyclohexanol", "cyclohexanone", "cyclopentanone",
    "di-n-butylether", "diethylcarbonate", "diethyleneglycol",
    "diethyleneglycolmonobutylether", "dimethylformamide", "dimethylsulfoxide",
    "dipentene", "diphenylether", "dodecane", "ethanol", "ethylacetate",
    "glycol", "gvl", "hexane", "isoamylacetate", "isophorone", "isopropylamine",
    "methanol", "methylacetate", "n-butylacetate", "n-heptane", "n-hexylacetate",
    "n-pentylacetate", "octane", "propanol", "propanone", "propylenecarbonate",
    "propyleneglycol", "tert-butanol", "tetrahydrothiophene-1,1-dioxide",
    "tetralin", "thf", "thp", "toluene", "triethylamine", "triethyleneglycol",
))


def get_connection() -> duckdb.DuckDBPyConnection:
    """Return a read-only connection isolated to the calling thread."""
    connection = getattr(_LOCAL, "connection", None)
    if connection is None:
        connection = duckdb.connect(str(_ASSET), read_only=True)
        # Shadow the raw table only in this connection: the asset and its
        # recorded rejection reason remain unchanged.
        catalog = _ASSET.stem.replace('"', '""')
        connection.execute(
            "CREATE TEMP VIEW solubility_grid AS "
            "SELECT * REPLACE ("
            "(is_valid OR invalid_reason = 'exact_100_artifact') AS is_valid"
            ") FROM "
            f'"{catalog}".main.solubility_grid'
        )
        _LOCAL.connection = connection
    return connection


@lru_cache(maxsize=1)
def _grid_pairs() -> dict[tuple[str, str], dict]:
    """Load the unified source grid, retaining filtered-point dispositions."""
    connection = get_connection()

    def pair(polymer: str, solvent: str) -> tuple[str, str]:
        return polymer.strip().upper(), solvent.strip().lower()

    # All points in one list, pair after pair, cut up below: fetching the labels with every point takes far longer.
    points = connection.execute(
        "SELECT temperature_c::DOUBLE, solubility_pct FROM solubility_grid WHERE is_valid "
        "ORDER BY polymer, solvent, temperature_c"
    ).fetchall()
    lookup: dict[tuple[str, str], dict] = {}
    start = 0
    for polymer, solvent, valid_count, source_tables in connection.execute(
        "SELECT polymer, solvent, count(*) FILTER (is_valid), list(DISTINCT source_table) FROM solubility_grid "
        "GROUP BY polymer, solvent ORDER BY polymer, solvent"
    ).fetchall():
        lookup[pair(polymer, solvent)] = {
            "valid_points": tuple(points[start:start + valid_count]),
            "filtered_reasons": {},
            "source_tables": tuple(sorted(source_tables)),
        }
        start += valid_count
    for polymer, solvent, reason, count in connection.execute(
        "SELECT polymer, solvent, coalesce(invalid_reason, 'invalid') AS reason, count(*) FROM solubility_grid "
        "WHERE NOT is_valid GROUP BY polymer, solvent, reason ORDER BY polymer, solvent, min(temperature_c)"
    ).fetchall():
        lookup[pair(polymer, solvent)]["filtered_reasons"][reason] = count
    return lookup


@lru_cache(maxsize=1)
def _aliases() -> dict[str, dict]:
    cursor = get_connection().execute("SELECT * FROM solvent_aliases")
    columns = [item[0] for item in cursor.description]
    return {
        row[0].strip().lower(): dict(zip(columns, row))
        for row in cursor.fetchall()
    }


_TERMINAL_COMPOSITE_LABEL = re.compile(r"^\s*(.+?)\s*\(([^()]{1,24})\)\s*$")


def _resolve_registered_composite_identity(
    name: str, resolve_atom: Callable[[str], Optional[str]],
) -> Optional[str]:
    """Accept ``Name (ACRONYM)`` only when both labels resolve identically."""
    match = _TERMINAL_COMPOSITE_LABEL.fullmatch(str(name))
    if not match:
        return None
    base = resolve_atom(match.group(1))
    acronym = resolve_atom(match.group(2))
    return base if base is not None and base == acronym else None


@lru_cache(maxsize=1)
def _usable_grid_pairs() -> frozenset[tuple[str, str]]:
    """Pairs holding at least one valid stored value. This is the roster.

    v12: what the system says it has is what the grid actually holds. v11
    derived both rosters from ``solubility_coefficients``, so measured grid
    pairs missing from that table were invisible — which is why PU and 205
    solvents could not be reached.
    """
    return frozenset(
        pair for pair, record in _grid_pairs().items()
        if record["valid_points"]
    )


@lru_cache(maxsize=1)
def _available_polymers() -> frozenset[str]:
    return frozenset(polymer for polymer, _ in _usable_grid_pairs())


def get_available_polymers() -> set[str]:
    return set(_available_polymers())


@lru_cache(maxsize=1)
def _available_solvents() -> frozenset[str]:
    return frozenset(solvent for _, solvent in _usable_grid_pairs())


def parse_solvent_scope_token(value: object) -> str:
    """Return ``common`` or ``all``. Raise ``ValueError`` on any other token."""
    if isinstance(value, str):
        token = value.strip().casefold()
        if token in {"common", "all"}:
            return token
    raise ValueError("solvent_scope must be common or all")


def resolve_solvent_scope() -> tuple[str, str]:
    """Precedence: query override → session default → built-in ``all``."""
    query = _QUERY_SOLVENT_SCOPE.get()
    if query is not None:
        return query
    from .session import current_tool_session

    record = current_tool_session()
    stored = record.get("solvent_scope") if isinstance(record, dict) else None
    if isinstance(stored, dict):
        token = stored.get("scope")
        if token in {"common", "all"}:
            return str(token), "session_default"
    return "all", "built_in"


@contextmanager
def bind_query_solvent_scope(query_value: object | None) -> Iterator[None]:
    """Apply a tool-kwarg override for one call. ``None`` leaves session/built-in."""
    if query_value is None:
        yield
        return
    scope = parse_solvent_scope_token(query_value)
    token = _QUERY_SOLVENT_SCOPE.set((scope, "query"))
    try:
        yield
    finally:
        _QUERY_SOLVENT_SCOPE.reset(token)


def active_solvent_universe() -> set[str]:
    """The only intersection of the 990-solvent asset roster with the common set."""
    roster = set(_available_solvents())
    scope, _origin = resolve_solvent_scope()
    if scope == "all":
        return roster
    return roster & COMMON_INTERP_KEYS


def solvent_scope_stamp() -> dict[str, object]:
    scope, origin = resolve_solvent_scope()
    return {
        "solvent_scope": scope,
        "solvent_scope_origin": origin,
        "solvent_scope_n": len(active_solvent_universe()),
    }


def solvents_outside_active_scope(resolved: Sequence[str]) -> list[str]:
    """Return interp keys that resolve in the 990 but are not in the active universe."""
    active = active_solvent_universe()
    return [
        name for name in dict.fromkeys(resolved)
        if name not in active
    ]


def get_available_solvents() -> set[str]:
    return active_solvent_universe()


def resolve_polymer_identity(name: str) -> Optional[str]:
    """Resolve a user label independently of any scientific data source."""
    return POLYMER_ALIASES.get(polymer_label_key(name))


def polymer_identity_labels(name: str) -> tuple[str, ...]:
    """Return canonical and alias labels for one resolved polymer identity."""
    identity = resolve_polymer_identity(name)
    return _identity_aliases(identity) if identity else ()


def hsp_family_for_polymer_query(name: str) -> Optional[str]:
    """Return the HSP family selected by a centrally resolved family noun."""
    identity = resolve_polymer_identity(name)
    if not identity:
        return None
    family = POLYMER_IDENTITIES[identity].get("hsp_family")
    return str(family) if family else None


def expand_polymer_identity(name: str) -> tuple[str, ...]:
    """Return every stored-grid identity represented by a feed label."""
    candidates = _available_polymers()
    identity = resolve_polymer_identity(name)
    if identity is None:
        return ()
    record = POLYMER_IDENTITIES[identity]
    members = tuple(str(item) for item in record.get("thermodynamic_members", (identity,)))
    return tuple(item for item in members if item in candidates)


def resolve_polymer(name: str) -> Optional[str]:
    candidates = _available_polymers()
    identity = resolve_polymer_identity(name)
    if identity in candidates:
        return identity
    expanded = expand_polymer_identity(name)
    if len(expanded) == 1:
        return expanded[0]
    default = POLYMER_IDENTITIES.get(identity or "", {}).get("point_default")
    return str(default) if default in candidates else None


_NAME_ANNOTATIONS = frozenset({"DM"})  # "Trinitrotoluene (TNT) (DM)" ends in a data annotation, not a name


@lru_cache(maxsize=1)
def _property_name_labels() -> dict[str, str]:
    """Labels a property name spells out that no registered alias covers: "N-Methyl-2-Pyrrolidone (NMP)" also answers
    to "N-Methyl-2-Pyrrolidone" and to "NMP". A label two solvents would share is left out."""
    registered = _aliases()
    found: dict[str, Optional[str]] = {}
    for row in registered.values():
        match = _TERMINAL_COMPOSITE_LABEL.fullmatch(str(row.get("property_name") or ""))
        if not match:
            continue
        base, tail = match.group(1).strip(), match.group(2).strip()
        labels = [base.lower()]
        if re.fullmatch(r"[A-Z]{2,6}", tail) and tail not in _NAME_ANNOTATIONS:
            labels.append(tail.lower())
        for label in labels:
            if label in registered:
                continue
            if label in found and found[label] != row.get("interp_key"):
                found[label] = None
            else:
                found.setdefault(label, row.get("interp_key"))
    return {label: key for label, key in found.items() if key}


def _resolve_solvent_atom(name: str) -> Optional[str]:
    """Resolve one exact solvent identity or registered alias without guessing."""
    candidates = _available_solvents()
    normalized = str(name).strip().lower()
    if normalized in _ambiguous_property_identity_labels():
        return None
    resolved: Optional[str] = None
    if normalized in candidates:
        resolved = normalized
    else:
        source_alias = SOURCE_SOLVENT_ALIASES.get(normalized)
        if source_alias in candidates:
            resolved = source_alias
        else:
            registered_alias = _aliases().get(normalized, {}).get("interp_key") or _property_name_labels().get(
                normalized)
            if registered_alias in candidates:
                resolved = str(registered_alias)
    if resolved is None:
        return None

    # A property-table label and a registered model alias must identify the
    # same molecule.  This rejects stale/conflicting aliases instead of
    # returning a valid number for a different CAS identity.
    supplied_identity = identify_known_solvent(normalized)
    if supplied_identity is None:
        return resolved
    resolved_identity = identify_known_solvent(resolved)
    if (
        resolved_identity is None
        or _property_identity_key(supplied_identity)
        != _property_identity_key(resolved_identity)
    ):
        return None
    return resolved


# The cached solvent lookups depend on the name alone, never on the session or its solvent scope. The catalog's own
# keys and labels fit several times over; other names push the oldest entries out.
_SOLVENT_NAME_CACHE = 16_384


@lru_cache(maxsize=_SOLVENT_NAME_CACHE)
def _resolve_solvent_label(label: str) -> Optional[str]:
    direct = _resolve_solvent_atom(label)
    if direct is not None:
        return direct
    return _resolve_registered_composite_identity(label, _resolve_solvent_atom)


def resolve_solvent(name: str) -> Optional[str]:
    return _resolve_solvent_label(str(name))


def resolve_names(polymer: str, solvent: str) -> tuple[Optional[str], Optional[str]]:
    return resolve_polymer(polymer), resolve_solvent(solvent)


@lru_cache(maxsize=_SOLVENT_NAME_CACHE)
def canonical_solvent_name(name: str) -> str:
    """Return the user-facing property-database name for a grid solvent."""
    resolved = resolve_solvent(name) or name.strip().lower()
    alias = _aliases().get(resolved, {})
    return str(alias.get("property_name") or resolved.title())


def solvent_identity_labels(name: str) -> tuple[str, ...]:
    """Return every registered label for one grid solvent identity."""
    resolved = resolve_solvent(name)
    if not resolved:
        return ()
    labels = {resolved, canonical_solvent_name(resolved)}
    labels.update(alias for alias, row in _aliases().items() if row.get("interp_key") == resolved)
    return tuple(sorted(labels, key=lambda item: (-len(item), item.casefold())))


def _unavailable_grid_result(
    temperature_c: float,
    pair: dict,
    reason: str,
) -> dict:
    return {
        "available": False,
        "solubility_pct": None,
        "temperature_c": float(temperature_c),
        "unavailable_reason": reason,
        "grid_valid_point_count": len(pair["valid_points"]),
        "grid_filtered_point_count": sum(pair["filtered_reasons"].values()),
        "grid_filtered_reasons": dict(pair["filtered_reasons"]),
        "grid_source_tables": list(pair["source_tables"]),
    }


@lru_cache(maxsize=524_288)
def get_solubility_result(
    polymer: str,
    solvent: str,
    temperature_c: float,
) -> dict:
    """Return one measured grid value, or a typed refusal.

    A temperature between stored nodes is refused rather than estimated.
    """
    requested_temperature_c = float(temperature_c)
    grid_pair = _grid_pairs().get(resolve_names(polymer, solvent))
    if grid_pair is None:
        return {
            "available": False,
            "solubility_pct": None,
            "temperature_c": requested_temperature_c,
            "unavailable_reason": "pair_not_found",
        }
    valid_points: tuple[tuple[float, float], ...] = grid_pair["valid_points"]
    if not valid_points:
        return _unavailable_grid_result(
            requested_temperature_c, grid_pair, "all_grid_points_filtered",
        )
    grid_min_c, grid_max_c = valid_points[0][0], valid_points[-1][0]
    exact = None
    if grid_min_c <= requested_temperature_c <= grid_max_c:
        exact = next((
            point for point in valid_points
            if math.isclose(
                point[0], requested_temperature_c,
                rel_tol=0.0, abs_tol=1e-9,
            )
        ), None)
    if exact is None:
        return {
            **_unavailable_grid_result(
                requested_temperature_c, grid_pair,
                "above_retained_grid_range" if requested_temperature_c > grid_max_c
                else "temperature_not_a_grid_node",
            ),
            "source_grid_temperature_range_c": [grid_min_c, grid_max_c],
        }
    return {
        "available": True,
        "solubility_pct": exact[1],
        "temperature_c": requested_temperature_c,
        "source_temperatures_c": [exact[0]],
        "grid_valid_point_count": len(valid_points),
        "grid_filtered_point_count": sum(
            grid_pair["filtered_reasons"].values()
        ),
        "grid_source_tables": list(grid_pair["source_tables"]),
        "source_grid_temperature_range_c": [grid_min_c, grid_max_c],
    }


def has_solubility_pair(polymer: str, solvent: str) -> bool:
    resolved_polymer, resolved_solvent = resolve_names(polymer, solvent)
    if not resolved_polymer or not resolved_solvent:
        return False
    return (resolved_polymer, resolved_solvent) in _usable_grid_pairs()


@lru_cache(maxsize=262_144)
def get_solubility(
    polymer: str,
    solvent: str,
    temperature_c: float,
) -> Optional[float]:
    result = get_solubility_result(polymer, solvent, temperature_c)
    value = result.get("solubility_pct")
    return float(value) if result.get("available") and value is not None else None


@lru_cache(maxsize=1)
def _grid_nodes() -> tuple[float, ...]:
    """The temperatures the asset actually stores. Read once, never asserted."""
    return tuple(float(row[0]) for row in get_connection().execute(
        "SELECT DISTINCT temperature_c FROM solubility_grid ORDER BY 1"
    ).fetchall())


@lru_cache(maxsize=1)
def _solvent_rows() -> dict[str, int]:
    """The row of each catalog solvent in the _solubility_table arrays."""
    return {solvent: row for row, solvent in enumerate(sorted(_available_solvents()))}


@lru_cache(maxsize=32)
def _solubility_table(polymer: str) -> Any:
    """One stored polymer's values as a read-only numpy array: a row per catalog solvent, a column per grid node, NaN
    where the grid holds no usable value. A screen of the whole catalog reads this instead of one record per cell."""
    import numpy as np

    rows = _solvent_rows()
    columns = {node: column for column, node in enumerate(_grid_nodes())}
    table = np.full((len(rows), len(columns)), np.nan)
    for (member, solvent), record in _grid_pairs().items():
        if member == polymer:
            for temperature, value in record["valid_points"]:
                table[rows[solvent], columns[temperature]] = value
    table.flags.writeable = False
    return table


def _solubility_values(polymer: str, solvents: Sequence[str], temperatures: Sequence[float]) -> Any:
    """The _solubility_table values of these catalog solvents (rows) at these grid nodes (columns)."""
    import numpy as np

    rows, nodes = _solvent_rows(), _grid_nodes()
    return _solubility_table(polymer)[np.ix_(
        [rows[solvent] for solvent in solvents], [nodes.index(temperature) for temperature in temperatures],
    )]


def _nearest_nodes(temperature: float) -> list[float]:
    """Return the stored grid nodes immediately bracketing one temperature."""
    nodes = _grid_nodes()
    below = [node for node in nodes if node <= temperature]
    above = [node for node in nodes if node >= temperature]
    nearest = [
        node for node in (
            below[-1] if below else None,
            above[0] if above else None,
        )
        if node is not None
    ]
    return list(dict.fromkeys(nearest))


def _temperature_grid(start: float, end: float, step: float, strict: bool = False) -> list[float]:
    """Return the stored grid nodes inside the requested bounds. Every range sweep goes through here.

    v12: a sweep may only visit temperatures the grid holds. v11 anchored the
    sweep to ``start`` and stepped from there, so a bound one degree off a node
    produced a list of temperatures with no stored value — every point
    interpolated. With interpolation gone those points return nothing, and a
    screen that evaluated nothing reported "no candidate qualified" rather than
    "nothing was evaluable".

    Snapping is inward only: every temperature returned is a node with a stored
    value, and none lies outside the requested bounds. An empty result is the
    caller's cue to refuse, which every call site already does.
    """
    if end < start:
        return []
    lower, upper = float(start), float(end)
    inside = [
        node for node in _grid_nodes()
        if node >= lower - 1e-9
        and (node < upper - 1e-9 if strict else node <= upper + 1e-9)
    ]
    stride = max(1, int(round(float(step) / 5.0)))
    return inside[::stride]


def get_solubility_curve(
    polymer: str,
    solvent: str,
    t_start_c: float = 25.0,
    t_end_c: float = 160.0,
    t_step_c: float = 5.0,
) -> list[dict]:
    resolved_polymer, resolved_solvent = resolve_names(polymer, solvent)
    if not resolved_polymer or not resolved_solvent:
        return []
    temperatures = _temperature_grid(t_start_c, t_end_c, t_step_c)
    rows = []
    for temperature in temperatures:
        result = get_solubility_result(
            resolved_polymer, resolved_solvent, temperature,
        )
        if not result.get("available"):
            continue
        rows.append({
            "temperature": temperature,
            "solubility": float(result["solubility_pct"]),
            "source_grid_temperature_range_c": result.get(
                "source_grid_temperature_range_c",
            ),
        })
    return rows


def get_available_solvents_for_polymer(polymer: str) -> set[str]:
    resolved = resolve_polymer(polymer)
    if not resolved:
        return set()
    active = active_solvent_universe()
    return {
        solvent for (candidate, solvent) in _usable_grid_pairs()
        if candidate == resolved and solvent in active
    }


def _property_identity_key(row: dict) -> tuple[str, str]:
    """Return the strongest locally available identity key for one row."""
    cas_number = str(row.get("cas_number") or "").strip().lower()
    if cas_number:
        return "cas_number", cas_number
    cosmobase_name = str(row.get("cosmobase_name") or "").strip().lower()
    if cosmobase_name:
        return "cosmobase_name", cosmobase_name
    return "solvent_name", str(row.get("solvent_name") or "").strip().lower()


@lru_cache(maxsize=1)
def _property_identity_index() -> tuple[dict[str, dict], frozenset[str]]:
    """Index exact property identities and expose labels with conflicting CAS."""
    cursor = get_connection().execute(
        "SELECT * FROM solvent_data ORDER BY source_row"
    )
    columns = [item[0] for item in cursor.description]
    candidates: dict[str, dict[tuple[str, str], dict]] = {}
    for values in cursor.fetchall():
        row = dict(zip(columns, values))
        identity_key = _property_identity_key(row)
        for value in (
            row.get("solvent_name"),
            row.get("cosmobase_name"),
            row.get("cas_number"),
        ):
            key = str(value or "").strip().lower()
            if key:
                candidates.setdefault(key, {}).setdefault(identity_key, row)
    ambiguous = frozenset(
        label for label, rows in candidates.items() if len(rows) > 1
    )
    unambiguous = {
        label: next(iter(rows.values()))
        for label, rows in candidates.items()
        if len(rows) == 1
    }
    return unambiguous, ambiguous


def _property_identity_rows() -> dict[str, dict]:
    """Return exact, unambiguous property identities without model claims."""
    return _property_identity_index()[0]


def _ambiguous_property_identity_labels() -> frozenset[str]:
    return _property_identity_index()[1]


def identify_known_solvent(name: str) -> Optional[dict]:
    """Return an exact unambiguous identity independently of model scope."""
    normalized = str(name).strip().lower()
    if normalized in _ambiguous_property_identity_labels():
        return None
    alias = _aliases().get(normalized, {})
    candidates = (
        normalized,
        alias.get("property_name"),
        alias.get("bp_db_key"),
        alias.get("cas_number"),
    )
    for candidate in candidates:
        key = str(candidate or "").strip().lower()
        if key in _ambiguous_property_identity_labels():
            continue
        row = _property_identity_rows().get(key)
        if row is not None:
            return {
                "solvent_name": row.get("solvent_name"),
                "cosmobase_name": row.get("cosmobase_name"),
                "cas_number": row.get("cas_number"),
            }
    return None


def get_fitted_solvent_status(name: str) -> str:
    """Classify stored-grid availability independently from chemical identity."""
    return "unavailable" if resolve_solvent(name) is None else "available"


@lru_cache(maxsize=1)
def get_property_solvent_record_count() -> int:
    """Return property-record cardinality, which is not a model denominator."""
    return int(
        get_connection().execute("SELECT COUNT(*) FROM solvent_data").fetchone()[0]
    )


@lru_cache(maxsize=1)
def _solvent_admission_rows() -> dict[str, dict]:
    """Return the governed admission records by grid solvent key."""
    cursor = get_connection().execute(
        "SELECT * FROM solvent_admission_data ORDER BY interp_key"
    )
    columns = [item[0] for item in cursor.description]
    return {
        str(row[0]).strip().lower(): dict(zip(columns, row))
        for row in cursor.fetchall()
    }


def get_solvent_admission_record(solvent: str) -> dict[str, object]:
    """Return the governed admission record behind one grid solvent label."""
    resolved = resolve_solvent(solvent) or str(solvent).strip().lower()
    return dict(_solvent_admission_rows().get(resolved, {}))


@lru_cache(maxsize=_SOLVENT_NAME_CACHE)
def _ghs_signal_word(solvent: str) -> str:
    resolved = resolve_solvent(solvent) or solvent.strip().lower()
    row = _solvent_admission_rows().get(resolved, {})
    return str(row.get("ghs_signal_word") or "").strip() or "unknown"


def get_solvent_hazard_framing(solvent: str) -> dict[str, object]:
    """Return a total GHS decision for a thermodynamic candidate.

    Missing signal words are represented as ``unknown`` rather than as an
    absent or implicitly safe value.  Danger and unknown both carry an
    explicit framing requirement for downstream prose.
    """
    return {"ghs_signal_word": _ghs_signal_word(str(solvent))}


@lru_cache(maxsize=1)
def get_solvent_catalog_provenance() -> dict[str, object]:
    """Describe the deterministic admission guards beside every discovery result."""
    metadata = dict(get_connection().execute(
        "SELECT key, value FROM thermodynamic_metadata "
        "WHERE key LIKE 'extended_%'"
    ).fetchall())
    admitted = int(metadata.get("extended_admitted_solvent_count", "0"))
    result: dict[str, object] = {
        "fitted_solvent_count": len(_available_solvents()),
        "extended_admitted_solvent_count": admitted,
        "admission_guards": {
            "boiling_point_required": True,
            "minimum_boiling_point_c": EXTENDED_ADMISSION_MIN_BOILING_POINT_C,
            "cas_required": True,
            "hazard_lookup": "resolved",
            "ghs_unknown_is_safe": False,
        },
    }
    return result


def _property(solvent: str, field: str) -> Optional[float]:
    normalized = solvent.strip().lower()
    if normalized in _ambiguous_property_identity_labels():
        return None
    resolved = resolve_solvent(solvent)
    alias = _aliases().get(normalized, {}) or _aliases().get(resolved or "", {})
    candidates = (
        normalized,
        resolved,
        alias.get("interp_key"),
        alias.get("property_name"),
        alias.get("bp_db_key"),
    )
    for candidate in candidates:
        row = (
            _property_identity_rows().get(str(candidate).strip().lower())
            if candidate else None
        )
        value = row.get(field) if row else None
        if value is not None and not math.isnan(float(value)):
            return float(value)
    if field == "boiling_point_c":
        admission = _solvent_admission_rows().get(resolved or normalized, {})
        value = admission.get("boiling_point_c")
        if value is not None and not math.isnan(float(value)):
            return float(value)
    return None


@lru_cache(maxsize=_SOLVENT_NAME_CACHE)
def get_boiling_point(solvent: str) -> Optional[float]:
    return _property(solvent, "boiling_point_c")


# --- tools: Model-selectable deterministic thermodynamic tools.


def _with_solvent_scope(fn: Callable[..., str]) -> Callable[..., str]:
    """Bind optional ``solvent_scope`` for one tool call. Does not swallow ``_InputError``."""

    @wraps(fn)
    def wrapped(*args: Any, solvent_scope: Any = None, **kwargs: Any) -> str:
        try:
            if solvent_scope is not None:
                parse_solvent_scope_token(solvent_scope)
        except ValueError:
            return tool_error(
                fn.__name__,
                "solvent_scope must be common or all.",
                error_code="invalid_solvent_scope",
                requested=solvent_scope,
            )
        with bind_query_solvent_scope(solvent_scope):
            return fn(*args, **kwargs)

    signature = inspect.signature(fn)
    if "solvent_scope" not in signature.parameters:
        extra = inspect.Parameter(
            "solvent_scope",
            inspect.Parameter.KEYWORD_ONLY,
            default=None,
            annotation=Optional[str],
        )
        wrapped.__signature__ = signature.replace(
            parameters=(*signature.parameters.values(), extra),
        )
    return wrapped


def _require_solvents_in_scope(resolved: Sequence[str]) -> None:
    outside = solvents_outside_active_scope(list(resolved))
    if outside:
        raise _InputError(
            "solvent_not_in_scope", "Solvent(s) not in the active solvent scope: " + ", ".join(outside),
            solvents=outside,
            remedy=("These are outside the default screening set, not unknown. When the user named them, repeat this "
                    "call with solvent_scope='all'."),
            **solvent_scope_stamp(),
        )


class _InputError(ValueError):
    """A caller-visible validation failure with structured detail."""

    def __init__(self, code: str, message: str, **detail: Any) -> None:
        super().__init__(message)
        self.code = code
        self.detail = detail


def _answers_refusals(fn: Callable[..., str]) -> Callable[..., str]:
    """Turn an _InputError raised anywhere in a tool into that tool's refusal."""

    @wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> str:
        try:
            return fn(*args, **kwargs)
        except _InputError as error:
            return tool_error(fn.__name__, str(error), error_code=error.code, **error.detail)

    return wrapped


def _polymer_ambiguity_detail(
    value: object, field: str,
) -> dict[str, Any] | None:
    """Describe a known family only when a scalar boundary needs one member."""
    supplied = str(value or "").strip()
    members = expand_polymer_identity(supplied)
    if len(members) <= 1:
        return None
    return {
        "supplied_polymer": supplied,
        "polymer_field": field,
        "polymer_members": list(members),
    }


def _require_point_polymer(value: object, field: str) -> None:
    """Refuse a family name where one polymer is needed."""
    detail = _polymer_ambiguity_detail(value, field)
    if detail is not None:
        raise _InputError("ambiguous_polymer", f"{field} names a polymer family; choose one member.", **detail)


def _polymer_ambiguity_error(
    tool: str, value: object, field: str,
) -> str | None:
    """Return the shared scalar-family refusal, or None for a point identity."""
    try:
        _require_point_polymer(value, field)
    except _InputError as error:
        return tool_error(tool, str(error), error_code=error.code, **error.detail)
    return None


def _table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Render a compact deterministic table artifact, never conversational prose."""
    if not rows:
        return ""
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "|" + "|".join("---" for _ in headers) + "|",
        *("| " + " | ".join(str(value) for value in row) + " |" for row in rows),
    ])


def _solvent_resolution_detail(solvent_name: str) -> dict[str, Any]:
    """Describe one unresolved model identity without collapsing its cause."""
    identity = identify_known_solvent(solvent_name)
    model_status = get_fitted_solvent_status(solvent_name)
    identity_status = "not_found" if identity is None else "known_without_grid_values"
    return {
        "solvent_name": solvent_name,
        "solvent_identity_status": identity_status,
        "fitted_model_status": model_status,
        "known_solvent_identity": identity,
    }


def _unknown_solvents(solvent_names: Sequence[str]) -> _InputError:
    """The refusal for names that resolve to no catalog solvent, with what is known about each."""
    unsupported = list(dict.fromkeys(str(item) for item in solvent_names))
    details = [_solvent_resolution_detail(item) for item in unsupported]
    return _InputError(
        "unknown_solvents", "Unsupported solvent(s): " + ", ".join(unsupported),
        unsupported_solvents=unsupported,
        unsupported_solvent_details=details,
        **(details[0] if len(details) == 1 else {}),
        available_count=len(_available_solvents()),
    )


def _finite_optional(value: object, field: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise _InputError(
            f"invalid_{field}", f"{field} must be a finite number or null.",
            field=field, supplied_value=value,
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise _InputError(
            f"invalid_{field}", f"{field} must be a finite number or null.",
            field=field, supplied_value=value,
        ) from error
    if not math.isfinite(number):
        raise _InputError(
            f"non_finite_{field}", f"{field} must be finite.",
            field=field, supplied_value=value,
        )
    return number


def _page_integer(value: object, field: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise _InputError(
            f"invalid_{field}", f"{field} must be a {qualifier} integer.",
            field=field, supplied_value=value,
        )
    return value


def _top_k(value: int) -> int:
    try:
        return max(1, min(int(value), 50))
    except (TypeError, ValueError):
        return 10


def _unique_names(values: Sequence[str]) -> list[str]:
    result, seen = [], set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            result.append(text)
            seen.add(key)
    return result


def _grid_polymers(labels: Sequence[str]) -> tuple[list[str], list[str]]:
    """The stored-grid polymers these feed labels stand for, each once, and the labels that stand for none."""
    names: dict[str, None] = {}
    unsupported: list[str] = []
    for label in labels:
        members = expand_polymer_identity(label)
        if not members:
            unsupported.append(label)
        names.update(dict.fromkeys(members))
    return list(names), unsupported


def _grid_solvents(labels: Sequence[str]) -> tuple[list[str], list[str]]:
    """The catalog solvents these labels name, each once, and the labels that name none."""
    keys: dict[str, None] = {}
    unsupported: list[str] = []
    for label in labels:
        resolved = resolve_solvent(label)
        if resolved is None:
            unsupported.append(label)
        else:
            keys[resolved] = None
    return list(keys), unsupported


def _retained_limit(value: object) -> float | None:
    """max_retained_pct as a number; None leaves the limit off."""
    if value is None:
        return None
    try:
        limit = float(value)
    except (TypeError, ValueError):
        limit = math.nan
    if not math.isfinite(limit) or limit < 0:
        raise _InputError("invalid_max_retained_pct", "max_retained_pct must be a finite wt% of at least 0.")
    return limit


def _temperature_scope(minimum_supplied: bool, maximum_supplied: bool) -> str:
    """Which temperature bounds the caller gave."""
    if minimum_supplied:
        return "user_bounded" if maximum_supplied else "user_min_to_grid_max"
    return "grid_min_to_user_max" if maximum_supplied else "full_stored_grid_domain"


def normalize_feed_composition(
    supplied: Optional[dict[str, float]], polymers: list[str],
) -> Optional[dict[str, float]]:
    if supplied is None:
        return None
    if not isinstance(supplied, dict) or not supplied:
        raise _InputError(
            "invalid_feed_composition", "feed_mass_fractions must map every feed polymer to a fraction or percent",
        )
    resolved: dict[str, float] = {}
    for name, raw in supplied.items():
        supplied_polymer = str(name).strip()
        _require_point_polymer(supplied_polymer, "feed_mass_fractions")
        members = expand_polymer_identity(supplied_polymer)
        polymer = members[0] if members else resolve_polymer(supplied_polymer)
        try:
            value = float(raw)
        except (TypeError, ValueError) as error:
            raise _InputError("invalid_feed_composition", str(error)) from None
        if polymer is None or not math.isfinite(value) or value <= 0:
            raise _InputError(
                "invalid_feed_composition", "feed_mass_fractions contains an unknown polymer or invalid value",
            )
        resolved[polymer] = resolved.get(polymer, 0.0) + value
    if set(resolved) != set(polymers):
        raise _InputError(
            "invalid_feed_composition", "feed_mass_fractions must cover exactly the screened feed polymers",
        )
    total = sum(resolved.values())
    if abs(total - 100.0) <= 0.01:
        resolved = {key: value / 100.0 for key, value in resolved.items()}
    elif abs(total - 1.0) > 0.0001:
        raise _InputError("invalid_feed_composition", "feed_mass_fractions must sum to 1 or 100")
    return resolved


def _atmospheric_exclusion_counts() -> dict[str, int]:
    """Return the shared, explicit vocabulary for screen exclusions: the atmospheric ones, and a solvent left out
    because a retained polymer has no stored value there (it cannot be shown to stay intact)."""
    return {
        "excluded_for_missing_boiling_point": 0,
        "excluded_for_boiling_point": 0,
        "excluded_for_missing_retained_value": 0,
    }


def _atmospheric_exclusion_reason(
    boiling_point_c: Optional[float],
    temperature_c: float,
) -> Optional[str]:
    """Distinguish absent data from operation at or above a known boiling point."""
    if boiling_point_c is None:
        return "excluded_for_missing_boiling_point"
    if temperature_c >= boiling_point_c:
        return "excluded_for_boiling_point"
    return None


def _atmospheric_exclusion_applies(
    reason: Optional[str],
    require_atmospheric: Optional[bool],
) -> bool:
    """Apply the tri-state policy without treating missing data as a property."""
    if reason is None or require_atmospheric is False:
        return False
    if require_atmospheric is True:
        return True
    return reason == "excluded_for_boiling_point"


def _excluded_at_every_temperature(
    temperatures: Sequence[float], boiling_point_c: Optional[float], require_atmospheric: Optional[bool],
) -> Optional[str]:
    """Why the boiling-point rule leaves a solvent out at all of these temperatures, or None when one remains."""
    reasons = [_atmospheric_exclusion_reason(boiling_point_c, temperature) for temperature in temperatures]
    if all(_atmospheric_exclusion_applies(reason, require_atmospheric) for reason in reasons):
        return reasons[0]
    return None


def _lowest_qualifying(
    temperatures: Sequence[float], boiling_point_c: Optional[float], require_atmospheric: Optional[bool],
    qualify: Callable[[float], Any],
) -> tuple[Optional[float], Any, Optional[str]]:
    """The lowest temperature where qualify(temperature) is not None and the boiling-point rule lets the solvent in,
    with what qualify returned there. When there is none, the third item says why the rule left out a temperature that
    did qualify; it is None too when no temperature qualified."""
    exclusion = None
    for temperature in temperatures:
        found = qualify(temperature)
        if found is None:
            continue
        reason = _atmospheric_exclusion_reason(boiling_point_c, temperature)
        if not _atmospheric_exclusion_applies(reason, require_atmospheric):
            return temperature, found, None
        exclusion = reason
    return None, None, exclusion


def _atmospheric_filter_policy_name(
    require_atmospheric: Optional[bool],
) -> str:
    """Name the caller-visible meaning of the tri-state atmospheric option."""
    if require_atmospheric is True:
        return "strict_exclude_unknown_and_known_too_low"
    if require_atmospheric is False:
        return "off"
    return "default_keep_unknown_exclude_known_too_low"


def pressure_basis(require_atmospheric: Optional[bool]) -> str:
    """Say in words which pressure a result assumed. require_atmospheric is echoed as sent, and an echoed null (the
    1 atm default) was read by agents as 'pressure allowed' (2026-10-15 benchmark: 4 of 6 failed answers to one
    question said pressure was allowed while every condition above a boiling point had been excluded)."""
    if require_atmospheric is False:
        return ("Pressure allowed: conditions at or above a solvent's normal boiling point were kept "
                "(liquid under pressure).")
    if require_atmospheric is True:
        return ("1 atm, strict: conditions at or above a solvent's normal boiling point were excluded, and so were "
                "solvents without a recorded boiling point.")
    return ("1 atm (the default): conditions at or above a solvent's normal boiling point were excluded; solvents "
            "without a recorded boiling point were kept. To allow operation under pressure, send "
            "require_atmospheric false.")


