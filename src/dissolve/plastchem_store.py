"""The promoted PlastChem release: its files, the names it answers to, and its logP at other temperatures.

Every PlastChem contaminant the openCOSMO-RS campaign accepted is partitioned between each campaign polymer and each
panel solvent (neutral species, 298.15 K) and checked for liquid-liquid miscibility with each solvent at room
temperature and at the workbook's high temperature. plastchem_release builds the files from a sealed release; this
module only reads them, for the screens (contaminants) and the structure search (contaminant_search). Until a release is
there, each tool refuses with plastchem_data_unavailable."""

from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import duckdb

from .contracts import tool_error

_LOCAL = threading.local()
_PLASTCHEM_ASSET = Path(str(files("dissolve").joinpath("data/plastchem_opencosmo.duckdb")))
_PLASTCHEM_FAMILIES = Path(str(files("dissolve").joinpath("data/plastchem_families.json")))
# The temperature extension: the same partition, same surfaces and polymer ensembles, at 25-160 °C in 5 °C steps, packed
# by plastchem_release.promote_temperature_release. 25 °C is still read from the asset above.
_PLASTCHEM_TEMPERATURE_ASSET = Path(str(files("dissolve").joinpath("data/plastchem_partition_by_temperature.parquet")))
_LOGP_GRID_C = tuple(range(25, 165, 5))
_SERVED_CONVENTION = "normalized"  # the owner's choice; the other convention, "existing", is stored beside it
_MISCIBLE_BASIS = "15 wt%"  # the miscibility cutoff; its basis, wt%, is the owner's choice


def _key(value: Any) -> str:
    return " ".join(str(value or "").strip().casefold().split())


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


def _not_promoted(tool: str) -> str:
    return tool_error(tool, "The PlastChem contaminant release has not been promoted into DISSOLVE yet.",
                      error_code="plastchem_data_unavailable")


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


def _items(value: Any, split: Callable[[str], Iterable[str]] = lambda text: text.split(",")) -> list[str]:
    """The items of a list argument: a list, an array that the provider sent as a JSON string, or text to split."""
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            parsed = None
        value = parsed if isinstance(parsed, list) else split(value)
    return [text for item in (() if value is None else value) if (text := str(item).strip())]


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
                "SELECT name || ' (' || inchikey || ')' FROM contaminants WHERE id IN (SELECT unnest(?)) ORDER BY id",
                [hits]).fetchall()]
        elif hits:
            chosen.append(hits[0])
        else:
            unknown.append(str(item))
    return chosen, families, unknown, ambiguous


def _known_aliases(names: Iterable[str]) -> set[str]:
    """The names, folded, that the release knows a contaminant by, computed or not."""
    con = _plastchem()
    folded = sorted(set(map(_key, names)))
    if con is None or not folded:
        return set()
    return {row[0] for row in con.execute(
        "SELECT alias FROM aliases WHERE alias IN (SELECT unnest(?))", [folded]).fetchall()}


def _in_plastchem(names: Sequence[str]) -> list[str]:
    """The names the PlastChem screen computes, contaminants or families. A workbook screen that refuses them says so,
    so the agent can turn to it."""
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
    """The panel solvents' normal boiling points (°C) the cut was flagged with: the curated workbook's, which the served
    miscibility's high-temperature regime also uses."""
    return json.loads(release[1].get("solvent_boiling_points_c") or "{}")
