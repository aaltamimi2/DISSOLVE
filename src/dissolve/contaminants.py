"""The PlastChem partitioning tools, and what they share with the screens of the curated workbook (contaminant_workbook):
the workbook's connection and solvent names, the polymer's state in a solvent, and how a log10 value is shown."""

from __future__ import annotations

import math
import threading
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import duckdb

from . import contaminant_search
from . import thermodynamics as thermo
from .contracts import tool_error, tool_success
from .plastchem_store import (
    _LOGP_GRID_C, _MISCIBLE_BASIS, _boiling_points, _family_table, _key, _logp_at, _not_promoted, _plastchem,
    _requested, _resolve_plastchem, _temperature_release,
)

_ASSET = Path(str(files("dissolve").joinpath("data/contaminants.duckdb")))
_ASSET_SHA256 = "866d769b6a140bf289c5036fd5c0d7d2b6f424cb7994e71c76e16a1a1d9a4c5f"
_LOCAL = threading.local()
_DEFAULT_SWELLING_MIN = 1.0
_DEFAULT_SWELLING_MAX = 10.0
_DEFAULT_DISSOLUTION_MIN = 10.0
_DEFAULT_PRECIPITATION_THRESHOLD = 1.0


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


_NOT_AT_LISTED = 50  # contaminants named when the temperature extension lacks more; all are counted
_PLASTCHEM_THRESHOLDS = default_thresholds(include_precipitation=False)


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


def lookup_plastchem_contaminants(contaminants: str | list[str], solvent: str | None = None,
                                  temperature_c: float = 25.0, require_atmospheric: Optional[bool] = None) -> str:
    """Look up PlastChem contaminants by name, CAS number, InChIKey, abbreviation or family (phthalates, antioxidants, ...): each one's name, CAS number, InChIKey, SMILES, molecular weight and families, and whether the openCOSMO-RS release computed it; with a solvent, also its miscibility with that solvent and its logP between the solvent and every polymer at temperature_c (25-160 °C in 5 °C steps, default 25; a solvent that boils at or below it is refused unless require_atmospheric is false, for the liquid under pressure), no polymer needed (to rank every solvent for one polymer at once, call screen_contaminant_partitioning without a solvent)."""
    tool = "lookup_plastchem_contaminants"
    con = _plastchem()
    if con is None:
        return _not_promoted(tool)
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
    tool = "screen_contaminant_partitioning"
    con = _plastchem()
    if con is None:
        return _not_promoted(tool)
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
