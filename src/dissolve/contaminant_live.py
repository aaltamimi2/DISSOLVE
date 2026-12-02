"""Live openCOSMO-RS partition coefficients: logP(solvent/polymer) at any temperature, computed on request.

The stored release tabulates logP at 25-160 °C in 5 °C steps and never interpolates, so a question at 108 °C is
refused by screen_contaminant_partitioning. This tool computes the value instead, by the release's own numerical path
(campaigns/plastchem-hpc/scripts/temperature_worker.py + temperature_campaign.release): the served contaminant surface,
the panel-solvent surfaces and the polymer conformer ensemble, openCOSMO-RS 24a at infinite dilution with a
pure-component reference, the Boltzmann-weighted ensemble ("normalized") and the concentration basis. On grid
temperatures it reproduces the stored values to their 0.01 rounding. No DFT is run: surfaces are temperature
independent. The calculation runs in the isolated COSMO interpreter (DISSOLVE_COSMO_PYTHON), as ln_gamma_worker does.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Optional

from . import contaminants as _c
from . import thermodynamics as thermo
from .contracts import tool_error, tool_success
from .cosmo_logp import _cosmo_python

TOOL = "compute_contaminant_partition_live"
_WORKER = Path(__file__).resolve().parent / "cosmo_workers" / "partition_live_worker.py"
_ROOT = Path(__file__).resolve().parents[2]
_SURFACES = _ROOT / "campaigns/plastchem-hpc/opencosmo-outputs/opencosmo-outputs/MANIFEST.tsv"
_MAX_CONTAMINANTS = 25


def compute_contaminant_partition_live(
    polymer: str,
    contaminants: str | list[str],
    temperature_c: float,
    solvent: str | list[str] | None = None,
) -> str:
    """Compute logP(solvent/polymer) for named PlastChem contaminants live with openCOSMO-RS 24a at any temperature (use it when screen_contaminant_partitioning refuses a temperature off its 25-160 °C 5 °C grid, or to verify a stored value); same surfaces, polymer ensembles and method as the stored release; leave solvent out to rank all 32 panel solvents; positive logP favors the solvent."""
    value = _c._finite(temperature_c)
    if value is None or not (-50.0 <= value <= 250.0):
        return tool_error(TOOL, "Temperature must be a finite number of °C between -50 and 250.",
                          error_code="invalid_temperature")
    python = _cosmo_python()
    if not python.is_file() or not _WORKER.is_file() or not _SURFACES.is_file():
        return tool_error(TOOL, "Live COSMO calculation is unavailable: needs openCOSMO-RS in DISSOLVE_COSMO_PYTHON "
                                "and the campaign surfaces (campaigns/plastchem-hpc/opencosmo-outputs).",
                          error_code="live_cosmo_unavailable", cosmo_python=str(python))
    con = _c._plastchem()
    if con is None:
        return tool_error(TOOL, "The PlastChem release is not available.", error_code="release_missing")
    product = thermo.resolve_polymer(polymer) or str(polymer).strip().upper()
    mapped = con.execute("SELECT campaign, conformers FROM polymers WHERE product = ?", [product]).fetchone()
    if mapped is None:
        known = [row[0] for row in con.execute("SELECT product FROM polymers ORDER BY 1").fetchall()]
        return tool_error(TOOL, f"No polymer model for {polymer}.", error_code="polymer_not_in_release",
                          available_polymers=known)
    requested = _c._requested(contaminants)
    chosen, _families, unknown, ambiguous = _c._resolve_plastchem(con, requested)
    if not chosen:
        return tool_error(TOOL, "None of the named contaminants is a computed PlastChem structure.",
                          error_code="contaminant_not_found", unsupported_contaminants=unknown,
                          ambiguous_contaminants=ambiguous)
    if len(chosen) > _MAX_CONTAMINANTS:
        return tool_error(TOOL, f"At most {_MAX_CONTAMINANTS} contaminants per live calculation.",
                          error_code="too_many_contaminants", requested=len(chosen))
    ident = con.execute("SELECT id, inchikey, name FROM contaminants WHERE computed AND id IN "
                        "(SELECT unnest(?::INTEGER[]))", [chosen]).fetchall()
    keys = {row[1]: row[2] for row in ident}
    solvent_filter: list[str] | None = None
    if solvent is not None and _c._requested(solvent) and _c._key(_c._requested(solvent)[0]) != "all":
        solvent_filter = []
        for item in _c._requested(solvent):
            key, refusal = _c._plastchem_solvent(con, item, TOOL)
            if refusal is not None:
                return refusal
            solvent_filter.append(key)
    with tempfile.TemporaryDirectory(prefix="dissolve-live-") as tmp:
        out = Path(tmp) / "result.json"
        proc = subprocess.run(
            [str(python), "-I", str(_WORKER), "--dissolve", str(_ROOT), "--out", str(out),
             "--temperatures", f"{value:g}", "--polymers", mapped[0], "--contaminants", ",".join(keys)],
            capture_output=True, text=True, timeout=float(os.environ.get("DISSOLVE_COSMO_TIMEOUT_S", "1800")),
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
        if proc.returncode != 0 or not out.is_file():
            return tool_error(TOOL, "The openCOSMO-RS calculation failed.", error_code="live_cosmo_failed",
                              stderr_tail=(proc.stderr or "")[-1500:])
        payload = json.loads(out.read_text())
    boiling = {}
    try:
        release = _c._temperature_release(TOOL)[0]
        boiling = _c._boiling_points(release) if release is not None else {}
    except Exception:  # boiling points only annotate the rows
        boiling = {}
    rows = []
    for r in payload["results"]:
        if solvent_filter is not None and r["solvent"] not in solvent_filter:
            continue
        logp = float(r["logp"])
        bp = boiling.get(r["solvent"])
        rows.append(dict(contaminant=r["contaminant"], inchikey=r["inchikey"], solvent=r["solvent"],
                         temperature_c=value, logp_solvent_over_polymer=round(logp, 2),
                         partition_coefficient_k=round(10 ** logp, 3 if abs(logp) < 3 else 6),
                         partitions_toward="solvent" if logp > 0.5 else ("polymer" if logp < -0.5 else "neither"),
                         solvent_boiling_point_c=bp,
                         at_or_above_solvent_boiling_point=(bp is not None and value >= bp)))
    rows.sort(key=lambda row: (row["contaminant"], -row["logp_solvent_over_polymer"]))
    on_grid = value in _c._LOGP_GRID_C
    best = {}
    for row in rows:
        best.setdefault(row["contaminant"], row)
    display = (f"Computed live (openCOSMO-RS 24a) at {value:g} °C, {product} ({mapped[0]} ensemble, {mapped[1]} "
               f"conformers): " + "; ".join(f"{name}: best {r['solvent']} logP {r['logp_solvent_over_polymer']:+.2f}"
                                            for name, r in best.items()))
    return tool_success(
        TOOL, display=display, evidence_class="computed_live_opencosmo_rs_24a", polymer=product,
        polymer_model=f"{mapped[0]} oligomer ensemble ({mapped[1]} conformers)", temperature_c=value,
        temperature_on_stored_grid=on_grid, method=payload["method"], wall_time_s=payload["timing_s"],
        sign_convention="log10 P(solvent/polymer); positive favors the solvent",
        rows=rows, unsupported_contaminants=unknown, ambiguous_contaminants=ambiguous,
    )
