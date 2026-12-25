"""Live STRAP TEA — per-polymer parameters.

THIS IS THE FILE TO EDIT.

A chemical engineer updating polymer assumptions for live BioSTEAM TEA
opens this file and this file only. Do not put these numbers in
``tea_worker.py``. Do not treat the unpublished plastics package as the
place we record our standing. The package is the plant; this table is
what we are willing to run, every number we assume, and whether that
number is VALIDATED or PROVISIONAL. This table does not configure the
plant — the unpublished package does. The table is a checkable claim:
executed setpoints and inspectable package source are compared to these
rows, and disagreement is provisional (or a typed refusal), never
validated. Editing a number here changes the verdict, not the simulation.

Every solubility-grid polymer appears here, including polymers we
refuse to simulate. Absence from this table is a refusal, not a
fall-through to the generic factory.

Standing (a code that travels with each served number; D-8)
------------------------------------------------------------
``validated``     a number produced from this parameter may be treated
                  as a defended process assumption. For process steps
                  that means the assumptions that actually reached the
                  worker, not the pair's names: dissolution T,
                  precipitation T, and capacity must match the committed
                  six-field basis after unit normalization. Config
                  capacity is wt % because ``set_dissolution_capacity``
                  stores wt/vol as percent/100; this table records wt/vol.
``provisional``   the number is servable, but every emitted costed
                  metric MUST carry ``process_parameter_status``.
                  ``can_cite_as_validated_process`` is False. A caller
                  cannot treat it as a validated design point. A
                  same-polymer/same-solvent override (or a table that
                  disagrees with the inspectable package) is provisional.

Admission is a predicate, not a remembered name list
----------------------------------------------------
Live execution proceeds only when all of these are true:

1. This table has a row for the requested grid name.
2. That row's ``admission`` is ``live`` (not ``refuse``).
3. After ``identity_in_model`` mapping, the unpublished package's
   ``STRAP_chemicals_outline`` already contains that chemical ID.
   Otherwise the generic factory PET-clones it, which we refuse.
4. The oligomer ID is already in that outline, or this row supplies
   ``inject_if_missing`` so the worker can append it at runtime
   without editing the package.

A name on neither this table nor the package outline cannot fall
through. That was the PES (package-ready, wrapper-blind) / PU
(no draft, PET-cloned) defect.

Do not import BioSTEAM, dissolve engines, or the plastics package
from this module. The live worker file-loads it as a sibling.
"""

from __future__ import annotations

import ast
import hashlib
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import AbstractSet, Any, Iterable, Mapping, Optional, Sequence

VALIDATED = "validated"
PROVISIONAL = "provisional"

ADMISSION_LIVE = "live"
ADMISSION_REFUSE = "refuse"

PROCESS_PARAMETER_STATUS_CODE = "provisional_live_process_parameters"
PROCESS_PARAMETER_STATUS_DEFINITION = {
    "status": PROVISIONAL,
    "reason": (
        "One or more live STRAP process parameters for this polymer are "
        "provisional (generic factory steps, an injected oligomer proxy, "
        "and/or a chemist-sign-off flag). The MSP/TCI/AOC/GWP number is "
        "the simulation of those assumptions, not a validated design point."
    ),
    "served_value_role": (
        "provisional_process_assumption_not_validated_design_point"
    ),
    "current_scientific_use": "not_admitted_as_validated_process",
    "can_cite_as_validated_process": False,
}

# Costed fields that inherit process-parameter standing: the number is present; the code travels with it.
LIVE_COSTED_METRIC_FIELDS = (
    "msp_usd_per_kg",
    "tci_usd",
    "aoc_usd_per_yr",
    "gwp_kg_co2e_per_kg",
    "htc_ctuh_per_kg",
    "htnc_ctuh_per_kg",
    "etox_ctue_per_kg",
    "electricity_consumed_mj_per_kg",
    "heating_duty_mj_per_kg",
    "cooling_duty_mj_per_kg",
    "total_energy_mj_per_kg",
)


# ---------------------------------------------------------------------------
# Package factory defaults (plastics 0.1.4 define_dissolution /
# define_precipitation). Used for every pair that is not a committed
# named step. These numbers are PROVISIONAL for every polymer.
# ---------------------------------------------------------------------------

GENERIC_FACTORY_DISSOLUTION_T_C = 130.0
GENERIC_FACTORY_CAPACITY_WT_PER_VOL = 0.05
GENERIC_FACTORY_TAU_H = 0.5
GENERIC_FACTORY_PRECIPITATION_T_C = 35.0  # 308.15 K
GENERIC_FACTORY_PRECIPITATION_SOLUBILITY = 0.0
GENERIC_FACTORY_PRECIPITATION_TAU_H = 0.5

# Worker-applied knobs. process_model.set_dissolution_capacity takes wt %
# and stores wt/vol = percent/100. Temperatures on the request are °C;
# the plant setters add 273.15. Named package steps store Kelvin and wt/vol.
KELVIN_OFFSET = 273.15


_INSPECTION_KIND = {
    "property_package.py": "property package",
    "dissolution_steps.py": "dissolution steps",
    "precipitation_steps.py": "precipitation steps",
    "process_model.py": "process model",
    "tea_worker.py": "live worker source",
}
_INSPECTION_REASON = {
    "property_package.py": "property_package_unreadable",
    "dissolution_steps.py": "cited_package_unreadable",
    "precipitation_steps.py": "cited_package_unreadable",
    "process_model.py": "process_model_unreadable",
    "tea_worker.py": "worker_source_unreadable",
}


class PackageInspectionError(Exception):
    """A strap source file existed but could not be read as Python AST."""

    def __init__(self, path: Path, cause: BaseException):
        self.path = Path(path)
        self.cause_type = type(cause).__name__
        self.cause = cause
        kind = _INSPECTION_KIND.get(self.path.name, "cited package source")
        super().__init__(
            f"{kind} at {self.path} could not be inspected "
            f"({self.cause_type})"
        )

    @property
    def diagnostic_reason(self) -> str:
        return _INSPECTION_REASON.get(
            self.path.name, "cited_package_unreadable",
        )


@dataclass(frozen=True)
class ChemicalAssumptions:
    """Solid-film ThermoSTEAM draft. IDs are case-sensitive in the package."""

    formula: str
    rho_kg_m3: float
    cp_j_per_g_k: float
    tm_k: float
    tb_k: Optional[float]
    lhv_note: str
    standing: str
    source: str


@dataclass(frozen=True)
class OligomerAssumptions:
    """Dissolved-state liquid proxy. Reaction is {plastic} → {plastic}oligomer."""

    chemical_id: str
    search_id: str
    in_package_outline: bool
    standing: str
    inject_if_missing: bool
    source: str
    note: str = ""


@dataclass(frozen=True)
class ProcessAssumptions:
    """Dissolution / precipitation knobs we claim the live plant uses.

    The package owns the plant. Validated standing requires the executed
    worker config and the inspectable package source to agree with these
    numbers after unit normalization.
    """

    dissolution_temperature_c: float
    dissolution_capacity_wt_per_vol: float
    dissolution_tau_h: float
    precipitation_temperature_c: float
    precipitation_solubility_wt_wt: float
    precipitation_tau_h: float
    standing: str
    source: str
    committed_pair: Optional[str] = None


@dataclass(frozen=True)
class PolymerRow:
    """One grid polymer. Admission, numbers, standing, judgement flags."""

    grid_name: str
    identity_in_model: str
    admission: str
    chemical: Optional[ChemicalAssumptions]
    oligomer: Optional[OligomerAssumptions]
    process: Optional[ProcessAssumptions]
    chemist_signoff_required: bool = False
    chemist_signoff_note: str = ""
    refuse_reason: str = ""
    notes: str = ""


@dataclass(frozen=True)
class LiveAdmission:
    """Result of the admission predicate. Never a raw-name fall-through."""

    admitted: bool
    grid_name: str
    identity_in_model: Optional[str]
    error_type: Optional[str]
    error: str
    package_chemical_present: Optional[bool]
    package_oligomer_present: Optional[bool]
    oligomer_injection_required: bool
    row: Optional[PolymerRow] = None


def _generic_process() -> ProcessAssumptions:
    return ProcessAssumptions(
        dissolution_temperature_c=GENERIC_FACTORY_DISSOLUTION_T_C,
        dissolution_capacity_wt_per_vol=GENERIC_FACTORY_CAPACITY_WT_PER_VOL,
        dissolution_tau_h=GENERIC_FACTORY_TAU_H,
        precipitation_temperature_c=GENERIC_FACTORY_PRECIPITATION_T_C,
        precipitation_solubility_wt_wt=GENERIC_FACTORY_PRECIPITATION_SOLUBILITY,
        precipitation_tau_h=GENERIC_FACTORY_PRECIPITATION_TAU_H,
        standing=PROVISIONAL,
        source=(
            "plastics 0.1.4 define_dissolution/define_precipitation "
            "generic factory (capacity 0.05, 130 C, tau 0.5 h, "
            "precipitation 35 C, solubility 0)"
        ),
        committed_pair=None,
    )


def _pe_chemical(*, standing: str = VALIDATED, source_note: str = "") -> ChemicalAssumptions:
    return ChemicalAssumptions(
        formula="C2H4",
        rho_kg_m3=920.0,  # 0.5 * (880 + 960), LDPE–HDPE midpoint in the draft
        cp_j_per_g_k=1.865,  # 0.5 * (1.330 + 2.400)
        tm_k=398.15,  # 0.5 * (115 + 135) + 273.15
        tb_k=None,
        lhv_note="261.0 * MW(C2H4); NIST jresv78An5p611 cited in the draft",
        standing=standing,
        source="plastics 0.1.4 property_package.PE" + source_note,
    )


def _pe_oligomer() -> OligomerAssumptions:
    return OligomerAssumptions(
        chemical_id="PEoligomer",
        search_id="1-Hexene",
        in_package_outline=True,
        standing=VALIDATED,
        inject_if_missing=False,
        source="plastics 0.1.4 property_package.PEoligomer",
    )


# Committed pair-specific steps in dissolution_steps.py / precipitation_steps.py.
# Only these (identity, solvent-id) pairs are VALIDATED process steps.
# Solvent IDs are the process-model identifiers, casefolded for matching.
COMMITTED_PAIR_STEPS: dict[tuple[str, str], ProcessAssumptions] = {
    ("PE", "toluene"): ProcessAssumptions(
        dissolution_temperature_c=95.0,  # 368.15 K
        dissolution_capacity_wt_per_vol=0.03,
        dissolution_tau_h=0.5,
        precipitation_temperature_c=35.0,
        precipitation_solubility_wt_wt=0.0,
        precipitation_tau_h=0.5,
        standing=VALIDATED,
        source="plastics 0.1.4 PE_Toluene_dissolution / PE_Toluene_precipitation",
        committed_pair="PE/Toluene",
    ),
    ("EVOH", "dmsowater"): ProcessAssumptions(
        dissolution_temperature_c=110.0,  # 383.15 K
        dissolution_capacity_wt_per_vol=0.03,
        dissolution_tau_h=4.0,
        precipitation_temperature_c=35.0,
        precipitation_solubility_wt_wt=0.0,
        precipitation_tau_h=0.5,
        standing=VALIDATED,
        source=(
            "plastics 0.1.4 EVOH_DMSOWater_dissolution / "
            "EVOH_DMSOWater_precipitation"
        ),
        committed_pair="EVOH/DMSOWater",
    ),
    ("PC", "thf"): ProcessAssumptions(
        dissolution_temperature_c=63.0,  # 336.15 K
        dissolution_capacity_wt_per_vol=0.03,
        dissolution_tau_h=0.5,
        precipitation_temperature_c=35.0,
        precipitation_solubility_wt_wt=0.0,
        precipitation_tau_h=0.5,
        standing=VALIDATED,
        source="plastics 0.1.4 PC_THF_dissolution / PC_THF_precipitation",
        committed_pair="PC/THF",
    ),
}


# ===========================================================================
# THE TABLE. Grid name → everything we assume. Edit rows here.
# ===========================================================================

POLYMERS: dict[str, PolymerRow] = {
    "LDPE": PolymerRow(
        grid_name="LDPE",
        identity_in_model="PE",
        admission=ADMISSION_LIVE,
        chemical=_pe_chemical(),
        oligomer=_pe_oligomer(),
        process=_generic_process(),
        notes=(
            "LDPE and HDPE share the PE chemical and the PE process. "
            "The live engine has no LDPE-vs-HDPE distinction. Pair-specific "
            "steps are validated only for PE/Toluene; every other solvent "
            "uses the generic factory (provisional)."
        ),
    ),
    "HDPE": PolymerRow(
        grid_name="HDPE",
        identity_in_model="PE",
        admission=ADMISSION_LIVE,
        # The PE row's 920 kg/m3 density is in the LDPE range (HDPE is 940-970 kg/m3), so an HDPE run uses a
        # chemistry that is not HDPE's and is never cited as the validated PE/Toluene process.
        chemical=_pe_chemical(
            standing=PROVISIONAL,
            source_note=" (LDPE-range density 920 kg/m3 applied to HDPE)",
        ),
        oligomer=_pe_oligomer(),
        process=_generic_process(),
        notes=(
            "Same PE identity as LDPE, with the PE row's LDPE-range properties; provisional for HDPE. "
            "See LDPE notes."
        ),
    ),
    "EVOH": PolymerRow(
        grid_name="EVOH",
        identity_in_model="EVOH",
        admission=ADMISSION_LIVE,
        chemical=ChemicalAssumptions(
            formula="C2H4OC2H4",
            rho_kg_m3=1130.0,  # 0.5 * (1120 + 1140)
            cp_j_per_g_k=2.4,
            tm_k=450.62,
            tb_k=None,
            lhv_note="21285 * MW(C2H4OC2H4); draft TODO to adjust and cite",
            standing=VALIDATED,
            source="plastics 0.1.4 property_package.EVOH",
        ),
        oligomer=OligomerAssumptions(
            chemical_id="EVOHoligomer",
            search_id="3-buten-2-ol",
            in_package_outline=True,
            standing=VALIDATED,
            inject_if_missing=False,
            source="plastics 0.1.4 property_package.EVOHoligomer",
            note="Approximate monomer.",
        ),
        process=_generic_process(),
        notes="Committed dissolution is the DMSOWater mixture, not catalog DMSO.",
    ),
    "PC": PolymerRow(
        grid_name="PC",
        identity_in_model="PC",
        admission=ADMISSION_LIVE,
        chemical=ChemicalAssumptions(
            formula="C16H14O3",
            rho_kg_m3=1200.0,
            cp_j_per_g_k=1.2,
            tm_k=573.15,
            tb_k=None,
            lhv_note="not in package draft (burn path only; worker uses no-burn)",
            standing=VALIDATED,
            source="plastics 0.1.4 property_package.PC",
        ),
        oligomer=OligomerAssumptions(
            chemical_id="PColigomer",
            search_id="1-Heptene",
            in_package_outline=True,
            standing=VALIDATED,
            inject_if_missing=False,
            source="plastics 0.1.4 property_package.PColigomer",
        ),
        process=_generic_process(),
    ),
    "PET": PolymerRow(
        grid_name="PET",
        identity_in_model="PET",
        admission=ADMISSION_LIVE,
        chemical=ChemicalAssumptions(
            formula="C10H8O4",
            rho_kg_m3=1380.0,
            cp_j_per_g_k=1.0,
            tm_k=523.0,
            tb_k=623.0,
            lhv_note="21285 * 192.16812 in the draft",
            standing=VALIDATED,
            source="plastics 0.1.4 property_package.PET",
        ),
        oligomer=OligomerAssumptions(
            chemical_id="PEToligomer",
            search_id="Dimethyl terephthalate",
            in_package_outline=False,
            standing=PROVISIONAL,
            inject_if_missing=True,
            source="this table; plastics 0.1.4 has no PEToligomer draft",
            note=(
                "The package will not invent an oligomer for an ID already "
                "in the outline. We inject this liquid-phase proxy at "
                "runtime so STRAP can compile. This is STRAP dissolution, "
                "not PET glycolysis. A chemist should confirm the proxy."
            ),
        ),
        process=_generic_process(),
        notes=(
            "A PET number from this model is STRAP on PET film with a "
            "provisional oligomer, not a glycolysis / methanolysis plant."
        ),
    ),
    "PP": PolymerRow(
        grid_name="PP",
        identity_in_model="PP",
        admission=ADMISSION_LIVE,
        chemical=ChemicalAssumptions(
            formula="C3H6",
            rho_kg_m3=905.0,
            cp_j_per_g_k=1.9,
            tm_k=460.7,
            tb_k=None,
            lhv_note="not in package draft (burn path only)",
            standing=VALIDATED,
            source="plastics 0.1.4 property_package.PP",
        ),
        oligomer=OligomerAssumptions(
            chemical_id="PPoligomer",
            search_id="4-Methyl-1-pentene",
            in_package_outline=True,
            standing=VALIDATED,
            inject_if_missing=False,
            source="plastics 0.1.4 property_package.PPoligomer",
        ),
        process=_generic_process(),
        notes="Chemical drafts exist. Process steps are the generic factory.",
    ),
    "PS": PolymerRow(
        grid_name="PS",
        identity_in_model="PS",
        admission=ADMISSION_LIVE,
        chemical=ChemicalAssumptions(
            formula="C8H8",
            rho_kg_m3=1050.0,
            cp_j_per_g_k=1.3,
            tm_k=516.2,
            tb_k=None,
            lhv_note="not in package draft (burn path only)",
            standing=VALIDATED,
            source="plastics 0.1.4 property_package.PS",
        ),
        oligomer=OligomerAssumptions(
            chemical_id="PSoligomer",
            search_id="Styrene",
            in_package_outline=True,
            standing=VALIDATED,
            inject_if_missing=False,
            source="plastics 0.1.4 property_package.PSoligomer",
        ),
        process=_generic_process(),
        notes="Chemical drafts exist. Process steps are the generic factory.",
    ),
    "PVC": PolymerRow(
        grid_name="PVC",
        identity_in_model="PVC",
        admission=ADMISSION_LIVE,
        chemical=ChemicalAssumptions(
            formula="C2H3Cl",
            rho_kg_m3=1380.0,
            cp_j_per_g_k=0.9,
            tm_k=546.0,
            tb_k=None,
            lhv_note="not in package draft (burn path only)",
            standing=VALIDATED,
            source="plastics 0.1.4 property_package.PVC",
        ),
        oligomer=OligomerAssumptions(
            chemical_id="PVColigomer",
            search_id="1,2-Dichloroethane",
            in_package_outline=True,
            standing=VALIDATED,
            inject_if_missing=False,
            source="plastics 0.1.4 property_package.PVColigomer",
            note="Chlorinated liquid-phase proxy.",
        ),
        process=_generic_process(),
        chemist_signoff_required=True,
        chemist_signoff_note=(
            "Whether STRAP-style dissolution is the right plant for PVC "
            "(HCl, plasticizer, different solvents) is engineering "
            "judgement, not a missing ThermoSTEAM field. Admitted as "
            "provisional until a chemist signs off. Do not upgrade this "
            "row to validated without that sign-off."
        ),
        notes=(
            "Package authors put PVC in the property package next to PS "
            "and PP. That is intent to represent the species, not a "
            "process sign-off that dissolution is the plant."
        ),
    ),
    "NYLON6": PolymerRow(
        grid_name="NYLON6",
        identity_in_model="Nylon6",
        admission=ADMISSION_LIVE,
        chemical=ChemicalAssumptions(
            formula="C6H11NO",
            rho_kg_m3=1130.0,
            cp_j_per_g_k=1.7,
            tm_k=533.0,
            tb_k=None,
            lhv_note="not in package draft (burn path only)",
            standing=VALIDATED,
            source="plastics 0.1.4 property_package.Nylon6",
        ),
        oligomer=OligomerAssumptions(
            chemical_id="Nylon6oligomer",
            search_id="Caprolactam",
            in_package_outline=True,
            standing=VALIDATED,
            inject_if_missing=False,
            source="plastics 0.1.4 property_package.Nylon6oligomer",
        ),
        process=_generic_process(),
        notes=(
            "Grid/worker ID is NYLON6; package ID is Nylon6. Passing "
            "NYLON6 through unchanged would PET-clone a new solid and "
            "ignore the real draft. Always map."
        ),
    ),
    "NYLON66": PolymerRow(
        grid_name="NYLON66",
        identity_in_model="Nylon66",
        admission=ADMISSION_LIVE,
        chemical=ChemicalAssumptions(
            formula="C12H22N2O2",
            rho_kg_m3=1140.0,
            cp_j_per_g_k=1.7,
            tm_k=574.0,
            tb_k=None,
            lhv_note="not in package draft (burn path only)",
            standing=VALIDATED,
            source="plastics 0.1.4 property_package.Nylon66",
        ),
        oligomer=OligomerAssumptions(
            chemical_id="Nylon66oligomer",
            search_id="Hexamethylenediamine",
            in_package_outline=True,
            standing=VALIDATED,
            inject_if_missing=False,
            source="plastics 0.1.4 property_package.Nylon66oligomer",
        ),
        process=_generic_process(),
        notes="Grid/worker ID is NYLON66; package ID is Nylon66. Always map.",
    ),
    "PES": PolymerRow(
        grid_name="PES",
        identity_in_model="PES",
        admission=ADMISSION_LIVE,
        chemical=ChemicalAssumptions(
            formula="C12H8O3S",
            rho_kg_m3=1370.0,
            cp_j_per_g_k=1.37,
            tm_k=613.15,
            tb_k=None,
            lhv_note="not in package draft (burn path only)",
            standing=VALIDATED,
            source="plastics 0.1.4 property_package.PES",
        ),
        oligomer=OligomerAssumptions(
            chemical_id="PESoligomer",
            search_id="Diphenyl sulfone",
            in_package_outline=True,
            standing=VALIDATED,
            inject_if_missing=False,
            source="plastics 0.1.4 property_package.PESoligomer",
        ),
        process=_generic_process(),
        notes=(
            "On the grid and in the package. The old denylist/default "
            "wrapper never named PES, so a live call reached the generic "
            "factory unlabelled. Now admitted through this table with "
            "provisional process standing."
        ),
    ),
    "PU": PolymerRow(
        grid_name="PU",
        identity_in_model="PU",
        admission=ADMISSION_REFUSE,
        chemical=None,
        oligomer=None,
        process=None,
        refuse_reason=(
            "No PU chemical draft and no PUoligomer in plastics 0.1.4. "
            "A live call with the raw name would PET-clone the solid "
            "(formula C10H8O4, PET LHV) and 1-hexene-clone the oligomer. "
            "That is the silent substitution this table exists to stop. "
            "Do not invent PU ρ/Cp/Tm here without a domain source."
        ),
        notes="On the solubility grid (thin: 78 solvents). Not modellable.",
    ),
}


def live_grid_targets() -> tuple[str, ...]:
    """Grid names we will attempt to simulate. Sorted, no fall-through names."""
    return tuple(sorted(
        name for name, row in POLYMERS.items()
        if row.admission == ADMISSION_LIVE
    ))


def live_identity_map() -> dict[str, str]:
    """Admitted grid name → process-model ID. No default identity."""
    return {
        name: row.identity_in_model
        for name, row in POLYMERS.items()
        if row.admission == ADMISSION_LIVE
    }


def polymer_row(name: str) -> Optional[PolymerRow]:
    token = str(name or "").strip().upper()
    return POLYMERS.get(token)


def committed_process_for(
    identity_in_model: str, solvent: Optional[str],
) -> Optional[ProcessAssumptions]:
    if not solvent:
        return None
    return COMMITTED_PAIR_STEPS.get(
        (identity_in_model, str(solvent).strip().casefold())
    )


def process_assumptions_for(
    row: PolymerRow, solvent: Optional[str] = None,
) -> Optional[ProcessAssumptions]:
    committed = committed_process_for(row.identity_in_model, solvent)
    return committed if committed is not None else row.process


def _close(left: float, right: float, abs_tol: float = 1e-9) -> bool:
    return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=abs_tol)


def _config_float(config: Mapping[str, Any], key: str) -> Optional[float]:
    try:
        return float(config.get(key))
    except (TypeError, ValueError):
        return None


def executed_setpoint_mismatches(
    process: Optional[ProcessAssumptions], config: Optional[Mapping[str, Any]],
) -> tuple[str, ...]:
    """Worker-applied knobs that differ from this process basis.

    A missing config cannot be cited as a validated execution: standing is
    a predicate over what ran, not over the pair's names.
    """
    if process is None or config is None:
        return ("dissolution_temperature_c", "precipitation_temperature_c", "dissolution_capacity")
    temperature = _config_float(config, "dissolution_temperature_c")
    precipitation = _config_float(config, "precipitation_temperature_c")
    capacity_pct = _config_float(config, "dissolution_capacity")
    capacity = None if capacity_pct is None else capacity_pct / 100.0
    executed_and_claimed = (
        ("dissolution_temperature_c", temperature, process.dissolution_temperature_c, 1e-9),
        ("precipitation_temperature_c", precipitation, process.precipitation_temperature_c, 1e-9),
        ("dissolution_capacity", capacity, process.dissolution_capacity_wt_per_vol, 1e-12),
    )
    return tuple(name for name, executed, claimed, tolerance in executed_and_claimed
                 if executed is None or not _close(executed, claimed, tolerance))


def _standings(
    row: PolymerRow, process: Optional[ProcessAssumptions], mismatches: Sequence[str], disagreements: Sequence[str],
) -> tuple[dict[str, str], list[str]]:
    """The standing of each group of parameters behind a live number, and the name of every one that is not validated."""
    steps_as_claimed = process is not None and not mismatches and not disagreements
    standings = {
        "chemical": row.chemical.standing if row.chemical else PROVISIONAL,
        "oligomer": row.oligomer.standing if row.oligomer else PROVISIONAL,
        "process_steps": process.standing if steps_as_claimed else PROVISIONAL,
    }
    provisional = [name for name, standing in standings.items() if standing != VALIDATED]
    if row.chemist_signoff_required:
        provisional.append("chemist_signoff_required")
    return standings, list(dict.fromkeys([*provisional, *mismatches, *disagreements]))


def parameters_are_provisional(
    row: PolymerRow,
    solvent: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
    package_disagreements: Optional[Iterable[str]] = None,
) -> bool:
    """True if any parameter that feeds a live number is provisional."""
    process = process_assumptions_for(row, solvent)
    return bool(_standings(row, process, executed_setpoint_mismatches(process, config), tuple(package_disagreements or ()))[1])


def live_parameter_standing_payload(
    row: PolymerRow,
    *,
    solvent: Optional[str] = None,
    present_metrics: Optional[Iterable[str]] = None,
    config: Optional[Mapping[str, Any]] = None,
    package_disagreements: Optional[Iterable[str]] = None,
    plastics_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Attach standing to a live success payload.

    Validated runs emit ``can_cite_as_validated_process: true`` and no
    per-metric status codes (same as unqualified LCA fields).
    Provisional runs emit the code on every present costed metric and
    ``can_cite_as_validated_process: false``.
    """
    process = process_assumptions_for(row, solvent)
    disagreements = tuple(package_disagreements or ())
    if package_disagreements is None and plastics_root is not None:
        try:
            disagreements = surface_package_disagreements(row, solvent, plastics_root)
        except PackageInspectionError as error:
            disagreements = (error.diagnostic_reason,)
    mismatches = executed_setpoint_mismatches(process, config)
    standings, provisional_parameters = _standings(row, process, mismatches, disagreements)
    executed = None
    if config is not None:
        capacity_pct = _config_float(config, "dissolution_capacity")
        executed = {
            "dissolution_temperature_c": _config_float(config, "dissolution_temperature_c"),
            "precipitation_temperature_c": _config_float(config, "precipitation_temperature_c"),
            "dissolution_capacity_wt_percent": capacity_pct,
            "dissolution_capacity_wt_per_vol": None if capacity_pct is None else capacity_pct / 100.0,
        }
    standing = {
        "target_plastic": row.grid_name,
        "identity_in_model": row.identity_in_model,
        **standings,
        "committed_pair": process.committed_pair if process else None,
        "chemist_signoff_required": row.chemist_signoff_required,
        "provisional_parameters": provisional_parameters,
        "committed_setpoint_mismatches": list(mismatches),
        "package_disagreements": list(disagreements),
        "executed_setpoints": executed,
        "parameter_surface": "dissolve.tea_polymer_parameters",
    }
    if row.chemist_signoff_required:
        standing["chemist_signoff_note"] = row.chemist_signoff_note
    payload: dict[str, Any] = {
        "can_cite_as_validated_process": not provisional_parameters,
        "live_parameter_standing": standing,
    }
    if provisional_parameters:
        payload["process_parameter_status"] = {
            metric: PROCESS_PARAMETER_STATUS_CODE for metric in present_metrics or LIVE_COSTED_METRIC_FIELDS
        }
        payload["process_parameter_status_definitions"] = {
            PROCESS_PARAMETER_STATUS_CODE: dict(PROCESS_PARAMETER_STATUS_DEFINITION),
        }
    return payload


def attach_live_parameter_standing(
    result: dict[str, Any],
    row: PolymerRow,
    *,
    solvent: Optional[str] = None,
    config: Optional[Mapping[str, Any]] = None,
    package_disagreements: Optional[Iterable[str]] = None,
    plastics_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Write standing onto the live payload *and* onto ``tea``.

    A caller who only copies ``result["tea"]`` still sees
    ``can_cite_as_validated_process`` next to the MSP. Absence of the
    flag on a live ``tea`` object is a defect; validated and provisional
    must not serialize identically.
    """
    attached = live_parameter_standing_payload(
        row,
        solvent=solvent,
        present_metrics=present_costed_metrics(result),
        config=config if config is not None else result.get("config"),
        package_disagreements=package_disagreements,
        plastics_root=plastics_root,
    )
    result.update(attached)
    tea = dict(result.get("tea") or {})
    tea["can_cite_as_validated_process"] = attached["can_cite_as_validated_process"]
    if attached.get("process_parameter_status"):
        tea["process_parameter_status"] = dict(attached["process_parameter_status"])
    result["tea"] = tea
    return result


def _refuse(
    grid_name: str, error: str, row: Optional[PolymerRow] = None, *,
    chemical_present: Optional[bool] = None, oligomer_present: Optional[bool] = None,
) -> LiveAdmission:
    return LiveAdmission(
        admitted=False,
        grid_name=grid_name,
        identity_in_model=row.identity_in_model if row else None,
        error_type="unsupported_live_target",
        error=error,
        package_chemical_present=chemical_present,
        package_oligomer_present=oligomer_present,
        oligomer_injection_required=False,
        row=row,
    )


def admit_live_target(
    name: str,
    package_chemical_ids: Optional[AbstractSet[str]] = None,
) -> LiveAdmission:
    """Predicate: table row + package outline, never raw-name default.

    ``package_chemical_ids`` is the set of IDs already in
    ``STRAP_chemicals_outline``. Pass ``None`` only when the package
    has not been inspected yet (doctor / parent classify). The worker
    must inspect before constructing a process.
    """
    token = str(name or "").strip().upper()
    row = POLYMERS.get(token)
    if row is None:
        return _refuse(token, (
            f"{token} is not on the live TEA parameter surface; "
            "refusing to pass the raw name into the generic STRAP "
            "factory (that path PET-clones unknown plastics)."
        ))
    if row.admission != ADMISSION_LIVE:
        return _refuse(
            row.grid_name, f"Live TEA will not simulate {row.grid_name}: {row.refuse_reason}", row,
            chemical_present=False, oligomer_present=False,
        )
    chemical_present: Optional[bool] = None
    oligomer_present: Optional[bool] = None
    can_inject = bool(row.oligomer and row.oligomer.inject_if_missing)
    if package_chemical_ids is not None:
        oligomer_id = row.oligomer.chemical_id if row.oligomer else None
        chemical_present = row.identity_in_model in package_chemical_ids
        oligomer_present = oligomer_id is not None and oligomer_id in package_chemical_ids
        if not chemical_present:
            return _refuse(row.grid_name, (
                f"{row.grid_name} maps to process-model ID "
                f"{row.identity_in_model}, which is not in the "
                "package chemical outline. Refusing to let the "
                "generic factory PET-clone it."
            ), row, chemical_present=False, oligomer_present=oligomer_present)
        if not oligomer_present and not can_inject:
            return _refuse(row.grid_name, (
                f"{row.grid_name} chemical {row.identity_in_model} "
                "is in the outline but "
                f"{oligomer_id} is not, and this table does not "
                "supply an oligomer injection. Refusing to compile "
                "a reaction against a missing species."
            ), row, chemical_present=True, oligomer_present=False)
    return LiveAdmission(
        admitted=True,
        grid_name=row.grid_name,
        identity_in_model=row.identity_in_model,
        error_type=None,
        error="",
        package_chemical_present=chemical_present,
        package_oligomer_present=oligomer_present,
        oligomer_injection_required=can_inject and not oligomer_present,
        row=row,
    )


def present_costed_metrics(result: Mapping[str, Any]) -> tuple[str, ...]:
    """Metric names that actually appear on a live worker payload."""
    tea = result.get("tea") or {}
    lca = result.get("lca") or {}
    operations = result.get("operations") or {}
    sections = {**tea, **lca, **operations}
    return tuple(
        field for field in LIVE_COSTED_METRIC_FIELDS
        if sections.get(field) is not None
    )


# ===========================================================================
# Package inspection. Not the expert table. Reads unpublished 0.1.4 source
# without importing BioSTEAM. Used by admission and by doctor.
# ===========================================================================

CITED_STRAP_SOURCE_NAMES = (
    "property_package",
    "dissolution_steps",
    "precipitation_steps",
)


def _read_strap_bytes(path: Path) -> bytes:
    """Read a cited source for hashing. OSError is a named inspection failure."""
    try:
        return path.read_bytes()
    except OSError as error:
        raise PackageInspectionError(path, error) from error


def _source_hashes(paths: Mapping[str, Optional[Path]]) -> dict[str, Any]:
    sources: dict[str, dict[str, Any]] = {}
    for name, path in paths.items():
        if path is None or not path.is_file():
            sources[name] = {"path": None, "sha256": None}
        else:
            sources[name] = {"path": str(path), "sha256": hashlib.sha256(_read_strap_bytes(path)).hexdigest()}
    return {"sources": sources, "missing": tuple(name for name, source in sources.items() if source["path"] is None)}


def cited_strap_source_provenance(
    plastics_root: Path,
) -> dict[str, Any]:
    """SHA-256 of the package files the expert table claims against.

    process_model.py is sealed separately by the TEA-cache pin. These three
    are the files the table copies numbers from; a handshake that hashes
    only process_model.py seals the wrong door.
    """
    return _source_hashes({name: _strap_file(plastics_root, name) for name in CITED_STRAP_SOURCE_NAMES})


def loaded_cited_strap_source_provenance() -> dict[str, Any]:
    """Hash imported ``plastics.strap`` modules the table cites."""
    loaded = {name: getattr(sys.modules.get(f"plastics.strap.{name}"), "__file__", None) for name in CITED_STRAP_SOURCE_NAMES}
    return _source_hashes({name: Path(str(file)).resolve() if file else None for name, file in loaded.items()})


def cited_package_sha256_map(
    provenance: Mapping[str, Any],
) -> dict[str, str]:
    sources = provenance.get("sources") if isinstance(provenance, Mapping) else None
    if not isinstance(sources, Mapping):
        return {}
    mapped: dict[str, str] = {}
    for name in CITED_STRAP_SOURCE_NAMES:
        row = sources.get(name) if isinstance(sources.get(name), Mapping) else {}
        digest = str((row or {}).get("sha256") or "").strip().casefold()
        if digest:
            mapped[name] = digest
    return mapped


def cited_package_hash_mismatches(
    expected: Mapping[str, str],
    actual: Mapping[str, Any],
) -> tuple[str, ...]:
    """Source names whose loaded digest does not match the parent seal."""
    actual_map = cited_package_sha256_map(actual)
    mismatches: list[str] = []
    for name in CITED_STRAP_SOURCE_NAMES:
        wanted = str(expected.get(name) or "").strip().casefold()
        got = actual_map.get(name) or ""
        if not wanted or wanted != got:
            mismatches.append(name)
    return tuple(mismatches)


#: Where a source checkout keeps the plastics process model until it is published (kept out of git).
VENDORED_PLASTICS = Path(__file__).resolve().parents[2] / "vendor" / "plastics"


def resolve_plastics_path(path: Optional[str] = None) -> Optional[Path]:
    """The plastics model root: ``path``, else DISSOLVE_PLASTICS_PATH, else the checkout's vendor/plastics."""
    raw = str(
        path if path is not None else os.getenv("DISSOLVE_PLASTICS_PATH") or ""
    ).strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return VENDORED_PLASTICS if (VENDORED_PLASTICS / "plastics").is_dir() else None


def _strap_file(root: Path, name: str) -> Optional[Path]:
    """One strap source file, whether ``root`` is the folder that holds the plastics package or the package itself."""
    for folder in (root / "plastics" / "strap", root / "strap"):
        if (folder / f"{name}.py").is_file():
            return folder / f"{name}.py"
    return None


def plastics_layout_diagnosis(root: Path) -> dict[str, Any]:
    """Say which layout DISSOLVE_PLASTICS_PATH actually is."""
    property_package = _strap_file(root, "property_package")
    process_model = _strap_file(root, "process_model")
    if property_package is None:
        layout = "unrecognised"
        expected_import = (
            "neither plastics/strap/property_package.py nor "
            "strap/property_package.py exists under this path"
        )
    elif property_package == root / "plastics" / "strap" / "property_package.py":
        layout = "package_parent"
        expected_import = "plastics.strap (PYTHONPATH = this directory)"
    else:
        layout = "inner_package_dir"
        expected_import = (
            "plastics.strap requires DISSOLVE_PLASTICS_PATH to be the "
            "parent of this directory (the folder that contains the "
            "`plastics` package), not the inner package dir"
        )
    return {
        "root": str(root),
        "layout": layout,
        "property_package_path": str(property_package) if property_package else None,
        "process_model_path": str(process_model) if process_model else None,
        "import_note": expected_import,
    }


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return ""


def _parse_strap_source(path: Path) -> ast.AST:
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        compile(tree, str(path), "exec")  # what only the compiler refuses, such as a return outside a function
        return tree
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as error:
        raise PackageInspectionError(path, error) from error


def inspect_cited_strap_sources(plastics_root: Path) -> None:
    """Parse every cited strap file whose digest participates in readiness.

    Hashing a file does not prove it is executable Python. Doctor and
    ``live_engine_status`` must fail named if a cited source cannot be
    inspected, rather than hashing it and calling the path ready.
    """
    cited = cited_strap_source_provenance(plastics_root)
    for name in CITED_STRAP_SOURCE_NAMES:
        row = cited["sources"].get(name) or {}
        path_raw = row.get("path")
        if not path_raw:
            continue
        _parse_strap_source(Path(path_raw))


def inspect_ready_claim_sources(plastics_root: Path) -> None:
    """Parse cited strap sources and process_model.py when the file exists."""
    inspect_cited_strap_sources(plastics_root)
    model = _strap_file(plastics_root, "process_model")
    if model is not None:
        _parse_strap_source(model)


def _ast_number(node: Optional[ast.AST]) -> Optional[float]:
    """Evaluate a numeric AST made of constants and + - * / only."""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _ast_number(node.operand)
        return None if inner is None else -inner
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
        return _ast_number(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in {
        ast.Add, ast.Sub, ast.Mult, ast.Div,
    }:
        left = _ast_number(node.left)
        right = _ast_number(node.right)
        if left is None or right is None:
            return None
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if right == 0:
            return None
        return left / right
    return None


def _ast_string(node: Optional[ast.AST]) -> Optional[str]:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _outline_entries(tree: ast.Module) -> list[ast.expr]:
    """The elements of STRAP_chemicals_outline = ChemicalsOutline([ ... ])."""
    entries: list[ast.expr] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "STRAP_chemicals_outline" for target in node.targets
        ):
            call = node.value
            if (isinstance(call, ast.Call) and _call_name(call.func) == "ChemicalsOutline" and call.args
                    and isinstance(call.args[0], (ast.List, ast.Tuple))):
                entries += call.args[0].elts
    return entries


def _draft_id(entry: ast.expr) -> Optional[str]:
    """The ID a ``ChemicalDraft(...)`` entry declares; None for any other entry."""
    if isinstance(entry, ast.Call) and _call_name(entry.func) == "ChemicalDraft" and entry.args:
        return _ast_string(entry.args[0])
    return None


def _outline_chemical_drafts(tree: ast.Module) -> dict[str, dict[str, Any]]:
    """Each draft's formula, search ID and constant numbers by its ID; what cannot be read from the source is left out."""
    drafts: dict[str, dict[str, Any]] = {}
    for entry in _outline_entries(tree):
        ident = _draft_id(entry)
        if ident is None:
            continue
        given = {keyword.arg: keyword.value for keyword in entry.keywords}
        fields = {name: _ast_string(given.get(name)) for name in ("formula", "search_ID")}
        fields.update((name, _ast_number(given.get(name))) for name in ("rho", "Cp", "Tm", "Tb"))
        drafts[ident] = {name: value for name, value in fields.items() if value is not None}
    return drafts


# Constructor parameter order in plastics 0.1.4 (dissolution_steps.py, precipitation_steps.py).
_DISSOLUTION_STEP_PARAMETERS = (
    "plastic", "dissolved_plastic", "solvent", "reaction", "capacity", "solvent_content", "T", "tau",
)
_PRECIPITATION_STEP_PARAMETERS = (
    "solvent", "plastic", "dissolved_plastic", "solubility", "precipitate_solvent_content",
    "screw_press_solvent_content", "T", "tau", "T_condensation",
)


def _call_arguments(call: ast.Call, names: Sequence[str]) -> dict[str, ast.AST]:
    """Constructor arguments by parameter name, whether passed by position or by keyword."""
    bound = {name: node for name, node in zip(names, call.args)}
    for keyword in call.keywords:
        if keyword.arg is not None:
            bound[keyword.arg] = keyword.value
    return bound


def _steps_from_source(
    path: Path, constructor: str, parameters: Sequence[str], numbers: Mapping[str, str],
) -> dict[tuple[str, str], dict[str, float]]:
    """The steps a source file builds for a named plastic and solvent, when every one of ``numbers`` is a constant there.

    ``numbers`` maps the constructor's parameter to the name the number is returned under.
    """
    steps: dict[tuple[str, str], dict[str, float]] = {}
    for call in ast.walk(_parse_strap_source(path)):
        if not isinstance(call, ast.Call) or _call_name(call.func) != constructor:
            continue
        bound = _call_arguments(call, parameters)
        plastic, solvent = _ast_string(bound.get("plastic")), _ast_string(bound.get("solvent"))
        values = {field: _ast_number(bound.get(name)) for name, field in numbers.items()}
        if plastic is not None and solvent is not None and all(value is not None for value in values.values()):
            steps[(plastic, solvent.casefold())] = values
    return steps


def package_dissolution_steps_from_source(
    path: Path,
) -> dict[tuple[str, str], dict[str, float]]:
    """Named DissolutionStep constructor args: capacity, T (K), tau (h)."""
    return _steps_from_source(path, "DissolutionStep", _DISSOLUTION_STEP_PARAMETERS,
                              {"capacity": "capacity_wt_per_vol", "T": "temperature_k", "tau": "tau_h"})


def package_precipitation_steps_from_source(
    path: Path,
) -> dict[tuple[str, str], dict[str, float]]:
    """Named PrecipitationStep args: solubility, T (K), tau (h)."""
    return _steps_from_source(path, "PrecipitationStep", _PRECIPITATION_STEP_PARAMETERS,
                              {"solubility": "solubility_wt_wt", "T": "temperature_k", "tau": "tau_h"})


def _chemical_source_disagreements(
    chemical: ChemicalAssumptions, draft: Mapping[str, Any],
) -> list[str]:
    """Required chemical fields missing or unreducible are unverifiable."""
    disagreements: list[str] = []
    if "formula" not in draft:
        disagreements.append("formula_uninspectable")
    elif chemical.formula != draft["formula"]:
        disagreements.append("formula")
    for package_name, field in (("rho", "rho_kg_m3"), ("Cp", "cp_j_per_g_k"), ("Tm", "tm_k"), ("Tb", "tb_k")):
        claimed = getattr(chemical, field)
        if claimed is None:  # the table makes no claim (only a boiling point may be left out)
            continue
        if package_name not in draft:
            disagreements.append(f"{field}_uninspectable")
        elif not _close(claimed, draft[package_name]):
            disagreements.append(field)
    return disagreements


def _step_disagreements(
    steps: Mapping[tuple[str, str], Mapping[str, float]], pair: tuple[str, str], missing: str,
    claims: Sequence[tuple[str, str, float, float]],
) -> list[str]:
    """``claims`` are (name of the disagreement, the step's field, the table's value, tolerance)."""
    step = steps.get(pair)
    if step is None:
        return [missing]
    return [name for name, field, claimed, tolerance in claims if not _close(step[field], claimed, tolerance)]


def surface_package_disagreements(
    row: PolymerRow,
    solvent: Optional[str],
    plastics_root: Path,
) -> tuple[str, ...]:
    """Fields where the expert table disagrees with inspectable package source.

    Missing step files are unverifiable, not a disagreement — live TEA
    without a plastics path still has to bind standing to executed
    setpoints. When the files are present, a mismatch cannot be cited
    as validated. A required chemical field that is absent or not
    statically reducible is a named uninspectable disagreement, not
    silent agreement.
    """
    disagreements: list[str] = []
    property_package = _strap_file(plastics_root, "property_package")
    if property_package is not None:
        drafts = _outline_chemical_drafts(_parse_strap_source(property_package))
        if row.chemical is not None:
            draft = drafts.get(row.identity_in_model)
            if draft is None:
                disagreements.append("chemical_not_in_package_source")
            else:
                disagreements += _chemical_source_disagreements(row.chemical, draft)
        oligomer = row.oligomer
        if oligomer is not None and oligomer.in_package_outline:
            draft = drafts.get(oligomer.chemical_id)
            if draft is None:
                disagreements.append("oligomer_not_in_package_source")
            elif oligomer.search_id:
                search = draft.get("search_ID")
                if not search:
                    disagreements.append("oligomer_search_id_uninspectable")
                elif search != oligomer.search_id:
                    disagreements.append("oligomer_search_id")

    process = process_assumptions_for(row, solvent)
    if process is None or process.committed_pair is None or not solvent:
        return tuple(disagreements)
    pair = (row.identity_in_model, str(solvent).strip().casefold())
    dissolution_path = _strap_file(plastics_root, "dissolution_steps")
    if dissolution_path is not None:
        temperature_k = process.dissolution_temperature_c + KELVIN_OFFSET
        disagreements += _step_disagreements(
            package_dissolution_steps_from_source(dissolution_path), pair, "committed_dissolution_step_missing", (
                ("package_dissolution_temperature_c", "temperature_k", temperature_k, 1e-9),
                ("package_dissolution_capacity", "capacity_wt_per_vol", process.dissolution_capacity_wt_per_vol, 1e-12),
                ("dissolution_tau_h", "tau_h", process.dissolution_tau_h, 1e-9)))
    precipitation_path = _strap_file(plastics_root, "precipitation_steps")
    if precipitation_path is not None:
        temperature_k = process.precipitation_temperature_c + KELVIN_OFFSET
        disagreements += _step_disagreements(
            package_precipitation_steps_from_source(precipitation_path), pair, "committed_precipitation_step_missing", (
                ("package_precipitation_temperature_c", "temperature_k", temperature_k, 1e-9),
                ("precipitation_solubility_wt_wt", "solubility_wt_wt", process.precipitation_solubility_wt_wt, 1e-9),
                ("precipitation_tau_h", "tau_h", process.precipitation_tau_h, 1e-9)))
    return tuple(disagreements)


def package_chemical_ids_from_source(property_package: Path) -> frozenset[str]:
    """IDs declared on STRAP_chemicals_outline, from source, no BioSTEAM."""
    entries = _outline_entries(_parse_strap_source(property_package))
    return frozenset(ident for ident in (_ast_string(entry) or _draft_id(entry) for entry in entries) if ident)


def package_chemical_ids(
    plastics_root: Optional[Path] = None,
) -> Optional[frozenset[str]]:
    root = plastics_root or resolve_plastics_path()
    source = _strap_file(root, "property_package") if root is not None else None
    return None if source is None else package_chemical_ids_from_source(source)
