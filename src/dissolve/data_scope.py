"""Which data cover the polymers and materials a question names."""

from __future__ import annotations

import math
from typing import Any, Optional

from . import thermodynamics as thermo
from .contracts import tool_error, tool_success
from .tool_inputs import _feed_names


def resolve_polymer_data_scope(
    feed_polymers: list[str],
    operating_solvent: Optional[str] = None,
    operating_temperature_c: Optional[float] = None,
    include_capability_inventory: bool = False,
) -> str:
    """Resolve labels, then use the HSP ML model only after a grid-data gap."""
    tool = "resolve_polymer_data_scope"
    if not isinstance(feed_polymers, (list, tuple)):
        return tool_error(tool, "feed_polymers must be a list", error_code="invalid_feed_polymers")
    requested = list(dict.fromkeys(str(value).strip() for value in feed_polymers if str(value).strip()))
    if not requested and include_capability_inventory is not True:
        return tool_error(tool, "feed_polymers cannot be empty", error_code="invalid_feed_polymers")
    has_solvent = bool(str(operating_solvent or "").strip())
    has_temperature = operating_temperature_c is not None
    if has_solvent != has_temperature:
        return tool_error(
            tool, "operating_solvent and operating_temperature_c must be supplied together.",
            error_code="incomplete_operating_condition",
        )
    if has_temperature:
        try:
            operating_temperature_c = float(operating_temperature_c)
        except (TypeError, ValueError):
            return tool_error(tool, "operating_temperature_c must be numeric.", error_code="invalid_temperature")
        if not math.isfinite(operating_temperature_c):
            return tool_error(tool, "operating_temperature_c must be finite.", error_code="invalid_temperature")
    solvent_key = thermo.resolve_solvent(str(operating_solvent)) if has_solvent else None
    modeled, unsupported = _feed_names(requested)
    rows = []
    for label in requested:
        resolved, _ = _feed_names([label])
        row: dict[str, Any] = {
            "requested_polymer": label,
            "canonical_identity": thermo.resolve_polymer_identity(label),
            "modeled_polymers": resolved,
            "status": "supported" if resolved else "out_of_scope",
            "evidence_path": "thermodynamic" if resolved else "no_local_data",
        }
        if resolved and solvent_key and operating_temperature_c is not None:
            operating_results = []
            for polymer in resolved:
                evidence = thermo.get_solubility_result(
                    polymer, solvent_key, operating_temperature_c,
                )
                if not evidence.get("available"):
                    continue
                operating_results.append({
                    "polymer": polymer,
                    "solvent": thermo.canonical_solvent_name(solvent_key),
                    "temperature_c": operating_temperature_c,
                    "solubility_wt_pct": evidence["solubility_pct"],
                })
            row["operating_condition_results"] = operating_results
        if not resolved:
            from .analysis import hsp_fallback_evidence

            fallback = hsp_fallback_evidence(
                label, [str(operating_solvent)] if has_solvent else None,
            )
            row["hsp_fallback"] = fallback
            if fallback["status"] != "no_hsp_record":
                row["evidence_path"] = "hsp_fallback"
        rows.append(row)
    supported = [row["requested_polymer"] for row in rows if row["status"] == "supported"]
    fallback = [row["requested_polymer"] for row in rows if row["evidence_path"] == "hsp_fallback"]
    no_data = [row["requested_polymer"] for row in rows if row["evidence_path"] == "no_local_data"]
    operating_condition = (
        {
            "solvent": thermo.canonical_solvent_name(solvent_key) if solvent_key else str(operating_solvent),
            "temperature_c": operating_temperature_c,
        }
        if has_solvent else None
    )
    capability_inventory = ({
        "available_thermodynamic_solvents": sorted(thermo.canonical_solvent_name(item) for item in thermo.get_available_solvents()), "available_thermodynamic_solvent_count": len(thermo.get_available_solvents()),
    } if include_capability_inventory else {})
    return tool_success(
        tool, analysis_type="polymer_data_scope",
        requested_polymers=requested, requested_label_count=len(requested),
        supported_requested_polymers=supported,
        unsupported_requested_polymers=unsupported,
        hsp_fallback_requested_polymers=fallback,
        no_local_data_requested_polymers=no_data,
        available_thermodynamic_polymers=(
            sorted(thermo.get_available_polymers()) if unsupported or include_capability_inventory is True else []
        ),
        polymers=modeled, modeled_polymer_count=len(modeled), results=rows,
        operating_condition=operating_condition,
        **capability_inventory,
        **thermo.solvent_scope_stamp(),
        warnings=[
            "The HSP Random Forest is temperature-independent binary screening trained on RED < 1 labels; it is not wt% solubility.",
            "Coverage does not establish a feasible route or experimental validation.",
        ],
        model_basis=(
            "stored-grid thermodynamics, "
            "then checksummed HSP Random Forest fallback"
        ),
    )


def lookup_material_database_membership(material_names: list[str]) -> str:
    """Check each label independently against polymer and solvent namespaces."""
    tool = "lookup_material_database_membership"
    if not isinstance(material_names, (list, tuple)):
        return tool_error(
            tool, "material_names must be a list",
            error_code="invalid_material_names",
        )
    requested = list(dict.fromkeys(
        str(value).strip() for value in material_names
        if str(value).strip()
    ))
    if not requested:
        return tool_error(
            tool, "material_names cannot be empty",
            error_code="invalid_material_names",
        )
    results = []
    for label in requested:
        polymer_identity = thermo.resolve_polymer_identity(label)
        modeled_polymers = list(thermo.expand_polymer_identity(label))
        solvent_key = thermo.resolve_solvent(label)
        namespaces = []
        if polymer_identity is not None:
            namespaces.append("polymer_identity")
        if modeled_polymers:
            namespaces.append("thermodynamic_polymer")
        if solvent_key is not None:
            namespaces.append("thermodynamic_solvent")
        results.append({
            "requested_material": label,
            "namespace_memberships": namespaces,
            "polymer_identity": polymer_identity,
            "modeled_polymer_identities": modeled_polymers,
            "solvent_identity": (
                thermo.canonical_solvent_name(solvent_key)
                if solvent_key is not None else None
            ),
            "present_in_database": bool(namespaces),
        })
    return tool_success(
        tool,
        analysis_type="material_database_membership",
        requested_materials=requested,
        known_materials=[
            row["requested_material"] for row in results
            if row["present_in_database"]
        ],
        unknown_materials=[
            row["requested_material"] for row in results
            if not row["present_in_database"]
        ],
        results=results,
        warnings=[
            "Namespace membership identifies local records; it does not by "
            "itself establish a process condition or experimental validation.",
        ],
        model_basis="canonical polymer identity registry and admitted thermodynamic solvent aliases",
    )
