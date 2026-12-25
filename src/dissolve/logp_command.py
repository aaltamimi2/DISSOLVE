"""`/contaminant logp`: contaminant partition numbers for typed pairs or a file of them."""

from __future__ import annotations

from typing import Any, Sequence

from rich.console import Console

# There is no contaminant setting: naming a contaminant in a separation question has it assessed.
_CONTAMINANT_NOTE = (
    "Contaminant removal has no setting: name the contaminant in your question, for example "
    "\"Plan a PVC/PET separation that also removes DEHP\". /contaminant logp still computes a partition coefficient."
)
_LOGP_USAGE = (
    "usage: /contaminant logp (--smiles <SMILES> | --file <path> | --job <handle> "
    "| --solvent-dft <name>) "
    "[--solvents <name,name>] [--reference <name>] [--absolute] "
    "[--literature-logp <float>]"
)
_LOGP_VALUE_FLAGS = {
    "--smiles": "smiles", "--file": "file", "--job": "job", "--solvent-dft": "solvent_dft",
    "--solvents": "solvents", "--reference": "reference", "--literature-logp": "literature_logp",
}


def _parse_contaminant_logp(tokens: Sequence[str]) -> dict[str, Any]:
    """The arguments of one /contaminant logp calculation. Raises ValueError with the usage on anything else."""
    given: dict[str, Any] = dict.fromkeys(_LOGP_VALUE_FLAGS.values())
    given["absolute"] = False
    words = iter(tokens)
    for flag in words:
        if flag == "--absolute":
            given["absolute"] = True
            continue
        value = next(words, None)
        if flag not in _LOGP_VALUE_FLAGS or value is None:
            raise ValueError(_LOGP_USAGE)
        if flag == "--literature-logp":
            try:
                value = float(value)
            except ValueError:
                raise ValueError(_LOGP_USAGE) from None
        given[_LOGP_VALUE_FLAGS[flag]] = value
    if sum(bool(given[source]) for source in ("smiles", "file", "job", "solvent_dft")) != 1:
        raise ValueError(_LOGP_USAGE)
    if given["literature_logp"] is not None and not given["smiles"]:
        raise ValueError(_LOGP_USAGE)
    given["solvents"] = [item.strip() for item in (given["solvents"] or "").split(",") if item.strip()]
    return given


def _parse_contaminant_slash(tokens: Sequence[str]) -> dict[str, Any] | None:
    """/contaminant logp is the one-shot calculation; anything else gets the note (None). Raises ValueError on a bad
    logp argument."""
    if tokens and tokens[0].strip().casefold() == "logp":
        return _parse_contaminant_logp(tokens[1:])
    return None


def _yes_no(flag: Any) -> str:
    return "yes" if flag else "no"


def _print_delta_rows(
    console: Console, computed: dict[str, Any], dft: str = "dft=not_run", *, batch: bool = False, scores: bool = False,
) -> None:
    """One solute's ΔlogD rows with where they come from. A batch names the file's line and leaves out theory and
    temperature; `scores` adds the activity coefficients and file digests behind each row."""
    line = f"line={computed.get('line')}  " if batch else ""
    inchikey = f"inchikey={computed.get('inchikey')}  " if batch else ""
    console.print(
        "delta provenance  "
        f"{line}{inchikey}"
        f"reference={computed.get('reference')}  "
        f"validation_status={computed.get('validation_status')}  "
        f"validated_ok={_yes_no(computed.get('validated_ok'))}  "
        f"{dft}"
    )
    for row in computed.get("results") or []:
        if not row.get("success"):
            console.print(f"[red]{row.get('error_code')}[/]  {line}solvent={row.get('query')}")
            continue
        theory = "" if batch else f"theory={row['level_of_theory']}  "
        temperature = "" if batch else f"T={row['temperature']}  "
        console.print(
            "delta  "
            f"{line}"
            f"solvent={row['solvent_key']}  "
            f"reference={row['reference']}  "
            f"delta_logd={row['delta_logd']:.4f}  "
            f"route={row['route']}  "
            f"param={row['parameterisation']}  "
            f"engine={row.get('engine') or 'orca'}  "
            f"basis={row.get('basis')}  "
            f"{theory}"
            f"n_conformers={row['n_conformers']}  "
            f"{temperature}"
            f"validation_status={row['validation_status']}  "
            f"validated_ok={_yes_no(row['validated_ok'])}  "
            f"{dft}"
        )
        if scores:
            console.print(
                "score  "
                f"ln_gamma_solvent={row['ln_gamma_solvent']:.6f}  "
                f"ln_gamma_reference={row['ln_gamma_reference']:.6f}  "
                f"volume_correction={row['volume_correction']:.6f}"
            )
            console.print(
                "digests  "
                f"solute_sha256={row['solute_sha256']}  "
                f"solvent_sha256={row['solvent_sha256']}  "
                f"reference_sha256={row['reference_sha256']}"
            )


def _run_contaminant_logp(
    console: Console, *, smiles: str | None, file: str | None, job: str | None, solvent_dft: str | None,
    solvents: list[str], reference: str | None, absolute: bool, literature_logp: float | None,
) -> None:
    """The one of the four sources that was given: a stored job, a solvent surface, a file of SMILES, or one SMILES."""
    from dissolve import cosmo_logp as cl

    if job:
        _print_logp_job(console, cl.solute_dft_job_status(job), submit=False)
        return
    if solvent_dft:
        _print_logp_job(console, cl.submit_solvent_dft_job(solvent_dft, background=True), submit=True)
        return
    asked = {"reference": "water" if reference is None else reference, "absolute": absolute}
    if file:
        _print_logp_batch(console, file, cl.compute_delta_logd_batch(file, solvents, **asked))
        return
    result = cl.ingest_smiles(smiles)
    if not result["success"]:
        console.print(f"[red]{result['error_code']}[/]")
        return
    coverage = cl.solvent_route_coverage()
    estimate = cl.estimate_dft_cost(
        int(result.get("n_atoms") or 1),
        int(result.get("n_rotatable_bonds") or 0),
    )
    console.print(
        "logp intake  "
        f"inchikey={result['inchikey']}  "
        f"n_atoms={result['n_atoms']}  "
        f"n_rotatable_bonds={result['n_rotatable_bonds']}  "
        f"estimated_wall_min={estimate['estimated_wall_min']}  "
        "dft=not_run  "
        f"coverage table={coverage['n_table']} "
        f"orca={coverage['n_orca']}/{coverage['n_table']} "
        f"cosmobase={coverage['n_cosmobase']}/{coverage['n_table']} "
        f"orca_param={coverage['orca_parameterisation']} "
        f"cosmobase_param={coverage['cosmobase_parameterisation']}"
    )
    if literature_logp is not None:
        _print_logp_sanity(console, cl.octanol_water_sanity(smiles, literature_logp))
        return
    if cl.orca_solute_cosmo_path(result["inchikey"]) is None:
        _print_logp_job(console, cl.submit_solute_dft_job(smiles, solvents, **asked), submit=True)
        return
    if not solvents and not absolute:
        console.print("reference=water (not computed)")
        return
    computed = cl.compute_delta_logd(smiles, solvents, **asked)
    if computed.get("error_code") == "absolute_logp_refused":
        console.print(f"[red]{computed['error_code']}[/]  reference is required")
        return
    if computed.get("error_code") == "solvent_not_available" and not computed.get("results"):
        console.print(f"[red]{computed['error_code']}[/]  reference={computed.get('reference_query')}")
        return
    _print_delta_rows(console, computed, scores=True)


def _print_logp_job(console: Console, record: dict[str, Any], *, submit: bool) -> None:
    """A COSMO job's handle, state and cost estimate. A submitted job always reads dft=not_run."""
    handle = record.get("handle") or ""
    estimate = record.get("estimate") or {}
    dft = "dft=not_run" if submit or not record.get("dft_ran") else "dft_ran=yes"
    line = (
        "logp job  "
        f"handle={handle}  "
        f"status={record.get('status')}  "
        f"reused={_yes_no(record.get('reused'))}  "
        f"estimated_wall_min={estimate.get('estimated_wall_min')}  "
        f"n_atoms={estimate.get('n_atoms')}  "
        f"n_rotatable_bonds={estimate.get('n_rotatable_bonds')}  "
        f"{dft}"
    )
    if record.get("validation_status"):
        line += f"  validation_status={record.get('validation_status')}"
        line += f"  validated_ok={_yes_no(record.get('validated_ok'))}"
    console.print(line)
    if record.get("error_code"):
        console.print(f"[red]{record['error_code']}[/]  handle={handle}")
    for refusal in record.get("refusals") or []:
        console.print(
            f"[red]{refusal.get('error_code')}[/]  "
            f"solvent={refusal.get('query') or refusal.get('solvent_key')}"
        )
    if not submit and isinstance(record.get("result"), dict):
        _print_delta_rows(console, record["result"], dft)


def _print_logp_sanity(console: Console, record: dict[str, Any]) -> None:
    """A computed octanol/water logP beside the literature value: a sanity check, never a gate or a validation."""
    console.print(
        "sanity octanol/water  "
        f"literature={record.get('literature_logp')}  "
        f"computed={record.get('computed_logp')}  "
        f"residual={record.get('residual')}  "
        f"role={record.get('role') or 'sanity_check'}  "
        "gate=no  "
        f"validation_status={record.get('validation_status')}  "
        "validated_ok=no  "
        f"route={record.get('route')}  "
        f"param={record.get('parameterisation')}  "
        "dft=not_run"
    )
    if record.get("error_code"):
        console.print(f"[red]{record['error_code']}[/]  role=sanity_check  gate=no")


def _print_logp_batch(console: Console, file: str, batch: dict[str, Any]) -> None:
    """A file with one SMILES per line: its counts, what was skipped or refused, and each solute's rows."""
    from dissolve import cosmo_logp as cl

    if batch.get("error_code") == "batch_file_unavailable":
        console.print(f"[red]{batch['error_code']}[/]  file={file}")
        return
    coverage = cl.solvent_route_coverage()
    console.print(
        "logp batch  "
        f"n_lines={batch['n_lines']}  "
        f"n_ok={batch['n_ok']}  "
        f"n_refused={batch['n_refused']}  "
        f"n_skipped={batch['n_skipped']}  "
        "dft=not_run  "
        f"max_concurrent_dft={batch['max_concurrent_dft']}  "
        f"coverage table={coverage['n_table']} "
        f"orca={coverage['n_orca']}/{coverage['n_table']} "
        f"orca_param={coverage['orca_parameterisation']}"
    )
    for skip in batch.get("skipped") or []:
        console.print(f"skipped  line={skip['line']}  reason={skip['reason']}")
    for row in batch.get("refused") or []:
        console.print(f"[red]{row.get('error_code')}[/]  line={row.get('line')}  smiles={row.get('smiles')}")
    for computed in batch.get("results") or []:
        if computed.get("success"):
            _print_delta_rows(console, computed, batch=True)
