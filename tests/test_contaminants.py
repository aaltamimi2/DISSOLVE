"""Contaminants tests."""
from __future__ import annotations

import errno
import fcntl
import hashlib
import inspect
import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path

import duckdb
import pytest
from guards import block_conformers, block_processes
from rich.console import Console
from standin_tea import patch_everywhere

from dissolve import (
    agent, contaminant_removal, contaminant_workbook, contaminants, plastchem_release, plastchem_store, separation, tea,
    tea_ranking, thermodynamics,
)
from dissolve import contaminant_workbook as C
from dissolve import cosmo_logp as cl
from dissolve.cli import CliApp
from dissolve.contracts import parse_tool_result
from dissolve.cosmo_logp import Atom
from dissolve.logp_command import _parse_contaminant_slash
from dissolve.session import bind_tool_session, new_session


@pytest.fixture(autouse=True)
def _live_tea_works(monkeypatch, tmp_path):
    """TEA answers only when live TEA works; these tests stand in a working engine (tests of the check itself
    override this) and never see this checkout's own live environment (.venv-tea, vendor/plastics)."""
    monkeypatch.setattr(tea, "_live_tea_blocker", lambda: None)
    patch_everywhere(monkeypatch, tea, "_REPO_TEA_PYTHON", tmp_path / "no-venv-tea" / "python")
    monkeypatch.setattr(tea.tea_polymer_parameters, "VENDORED_PLASTICS", tmp_path / "no-vendored-plastics")


@pytest.fixture(autouse=True)
def _cosmo_jobs_in_tmp(monkeypatch, tmp_path):
    """COSMO jobs, DFT slot locks and ORCA surfaces never land in ~/cosmo-artifacts."""
    monkeypatch.setenv(cl.JOBS_DIR_ENV, str(tmp_path / "cosmo-jobs"))
    monkeypatch.setenv(cl.ARTIFACTS_DIR_ENV, str(tmp_path / "cosmo-artifacts"))


@pytest.fixture
def held_files_only(monkeypatch):
    """No process starts (ORCA and openCOSMO-RS each run in one) and no conformer is embedded for a new run."""
    commands, embedded = block_processes(monkeypatch), block_conformers(monkeypatch)
    yield
    assert commands == [] and embedded == []


@pytest.fixture
def held_surfaces(monkeypatch, tmp_path):
    """Made-up ORCA surfaces and COSMObase files where the command line looks for them. The real ones are not published
    (COSMObase is licensed; new surfaces need ORCA 6), and only their names matter when ln(gamma) is stubbed."""
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    monkeypatch.setenv(cl.ARTIFACTS_DIR_ENV, str(artifacts))
    monkeypatch.setattr(cl, "DEFAULT_COSMOBASE_SOLVENTS_DIR", solvents)


# --- from test_contaminant_aliases.py: Commit F: table lookup + served identity. No query-time parser.
_ROOT = Path(__file__).resolve().parents[1]


_HELD = _ROOT / "src/dissolve/data/contaminant_cas_phthalates.local.v1.json"


_HELD_SHA256 = "eca9233329f8a33612996fd40669d94bdcd8036ed2641e51439bb3e18ee8654c"


_PIN = "866d769b6a140bf289c5036fd5c0d7d2b6f424cb7994e71c76e16a1a1d9a4c5f"


_SHORTS = ("BBP", "DEHP", "DiDP", "DiNP", "DBP", "DnHP", "DnOP", "DEP")


_OWNER = {
    "butyl benzyl phthalate (bbp)": ("85-68-7", "2347"),
    "di-(2-ethylhexyl) phthalate (dehp)": ("117-81-7", "8343"),
    "di-isodecyl phthalate(didp)": ("26761-40-0", "33599"),
    "di-isononyl phthalate (dinp)": ("28553-12-0", "590836"),
    "di-n-butyl phthalate (dbp)": ("84-74-2", "3026"),
    "di-n-hexyl phthalate (dnhp)": ("84-75-3", "6786"),
    "di-n-octyl phthalate (dnop)": ("117-84-0", "8346"),
    "diethyl phthalate (dep)": ("84-66-2", "6781"),
}


_PERFLUORO_SOLVENT_CAS = {
    "355-25-9", "335-57-9", "355-42-0", "678-26-2",
    "355-02-2", "116-14-3", "76-05-1",
}


_BASIS = {"cas_verified", "held_snapshot", "catalog_declared"}


def _key(value: object) -> str:
    return " ".join(str(value or "").strip().casefold().split())


def _rows() -> list[tuple]:
    return contaminants._connection().execute(
        "SELECT alias, contaminant_key, canonical_name, family, "
        "cas_number, resolution_basis, pubchem_cid FROM contaminant_aliases"
    ).fetchall()


def _meta(key: str) -> str:
    return contaminants._connection().execute(
        "SELECT value FROM metadata WHERE key=?", [key]
    ).fetchone()[0]


def test_held_file_and_pin_are_the_verified_bytes():
    assert hashlib.sha256(_HELD.read_bytes()).hexdigest() == _HELD_SHA256
    assert json.loads(_HELD.read_text())["schema"] == (
        "dissolve.contaminant-cas.local.v1"
    )
    digest = hashlib.sha256(contaminants._ASSET.read_bytes()).hexdigest()
    assert digest == _PIN
    assert contaminants._ASSET_SHA256 == _PIN


def test_thirty_four_keys_and_workbook_counts_do_not_grow():
    con = contaminants._connection()
    assert con.execute("SELECT COUNT(*) FROM contaminants").fetchone()[0] == 34
    families = dict(con.execute(
        "SELECT family, COUNT(*) FROM contaminants GROUP BY family"
    ).fetchall())
    assert families == {"PFAS": 26, "Phthalates": 8}
    assert con.execute("SELECT COUNT(*) FROM logd").fetchone()[0] == 1088
    assert con.execute("SELECT COUNT(*) FROM miscibility").fetchone()[0] == 1344
    keys = {
        row[0] for row in con.execute(
            "SELECT DISTINCT contaminant_key FROM contaminant_aliases"
        ).fetchall()
    }
    catalog = {
        row[0] for row in con.execute(
            "SELECT contaminant_key FROM contaminants"
        ).fetchall()
    }
    assert keys == catalog
    assert len(keys) == 34


def test_every_row_has_a_three_token_resolution_basis():
    columns = {
        row[0]
        for row in contaminants._connection().execute(
            "DESCRIBE contaminant_aliases"
        ).fetchall()
    }
    assert columns == {
        "alias", "contaminant_key", "canonical_name", "family",
        "cas_number", "resolution_basis", "pubchem_cid",
    }
    assert "cas_status" not in columns
    keys_by_basis: dict[str, set[str]] = defaultdict(set)
    for alias, key, _name, family, cas, basis, cid in _rows():
        assert basis in _BASIS
        assert basis
        keys_by_basis[basis].add(key)
        if basis == "cas_verified":
            assert family == "Phthalates"
            assert cas and cid
            assert (cas, cid) == _OWNER[key]
        elif basis == "catalog_declared":
            assert family == "PFAS"
            assert cas is None
            assert cid is None
        else:
            raise AssertionError("held_snapshot must be empty today")
    assert keys_by_basis["cas_verified"] == set(_OWNER)
    assert len(keys_by_basis["catalog_declared"]) == 26
    assert "held_snapshot" not in keys_by_basis
    assert _meta("cas_absent_count") == "26"
    assert _meta("cas_local_count") == "8"
    assert _meta("held_snapshot_count") == "0"


def test_cas_discipline_on_rows_that_have_one():
    folded: dict[str, set[tuple[str, str | None]]] = defaultdict(set)
    cas_keys: dict[str, set[str]] = defaultdict(set)
    for alias, key, name, _family, cas, basis, cid in _rows():
        folded[_key(alias)].add((key, cas))
        if cas:
            cas_keys[cas].add(key)
            assert basis in {"cas_verified", "held_snapshot"}
            if basis == "cas_verified":
                assert cid
        else:
            assert basis == "catalog_declared"
            assert cid is None
        assert _key(name) or name
    assert all(len(group) == 1 for group in folded.values())
    assert all(len(group) == 1 for group in cas_keys.values())


def test_eight_phthalate_shorts_are_cas_verified_rows():
    con = contaminants._connection()
    for short in _SHORTS:
        row = con.execute(
            "SELECT contaminant_key, family, cas_number, "
            "resolution_basis, pubchem_cid "
            "FROM contaminant_aliases WHERE lower(alias)=lower(?)",
            [short],
        ).fetchone()
        assert row is not None, short
        assert row[1] == "Phthalates"
        assert (row[2], row[4]) == _OWNER[row[0]]
        assert row[3] == "cas_verified"
    for cas, cid in _OWNER.values():
        rows = con.execute(
            "SELECT DISTINCT contaminant_key, pubchem_cid "
            "FROM contaminant_aliases WHERE cas_number=?",
            [cas],
        ).fetchall()
        assert len(rows) == 1
        assert rows[0][1] == cid


def test_traps_are_not_in_the_table():
    aliases = {_key(row[0]) for row in _rows()}
    assert "2-ethylhexyl" not in aliases
    assert "heptafluoropropoxy" not in aliases
    assert "dioctyl phthalate" not in aliases
    assert "genx" not in aliases
    assert "pfoa" not in aliases
    assert not any(row[4] in _PERFLUORO_SOLVENT_CAS for row in _rows())
    assert not any(row[4] == "131-11-3" for row in _rows())
    dehp = [
        row for row in _rows()
        if row[1] == "di-(2-ethylhexyl) phthalate (dehp)"
    ]
    assert {row[4] for row in dehp} == {"117-81-7"}
    assert {row[6] for row in dehp} == {"8343"}
    assert all("dioctyl" not in _key(row[0]) for row in dehp)


def test_parenthetical_pfas_are_catalog_declared_with_null_cas():
    con = contaminants._connection()
    rows = con.execute(
        """
        SELECT contaminant_key, cas_number, resolution_basis, pubchem_cid
        FROM contaminant_aliases
        WHERE contaminant_key LIKE '%heptafluoropropoxy%'
        """
    ).fetchall()
    keys = {row[0] for row in rows}
    assert keys == {
        "2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoic acid",
        "ammonium 2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoate",
    }
    assert all(
        cas is None and basis == "catalog_declared" and cid is None
        for _key, cas, basis, cid in rows
    )


def _data(raw: str) -> dict:
    return parse_tool_result(raw)["data"]


def test_lookup_is_the_table_and_the_parser_is_gone():
    for row in _rows():
        assert contaminant_workbook._expand([row[0]])[0] == [row[2]]  # every alias of the table, and nothing derived from one:
    invented = ["a new phthalate (DEHP)", "(DEHP)", "di-(2-ethylhexyl) phthalate"]
    assert not {_key(name) for name in invented} & {row[0] for row in _rows()}
    assert contaminant_workbook._expand(invented)[:2] == ([], invented)
    assert not hasattr(contaminants, "_TRAILING_SHORT_NAME")
    assert not hasattr(contaminants, "_name_aliases")
    supported, unsupported, families, _uncovered = contaminant_workbook._expand(
        ["DEHP", "117-81-7", "2-ethylhexyl", "heptafluoropropoxy", "PFOA"]
    )
    # PFOA resolves through the explicit acronym table (2026-09-24), not a parser: name fragments still do not.
    assert supported == ["di-(2-ethylhexyl) phthalate (DEHP)", "Perfluorooctanoic Acid"]
    assert families == ["PFAS", "Phthalates"]
    assert unsupported == ["2-ethylhexyl", "heptafluoropropoxy"]
    refuse = _data(contaminant_workbook.screen_contaminant_leaching(
        "LDPE", ["2-ethylhexyl", "heptafluoropropoxy"],
    ))
    assert refuse["success"] is False
    assert refuse["error_code"] == "unsupported_contaminants"
    assert refuse["unsupported_contaminants"] == [
        "2-ethylhexyl", "heptafluoropropoxy",
    ]
    parameters = inspect.signature(separation.plan_multistage_separation).parameters
    assert "contaminants" in parameters and "contaminant_route" in parameters
    assert "contaminant_mode" not in parameters  # no setting and no mode argument (owner, 2026-10-05)
    assert not hasattr(separation, "plan_multistage_separation_with_contaminants")


def test_eight_shorts_and_hfpo_catalog_rows_serve_the_basis():
    for short, (cas, cid) in zip(_SHORTS, [_OWNER[k] for k in (
        "butyl benzyl phthalate (bbp)",
        "di-(2-ethylhexyl) phthalate (dehp)",
        "di-isodecyl phthalate(didp)",
        "di-isononyl phthalate (dinp)",
        "di-n-butyl phthalate (dbp)",
        "di-n-hexyl phthalate (dnhp)",
        "di-n-octyl phthalate (dnop)",
        "diethyl phthalate (dep)",
    )]):
        supported, unsupported, _families, _uncovered = contaminant_workbook._expand([short])
        assert unsupported == []
        catalog = contaminant_workbook._contaminant_catalog(supported)
        assert len(catalog) == 1
        row = catalog[0]
        assert row["resolution_basis"] == "cas_verified"
        assert row["identity_verified"] is True
        assert row["cas_number"] == cas
        assert row["pubchem_cid"] == cid
    names = [
        "2,3,3,3-Tetrafluoro-2-(heptafluoropropoxy)propanoic acid",
        "2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoic acid",
        "Ammonium 2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoate",
        "ammonium 2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoate",
    ]
    supported, unsupported, _families, _uncovered = contaminant_workbook._expand(names)
    assert unsupported == []
    assert supported == [
        "2,3,3,3-Tetrafluoro-2-(heptafluoropropoxy)propanoic acid",
        "Ammonium 2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoate",
    ]
    catalog = contaminant_workbook._contaminant_catalog(supported)
    assert {row["contaminant_key"] for row in catalog} == {
        "2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoic acid",
        "ammonium 2,3,3,3-tetrafluoro-2-(heptafluoropropoxy)propanoate",
    }
    assert all(
        row["resolution_basis"] == "catalog_declared"
        and row["identity_verified"] is False
        and row["cas_number"] is None
        for row in catalog
    )


def test_served_catalog_marks_only_cas_verified_as_identity_verified():
    screens = (
        contaminant_workbook.screen_contaminant_leaching,
        contaminant_workbook.screen_contaminant_strap_removal,
        contaminant_workbook.compare_contaminant_removal_modes,
    )
    for screen in screens:
        pfas = _data(screen("LDPE", ["PFAS"]))
        catalog = pfas["contaminant_catalog"]
        assert len(catalog) == 26
        assert all(
            row["resolution_basis"] == "catalog_declared"
            and row["identity_verified"] is not True
            and row["cas_number"] is None
            for row in catalog
        )
        dehp = _data(screen("LDPE", ["DEHP"]))
        assert len(dehp["contaminant_catalog"]) == 1
        row = dehp["contaminant_catalog"][0]
        assert row["resolution_basis"] == "cas_verified"
        assert row["identity_verified"] is True
        assert row["cas_number"] == "117-81-7"
        assert row["pubchem_cid"] == "8343"


# --- from test_contaminant_cli.py: v3 §8 commit 1: /contaminant CLI skin, not a solvents bind.
def _app(tmp_path, monkeypatch, **kwargs):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    buf = io.StringIO()
    app = CliApp(
        session_id="contaminant-cli",
        store_root=tmp_path,
        console=Console(file=buf, force_terminal=True, width=80, color_system=None),
        **kwargs,
    )
    return app, buf


def test_only_logp_parses_every_other_token_gets_the_note():
    """There is no contaminant setting (owner, 2026-10-05): every /contaminant token but logp gets the note (None)
    and stores nothing; logp still parses its own arguments."""
    for tokens in ([], ["off"], ["leaching"], ["strap"], ["swing"], ["compare"], ["bind"], ["banana"]):
        assert _parse_contaminant_slash(tokens) is None
    try:
        _parse_contaminant_slash(["logp"])
        raise AssertionError("expected ValueError")
    except ValueError as error:
        assert "--smiles" in str(error) and "--file" in str(error)


def test_old_setting_commands_print_the_note_and_store_nothing(tmp_path, monkeypatch):
    from dissolve import cli

    app, buf = _app(tmp_path, monkeypatch)
    for text in ("/contaminant leaching", "/contaminant swing", "/contaminant strap", "/contaminant", "/contaminant compare",
                 "/contaminant bind"):
        assert app.handle_command(text) is False
    assert "contaminant_mode" not in app.session
    assert buf.getvalue().count("Contaminant removal has no setting") == 6
    asked = []

    def model_turn(query, **_kwargs):
        asked.append(query)
        return agent.TurnResult(answer="ok", status="completed", tool_trace=[], turn_record="")

    monkeypatch.setattr(cli, "run_turn", model_turn)
    app.ask("/contaminant strap")  # a question is never read as a command
    assert asked == ["/contaminant strap"]
    assert buf.getvalue().count("Contaminant removal has no setting") == 6
    for gone in ("_contaminant_picker_options", "_format_contaminant_default", "_last_contaminant_screen"):
        assert not hasattr(cli, gone)
    assert not hasattr(CliApp, "_pick_contaminant_mode") and not hasattr(CliApp, "_run_contaminant_compare")


def test_a_stored_contaminant_mode_changes_nothing():
    """Chats saved before 2026-10-05 may still hold contaminant_mode, in any shape. Nothing reads it: plans with and
    without contaminants and the screens come out the same whatever it holds."""
    def run(mode):
        record = new_session()
        if mode is not None:
            record["contaminant_mode"] = mode
        with bind_tool_session(record):
            return (
                separation.plan_multistage_separation(["LDPE", "PP"]),
                separation.plan_multistage_separation(["LDPE", "PET"], contaminants=["DEHP"]),
                contaminant_workbook.screen_contaminant_leaching(
                    "LDPE", ["di-(2-ethylhexyl) phthalate (DEHP)"], solvents=["toluene"],
                ),
            )

    unset = run(None)
    for mode in ({"mode": "off"}, {"mode": "leaching"}, {"mode": "strap"}, {"mode": "swing"}, {"mode": None}, "junk", 7):
        assert run(mode) == unset
    assert _data(unset[2])["success"] is True


def test_logp_one_shot_parses_smiles_and_does_not_persist_a_mode(tmp_path, monkeypatch):
    app, buf = _app(tmp_path, monkeypatch)
    app.session["contaminant_mode"] = {"mode": "leaching"}
    assert app.handle_command(
        "/contaminant logp --smiles CCOC(=O)c1ccccc1C(=O)OCC"
    ) is False
    assert app.session.get("contaminant_mode") == {"mode": "leaching"}
    text = buf.getvalue()
    assert "FLKPEMZONWLCSK-UHFFFAOYSA-N" in text
    assert "dft=not_run" in text
    assert "n_rotatable_bonds=" in text
    assert "invalid_smiles" not in text
    assert "table=33" in text
    assert "orca=5/33" in text


def test_logp_solvents_report_routes_and_refuse_a_cousin_substitute(tmp_path, monkeypatch):
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command(
        "/contaminant logp --smiles CCOC(=O)c1ccccc1C(=O)OCC "
        "--solvents toluene,xylene,water"
    ) is False
    assert "contaminant_mode" not in app.session
    text = buf.getvalue()
    assert "FLKPEMZONWLCSK-UHFFFAOYSA-N" in text
    assert "dft=not_run" in text
    assert "solvent_not_available" in text
    assert "solvent=xylene" in text
    assert "water" in text
    assert "24a" in text
    for line in text.splitlines():
        if "xylene" in line and "delta_logd=" in line:
            raise AssertionError(line)


def test_logp_is_the_only_contaminant_command():
    try:
        _parse_contaminant_slash(["logp"])
        raise AssertionError("expected ValueError")
    except ValueError as error:
        assert "--smiles" in str(error)
        assert "--file" in str(error)
    assert _parse_contaminant_slash(["banana"]) is None  # the note, not a usage error


def test_logp_absolute_is_refused_and_does_not_persist(tmp_path, monkeypatch):
    app, buf = _app(tmp_path, monkeypatch)
    parsed = _parse_contaminant_slash(["logp", "--smiles", "CC", "--absolute"])
    assert parsed["absolute"] is True
    assert app.handle_command(
        "/contaminant logp --smiles CCOC(=O)c1ccccc1C(=O)OCC --absolute"
    ) is False
    assert "contaminant_mode" not in app.session
    text = buf.getvalue()
    assert "absolute_logp_refused" in text
    assert "delta_logd=" not in text.lower()
    assert "dft=not_run" in buf.getvalue() or "dft=not_run" in text or "absolute_logp_refused" in text


def test_logp_prints_delta_against_named_water_when_gamma_is_mocked(
    tmp_path, monkeypatch, held_surfaces, held_files_only,
):
    monkeypatch.setattr(
        cl, "ln_gamma_infinite_dilution",
        lambda *a, **k: 1.0,
    )
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command(
        "/contaminant logp --smiles CCOC(=O)c1ccccc1C(=O)OCC "
        "--solvents dichloromethane,toluene,xylene"
    ) is False
    assert "contaminant_mode" not in app.session
    text = buf.getvalue()
    assert "FLKPEMZONWLCSK-UHFFFAOYSA-N" in text or cl.DEP_INCHIKEY in text
    assert "reference=water" in text
    assert "delta_logd=" in text
    assert "param=24a" in text
    assert "param=2002" in text
    assert "solvent_not_available" in text
    assert "solvent=xylene" in text
    assert "validated_ok=yes" not in text
    assert "dft=not_run" in text
    assert "solute_sha256=" in text
    assert "ln_gamma_solvent=" in text
    row = r"delta solvent={} reference=water delta_logd=\S+ route=\S+ param={} "
    unwrapped = " ".join(text.split())
    for solvent, parameterisation in (("dichloromethane", "24a"), ("toluene", "2002")):
        assert re.search(row.format(solvent, parameterisation), unwrapped)
    for line in text.splitlines():
        if "xylene" in line and "delta_logd=" in line:
            raise AssertionError(line)


def test_logp_unknown_smiles_is_no_validation_basis(tmp_path, monkeypatch, held_surfaces, held_files_only):
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command(
        "/contaminant logp --smiles CCO --solvents toluene"
    ) is False
    text = buf.getvalue()
    assert "no_validation_basis" in text
    assert "validated_ok=yes" not in text
    assert "solvent_orca_unavailable" in text
    assert "handle=" in text
    assert "estimated_wall_min=" in text
    assert "dft=not_run" in text
    assert "contaminant_mode" not in app.session


def test_logp_file_is_not_a_persistent_mode_and_continues_after_a_refusal(
    tmp_path, monkeypatch, held_surfaces, held_files_only,
):
    monkeypatch.setattr(cl, "ln_gamma_infinite_dilution", lambda *a, **k: 1.0)
    smiles_file = tmp_path / "batch.smi"
    smiles_file.write_text("\n".join([cl.DEP_SMILES, "not_a_smiles", "CCO"]) + "\n")
    parsed = _parse_contaminant_slash(
        ["logp", "--file", str(smiles_file), "--solvents", "toluene,xylene"]
    )
    assert parsed["file"] == str(smiles_file)
    assert parsed["smiles"] is None
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command(
        f"/contaminant logp --file {smiles_file} --solvents toluene,xylene"
    ) is False
    assert "contaminant_mode" not in app.session
    text = buf.getvalue()
    assert "logp batch" in text
    assert "n_ok=" in text
    assert "n_refused=" in text
    assert "invalid_smiles" in text
    assert "line=2" in text
    assert "delta_logd=" in text
    assert "reference=water" in text
    assert "solvent_not_available" in text
    assert "solvent=xylene" in text
    assert "no_validation_basis" in text
    assert "validated_ok=yes" not in text
    assert "dft=not_run" in text
    assert "max_concurrent_dft=4" in text


def test_logp_file_xor_smiles_and_missing_file_are_named(tmp_path, monkeypatch):
    try:
        _parse_contaminant_slash(["logp", "--smiles", "CC", "--file", "x.smi"])
        raise AssertionError("expected ValueError")
    except ValueError as error:
        assert "logp" in str(error)
    app, buf = _app(tmp_path, monkeypatch)
    missing = tmp_path / "missing.smi"
    assert app.handle_command(f"/contaminant logp --file {missing} --solvents toluene") is False
    assert "contaminant_mode" not in app.session
    assert "batch_file_unavailable" in buf.getvalue()
    assert "banana" not in buf.getvalue()


def test_logp_job_xor_and_status_query(tmp_path, monkeypatch, held_files_only):
    from dissolve import cosmo_logp as cl

    monkeypatch.setenv("DISSOLVE_COSMO_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("DISSOLVE_COSMO_ARTIFACTS_DIR", str(tmp_path / "orca"))
    try:
        _parse_contaminant_slash(["logp", "--smiles", "CC", "--job", "abc"])
        raise AssertionError("expected ValueError")
    except ValueError as error:
        assert "--smiles" in str(error) or "logp" in str(error)
    try:
        _parse_contaminant_slash(["logp", "--smiles", "CC", "--solvent-dft", "1-octanol"])
        raise AssertionError("expected ValueError")
    except ValueError as error:
        assert "logp" in str(error)
    parsed = _parse_contaminant_slash(["logp", "--job", "missing-handle"])
    assert parsed["job"] == "missing-handle"
    assert parsed["smiles"] is None
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command("/contaminant logp --job missing-handle") is False
    assert "job_not_found" in buf.getvalue()
    assert "banana" not in buf.getvalue()
    assert not (tmp_path / "jobs").exists()


_FOREVER_S = 60.0  # longer than any run here takes on a busy machine; only a failing test waits this long


def _ended_job(handle: str, jobs_dir: Path) -> dict:
    deadline = time.monotonic() + _FOREVER_S
    while time.monotonic() < deadline:
        record = cl.solute_dft_job_status(handle, jobs_dir=jobs_dir)
        if record.get("status") in {"done", "failed"}:
            return record
        time.sleep(0.02)
    raise AssertionError(f"job {handle} did not end: {record}")


def test_logp_new_smiles_returns_handle_and_estimate_without_blocking(
    tmp_path, monkeypatch,
):
    from dissolve import cosmo_logp as cl

    jobs = tmp_path / "jobs"
    monkeypatch.setenv("DISSOLVE_COSMO_JOBS_DIR", str(jobs))
    monkeypatch.setenv("DISSOLVE_COSMO_ARTIFACTS_DIR", str(tmp_path / "orca"))
    release, finished = threading.Event(), threading.Event()

    def runner(ctx):
        release.wait(timeout=_FOREVER_S)
        dest = Path(ctx["artifacts_dir"]) / f"{ctx['inchikey']}_cosmo.solute.orcacosmo"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("dummy-surface\n")
        finished.set()
        return {"orcacosmo": dest}

    monkeypatch.setattr(cl, "run_dft_orca", runner)
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command("/contaminant logp --smiles CCO") is False
    assert not finished.is_set()  # the command is back while its run is still held
    release.set()
    assert finished.wait(timeout=_FOREVER_S)  # and it was this run that the command had started
    text = buf.getvalue()
    assert "handle=" in text
    assert "estimated_wall_min=" in text
    assert "n_atoms=" in text
    assert "n_rotatable_bonds=" in text
    assert "dft=not_run" in text
    assert "contaminant_mode" not in app.session
    assert "%pal" not in text
    handle = None
    for token in text.split():
        if token.startswith("handle="):
            handle = token.split("=", 1)[1]
    assert handle
    assert _ended_job(handle, jobs)["dft_ran"] is True
    app2, buf2 = _app(tmp_path, monkeypatch)
    assert app2.handle_command(f"/contaminant logp --job {handle}") is False
    status = buf2.getvalue()
    assert handle in status
    assert "job_not_found" not in status


def test_logp_solvent_dft_returns_handle_without_blocking(tmp_path, monkeypatch):
    from dissolve import cosmo_logp as cl

    monkeypatch.setenv("DISSOLVE_COSMO_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("DISSOLVE_COSMO_ARTIFACTS_DIR", str(tmp_path / "orca"))
    release, finished = threading.Event(), threading.Event()

    def runner(ctx):
        release.wait(timeout=_FOREVER_S)
        dest = Path(ctx["artifacts_dir"]) / "octanol_cosmo.solute.orcacosmo"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("dummy-octanol-surface\n")
        finished.set()
        return {"orcacosmo": dest}

    monkeypatch.setattr(cl, "run_dft_orca", runner)
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command("/contaminant logp --solvent-dft 1-octanol") is False
    assert not finished.is_set()  # the command is back while its run is still held
    release.set()
    assert finished.wait(timeout=_FOREVER_S)  # and it was this run that the command had started
    text = buf.getvalue()
    assert "handle=" in text
    assert "estimated_wall_min=" in text
    assert "dft=not_run" in text
    assert "contaminant_mode" not in app.session
    assert "%pal" not in text
    parsed = _parse_contaminant_slash(["logp", "--solvent-dft", "octanol"])
    assert parsed["solvent_dft"] == "octanol"
    assert parsed["smiles"] is None


def test_logp_literature_is_a_sanity_check_never_a_gate(tmp_path, monkeypatch, held_files_only):
    from dissolve import cosmo_logp as cl

    parsed = _parse_contaminant_slash(
        ["logp", "--smiles", "CCO", "--literature-logp", "-0.31"],
    )
    assert parsed["smiles"] == "CCO"
    assert parsed["literature_logp"] == -0.31
    try:
        _parse_contaminant_slash(
            ["logp", "--solvent-dft", "octanol", "--literature-logp", "1.2"],
        )
        raise AssertionError("expected ValueError")
    except ValueError as error:
        assert "usage: /contaminant logp" in str(error)

    monkeypatch.setenv("DISSOLVE_COSMO_JOBS_DIR", str(tmp_path / "jobs"))
    monkeypatch.setenv("DISSOLVE_COSMO_ARTIFACTS_DIR", str(tmp_path / "orca"))
    monkeypatch.setattr(
        cl, "submit_solute_dft_job",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("sanity must not start DFT")),
    )
    app, buf = _app(tmp_path, monkeypatch)
    assert app.handle_command(
        "/contaminant logp --smiles CCO --literature-logp -0.31"
    ) is False
    text = buf.getvalue()
    assert "octanol_orca_unavailable" in text
    assert "role=sanity_check" in text
    assert "gate=no" in text
    assert "validated_ok=no" in text
    assert "handle=" not in text
    assert "contaminant_mode" not in app.session
    assert "dft=not_run" in text
    assert not (tmp_path / "jobs").exists()

    artifacts = tmp_path / "orca"
    artifacts.mkdir(parents=True, exist_ok=True)
    (artifacts / "water_cosmo.solute.orcacosmo").write_text("dummy-water\n")
    (artifacts / "dep_cosmo.solute.orcacosmo").write_text("dummy-dep\n")
    (artifacts / "octanol_cosmo.solute.orcacosmo").write_text(
        "route=orca\nparameterisation=24a\n"
    )
    solvents = tmp_path / "cosmo"
    solvents.mkdir(parents=True, exist_ok=True)
    (solvents / "1-octanol_c0.cosmo").write_text("dummy-octanol-cb\n")
    (solvents / "h2o_c0.cosmo").write_text("dummy-water-cb\n")
    monkeypatch.setattr(cl, "DEFAULT_COSMOBASE_SOLVENTS_DIR", solvents)
    monkeypatch.setattr(cl, "ln_gamma_infinite_dilution", lambda *a, **k: 0.0)
    app2, buf2 = _app(tmp_path, monkeypatch)
    assert app2.handle_command(
        f"/contaminant logp --smiles {cl.DEP_SMILES} --literature-logp 0.0"
    ) is False
    ok = buf2.getvalue()
    volumes = math.log10(cl._VOLUMES_CM3["water"] / cl._VOLUMES_CM3["1-octanol"])
    assert f"computed={volumes} residual={volumes} " in " ".join(ok.split())
    assert "role=sanity_check" in ok
    assert "gate=no" in ok
    assert "validated_ok=no" in ok
    assert "no_validation_basis" in ok
    assert "handle=" not in ok
    assert "contaminant_mode" not in app2.session
    assert "dft=not_run" in ok


# --- from test_contaminant_leftovers_cl1.py: CL-1: validate contaminant_mode before the empty-contaminants short-circuit.
_DEHP = "di-(2-ethylhexyl) phthalate (DEHP)"


def _plan(**kwargs) -> dict:
    return _data(separation.plan_multistage_separation(
        ["LDPE", "PP"], top_k_routes=1, breadth=1, **kwargs,
    ))


def _candidate(payload: dict, solvent: str) -> dict:
    wanted = solvent.casefold()
    for row in payload.get("candidate_solvents") or []:
        if str(row.get("solvent") or "").casefold() == wanted:
            return row
    return {}


def _regimes(row: dict) -> list[str]:
    hot = [item.get("miscibility_regime") for item in (row.get("contaminants") or [])]
    cold = [
        item.get("miscibility_regime")
        for item in (row.get("precipitation_regime_contaminants") or [])
    ]
    return [str(item) for item in hot + cold if item is not None]


def test_argument_junk_refuses_even_without_contaminants():
    payload = _plan(contaminant_route="banana")
    assert payload["success"] is False
    assert payload["error_code"] == "invalid_contaminant_route"
    with pytest.raises(TypeError):  # the old argument is gone; the agent turns this into unexpected_argument
        _plan(contaminant_mode="off")


def test_a_requested_route_needs_contaminants_and_old_tokens_are_not_mapped():
    for route in ("strap", "wash"):
        payload = _plan(contaminant_route=route)
        assert payload["success"] is False
        assert payload["error_code"] == "contaminant_route_without_contaminants"
    for token in ("leaching", "swing", "off"):  # never silently mapped onto a route
        payload = _plan(contaminants=_DEHP, contaminant_route=token)
        assert payload["success"] is False
        assert payload["error_code"] == "invalid_contaminant_route"


def test_auto_without_contaminants_is_identical_to_unset():
    unset = _plan()
    assert unset["success"] is True
    assert _plan(contaminant_route="auto") == unset
    assert "contaminant_removal" not in unset and "wash" not in (unset.get("best_sequence") or [])


def test_session_mode_without_contaminants_stays_a_silent_noop():
    def run(mode: str | None) -> dict:
        record = new_session()
        if mode is not None:
            record["contaminant_mode"] = {"mode": mode}
        with bind_tool_session(record):
            return _plan()

    unset = run(None)
    assert unset["success"] is True
    assert unset == run("off") == run("leaching") == run("strap") == run("banana")


def test_argument_junk_with_dehp_still_invalid():
    payload = _plan(contaminants=_DEHP, contaminant_route="banana")
    assert payload["success"] is False
    assert payload["error_code"] == "invalid_contaminant_route"


def test_accept_test_2_unchanged():
    fail = contaminant_workbook.evaluate_contaminant_at_feed_state(
        "strap", "LDPE", ["PET", "EVOH"], [_DEHP], solvents=["toluene"],
    )
    passed = contaminant_workbook.evaluate_contaminant_at_feed_state(
        "strap", "LDPE", ["EVOH"], [_DEHP], solvents=["toluene"],
    )
    fail_row = _candidate(fail, "toluene")
    pass_row = _candidate(passed, "toluene")
    assert fail["success"] is True
    assert fail_row.get("passes") is False
    assert passed["success"] is True
    assert pass_row.get("passes") is True
    assert _regimes(pass_row) == ["rt", "rt"]


# --- from test_contaminant_leftovers_cl2.py: CL-2: omit a wash that cannot run; publish positions_considered with reasons.
_TRIPLE = ["LDPE", "PET", "EVOH"]


_ROUTE = {
    "complete": True,
    "final_residue": "PP",
    "unresolved_polymers": [],
    "steps": [{
        "step_kind": "dissolution",
        "dissolved_polymer": "LDPE",
        "solvent": "toluene",
        "temperature_c": 105.0,
        "selectivity_pct": 80.0,
        "target_solubility_pct": 20.0,
        "off_target_solubilities_pct": {"PP": 0.5},
    }],
}


def _empty_screen(*_args, **_kwargs) -> dict:
    return {
        "success": True,
        "recommended_solvents": [],
        "candidate_solvents": [{
            "solvent": "toluene",
            "passes": False,
        }],
    }


def test_no_passing_wash_inserts_nothing_and_says_why(monkeypatch):
    monkeypatch.setattr(contaminant_workbook, "evaluate_contaminant_at_feed_state", _empty_screen)
    steps, summary = contaminant_removal.assess(
        _ROUTE, feed=["LDPE", "PP"], supported=[_DEHP], request={"supported": [_DEHP]}, requested_route="wash",
        maximum=None, strict_maximum=False, step_c=5.0,
    )
    assert all(item.get("step_kind") != "wash" for item in steps)
    assert (summary["applied_route"], summary["status"]) == ("none", "forced_route_unavailable")
    assert summary["wash"]["chosen"] is None
    assert (summary["wash"]["passing_pairs"], summary["wash"]["eligible_pairs"]) == (0, 0)


def test_the_rule_places_one_safe_wash_where_it_reaches_every_product():
    """LDPE/PET/EVOH with DEHP: the planner's stages dissolve at 25 °C (EVOH in triethylamine: no node to cool to, so
    STRAP fails) and in HFIP (no DEHP data: not checkable). The rule therefore washes, before any dissolution, since a
    later wash could not reach the products already recovered (D6), with a recommended or problematic solvent (D7) at
    least 10 °C below its boiling point (D1)."""
    for route in ("auto", "wash"):
        payload = _data(separation.plan_multistage_separation(
            _TRIPLE, contaminants=_DEHP, contaminant_route=route, top_k_routes=1, breadth=1,
        ))
        assert payload["success"] is True
        removal = payload["contaminant_removal"]
        assert (removal["applied_route"], removal["status"]) == ("wash", "applied_screen_pass")
        assert removal["selected_by"] == ("rule" if route == "auto" else "user")
        assert [(s["verdict"], s["reason"]) for s in removal["strap"]["stages"]] == [
            ("fail", "no_cooling_precipitation"), ("not_checkable", "no_contaminant_data_for_solvent"),
        ]
        chosen = removal["wash"]["chosen"]
        (wash,) = [item for item in payload["steps"] if item.get("step_kind") == "wash"]
        assert (wash["path"], wash["solvent"], wash["position_index"]) == ("leaching", chosen["solvent"], 0)
        assert payload["best_sequence"][0] == "wash"
        assert chosen["chem21_band"] in {"recommended", "problematic"} and chosen["boiling_margin_c"] >= 10.0
        assert removal["wash"]["excluded"]["prior_product_not_covered"] > 0


# --- from test_contaminant_leftovers_cl3.py: CL-3: unspecified_not_a_strap_basis stays; name whether leaching exists.
_PFOA = "Perfluorooctanoic Acid"


def _pfoa_unspecified_strap() -> dict:
    return _data(contaminant_workbook.screen_contaminant_strap_removal(
        "LDPE", [_PFOA], other_polymers=["PET"], solvents=["cyclohexanol"],
    ))


def test_pfoa_cyclohexanol_pet_still_refuses_and_names_leaching():
    payload = _pfoa_unspecified_strap()
    assert payload["success"] is False
    assert payload["error_code"] == "unspecified_not_a_strap_basis"
    assert "leaching_basis_available" in payload
    assert "leaching_basis_solvents" in payload
    assert payload["leaching_basis_available"] is True
    named = list(payload["leaching_basis_solvents"])
    assert named
    for solvent in named:
        logd = contaminant_workbook._logd(solvent, _PFOA)
        assert contaminant_workbook._logd_passes(logd)
    assert "steps" not in payload


def test_constructed_empty_leaching_basis_still_has_both_fields():
    original = contaminant_workbook._logd
    contaminant_workbook._logd = lambda *_args, **_kwargs: None
    try:
        payload = _pfoa_unspecified_strap()
    finally:
        contaminant_workbook._logd = original
    assert payload["success"] is False
    assert payload["error_code"] == "unspecified_not_a_strap_basis"
    assert payload["leaching_basis_available"] is False
    assert payload["leaching_basis_solvents"] == []
    assert "steps" not in payload


def test_evaluator_path_carries_the_same_fields():
    payload = contaminant_workbook.evaluate_contaminant_at_feed_state(
        "strap", "LDPE", ["PET"], [_PFOA], solvents=["cyclohexanol"],
    )
    assert payload["success"] is False
    assert payload["error_code"] == "unspecified_not_a_strap_basis"
    assert payload["leaching_basis_available"] is True
    assert payload["leaching_basis_solvents"]


# --- from test_contaminant_planner_embed.py: v3 §8.3–§8.4: leaching embed plus STRAP stamp on remaining-polymer others.
_PAIR = ["LDPE", "EVOH"]


def _plan_contaminant_planner_embed(feed, **kwargs) -> dict:
    return _data(separation.plan_multistage_separation(
        feed, top_k_routes=1, breadth=1, **kwargs,
    ))


def _candidate_contaminant_planner_embed(payload: dict, solvent: str | None = None) -> dict:
    rows = payload.get("candidate_solvents") or []
    if solvent is None:
        return rows[0] if rows else {}
    wanted = solvent.casefold()
    for row in rows:
        if str(row.get("solvent") or "").casefold() == wanted:
            return row
    return {}


def _published_routes(payload: dict) -> list[dict]:
    routes = list(payload.get("top_k_sequences") or [])
    if payload.get("steps") and payload not in routes:
        routes = [payload, *routes]
    return routes


def _ldpe_step(payload: dict, *, others: set[str] | None = None) -> dict:
    for route in _published_routes(payload):
        for item in route.get("steps") or []:
            if item.get("dissolved_polymer") != "LDPE":
                continue
            if others is None or set(item.get("other_polymers") or []) == others:
                return item
    raise AssertionError(
        f"planner emitted no LDPE dissolution with others={others}"
    )


def test_no_parallel_planner(monkeypatch):
    """The one planner has its steps assessed by contaminant_removal, which asks the STRAP screen at each stage."""
    answers = {"assess": [], "strap_at_stage": []}

    def recorded(module, name):
        real = getattr(module, name)

        def call(*args, **kwargs):
            answers[name].append(real(*args, **kwargs))
            return answers[name][-1]

        monkeypatch.setattr(module, name, call)

    recorded(contaminant_removal, "assess")
    recorded(contaminant_workbook, "strap_at_stage")
    plan = _data(separation.plan_multistage_separation(["LDPE", "PET"], contaminants=["DEHP"]))
    (_steps, summary), = answers["assess"]
    assert json.loads(json.dumps(summary)) == plan["contaminant_removal"]
    assert answers["strap_at_stage"]
    assert [(stage["verdict"], stage["reason"]) for stage in answers["strap_at_stage"]] == [
        (stage["verdict"], stage["reason"]) for stage in summary["strap"]["stages"]]
    assert [tool.name for tool in agent.REGISTRY if tool.name.startswith("plan_")] == ["plan_multistage_separation"]
    assert not hasattr(separation, "plan_multistage_separation_with_contaminants")
    for gone in ("_embed_leaching_route", "_stamp_strap_route", "_stamp_strap_step", "_planner_contaminant_mode"):
        assert not hasattr(separation, gone)


def test_omitted_contaminants_are_inert_across_session_modes():
    def run(mode: str | None) -> dict:
        record = new_session()
        if mode is not None:
            record["contaminant_mode"] = {"mode": mode}
        with bind_tool_session(record):
            return _plan_contaminant_planner_embed(["LDPE", "PP"])

    unset = run(None)
    assert unset["success"] is True
    assert unset == run("off") == run("leaching") == run("strap")
    assert all(not str(item).startswith("wash") for item in unset["best_sequence"])
    assert "wash" not in (unset.get("solvent_mapping") or {})
    assert "positions_considered" not in unset
    for item in unset.get("steps") or []:
        assert item.get("path") is None
        assert item.get("feed_state_at_step") is None


def test_a_mixed_request_assesses_the_supported_subset_and_says_so():
    payload = _plan_contaminant_planner_embed(["LDPE", "PP"], contaminants=["not-a-real-contaminant", _DEHP])
    assert payload["success"] is True
    removal = payload["contaminant_removal"]
    assert removal["contaminants"]["assessed"] == [_DEHP]
    assert removal["contaminants"]["unsupported_total"] == 1
    assert removal["contaminants"]["coverage"] == "only the supported subset was assessed"
    assert removal["whole_feed_cleanup_validated"] is False
    assert removal["status"] in {"applied_screen_pass", "no_screen_pass", "not_checkable", "partial_plan"}


def test_strap_is_judged_at_the_stage_temperature_with_the_polymers_present():
    """LDPE in toluene at 105 °C: STRAP passes with EVOH beside it (0.17 wt%) and fails once PET is present too (1.97
    wt%, above the 1 wt% proxy). The screen's own search for a better window may not stand in for the stage (CA01)."""
    fail = contaminant_workbook.strap_at_stage("LDPE", "toluene", ["PET", "EVOH"], [_DEHP], 105.0)
    ok = contaminant_workbook.strap_at_stage("LDPE", "toluene", ["EVOH"], [_DEHP], 105.0)
    assert (fail["verdict"], fail["reason"]) == ("fail", "other_polymer_dissolves")
    assert (ok["verdict"], ok["dissolution_c"], ok["precipitation_c"]) == ("pass", 105.0, 60.0)
    plan = _data(separation.plan_multistage_separation(_TRIPLE, contaminants=_DEHP, top_k_routes=5, breadth=1))
    stages = plan["contaminant_removal"]["strap"]["stages"]
    dissolutions = [item for item in plan["steps"] if item.get("step_kind") != "wash"]
    assert [s["temperature_c"] for s in stages] == [float(item["temperature_c"]) for item in dissolutions]


def test_strap_applies_only_when_every_stage_passes_and_is_never_swapped():
    def route():
        return {
            "complete": True, "final_residue": "EVOH", "unresolved_polymers": [],
            "steps": [{
                "step_kind": "dissolution", "dissolved_polymer": "LDPE", "solvent": "toluene", "temperature_c": 105.0,
                "selectivity_pct": 80.0, "target_solubility_pct": 20.0, "off_target_solubilities_pct": {"EVOH": 0.5},
            }],
        }

    common = dict(supported=[_DEHP], request={"supported": [_DEHP]}, requested_route="strap", maximum=None,
                  strict_maximum=False, step_c=5.0)
    steps, ok = contaminant_removal.assess(route(), feed=_PAIR, **common)
    assert ok["strap"]["all_stages_pass"] is True
    assert (ok["applied_route"], ok["status"], ok["selected_by"]) == ("strap", "applied_screen_pass", "user")
    assert (steps[0]["path"], steps[0]["precipitation_temperature_c"]) == ("strap", 60.0)
    steps, failed = contaminant_removal.assess(route(), feed=_TRIPLE, **common)  # PET present: the stage fails
    assert failed["strap"]["stages"][0]["verdict"] == "fail"
    assert (failed["applied_route"], failed["status"]) == ("none", "forced_route_unavailable")
    assert all(item.get("path") != "strap" and item.get("step_kind") != "wash" for item in steps)


def test_owner_example_strap_reports_every_stage_and_applies_nothing_it_cannot_pass():
    """The owner's PFAS example asking for STRAP: every dissolution stage is judged at its own temperature; when one
    fails or cannot be checked, no stamp and no wash are applied, and the wash the rule could have used is still shown."""
    payload = _plan_contaminant_planner_embed(_TRIPLE, contaminants="PFAS", contaminant_route="strap")
    assert payload["success"] is True
    removal = payload["contaminant_removal"]
    dissolutions = [item for item in payload["steps"] if item.get("dissolved_polymer")]
    assert len(removal["strap"]["stages"]) == len(dissolutions) == 2
    assert (removal["applied_route"], removal["status"]) == ("none", "forced_route_unavailable")
    assert all(item.get("path") is None for item in payload["steps"])
    assert "wash" not in (payload.get("best_sequence") or [])
    assert removal["wash"]["chosen"] is not None  # shown, not applied
    assert removal["contaminants"]["assessed_total"] == 26 and len(removal["contaminants"]["assessed"]) == 8
    catalog = payload.get("contaminant_catalog") or []
    assert len(catalog) == 26
    assert all(row["resolution_basis"] == "catalog_declared" and row["identity_verified"] is not True for row in catalog)


def test_unsupported_contaminants_never_cost_the_separation():
    """An unsupported name or an uncovered family used to refuse the whole plan. With contaminants always assessed
    that would block plain separation questions, so the plan stands and says what was not assessed."""
    plain = _data(separation.plan_multistage_separation(["LDPE", "PP"]))
    for named in ("not-a-real-contaminant", "BFR"):
        payload = _data(separation.plan_multistage_separation(["LDPE", "PP"], contaminants=named))
        assert payload["success"] is True
        assert payload["best_sequence"] == plain["best_sequence"]
        removal = payload["contaminant_removal"]
        assert (removal["status"], removal["applied_route"]) == ("unsupported_request", "none")
        assert removal["contaminants"]["assessed_total"] == 0
    assert [row["name"] for row in payload["contaminant_removal"]["contaminants"]["unsupported"]] == ["BFR"]
    junk = _data(separation.plan_multistage_separation(["LDPE", "PP"], contaminants="not-a-real-contaminant"))
    (row,) = junk["contaminant_removal"]["contaminants"]["unsupported"]
    assert row["name"] == "not-a-real-contaminant"
    assert row["plastchem"] in {"not_found", "unavailable"}
    invalid = _data(separation.plan_multistage_separation(
        ["LDPE", "PP"], contaminants=_DEHP, contaminant_route="banana",
    ))
    assert invalid["success"] is False
    assert invalid["error_code"] == "invalid_contaminant_route"


def test_accept_test_2_on_evaluator_only():
    fail = contaminant_workbook.evaluate_contaminant_at_feed_state(
        "strap", "LDPE", ["PET", "EVOH"], [_DEHP], solvents=["toluene"],
    )
    passed = contaminant_workbook.evaluate_contaminant_at_feed_state(
        "strap", "LDPE", ["EVOH"], [_DEHP], solvents=["toluene"],
    )
    fail_row = _candidate_contaminant_planner_embed(fail, "toluene")
    pass_row = _candidate_contaminant_planner_embed(passed, "toluene")
    assert fail["success"] is True
    assert fail_row.get("passes") is False
    assert passed["success"] is True
    assert pass_row.get("passes") is True
    assert _regimes(pass_row) == ["rt", "rt"]
    assert pass_row.get("unspecified_not_a_strap_basis") is False


def test_frozen_initial_feed_others_changes_the_toluene_evoh_result():
    derived_screen = contaminant_workbook.evaluate_contaminant_at_feed_state(
        "strap", "LDPE", ["EVOH"], [_DEHP], solvents=["toluene"],
    )
    frozen_screen = contaminant_workbook.evaluate_contaminant_at_feed_state(
        "strap", "LDPE", ["PET", "EVOH"], [_DEHP], solvents=["toluene"],
    )
    assert _candidate_contaminant_planner_embed(derived_screen, "toluene").get("passes") is True
    assert _candidate_contaminant_planner_embed(frozen_screen, "toluene").get("passes") is False
    assert _regimes(_candidate_contaminant_planner_embed(derived_screen, "toluene")) == ["rt", "rt"]


def test_a_wash_step_names_the_rule_and_carries_no_polymer():
    payload = _plan_contaminant_planner_embed(_TRIPLE, contaminants=_DEHP, contaminant_route="wash")
    assert payload["success"] is True
    removal = payload["contaminant_removal"]
    assert removal["rule"]["id"] == contaminant_removal.RULE_ID and removal["rule"]["text"] == contaminant_removal.RULE_TEXT
    assert removal["rule"]["wash_margin_c"] == 10.0
    (wash,) = [item for item in payload["steps"] if item.get("step_kind") == "wash"]
    assert wash["path"] == "leaching" and "dissolved_polymer" not in wash
    assert wash["polymers_present"] == ["LDPE", "PET", "EVOH"]  # position 0: the whole feed
    assert "wash" in (payload.get("best_sequence") or []) and "wash" not in (payload.get("solvent_mapping") or {})
    catalog = payload.get("contaminant_catalog") or []
    assert catalog and all(row["resolution_basis"] == "cas_verified" and row["identity_verified"] is True
                           for row in catalog)


def test_owner_example_wash_for_pfas_reaches_the_whole_feed():
    payload = _plan_contaminant_planner_embed(_TRIPLE, contaminants="PFAS", contaminant_route="wash")
    assert payload["success"] is True
    removal = payload["contaminant_removal"]
    assert (removal["applied_route"], removal["selected_by"]) == ("wash", "user")
    assert removal["wash"]["chosen"]["position"] == 0
    assert removal["wash"]["excluded"]["prior_product_not_covered"] > 0
    assert payload["steps"][0]["step_kind"] == "wash"
    assert len(json.dumps(removal, ensure_ascii=False).encode("utf-8")) <= contaminant_removal.SUMMARY_BYTES
    catalog = payload.get("contaminant_catalog") or []
    assert len(catalog) == 26


def test_a_clashing_wash_is_excluded_and_never_refuses_the_plan(monkeypatch):
    """A wash next to a dissolution in the same solvent must run within temperature_step_c of it. A clash used to
    refuse the whole plan; now the pair is excluded, and with nothing else the plan stands with no removal."""
    dissolution = {"step_kind": "dissolution", "dissolved_polymer": "LDPE", "solvent": "toluene", "temperature_c": 105.0}
    assert contaminant_removal._clashes([dissolution], 0, "toluene", 25.0, 5.0) is True
    assert contaminant_removal._clashes([dissolution], 0, "acetone", 25.0, 5.0) is False
    assert contaminant_removal._clashes([dissolution], 1, "toluene", 105.0, 5.0) is False

    def fake_evaluate(*_args, **_kwargs):
        return {"success": True, "candidate_solvents": [{
            "solvent": "toluene", "passes": True, "verdict": "pass", "operating_temperature_c": 25.0,
            "boiling_margin_c": 85.6, "contaminant_logd_min": 0.81, "chem21_band": "problematic",
            "chem21_max_subscore": 6, "safety_eligible": True,
        }]}

    monkeypatch.setattr(contaminant_workbook, "evaluate_contaminant_at_feed_state", fake_evaluate)
    route = {"complete": True, "final_residue": "PP", "unresolved_polymers": [], "steps": [dict(dissolution)]}
    steps, summary = contaminant_removal.assess(
        route, feed=["LDPE", "PP"], supported=[_DEHP], request={"supported": [_DEHP]}, requested_route="auto",
        maximum=None, strict_maximum=False, step_c=5.0,
    )
    assert summary["wash"]["excluded"]["adjacent_temperature_clash"] >= 1
    assert summary["wash"]["chosen"] is None and summary["wash"]["eligible_pairs"] == 0
    (stage,) = summary["strap"]["stages"]
    assert summary["applied_route"] == ("strap" if stage["verdict"] == "pass" else "none")
    assert all(item.get("step_kind") != "wash" for item in steps)


# --- from test_contaminant_refusals.py: v1 hold-to 3 / v3 §6: distinct absence codes, including unspecified STRAP.
def test_bfr_class_uses_family_code_not_junk_code():
    bfr = _data(C.screen_contaminant_leaching("LDPE", ["BFR"]))
    junk = _data(C.screen_contaminant_leaching("LDPE", ["xyzzy-not-a-contaminant"]))
    assert bfr["success"] is False
    assert bfr["error_code"] == "unsupported_contaminant_family"
    assert bfr["unsupported_families"] == ["BFR"]
    assert bfr["supported_families"] == ["PFAS", "Phthalates"]
    assert junk["error_code"] == "unsupported_contaminants"
    assert junk["error_code"] != bfr["error_code"]


def test_brominated_flame_retardants_alias_is_the_family_code():
    payload = _data(C.screen_contaminant_leaching(
        "LDPE", ["brominated flame retardants"],
    ))
    assert payload["error_code"] == "unsupported_contaminant_family"


def test_all_unknown_solvents_refuse_distinct_code():
    payload = _data(C.screen_contaminant_leaching(
        "LDPE", ["Perfluorooctanoic Acid"],
        solvents=["not-a-real-solvent-xyz"],
    ))
    assert payload["success"] is False
    assert payload["error_code"] == "unknown_contaminant_solvent"
    assert payload["unsupported_solvents"] == ["not-a-real-solvent-xyz"]


def test_mixed_known_and_unknown_solvent_continues():
    payload = _data(C.screen_contaminant_leaching(
        "LDPE", ["Perfluorooctanoic Acid"],
        solvents=["Toluene", "not-a-real-solvent-xyz"],
    ))
    assert payload["success"] is True
    assert payload["unsupported_solvents"] == ["not-a-real-solvent-xyz"]
    assert any(row.get("solvent") == "toluene" for row in payload["candidate_solvents"])


def test_unspecified_only_does_not_pass_strap():
    row = C._miscibility("toluene", "Perfluorooctanoic Acid", "rt")
    assert row is not None
    assert row["temperature_regime"] == "unspecified"
    strap = _data(C.screen_contaminant_strap_removal(
        "LDPE", ["Perfluorooctanoic Acid"],
        other_polymers=["PET"], solvents=["cyclohexanol"],
    ))
    assert strap["success"] is False
    assert strap["error_code"] == "unspecified_not_a_strap_basis"
    leach = _data(C.screen_contaminant_leaching(
        "LDPE", ["Perfluorooctanoic Acid"],
        other_polymers=["PET"], solvents=["toluene"],
    ))
    assert leach["success"] is True


def test_specified_rt_fallback_still_passes_strap():
    dehp = _data(C.screen_contaminant_strap_removal(
        "LDPE", ["di-(2-ethylhexyl) phthalate (DEHP)"],
        other_polymers=["EVOH"], solvents=["toluene"],
    ))
    assert dehp["success"] is True
    row = dehp["candidate_solvents"][0]
    assert row["passes"] is True
    assert row["unspecified_not_a_strap_basis"] is False
    assert [item["miscibility_regime"] for item in row["contaminants"]] == ["rt"]


# --- from test_cosmo_logp.py: ORCA_LOGP_SCOPE.v1 accept tests.
COSMOBASE = cl.DEFAULT_COSMOBASE_SOLVENTS_DIR


ARTIFACTS = cl.DEFAULT_ORCA_ARTIFACTS_DIR.parent


HAS_COSMOBASE = (COSMOBASE / "diethylphthalate_c0.cosmo").is_file()


HAS_OBABEL = shutil.which("obabel") is not None

# (SMILES, InChIKey) of the 1,4-isomer of each phthalate, which formula and mass cannot tell from it. The keys were
# computed from the SMILES with obabel.
_TEREPHTHALATES = {
    "DEP": ("CCOC(=O)c1ccc(C(=O)OCC)cc1", "ONIHPYYWNBVMID-UHFFFAOYSA-N"),
    "DBP": ("CCCCOC(=O)c1ccc(C(=O)OCCCC)cc1", "LQLQDKBJAIILIQ-UHFFFAOYSA-N"),
    "BBP": ("CCCCOC(=O)c1ccc(C(=O)OCc2ccccc2)cc1", "IEICWPCBTOBBDK-UHFFFAOYSA-N"),
    "DEHP": ("CCCCC(CC)COC(=O)c1ccc(C(=O)OCC(CC)CCCC)cc1", "RWPICVVBGZBXNA-UHFFFAOYSA-N"),
}


# ---------------------------------------------------------------- constants

def test_level_of_theory_is_the_parameterised_one():
    """openCOSMORS24a is fit to BP86/def2-TZVP(-f)//def2-TZVPD. A different
    level yields a valid sigma-profile the parameterisation never saw, and
    nothing raises -- so the constants are asserted, not merely documented."""
    assert cl.DFT_FUNCTIONAL == "BP86"
    assert cl.DFT_BASIS_OPT == "def2-TZVP(-f)"
    assert cl.DFT_BASIS_SP == "def2-TZVPD"
    assert cl.ORCA_MIN_VERSION >= (6, 0)      # 5.x has no COSMORS keyword


def test_tolerance_is_derived_from_published_accuracy_not_chosen():
    """AAD 0.76 implies sigma ~0.95. At tolerance 1.0 a CORRECT pipeline fails
    the 3-of-4 test about a third of the time; at 1.5 about 7%."""
    sigma = 0.76 / math.sqrt(2 / math.pi)
    phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    p_at_1_0 = 2 * phi(1.0 / sigma) - 1
    p_at_tol = 2 * phi(cl.ACCEPT_TOLERANCE_LOG_UNITS / sigma) - 1
    three_of_four = lambda p: p**4 + 4 * p**3 * (1 - p)
    assert three_of_four(p_at_1_0) < 0.70          # 1.0 would be too tight
    assert three_of_four(p_at_tol) > 0.90          # 1.5 is not
    assert cl.ACCEPT_TOLERANCE_LOG_UNITS == 1.5


def test_anchor_set_contains_a_water_free_pair():
    """Water is in three of four anchors and its sigma-profile is the most
    idiosyncratic in COSMO-RS. Without a water-free pair, a water error
    propagates into every pair and reads as agreement."""
    assert any((a, b) == cl.WATER_FREE_PAIR for a, b, _ in cl.ANCHOR_PAIRS)
    a, b = cl.WATER_FREE_PAIR
    assert "water" not in (a, b)


# ------------------------------------------------------------ pure geometry

def _atoms(*triples):
    return [cl.Atom(e, x, y, z) for e, x, y, z in triples]


def test_detect_length_unit_distinguishes_bohr_from_angstrom():
    """A C-C bond is ~1.5 A and ~2.9 bohr. Reading bohr as angstrom scales
    every coordinate by 1.89 and silently changes the molecule."""
    assert cl.detect_length_unit(_atoms(("C", 0, 0, 0), ("C", 1.54, 0, 0))) == "angstrom"
    assert cl.detect_length_unit(_atoms(("C", 0, 0, 0), ("C", 2.91, 0, 0))) == "bohr"


def test_detect_length_unit_defaults_to_angstrom_without_two_carbons():
    assert cl.detect_length_unit(_atoms(("O", 0, 0, 0), ("H", 0.96, 0, 0))) == "angstrom"


# ------------------------------------------------------------- ORCA text i/o

def test_new_simulations_are_optional_and_the_doctor_says_where_to_get_them(monkeypatch, tmp_path):
    from dissolve.cli import doctor_report

    monkeypatch.delenv("ORCA_BIN", raising=False)
    monkeypatch.setenv(cl.COSMO_PYTHON_ENV, str(tmp_path / "no-python"))
    monkeypatch.setattr(shutil, "which", lambda name: None)
    check = next(c for c in doctor_report(tmp_path)["checks"] if c["name"] == "New COSMO simulations")
    assert check["status"] == "not_required"
    assert check["found"] == {"ORCA 6": False, "openCOSMO-RS": False, "Open Babel": False}
    for where in ("orcaforum.kofo.mpg.de", "TUHH-TVT/opencosmorspy", cl.COSMO_PYTHON_ENV, "obabel"):
        assert where in check["detail"]
    monkeypatch.setenv("ORCA_BIN", "/opt/orca/orca")
    monkeypatch.setenv(cl.COSMO_PYTHON_ENV, sys.executable)
    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    check = next(c for c in doctor_report(tmp_path)["checks"] if c["name"] == "New COSMO simulations")
    assert check["status"] == "pass"
    with pytest.raises(cl.CosmoDependencyError, match="orcaforum.kofo.mpg.de"):
        monkeypatch.delenv("ORCA_BIN")
        monkeypatch.setattr(shutil, "which", lambda name: None)
        cl.run_dft_orca({"work_dir": tmp_path, "inchikey": "X", "smiles": "C"})


def test_orca_opt_input_names_the_parameterised_level():
    text = cl.orca_opt_input(_atoms(("H", 0, 0, 0), ("H", 0, 0, 0.74)))
    assert "! OPT BP86 def2-TZVP(-f) TightSCF" in text
    assert text.count("\n*\n") == 1 or text.rstrip().endswith("*")


def test_orca_cosmors_input_uses_the_keyword_that_emits_orcacosmo():
    text = cl.orca_cosmors_input(_atoms(("O", 0, 0, 0)), solvent="Water")
    assert text.startswith("! COSMORS(Water)")


def test_parse_orca_final_energy_takes_the_LAST_value():
    """An optimisation prints one energy per cycle; only the last is converged."""
    out = "FINAL SINGLE POINT ENERGY  -766.900000000000\nFINAL SINGLE POINT ENERGY  -766.923452708450\n"
    assert cl.parse_orca_final_energy(out) == pytest.approx(-766.923452708450)


def test_parse_orca_final_energy_refuses_output_without_one():
    with pytest.raises(cl.CosmoError):
        cl.parse_orca_final_energy("SCF failed to converge\n")


def test_parse_orca_optimised_geometry_takes_the_last_block():
    out = (
        "CARTESIAN COORDINATES (ANGSTROEM)\n----\n"
        "  O 0.0 0.0 0.0\n  H 0.9 0.0 0.0\n\n"
        "CARTESIAN COORDINATES (ANGSTROEM)\n----\n"
        "  O 0.0 0.0 0.4\n  H 0.8 0.0 -0.2\n\n"
    )
    atoms = cl.parse_orca_optimised_geometry(out)
    assert [a.element for a in atoms] == ["O", "H"]
    assert atoms[0].z == pytest.approx(0.4)


def test_orca_converged_reads_the_banner():
    assert cl.orca_converged("THE OPTIMIZATION HAS CONVERGED")
    assert not cl.orca_converged("OPTIMIZATION RUN DONE")


# ------------------------------------------------------ thermodynamic algebra

def test_boltzmann_weights_sum_to_one_and_favour_the_lowest():
    w = cl.boltzmann_weights([0.0, 0.55, 0.73])
    assert sum(w) == pytest.approx(1.0)
    assert w[0] > w[1] > w[2]


def test_boltzmann_weights_reproduce_the_measured_dep_ensemble():
    """DFT relative energies of the six DEP conformers, and the weights
    recorded in DEP_LOGD.stage2.v1.json."""
    w = cl.boltzmann_weights([0.0, 0.55, 0.46, 0.73, 0.55, 0.73])
    assert w[0] == pytest.approx(0.353, abs=0.01)
    assert w[2] == pytest.approx(0.162, abs=0.01)


def test_ensemble_ln_gamma_is_below_every_single_conformer():
    """More accessible states means a lower ensemble gamma. An implementation
    that averaged instead of summing exponentials would land in between."""
    per_conf = [1.0, 1.2, 1.4]
    ens = cl.boltzmann_combine(per_conf, [0.0, 0.3, 0.6])
    assert ens < min(per_conf)


def test_boltzmann_combine_of_one_conformer_is_that_conformer():
    assert cl.boltzmann_combine([2.5], [0.0]) == pytest.approx(2.5)


def test_boltzmann_combine_counts_every_copy_of_a_conformer():
    """The sum is not normalised, which leaves a solvent/solvent difference alone and nothing else."""
    copies = [cl.boltzmann_combine([value] * 4, [0.0] * 4) for value in (2.0, -1.0)]
    assert copies == pytest.approx([2.0 - math.log(4), -1.0 - math.log(4)])
    assert copies[0] - copies[1] == pytest.approx(3.0)


def test_boltzmann_combine_refuses_mismatched_lengths():
    with pytest.raises(cl.CosmoError):
        cl.boltzmann_combine([1.0, 2.0], [0.0])


@pytest.mark.parametrize(
    ('value_2', 'value_3', 'value_4'),
    [
        pytest.param(11.453, 2.043, 5.31, id='published'),
        pytest.param(25.989, 3.155, 12.11, id='measured_dehp'),
        pytest.param(17.316, 2.512, 8.06, id='measured_bbp'),
        pytest.param(16.039, 2.737, 7.61, id='measured_dbp'),
    ],
)
def test_delta_log_d_reproduces_the_dcm_water_value(value_2, value_3, value_4):
    value = cl.delta_log_d(
        -value_3, value_2,
        volume_a=cl.MOLAR_VOLUMES_CM3["dichloromethane"],
        volume_b=cl.MOLAR_VOLUMES_CM3["water"],
    )
    assert value == pytest.approx(value_4, abs=0.01)


def test_delta_log_d_is_antisymmetric():
    fwd = cl.delta_log_d(-2.0, 11.0, volume_a=64.0, volume_b=18.07)
    rev = cl.delta_log_d(11.0, -2.0, volume_a=18.07, volume_b=64.0)
    assert fwd == pytest.approx(-rev)


def test_a_solvent_independent_shift_cancels_in_a_difference():
    """The measured conformer finding, as arithmetic: the DEP ensemble moved
    ln gamma by -0.97 in EVERY solvent, so delta logD barely moved. This is why
    the single-conformer caveat is immaterial for a partition coefficient."""
    before = cl.delta_log_d(-2.043, 11.453)
    after = cl.delta_log_d(-2.043 - 0.97, 11.453 - 0.97)
    assert after == pytest.approx(before, abs=1e-9)


# ------------------------------------------------------------------ scoring

def test_linear_fit_recovers_an_exact_line():
    fit = cl.linear_fit([0.0, 1.0, 2.0, 3.0], [1.0, 3.0, 5.0, 7.0])
    assert fit.slope == pytest.approx(2.0)
    assert fit.intercept == pytest.approx(1.0)
    assert fit.r_squared == pytest.approx(1.0)


def test_linear_fit_refuses_too_few_points():
    with pytest.raises(cl.CosmoError):
        cl.linear_fit([1.0, 2.0], [1.0, 2.0])


def test_unit_slope_test_separates_the_two_recorded_fits():
    """The recorded result: over all 31 solvents the slope is 0.774 and
    EXCLUDES 1; dropping the one solvent COSMO-RS is independently known to get
    wrong gives 0.928, which INCLUDES 1. A constant reference phase predicts
    slope 1, so this is the test of whether the two are the same quantity."""
    tight = cl.LinearFit(0.928, 0.230, 0.909, 0.257, 30, 0.109 / 1.96)
    loose = cl.LinearFit(0.774, 0.140, 0.848, 0.342, 31, 0.119 / 1.96)
    assert tight.contains_unit_slope()
    assert not loose.contains_unit_slope()


def test_evaluate_anchor_pairs_accepts_the_published_stage1_numbers():
    result = cl.evaluate_anchor_pairs({
        "dichloromethane-water": 5.31, "cyclohexanol-water": 3.79,
        "hexane-water": 3.36, "dichloromethane-methanol": 1.45,
    })
    assert result["accept"]
    assert result["n_passing"] == 4
    assert result["water_free_passes"]


def test_evaluate_anchor_pairs_refuses_when_only_water_pairs_pass():
    """Three of four passing is enough ONLY if the water-free pair is among
    them. This case would pass a naive 3-of-4 count and must not pass here."""
    result = cl.evaluate_anchor_pairs({
        "dichloromethane-water": 5.31, "cyclohexanol-water": 3.79,
        "hexane-water": 3.36, "dichloromethane-methanol": 9.99,
    })
    assert result["n_passing"] == 3
    assert not result["water_free_passes"]
    assert not result["accept"]


def test_evaluate_anchor_pairs_refuses_a_missing_pair():
    result = cl.evaluate_anchor_pairs({"dichloromethane-water": 5.31})
    assert not result["accept"]


def test_dep_stage1_numbers_do_not_pass_the_dbp_accept():
    """Replaying the closed DEP measurement must not satisfy L1."""
    result = cl.evaluate_anchor_pairs(
        {
            "dichloromethane-water": 5.31, "cyclohexanol-water": 3.79,
            "hexane-water": 3.36, "dichloromethane-methanol": 1.45,
        },
        pairs=cl.DBP_ANCHOR_PAIRS,
    )
    assert not result["accept"]


@pytest.mark.parametrize(
    "dcm_water, cyclohexanol_water, hexane_water, dcm_methanol, pairs",
    [
        pytest.param(7.05, 5.17, 4.98, 2.18, "DBP_ANCHOR_PAIRS", id="dbp_numbers_on_dbp_pairs"),
        pytest.param(7.61, 5.88, 5.64, 1.92, "DBP_ANCHOR_PAIRS", id="the_measured_dbp_stage1_numbers"),
        pytest.param(7.18, 5.04, 4.61, 2.14, "BBP_ANCHOR_PAIRS", id="bbp_table_deltas_on_bbp_pairs"),
        pytest.param(8.06, 6.3, 5.94, 1.92, "BBP_ANCHOR_PAIRS", id="the_measured_bbp_stage1_numbers"),
        pytest.param(9.98, 8.13, 8.33, 2.6, "DEHP_ANCHOR_PAIRS", id="dehp_table_deltas_on_dehp_pairs"),
    ],
)
def test_evaluate_anchor_pairs_accepts(dcm_water, cyclohexanol_water, hexane_water, dcm_methanol, pairs):
    result = cl.evaluate_anchor_pairs(
        {
            "dichloromethane-water": dcm_water,
            "cyclohexanol-water": cyclohexanol_water,
            "hexane-water": hexane_water,
            "dichloromethane-methanol": dcm_methanol,
        },
        pairs=getattr(cl, pairs),
    )
    assert result["accept"]
    assert result["n_passing"] == 4
    assert result["water_free_passes"]


def test_measured_dehp_stage1_numbers_do_not_accept():
    """L3 stage-1: water-free passes; the three water pairs miss by ~2.1.
    This is the recorded fail. Do not weaken 1.5 to make it pass."""
    result = cl.evaluate_anchor_pairs(
        {
            "dichloromethane-water": 12.11, "cyclohexanol-water": 10.20,
            "hexane-water": 10.34, "dichloromethane-methanol": 2.73,
        },
        pairs=cl.DEHP_ANCHOR_PAIRS,
    )
    assert result["water_free_passes"]
    assert result["n_passing"] == 1
    assert result["tolerance"] == 1.5
    assert not result["accept"]


def test_measured_bbp_stage1_numbers_do_not_pass_the_dehp_accept():
    """L2's recorded Δ are not L3's accept surface."""
    result = cl.evaluate_anchor_pairs(
        {
            "dichloromethane-water": 8.06, "cyclohexanol-water": 6.30,
            "hexane-water": 5.94, "dichloromethane-methanol": 1.92,
        },
        pairs=cl.DEHP_ANCHOR_PAIRS,
    )
    assert not result["accept"]


@pytest.mark.parametrize(
    ('value', 'value_2', 'value_3', 'value_4'),
    [
        pytest.param(9.98, 8.13, 8.33, 2.6, id='dehp'),
        pytest.param(7.18, 5.04, 4.61, 2.14, id='bbp'),
    ],
)
def test_table_deltas_do_not_pass_the_dep_accept(value, value_2, value_3, value_4):
    result = cl.evaluate_anchor_pairs(
        {
            "dichloromethane-water": value, "cyclohexanol-water": value_2,
            "hexane-water": value_3, "dichloromethane-methanol": value_4,
        },
    )
    assert not result["accept"]


def test_chloroform_exclusion_is_recorded_with_a_mechanism():
    """The exclusion must be justified by a stated mechanism, not by which
    solvent the current fit happens to dislike."""
    assert "chloroform" in cl.KNOWN_METHOD_FAILURES
    assert "hydrogen-bond" in cl.KNOWN_METHOD_FAILURES["chloroform"]
    assert len(cl.KNOWN_METHOD_FAILURES) == 1


def test_solvent_file_stem_maps_corpus_names_to_cosmobase():
    assert cl.solvent_file_stem("dichloromethane") == "ch2cl2"
    assert cl.solvent_file_stem("Water") == "h2o"
    assert cl.solvent_file_stem("toluene") == "toluene"      # identity fallback


# ------------------------------------- a made-up .cosmo file, for machines without the licensed ones

@pytest.fixture
def obabel(monkeypatch, tmp_path):
    """Open Babel if it is installed, else a stand-in with its command line that perceives bonds with RDKit."""
    pytest.importorskip("rdkit")
    if HAS_OBABEL:
        return
    program = tmp_path / "bin" / "obabel"
    program.parent.mkdir()
    program.write_text(f"""#!{sys.executable}
import sys
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds
assert sys.argv[2:] == ["-oinchikey"]
molecule = Chem.MolFromXYZFile(sys.argv[1])
rdDetermineBonds.DetermineBonds(molecule, charge=0)
print(Chem.MolToInchiKey(molecule))
""")
    program.chmod(0o755)
    monkeypatch.setenv("PATH", str(program.parent), prepend=os.pathsep)


def _cosmo_file(path: Path, atoms: list[Atom]) -> Path:
    """The coordinate block as COSMObase files hold it: bohr, lower-case elements, a radius column."""
    rows = "".join(
        f"{number:4d} {atom.x / cl.BOHR_TO_ANGSTROM:.12f} {atom.y / cl.BOHR_TO_ANGSTROM:.12f}"
        f" {atom.z / cl.BOHR_TO_ANGSTROM:.12f}  {atom.element.lower()}  2.00000\n"
        for number, atom in enumerate(atoms, 1))
    path.write_text(f"$cosmo_data\n  fepsi=1.0\n$coord_rad\n#atom x y z element radius [A]\n{rows}$screening_charge\n")
    return path


def test_a_cosmo_file_is_read_in_angstrom_and_named_by_its_structure(tmp_path, obabel):
    """Ortho and para diethyl ester differ in neither formula nor mass, only in what is bonded to what."""
    atoms, _energy = cl.generate_conformers(cl.DEP_SMILES, n_embed=5)[0]
    path = _cosmo_file(tmp_path / "diethylphthalate_c0.cosmo", atoms)
    read = cl.parse_cosmo_geometry(path)
    assert [atom.element for atom in read] == [atom.element for atom in atoms]
    for got, wanted in zip(read, atoms):
        assert (got.x, got.y, got.z) == pytest.approx((wanted.x, wanted.y, wanted.z), abs=1e-9)
    assert cl.verify_identity(path, cl.DEP_INCHIKEY, scratch=tmp_path) == cl.DEP_INCHIKEY
    with pytest.raises(cl.CosmoIdentityError, match=cl.DEP_INCHIKEY):
        cl.verify_identity(path, _TEREPHTHALATES["DEP"][1], scratch=tmp_path)


def test_a_cosmo_file_without_coordinates_is_refused(tmp_path):
    path = tmp_path / "broken.cosmo"
    for text in ("$cosmo_data\n", "$coord_rad\n#atom x y z element radius [A]\n$screening_charge\n"):
        path.write_text(text)
        with pytest.raises(cl.CosmoError, match="coord_rad"):
            cl.parse_cosmo_geometry(path)


# --------------------------------------------- real data, skipped if absent

@pytest.mark.skipif(not HAS_COSMOBASE, reason="COSMObase .cosmo library not present")
def test_real_cosmo_geometry_comes_out_in_angstrom():
    atoms = cl.parse_cosmo_geometry(COSMOBASE / "diethylphthalate_c0.cosmo")
    carbons = [a for a in atoms if a.element == "C"]
    shortest = min(
        math.dist((a.x, a.y, a.z), (b.x, b.y, b.z))
        for i, a in enumerate(carbons) for b in carbons[i + 1:]
    )
    assert 1.3 < shortest < 1.7, "a C-C bond in angstrom"


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_identity_of_the_real_dep_file_binds_to_the_expected_inchikey(tmp_path):
    found = cl.verify_identity(
        COSMOBASE / "diethylphthalate_c0.cosmo", cl.DEP_INCHIKEY, scratch=tmp_path
    )
    assert found == cl.DEP_INCHIKEY


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_identity_check_rejects_a_molecule_that_is_not_the_target(tmp_path):
    """The must-refuse side. A check with no failing input has not been tested."""
    with pytest.raises(cl.CosmoIdentityError):
        cl.verify_identity(
            COSMOBASE / "diethylphthalate_c0.cosmo",
            _TEREPHTHALATES["DEP"][1],
            scratch=tmp_path,
        )


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_identity_of_the_real_dbp_file_binds_to_the_expected_inchikey(tmp_path):
    found = cl.verify_identity(
        COSMOBASE / "dibutylphthalate_c0.cosmo", cl.DBP_INCHIKEY, scratch=tmp_path
    )
    assert found == cl.DBP_INCHIKEY


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_dbp_identity_refuses_the_terephthalate_decoy(tmp_path):
    """Must-refuse: formula-colliding 1,4-isomer key is not this structure."""
    with pytest.raises(cl.CosmoIdentityError):
        cl.verify_identity(
            COSMOBASE / "dibutylphthalate_c0.cosmo",
            _TEREPHTHALATES["DBP"][1],
            scratch=tmp_path,
        )


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_dbp_file_is_not_dep(tmp_path):
    with pytest.raises(cl.CosmoIdentityError):
        cl.verify_identity(
            COSMOBASE / "dibutylphthalate_c0.cosmo", cl.DEP_INCHIKEY, scratch=tmp_path
        )


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_identity_of_the_real_bbp_file_binds_to_the_expected_inchikey(tmp_path):
    found = cl.verify_identity(
        COSMOBASE / "butylbenzylphthalate_c0.cosmo", cl.BBP_INCHIKEY, scratch=tmp_path
    )
    assert found == cl.BBP_INCHIKEY


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_bbp_identity_refuses_the_terephthalate_decoy(tmp_path):
    with pytest.raises(cl.CosmoIdentityError):
        cl.verify_identity(
            COSMOBASE / "butylbenzylphthalate_c0.cosmo",
            _TEREPHTHALATES["BBP"][1],
            scratch=tmp_path,
        )


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_bbp_file_is_not_dbp_or_dep(tmp_path):
    with pytest.raises(cl.CosmoIdentityError):
        cl.verify_identity(
            COSMOBASE / "butylbenzylphthalate_c0.cosmo", cl.DBP_INCHIKEY, scratch=tmp_path
        )
    with pytest.raises(cl.CosmoIdentityError):
        cl.verify_identity(
            COSMOBASE / "butylbenzylphthalate_c0.cosmo", cl.DEP_INCHIKEY, scratch=tmp_path
        )


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_identity_of_the_real_dehp_file_binds_to_the_perceived_stereo_key(tmp_path):
    found = cl.verify_identity(
        COSMOBASE / "di-2-ethylhexylphthalate_c0.cosmo", cl.DEHP_INCHIKEY, scratch=tmp_path
    )
    assert found == cl.DEHP_INCHIKEY


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_dehp_file_refuses_the_nostereo_catalog_key(tmp_path):
    """The local file is a specified stereoisomer, not the racemic catalog key."""
    with pytest.raises(cl.CosmoIdentityError):
        cl.verify_identity(
            COSMOBASE / "di-2-ethylhexylphthalate_c0.cosmo",
            "BJQHLKABXJIVAM-UHFFFAOYSA-N",
            scratch=tmp_path,
        )


@pytest.mark.skipif(not (HAS_COSMOBASE and HAS_OBABEL), reason="needs COSMObase and obabel")
def test_dehp_identity_refuses_the_terephthalate_decoy(tmp_path):
    with pytest.raises(cl.CosmoIdentityError):
        cl.verify_identity(
            COSMOBASE / "di-2-ethylhexylphthalate_c0.cosmo",
            _TEREPHTHALATES["DEHP"][1],
            scratch=tmp_path,
        )


@pytest.mark.skipif(not ARTIFACTS.is_dir(), reason="rescued ORCA artifacts not present")
def test_rescued_orcacosmo_files_are_all_present():
    """The stage-1 and stage-2 records cite these exact files."""
    found = sorted(p.name for p in ARTIFACTS.rglob("*.orcacosmo"))
    assert len(found) >= 12
    assert any("dep_cosmo.solute" in n for n in found)


def test_a_smiles_that_does_not_parse_is_refused_by_name():
    pytest.importorskip("rdkit")
    with pytest.raises(cl.CosmoError, match="could not parse SMILES: not_a_smiles"):
        cl.generate_conformers("not_a_smiles", n_embed=2)


def test_conformer_generation_produces_distinct_geometries_of_one_molecule():
    pytest.importorskip("rdkit")
    confs = cl.generate_conformers(cl.DEP_SMILES, n_embed=40, seed=12345)
    assert len(confs) >= 2
    assert all(len(atoms) == 30 for atoms, _ in confs)
    energies = [e for _, e in confs]
    assert energies == sorted(energies), "returned lowest-energy first"
    assert energies[0] == pytest.approx(0.0)


def test_dbp_conformer_generation_is_one_molecule_of_42_atoms():
    pytest.importorskip("rdkit")
    confs = cl.generate_conformers(cl.DBP_SMILES, n_embed=20, seed=12345)
    assert len(confs) >= 1
    assert all(len(atoms) == 42 for atoms, _ in confs)
    assert confs[0][1] == pytest.approx(0.0)


def test_bbp_conformer_generation_is_one_molecule_of_43_atoms():
    pytest.importorskip("rdkit")
    confs = cl.generate_conformers(cl.BBP_SMILES, n_embed=20, seed=12345)
    assert len(confs) >= 1
    assert all(len(atoms) == 43 for atoms, _ in confs)
    assert confs[0][1] == pytest.approx(0.0)


def test_dehp_conformer_generation_is_one_molecule_of_66_atoms():
    pytest.importorskip("rdkit")
    confs = cl.generate_conformers(cl.DEHP_SMILES, n_embed=20, seed=12345)
    assert len(confs) >= 1
    assert all(len(atoms) == 66 for atoms, _ in confs)
    assert confs[0][1] == pytest.approx(0.0)


def test_tea_separation_contaminants_do_not_import_cosmo_logp():
    """Hold-to 4: no planner/TEA bind of a computed logD. A new interpreter imports the three and runs them."""
    program = """
import sys
from dissolve import contaminant_workbook, separation, tea
from dissolve.contracts import parse_tool_result
tea._live_tea_blocker = lambda: None
for raw in (
    contaminant_workbook.screen_contaminant_leaching("LDPE", ["DEP"], solvents=["toluene"]),
    separation.plan_multistage_separation(["LDPE", "PET"], contaminants=["DEHP"]),
    tea.lookup_admitted_process_records(target_polymer="LDPE"),
):
    assert parse_tool_result(raw)["data"]["success"] is True, raw
print("cosmo_logp" in " ".join(sys.modules))
import dissolve.cosmo_logp
print("cosmo_logp" in " ".join(sys.modules))
"""
    source_root = Path(contaminants.__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", program], capture_output=True, text=True, check=False,
        env={**os.environ, "PYTHONPATH": str(source_root)})
    assert done.stdout.split() == ["False", "True"], done.stderr


def test_leftover_cl1_banana_still_invalid_and_accept_test_2_unchanged():
    """Ladder SHAs must not reopen leftovers. Same refuse / same accept-test-2 bits."""
    from dissolve import separation
    from dissolve.contracts import parse_tool_result

    dehp = "di-(2-ethylhexyl) phthalate (DEHP)"
    junk = parse_tool_result(separation.plan_multistage_separation(
        ["LDPE", "PP"], top_k_routes=1, breadth=1, contaminant_route="banana",
    ))["data"]
    assert junk["success"] is False
    assert junk["error_code"] == "invalid_contaminant_route"

    fail = contaminant_workbook.evaluate_contaminant_at_feed_state(
        "strap", "LDPE", ["PET", "EVOH"], [dehp], solvents=["toluene"],
    )
    passed = contaminant_workbook.evaluate_contaminant_at_feed_state(
        "strap", "LDPE", ["EVOH"], [dehp], solvents=["toluene"],
    )
    fail_row = next(
        r for r in fail["candidate_solvents"] if r["solvent"].casefold() == "toluene"
    )
    pass_row = next(
        r for r in passed["candidate_solvents"] if r["solvent"].casefold() == "toluene"
    )
    assert fail["success"] is True
    assert fail_row.get("passes") is False
    assert passed["success"] is True
    assert pass_row.get("passes") is True


def test_ingest_smiles_binds_inchikey_and_does_not_run_dft(held_files_only):
    pytest.importorskip("rdkit")
    dep = cl.ingest_smiles(cl.DEP_SMILES)
    assert dep["success"] is True
    assert dep["inchikey"] == cl.DEP_INCHIKEY
    assert dep["dft_ran"] is False
    assert dep["n_atoms"] == 30
    assert dep["n_rotatable_bonds"] >= 4
    decoy_smiles, decoy_key = _TEREPHTHALATES["DEP"]
    decoy = cl.ingest_smiles(decoy_smiles)
    assert decoy["success"] is True
    assert decoy["inchikey"] == decoy_key
    assert decoy["inchikey"] != dep["inchikey"]
    refused = cl.ingest_smiles("not_a_smiles")
    assert refused["success"] is False
    assert refused["error_code"] == "invalid_smiles"
    assert refused["dft_ran"] is False
    empty = cl.ingest_smiles("   ")
    assert empty["error_code"] == "invalid_smiles"


def test_table_solvent_set_is_thirty_three_and_orca_route_is_five():
    assert len(cl.TABLE_SOLVENT_KEYS) == 33
    assert len(cl.ORCA_ROUTE_SOLVENTS) == 5
    assert cl.ORCA_ROUTE_SOLVENTS <= cl.TABLE_SOLVENT_KEYS
    assert "xylene" in cl.TABLE_SOLVENT_KEYS
    assert "o-xylene" in cl.TABLE_SOLVENT_KEYS
    assert "xylene" not in cl.ORCA_ROUTE_SOLVENTS
    coverage = cl.solvent_route_coverage(solvents_dir=Path("/tmp/dissolve-missing-cosmobase"))
    assert coverage["n_table"] == 33
    assert coverage["n_orca"] == 5
    assert coverage["n_orca"] != 9
    assert coverage["dft_ran"] is False
    assert coverage["orca_parameterisation"] == "24a"
    assert coverage["cosmobase_parameterisation"] == "2002"


def test_the_solvent_names_kept_in_cosmo_logp_agree_with_the_packages_own():
    """cosmo_logp loads without the package, so it carries its own copy of the solvent names."""
    for table in ("logd", "miscibility"):
        assert cl.TABLE_SOLVENT_KEYS == {key for (key,) in contaminants._connection().execute(
            f"SELECT DISTINCT solvent_key FROM {table}").fetchall()}
    file_stems = {stem: key for key, stem in cl.SOLVENT_FILE_ALIASES.items()}
    for name, key in {**cl.SOLVENT_IDENTITY_ALIASES, **file_stems}.items():
        solvent = thermodynamics.resolve_solvent(key)
        assert solvent is not None, key
        assert thermodynamics.resolve_solvent(name) in (None, solvent), name  # None: a name it does not know


def test_xylene_does_not_silently_become_o_xylene(tmp_path):
    (tmp_path / "1,2-dimethylbenzene_c0.cosmo").write_text("pin\n")
    (tmp_path / "toluene_c0.cosmo").write_text("pin\n")
    xylene = cl.resolve_solvent("xylene", solvents_dir=tmp_path)
    isomer = cl.resolve_solvent("o-xylene", solvents_dir=tmp_path)
    toluene = cl.resolve_solvent("toluene", solvents_dir=tmp_path)
    typo = cl.resolve_solvent("toluenee", solvents_dir=tmp_path)
    assert xylene["success"] is False
    assert xylene["error_code"] == "solvent_not_available"
    assert xylene["dft_ran"] is False
    assert isomer["success"] is True
    assert isomer["solvent_key"] == "o-xylene"
    assert isomer["cosmobase"]["parameterisation"] == "2002"
    assert isomer["cosmobase"]["engine"] == "turbomole"
    assert isomer["orca"]["available"] is False
    assert toluene["success"] is True
    assert toluene["orca"]["available"] is False
    assert typo["error_code"] == "solvent_not_available"
    water = cl.resolve_solvent("water", solvents_dir=tmp_path)
    assert water["orca"]["available"] is True
    assert water["orca"]["parameterisation"] == "24a"
    assert water["cosmobase"]["available"] is False


@pytest.mark.skipif(not HAS_COSMOBASE, reason="COSMObase .cosmo library not present")
def test_real_cosmobase_covers_thirty_two_table_solvents_and_not_xylene():
    coverage = cl.solvent_route_coverage(solvents_dir=COSMOBASE)
    assert coverage["n_table"] == 33
    assert coverage["n_orca"] == 5
    assert coverage["n_cosmobase"] == 32
    assert coverage["unavailable"] == ["xylene"]
    dcm = cl.resolve_solvent("DCM", solvents_dir=COSMOBASE)
    assert dcm["success"] is True
    assert dcm["solvent_key"] == "dichloromethane"
    assert dcm["orca"]["available"] is True
    assert dcm["cosmobase"]["available"] is True
    assert dcm["cosmobase"]["parameterisation"] == "2002"
    assert dcm["cosmobase"]["parameterisation"] != "24a"


def test_no_dft_override_knobs_on_the_parameterised_level():
    """Hold-to 2: a different level still yields a σ-profile and nothing raises, so no argument may change it."""
    functions = [value for value in vars(cl).values() if inspect.isfunction(value) and value.__module__ == cl.__name__]
    arguments = {name.lower() for function in functions for name in inspect.signature(function).parameters}
    assert {"smiles", "maxcore_mb"} <= arguments
    assert not [name for name in arguments if re.search("func|basis|dftbas|level|theory|keyword|method", name)]
    atoms = [cl.Atom("C", 0, 0, 0)]
    assert cl.orca_opt_input(atoms).startswith("! OPT BP86 def2-TZVP(-f) TightSCF\n")
    assert cl.orca_cosmors_input(atoms).startswith("! COSMORS(Water)\n")  # ORCA's own keyword, which fixes the level
    for knob in ("--dftfunc", "--dftbas", "--functional", "--basis"):
        with pytest.raises(ValueError):
            _parse_contaminant_slash(["logp", "--smiles", "CCO", knob, "B3LYP"])
    assert cl.DFT_FUNCTIONAL == "BP86"
    assert cl.DFT_BASIS_OPT == "def2-TZVP(-f)"
    assert cl.DFT_BASIS_SP == "def2-TZVPD"


def test_dependency_errors_name_what_is_missing_and_how_to_get_it(monkeypatch):
    """A missing 17 GB licensed program should say so, not fail obscurely."""
    monkeypatch.setenv(cl.COSMO_PYTHON_ENV, "/no/such/dissolve-cosmo-python")
    try:
        import opencosmorspy  # noqa: F401
    except ImportError:
        with pytest.raises(cl.CosmoDependencyError) as exc:
            cl.ln_gamma_infinite_dilution("a.orcacosmo", "b.orcacosmo")
        assert "opencosmorspy" in str(exc.value)
        assert "github" in str(exc.value).lower()


# ------------------------------------------------------------- P-3 Δ vs named reference

def _touch(path: Path, body: str = "dummy-surface\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    return path


def _dummy_p3_dirs(root: Path) -> tuple[Path, Path]:
    """Isolated ORCA + COSMObase trees. No live DFT."""
    artifacts = root / "orca"
    solvents = root / "cosmo"
    for stem in (
        "dep", "dbp", "bbp", "dehp",
        "water", "dcm", "methanol", "hexane", "cyclohexanol",
    ):
        _touch(artifacts / f"{stem}_cosmo.solute.orcacosmo")
    for name in cl.SOLUTE_COSMOBASE_FILE_BY_INCHIKEY.values():
        _touch(solvents / name)
    for name in (
        "h2o_c0.cosmo", "ch2cl2_c0.cosmo", "methanol_c0.cosmo",
        "hexane_c0.cosmo", "cyclohexanol_c0.cosmo", "toluene_c0.cosmo",
        "1-octanol_c0.cosmo",
    ):
        _touch(solvents / name)
    return artifacts, solvents


def test_a_delta_says_whether_it_is_a_ratio_of_concentrations_or_of_mole_fractions(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    rows = cl.compute_delta_logd(
        cl.DEP_SMILES, ["dichloromethane", "1-octanol", "toluene"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )["results"]
    assert [row["basis"] for row in rows] == ["concentration", "concentration", "mole_fraction"]
    for row in rows:
        volume = cl._VOLUMES_CM3.get(row["solvent_key"])
        expected = 0.0 if volume is None else math.log10(cl._VOLUMES_CM3["water"] / volume)
        assert row["delta_logd"] == row["volume_correction"] == pytest.approx(expected)


def test_the_molar_volumes_agree_with_the_packages_density_table():
    con = duckdb.connect(str(contaminants._ASSET.with_name("density_validated.duckdb")), read_only=True)
    held = {name: 1000.0 * mass / density for name, mass, density in con.execute(
        "SELECT interp_key, molar_mass, rho_25c_kg_m3 FROM density_validated "
        "WHERE molar_mass IS NOT NULL AND rho_25c_kg_m3 IS NOT NULL").fetchall()}
    assert {"methanol", "hexane", "cyclohexanol", "1-octanol"} == cl._VOLUMES_CM3.keys() & held.keys()
    for name in cl._VOLUMES_CM3.keys() & held.keys():
        assert cl._VOLUMES_CM3[name] == pytest.approx(held[name], rel=0.005), name


def _solvent_key_from_path(path) -> str:
    name = Path(path).name.lower()
    mapping = (
        ("cyclohexanol", "cyclohexanol"),
        ("dichloromethane", "dichloromethane"),
        ("ch2cl2", "dichloromethane"),
        ("dcm", "dichloromethane"),
        ("methanol", "methanol"),
        ("hexane", "hexane"),
        ("water", "water"),
        ("h2o", "water"),
        ("toluene", "toluene"),
        ("1-octanol", "1-octanol"),
        ("octanol", "1-octanol"),
    )
    for needle, key in mapping:
        if needle in name:
            return key
    return name.split("_")[0]


def _ln_map_from_pairs(pairs) -> dict[str, float]:
    ln = {"water": 0.0}
    remaining = [(a, b, ours) for a, b, ours in pairs]
    for _ in range(len(remaining) + 2):
        nxt = []
        for a, b, ours in remaining:
            va = cl.MOLAR_VOLUMES_CM3.get(a)
            vb = cl.MOLAR_VOLUMES_CM3.get(b)
            vol_term = math.log10(vb / va) if va is not None and vb is not None else 0.0
            mole = ours - vol_term
            delta_ln = mole * math.log(10)
            if b in ln and a not in ln:
                ln[a] = ln[b] - delta_ln
            elif a in ln and b not in ln:
                ln[b] = ln[a] + delta_ln
            elif a not in ln or b not in ln:
                nxt.append((a, b, ours))
        remaining = nxt
        if not remaining:
            break
    assert not remaining, remaining
    return ln


def _ln_gamma_from_map(ln_map, default: float = 0.0):
    def ln_gamma(solute, solvent, **kwargs):
        return ln_map.get(_solvent_key_from_path(solvent), default)
    return ln_gamma


def test_absolute_logp_is_refused_and_does_not_run_dft(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    payload = cl.compute_delta_logd(
        cl.DEP_SMILES, ["toluene"], absolute=True,
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    assert payload["success"] is False
    assert payload["error_code"] == "absolute_logp_refused"
    assert payload["dft_ran"] is False
    none = cl.compute_delta_logd(
        cl.DEP_SMILES, ["toluene"], reference="none",
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    assert none["error_code"] == "absolute_logp_refused"
    assert none["dft_ran"] is False


def test_single_solvent_vs_default_water_is_not_an_absolute(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    payload = cl.compute_delta_logd(
        cl.DEP_SMILES, ["toluene"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 1.0,
    )
    assert payload["success"] is True
    assert payload["reference"] == "water"
    assert payload["error_code"] != "absolute_logp_refused"
    row = payload["results"][0]
    assert row["success"] is True
    assert row["solvent_key"] == "toluene"
    assert row["reference"] == "water"
    assert row["route"] == cl.COSMOBASE_ROUTE
    assert row["parameterisation"] == "2002"
    assert row["parameterisation"] != "24a"
    assert row["engine"] == "turbomole"
    assert row["dft_ran"] is False
    assert "delta_logd" in row
    assert row["n_conformers"] == 1
    assert row["temperature"] == cl.STANDARD_T
    assert len(row["solute_sha256"]) == 64
    assert "ln_gamma_solvent" in row
    assert "volume_correction" in row


def test_dichloromethane_water_is_24a_and_toluene_is_not_labelled_24a(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    payload = cl.compute_delta_logd(
        cl.DEP_SMILES, ["dichloromethane", "toluene"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    by_key = {row["solvent_key"]: row for row in payload["results"]}
    dcm = by_key["dichloromethane"]
    toluene = by_key["toluene"]
    assert dcm["success"] is True
    assert dcm["route"] == cl.ORCA_ROUTE
    assert dcm["parameterisation"] == "24a"
    assert dcm["engine"] is None
    assert cl.DFT_FUNCTIONAL in dcm["level_of_theory"]
    assert toluene["success"] is True
    assert toluene["route"] == cl.COSMOBASE_ROUTE
    assert toluene["parameterisation"] == "2002"
    assert toluene["engine"] == "turbomole"
    assert "24a" not in toluene["level_of_theory"]
    assert dcm["dft_ran"] is False
    assert toluene["dft_ran"] is False


def test_xylene_refuses_without_becoming_o_xylene(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    payload = cl.compute_delta_logd(
        cl.DEP_SMILES, ["xylene"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    row = payload["results"][0]
    assert row["success"] is False
    assert row["error_code"] == "solvent_not_available"
    assert row["query"] == "xylene"
    assert row["solvent_key"] == "xylene"
    assert row["dft_ran"] is False


def test_unknown_smiles_is_no_validation_basis_and_does_not_start_dft(tmp_path, held_files_only):
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    payload = cl.compute_delta_logd(
        "CCO", ["toluene"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    assert payload["validation_status"] == cl.VALIDATION_NO_BASIS
    assert payload["validated_ok"] is False
    row = payload["results"][0]
    assert row["error_code"] == "solute_cosmo_unavailable"
    assert row["dft_ran"] is False
    assert payload["dft_ran"] is False


def test_dehp_is_computed_unvalidated_and_tolerance_stays_1_5(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    payload = cl.compute_delta_logd(
        cl.DEHP_SMILES, ["dichloromethane"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    assert payload["inchikey"] == cl.DEHP_INCHIKEY
    assert payload["validation_status"] == cl.VALIDATION_COMPUTED_UNVALIDATED
    assert payload["validated_ok"] is False
    assert cl.ACCEPT_TOLERANCE_LOG_UNITS == 1.5
    row = payload["results"][0]
    assert row["success"] is True
    assert row["dft_ran"] is False


def test_dep_matching_anchors_is_validated_and_visually_distinct(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    ln_gamma = _ln_gamma_from_map(_ln_map_from_pairs(cl.ANCHOR_PAIRS))
    payload = cl.compute_delta_logd(
        cl.DEP_SMILES, ["dichloromethane"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=ln_gamma,
    )
    assert payload["validation_status"] == cl.VALIDATION_VALIDATED
    assert payload["validated_ok"] is True
    assert payload["validation_status"] != cl.VALIDATION_COMPUTED_UNVALIDATED
    assert payload["validation_status"] != cl.VALIDATION_NO_BASIS


def test_one_octanol_is_labelled_2002_and_does_not_start_dft(tmp_path, held_files_only):
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    payload = cl.compute_delta_logd(
        cl.DEP_SMILES, ["1-octanol"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.5,
    )
    row = payload["results"][0]
    assert row["success"] is True
    assert row["route"] == cl.COSMOBASE_ROUTE
    assert row["parameterisation"] == "2002"
    assert row["engine"] == "turbomole"
    assert row["dft_ran"] is False


def test_compute_delta_logd_does_not_write_the_logd_table(tmp_path):
    pytest.importorskip("rdkit")
    db = Path(__file__).resolve().parents[1] / "src" / "dissolve" / "data" / "contaminants.duckdb"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    cl.compute_delta_logd(
        cl.DEP_SMILES, ["toluene", "xylene"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after
    assert before.startswith("866d769b")


def test_batch_one_failure_does_not_abort_and_names_the_skip(tmp_path, held_files_only):
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    smiles_file = tmp_path / "batch.smi"
    smiles_file.write_text(
        "\n".join([cl.DEP_SMILES, "", "not_a_smiles", "CCO", cl.DEHP_SMILES]) + "\n"
    )

    payload = cl.compute_delta_logd_batch(
        smiles_file,
        ["toluene", "xylene"],
        solvents_dir=solvents,
        artifacts_dir=artifacts,
        ln_gamma=lambda *a, **k: 1.0,
    )
    assert payload["success"] is True
    assert payload["error_code"] is None
    assert payload["n_lines"] == 5
    assert payload["n_skipped"] == 1
    assert payload["n_refused"] == 1
    assert payload["n_ok"] == 3
    assert payload["dft_ran"] is False
    assert payload["max_concurrent_dft"] == 4
    assert cl.MAX_CONCURRENT_DFT == 4
    skipped = payload["skipped"][0]
    assert skipped["line"] == 2
    assert skipped["reason"] == "empty_line"
    refused = payload["refused"][0]
    assert refused["line"] == 3
    assert refused["error_code"] == "invalid_smiles"
    by_line = {row["line"]: row for row in payload["results"]}
    assert by_line[1]["success"] is True
    assert by_line[1]["inchikey"] == cl.DEP_INCHIKEY
    toluene = next(r for r in by_line[1]["results"] if r.get("solvent_key") == "toluene")
    assert toluene["success"] is True
    assert toluene["parameterisation"] == "2002"
    assert toluene["parameterisation"] != "24a"
    xylene = next(r for r in by_line[1]["results"] if r.get("query") == "xylene")
    assert xylene["error_code"] == "solvent_not_available"
    assert by_line[4]["success"] is True
    assert by_line[4]["validation_status"] == cl.VALIDATION_NO_BASIS
    assert by_line[4]["validated_ok"] is False
    assert by_line[5]["success"] is True
    assert by_line[5]["validation_status"] == cl.VALIDATION_COMPUTED_UNVALIDATED
    assert by_line[5]["validated_ok"] is False
    assert cl.ACCEPT_TOLERANCE_LOG_UNITS == 1.5
    assert "field_origin" not in payload


def test_batch_exception_on_one_line_does_not_abort_later_lines(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    smiles_file = tmp_path / "batch.smi"
    smiles_file.write_text(cl.DEP_SMILES + "\nCCO\n")
    seen = []
    real = cl.compute_delta_logd

    def wrapped(smiles, *args, **kwargs):
        seen.append(smiles)
        if len(seen) == 1:
            raise RuntimeError("injected failure")
        return real(smiles, *args, **kwargs)

    monkeypatch.setattr(cl, "compute_delta_logd", wrapped)
    payload = cl.compute_delta_logd_batch(
        smiles_file,
        ["toluene"],
        solvents_dir=solvents,
        artifacts_dir=artifacts,
        ln_gamma=lambda *a, **k: 0.0,
    )
    assert payload["success"] is True
    assert payload["n_refused"] == 1
    assert payload["n_ok"] == 1
    assert payload["refused"][0]["error_code"] == "batch_line_failed"
    assert payload["refused"][0]["line"] == 1
    assert payload["results"][1]["success"] is True
    assert payload["dft_ran"] is False
    assert seen == [cl.DEP_SMILES, "CCO"]


def test_batch_missing_file_is_named_and_does_not_run_dft(tmp_path, held_files_only):
    payload = cl.compute_delta_logd_batch(tmp_path / "missing.smi", ["toluene"])
    assert payload["success"] is False
    assert payload["error_code"] == "batch_file_unavailable"
    assert payload["dft_ran"] is False
    assert payload["results"] == []
    assert payload["n_ok"] == 0


def test_batch_absolute_refuses_each_line_without_aborting(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    smiles_file = tmp_path / "batch.smi"
    smiles_file.write_text(cl.DEP_SMILES + "\nCCO\n")
    payload = cl.compute_delta_logd_batch(
        smiles_file,
        ["toluene"],
        absolute=True,
        solvents_dir=solvents,
        artifacts_dir=artifacts,
        ln_gamma=lambda *a, **k: 0.0,
    )
    assert payload["success"] is True
    assert payload["n_refused"] == 2
    assert payload["n_ok"] == 0
    assert {row["error_code"] for row in payload["refused"]} == {"absolute_logp_refused"}
    assert payload["dft_ran"] is False


def test_batch_does_not_write_the_logd_table(tmp_path):
    pytest.importorskip("rdkit")
    db = Path(__file__).resolve().parents[1] / "src" / "dissolve" / "data" / "contaminants.duckdb"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    smiles_file = tmp_path / "batch.smi"
    smiles_file.write_text(cl.DEP_SMILES + "\n")
    cl.compute_delta_logd_batch(
        smiles_file, ["toluene"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after
    assert before.startswith("866d769b")


def test_leaching_tabulated_logd_carries_field_origin_and_does_not_write_logd():
    from dissolve import contaminants
    from dissolve.contracts import parse_tool_result

    db = Path(__file__).resolve().parents[1] / "src" / "dissolve" / "data" / "contaminants.duckdb"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    payload = parse_tool_result(contaminant_workbook.screen_contaminant_leaching(
        "LDPE", ["diethyl phthalate (DEP)"], solvents=["toluene"],
    ))["data"]
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after
    row = next(item for item in payload["candidate_solvents"] if item["solvent"] == "toluene")
    contaminant = row["contaminants"][0]
    assert contaminant["logd"] is not None
    assert contaminant["field_origin"] == cl.FIELD_ORIGIN_TABULATED
    assert contaminant["field_origin"] != cl.FIELD_ORIGIN_COMPUTED
    assert contaminant["tabulated_logd"] == contaminant["logd"]
    assert contaminant["computed_delta_logd"] is None
    with pytest.raises(duckdb.InvalidInputException, match="read-only"):
        contaminants._connection().execute("INSERT INTO logd SELECT * FROM logd LIMIT 1")


def test_leaching_computed_overlay_is_labelled_computed_and_cannot_wear_tabulated():
    from dissolve.contracts import parse_tool_result

    db = Path(__file__).resolve().parents[1] / "src" / "dissolve" / "data" / "contaminants.duckdb"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    overlay = [{
        "solvent_key": "toluene",
        "delta_logd": 9.99,
        "reference": "water",
        "field_origin": cl.FIELD_ORIGIN_TABULATED,
        "inchikey": cl.DEP_INCHIKEY,
    }]
    payload = parse_tool_result(contaminant_workbook.screen_contaminant_leaching(
        "LDPE", ["diethyl phthalate (DEP)"], solvents=["toluene"],
        computed_deltas=overlay,
    ))["data"]
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after
    row = next(item for item in payload["candidate_solvents"] if item["solvent"] == "toluene")
    contaminant = row["contaminants"][0]
    assert contaminant["field_origin"] == cl.FIELD_ORIGIN_TABULATED
    assert contaminant["logd"] == contaminant["tabulated_logd"]
    assert contaminant["logd"] != pytest.approx(9.99)
    assert contaminant["computed_delta_logd"] == pytest.approx(9.99)
    assert contaminant["computed_field_origin"] == cl.FIELD_ORIGIN_COMPUTED
    assert contaminant["computed_field_origin"] != cl.FIELD_ORIGIN_TABULATED
    assert contaminant["computed_reference"] == "water"


def test_leaching_uses_computed_delta_when_table_logd_is_missing():
    from dissolve.contracts import parse_tool_result

    payload = parse_tool_result(contaminant_workbook.screen_contaminant_leaching(
        "LDPE", ["diethyl phthalate (DEP)"], solvents=["xylene"],
        computed_deltas=[{
            "solvent_key": "xylene",
            "query": "xylene",
            "delta_logd": 1.25,
            "reference": "water",
            "field_origin": cl.FIELD_ORIGIN_COMPUTED,
            "inchikey": cl.DEP_INCHIKEY,
        }],
    ))["data"]
    row = next(item for item in payload["candidate_solvents"] if item["solvent"] == "xylene")
    contaminant = row["contaminants"][0]
    assert contaminant["tabulated_logd"] is None
    assert contaminant["logd"] == pytest.approx(1.25)
    assert contaminant["field_origin"] == cl.FIELD_ORIGIN_COMPUTED
    assert contaminant["computed_delta_logd"] == pytest.approx(1.25)
    assert contaminant["computed_field_origin"] == cl.FIELD_ORIGIN_COMPUTED
    assert row["contaminant_logd_pass"] is True
    assert any("field_origin=computed" in warning for warning in payload["warnings"])
    assert "o-xylene" not in str(payload).split("xylene")[0]


def test_leaching_overlay_does_not_inform_a_different_contaminant():
    from dissolve.contracts import parse_tool_result

    payload = parse_tool_result(contaminant_workbook.screen_contaminant_leaching(
        "LDPE",
        ["diethyl phthalate (DEP)", "di-n-butyl phthalate (DBP)"],
        solvents=["xylene"],
        computed_deltas=[{
            "solvent_key": "xylene",
            "delta_logd": 1.25,
            "reference": "water",
            "field_origin": cl.FIELD_ORIGIN_COMPUTED,
            "inchikey": cl.DEP_INCHIKEY,
        }],
    ))["data"]
    row = next(item for item in payload["candidate_solvents"] if item["solvent"] == "xylene")
    by_name = {item["contaminant"]: item for item in row["contaminants"]}
    dep = by_name["diethyl phthalate (DEP)"]
    dbp = by_name["di-n-butyl phthalate (DBP)"]
    assert dep["tabulated_logd"] is None
    assert dep["logd"] == pytest.approx(1.25)
    assert dep["field_origin"] == cl.FIELD_ORIGIN_COMPUTED
    assert dbp["tabulated_logd"] is None
    assert dbp["logd"] is None
    assert dbp["field_origin"] is None
    assert dbp["computed_delta_logd"] is None
    assert "o-xylene" not in str(payload).split("xylene")[0]


def test_leaching_family_expansion_does_not_share_one_overlay():
    from dissolve.contracts import parse_tool_result

    payload = parse_tool_result(contaminant_workbook.screen_contaminant_leaching(
        "LDPE", "phthalates", solvents=["xylene"],
        computed_deltas=[{
            "solvent_key": "xylene",
            "delta_logd": 1.25,
            "field_origin": cl.FIELD_ORIGIN_COMPUTED,
            "inchikey": cl.DEP_INCHIKEY,
        }],
    ))["data"]
    row = next(item for item in payload["candidate_solvents"] if item["solvent"] == "xylene")
    by_name = {item["contaminant"]: item for item in row["contaminants"]}
    assert len(by_name) > 1
    assert by_name["diethyl phthalate (DEP)"]["logd"] == pytest.approx(1.25)
    assert by_name["diethyl phthalate (DEP)"]["field_origin"] == cl.FIELD_ORIGIN_COMPUTED
    others = [
        item for name, item in by_name.items() if name != "diethyl phthalate (DEP)"
    ]
    assert others
    assert all(item["logd"] is None for item in others)
    assert all(item.get("computed_delta_logd") is None for item in others)


def test_leaching_unstamped_overlay_and_bare_map_do_not_inform():
    from dissolve.contracts import parse_tool_result

    unstamped = parse_tool_result(contaminant_workbook.screen_contaminant_leaching(
        "LDPE", ["diethyl phthalate (DEP)"], solvents=["xylene"],
        computed_deltas=[{
            "solvent_key": "xylene",
            "delta_logd": 1.25,
            "inchikey": cl.DEP_INCHIKEY,
        }],
    ))["data"]
    row = next(item for item in unstamped["candidate_solvents"] if item["solvent"] == "xylene")
    contaminant = row["contaminants"][0]
    assert contaminant["logd"] is None
    assert contaminant["field_origin"] is None

    bare = parse_tool_result(contaminant_workbook.screen_contaminant_leaching(
        "LDPE", ["diethyl phthalate (DEP)"], solvents=["xylene"],
        computed_deltas={"xylene": 1.25},
    ))["data"]
    row = next(item for item in bare["candidate_solvents"] if item["solvent"] == "xylene")
    contaminant = row["contaminants"][0]
    assert contaminant["logd"] is None
    assert contaminant["field_origin"] is None


def test_leaching_tabulated_stamp_does_not_fill_a_missing_table_cell():
    from dissolve.contracts import parse_tool_result

    payload = parse_tool_result(contaminant_workbook.screen_contaminant_leaching(
        "LDPE", ["diethyl phthalate (DEP)"], solvents=["xylene"],
        computed_deltas=[{
            "solvent_key": "xylene",
            "delta_logd": 1.25,
            "field_origin": cl.FIELD_ORIGIN_TABULATED,
            "inchikey": cl.DEP_INCHIKEY,
        }],
    ))["data"]
    row = next(item for item in payload["candidate_solvents"] if item["solvent"] == "xylene")
    contaminant = row["contaminants"][0]
    assert contaminant["tabulated_logd"] is None
    assert contaminant["logd"] is None
    assert contaminant["field_origin"] is None
    assert contaminant["computed_delta_logd"] == pytest.approx(1.25)
    assert contaminant["computed_field_origin"] == cl.FIELD_ORIGIN_COMPUTED


def test_leaching_overlay_without_identity_does_not_inform():
    from dissolve.contracts import parse_tool_result

    payload = parse_tool_result(contaminant_workbook.screen_contaminant_leaching(
        "LDPE", ["diethyl phthalate (DEP)"], solvents=["xylene"],
        computed_deltas=[{
            "solvent_key": "xylene",
            "delta_logd": 1.25,
            "field_origin": cl.FIELD_ORIGIN_COMPUTED,
        }],
    ))["data"]
    row = next(item for item in payload["candidate_solvents"] if item["solvent"] == "xylene")
    contaminant = row["contaminants"][0]
    assert contaminant["logd"] is None
    assert contaminant["field_origin"] is None
    assert contaminant["computed_delta_logd"] is None


# ------------------------------------------------------------- P-4b engine bridge

def _p4b_dummy_compute(tmp_path, monkeypatch, **env):
    pytest.importorskip("rdkit")
    for key, value in env.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    return cl.compute_delta_logd(
        cl.DEP_SMILES, ["dichloromethane"],
        solvents_dir=solvents, artifacts_dir=artifacts,
    )


def test_p4b_missing_interpreter_refuses_cosmo_rs_and_does_not_serve_2002(tmp_path, monkeypatch):
    payload = _p4b_dummy_compute(
        tmp_path, monkeypatch, **{cl.COSMO_PYTHON_ENV: "/no/such/dissolve-cosmo-python"},
    )
    row = payload["results"][0]
    assert row["success"] is False
    assert row["error_code"] == "cosmo_rs_unavailable"
    assert "opencosmorspy" in row["error"]
    assert row.get("delta_logd") is None
    assert "delta_logd" not in row or row["delta_logd"] is None
    assert row.get("parameterisation") != "2002"
    assert row.get("route") != cl.COSMOBASE_ROUTE
    assert payload["dft_ran"] is False
    assert row["dft_ran"] is False


def test_p4b_interpreter_without_opencosmorspy_refuses_and_does_not_recurse(tmp_path, monkeypatch):
    payload = _p4b_dummy_compute(
        tmp_path, monkeypatch, **{cl.COSMO_PYTHON_ENV: sys.executable},
    )
    row = payload["results"][0]
    assert row["success"] is False
    assert row["error_code"] == "cosmo_rs_unavailable"
    assert "opencosmorspy" in row["error"]
    assert row.get("delta_logd") is None
    assert row.get("parameterisation") != "2002"
    assert payload["dft_ran"] is False


def test_p4b_unparseable_stdout_and_timeout_are_named_refuses(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    monkeypatch.setenv(cl.COSMO_PYTHON_ENV, sys.executable)

    def fake_run(*_a, **_k):
        return type("R", (), {
            "returncode": 0, "stdout": "not-json {", "stderr": "",
        })()

    monkeypatch.setattr(cl.subprocess, "run", fake_run)
    payload = cl.compute_delta_logd(
        cl.DEP_SMILES, ["dichloromethane"],
        solvents_dir=solvents, artifacts_dir=artifacts,
    )
    row = payload["results"][0]
    assert row["error_code"] == "cosmo_rs_unavailable"
    assert "not-json" in row["error"]
    assert row.get("delta_logd") is None
    assert row.get("parameterisation") != "2002"

    def boom(*_a, **_k):
        raise cl.subprocess.TimeoutExpired(cmd=["python"], timeout=0.01)

    monkeypatch.setattr(cl.subprocess, "run", boom)
    timed = cl.compute_delta_logd(
        cl.DEP_SMILES, ["dichloromethane"],
        solvents_dir=solvents, artifacts_dir=artifacts,
    )
    trow = timed["results"][0]
    assert trow["error_code"] == "cosmo_rs_unavailable"
    assert "timed out" in trow["error"] or "timeout" in trow["error"].lower()
    assert trow.get("delta_logd") is None


_STUB_ENGINE = """
from pathlib import Path


class Parameterization:
    pass


class COSMORS:
    def __init__(self, parameters):
        self.scale, self.surfaces = parameters.scale, []

    def add_molecule(self, files):
        self.surfaces.append(float(Path(files[0]).read_text().split("=")[1]))

    def add_job(self, x, T, refst):
        assert refst == "pure_component"
        self.factor = self.scale * T * float(x[0])

    def calculate(self):
        solute, solvent = self.surfaces
        return {"tot": {"lng": [[(solute - solvent) * self.factor]]}}
"""


def test_p4b_bridge_returns_the_engines_values_through_an_argv_list_and_no_shell(tmp_path, monkeypatch):
    """A stand-in opencosmorspy in the isolated interpreter: its numbers come back unchanged, and the surfaces reach it
    as JSON on stdin, so no name of a file is ever read by a shell."""
    pytest.importorskip("rdkit")
    package = tmp_path / "engine" / "opencosmorspy"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text(_STUB_ENGINE)
    (package / "parameterization.py").write_text("class openCOSMORS24a:\n    scale = 24.0\n")
    monkeypatch.setenv("PYTHONPATH", str(package.parent))
    monkeypatch.setenv(cl.COSMO_PYTHON_ENV, sys.executable)
    monkeypatch.setitem(sys.modules, "opencosmorspy", None)  # not in this interpreter
    artifacts, solvents = _dummy_p3_dirs(tmp_path / "a b; $(id)")
    ethanol = "LFQSCWFLJHTTHZ-UHFFFAOYSA-N"
    for stem, value in ((ethanol, 1.0), ("dcm", 3.5), ("water", -9.0), ("hexane", 0.25)):
        _touch(artifacts / f"{stem}_cosmo.solute.orcacosmo", f"value={value}\n")
    runs = []

    class Recorded(subprocess.Popen):
        def __init__(self, command, **options):
            runs.append({"command": command, "shell": options.get("shell")})
            super().__init__(command, **options)

        def communicate(self, input=None, timeout=None):
            runs[-1]["request"] = json.loads(input)
            return super().communicate(input, timeout)

    monkeypatch.setattr(subprocess, "Popen", Recorded)

    def engine(solute, solvent, *, temperature):
        solute, solvent = (float(Path(path).read_text().split("=")[1]) for path in (solute, solvent))
        return (solute - solvent) * (24.0 * temperature * 1e-5)

    def compute(**options):
        return cl.compute_delta_logd(
            "CCO", ["dichloromethane", "hexane"],
            artifacts_dir=artifacts, solvents_dir=solvents, **options)

    through_the_bridge = compute()
    assert runs
    for run in runs:
        assert run["command"] == [sys.executable, str(cl.LN_GAMMA_WORKER)] and not run["shell"]
        assert str(artifacts) in json.dumps(run["request"])
    assert [row["success"] for row in through_the_bridge["results"]] == [True, True]
    assert through_the_bridge == compute(ln_gamma=engine)
    worker = Path(cl.LN_GAMMA_WORKER).read_text()  # a program of its own: what it must not contain is its text
    for text in ("shell=True", "/tmp/", "world-writable"):
        assert text not in worker


def test_p4b_main_env_matches_direct_venv_dep_counterfactual():
    """Same molecule, same files, main env after the bridge = direct venv."""
    pytest.importorskip("rdkit")
    if not cl.DEFAULT_COSMO_PYTHON.is_file():
        pytest.skip("isolated COSMO interpreter is not present")
    if cl.orca_solute_cosmo_path(cl.DEP_INCHIKEY) is None:
        pytest.skip("stage-1 DEP .orcacosmo is not present")
    db = Path(__file__).resolve().parents[1] / "src" / "dissolve" / "data" / "contaminants.duckdb"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    payload = cl.compute_delta_logd(
        cl.DEP_SMILES, ["dichloromethane", "hexane"], reference="water",
    )
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after
    assert before.startswith("866d769b")
    assert payload["success"] is True
    assert payload["validation_status"] == cl.VALIDATION_VALIDATED
    assert payload["validated_ok"] is True
    assert payload["dft_ran"] is False
    by_key = {row["solvent_key"]: row for row in payload["results"]}
    dcm = by_key["dichloromethane"]
    hexane = by_key["hexane"]
    assert dcm["success"] is True
    assert hexane["success"] is True
    assert dcm["delta_logd"] == pytest.approx(5.311936866031463, abs=1e-12)
    assert hexane["delta_logd"] == pytest.approx(3.3643418255389044, abs=1e-12)
    assert round(dcm["delta_logd"], 2) == 5.31
    assert round(hexane["delta_logd"], 2) == 3.36
    for row in (dcm, hexane):
        assert row["route"] == cl.ORCA_ROUTE
        assert row["parameterisation"] == "24a"
        assert row["parameterisation"] != "2002"
        assert row["validation_status"] == cl.VALIDATION_VALIDATED
        assert row["dft_ran"] is False
        assert row["n_conformers"] == 1
        assert row["temperature"] == cl.STANDARD_T
        assert payload.get("inchikey") == cl.DEP_INCHIKEY
        assert len(row["solute_sha256"]) == 64
        assert len(row["solvent_sha256"]) == 64
        assert len(row["reference_sha256"]) == 64
        assert "ln_gamma_solvent" in row
        assert "ln_gamma_reference" in row
        assert "volume_correction" in row
        assert cl.DFT_FUNCTIONAL in row["level_of_theory"]


def _p4c_fake_runner(artifacts: Path):
    def runner(ctx):
        dest = Path(ctx["artifacts_dir"]) / f"{ctx['inchikey']}_cosmo.solute.orcacosmo"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("dummy-surface\n")
        assert "%pal" not in str(ctx)
        assert "1-octanol" not in str(ctx.get("solvents") or [])
        return {"orcacosmo": dest}
    return runner


def test_surfaces_are_read_from_the_folder_that_jobs_write_to(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    named, home = tmp_path / "named", tmp_path / "home"
    _touch(home / "water_cosmo.solute.orcacosmo")
    monkeypatch.setattr(cl, "DEFAULT_ORCA_ARTIFACTS_DIR", home)
    monkeypatch.setenv(cl.ARTIFACTS_DIR_ENV, str(named))
    job = cl.submit_solute_dft_job("CCO", runner=_p4c_fake_runner(named), background=False)
    assert cl.orca_solute_cosmo_path(job["inchikey"]) == Path(job["solute_orcacosmo"])
    assert Path(job["solute_orcacosmo"]).parent == named
    assert cl.orca_solvent_cosmo_path("water") is None
    assert cl.orca_solvent_cosmo_path("water", artifacts_dir=home) == home / "water_cosmo.solute.orcacosmo"
    monkeypatch.delenv(cl.ARTIFACTS_DIR_ENV)
    assert cl.orca_solvent_cosmo_path("water") == home / "water_cosmo.solute.orcacosmo"


def test_p4c_estimate_uses_atom_and_rotor_counts():
    estimate = cl.estimate_dft_cost(30, 4)
    assert estimate["n_atoms"] == 30
    assert estimate["n_rotatable_bonds"] == 4
    assert estimate["estimated_wall_min"] == 7.0
    assert estimate["maxcore_mb"] == 1500
    assert estimate["max_concurrent_dft"] == 4
    assert estimate["pal"] is False
    assert cl.DFT_FUNCTIONAL in estimate["level_of_theory"]
    assert "%pal" not in cl.orca_opt_input([cl.Atom("C", 0, 0, 0)])
    assert "%maxcore 1500" in cl.orca_opt_input([cl.Atom("C", 0, 0, 0)])
    assert cl.DFT_FUNCTIONAL in cl.orca_opt_input([cl.Atom("C", 0, 0, 0)])
    assert "%pal" not in cl.orca_cosmors_input([cl.Atom("C", 0, 0, 0)])
    assert "%maxcore 1500" in cl.orca_cosmors_input([cl.Atom("C", 0, 0, 0)])


def test_p4c_new_smiles_job_does_not_block_and_reaches_done_with_held_orca(
    tmp_path, monkeypatch,
):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    jobs = tmp_path / "jobs"
    db = Path(__file__).resolve().parents[1] / "src" / "dissolve" / "data" / "contaminants.duckdb"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    submitted = cl.submit_solute_dft_job(
        "CCO",
        ["dichloromethane"],
        reference="water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        solvents_dir=solvents,
        ln_gamma=lambda *a, **k: 1.0,
        runner=_p4c_fake_runner(artifacts),
        background=True,
    )
    assert submitted.get("handle")
    assert submitted["status"] in {"queued", "running", "done"}
    assert submitted["dft_ran"] is False
    assert submitted["reused"] is False
    assert submitted["estimate"]["n_atoms"] >= 3
    assert "n_rotatable_bonds" in submitted["estimate"]
    record = _ended_job(submitted["handle"], jobs)
    assert record["status"] == "done"
    assert record["dft_ran"] is True
    assert record["reused"] is False
    assert record["error_code"] is None
    assert record["validation_status"] == cl.VALIDATION_NO_BASIS
    assert record["validated_ok"] is False
    computed = record["result"]
    assert computed["validation_status"] == cl.VALIDATION_NO_BASIS
    row = next(r for r in computed["results"] if r.get("solvent_key") == "dichloromethane")
    assert row["success"] is True
    assert row["route"] == cl.ORCA_ROUTE
    assert row["parameterisation"] == "24a"
    assert row["parameterisation"] != "2002"
    assert row["delta_logd"] is not None
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after
    assert before.startswith("866d769b")
    reused = cl.submit_solute_dft_job(
        "CCO",
        ["dichloromethane"],
        reference="water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        solvents_dir=solvents,
        ln_gamma=lambda *a, **k: 1.0,
        runner=lambda ctx: (_ for _ in ()).throw(RuntimeError("reuse must not DFT")),
        background=False,
    )
    assert reused["reused"] is True
    assert reused["dft_ran"] is False
    assert reused["status"] == "done"


def test_p4c_dep_reuse_serves_held_orca_delta_without_new_dft(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    jobs = tmp_path / "jobs"
    record = cl.submit_solute_dft_job(
        cl.DEP_SMILES,
        ["dichloromethane", "hexane"],
        reference="water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        solvents_dir=solvents,
        ln_gamma=lambda *a, **k: 1.0,
        runner=lambda ctx: (_ for _ in ()).throw(RuntimeError("DEP surface exists")),
        background=False,
    )
    assert record["reused"] is True
    assert record["dft_ran"] is False
    assert record["status"] == "done"
    by_key = {row["solvent_key"]: row for row in record["result"]["results"]}
    assert by_key["dichloromethane"]["success"] is True
    assert by_key["hexane"]["success"] is True
    assert by_key["dichloromethane"]["route"] == cl.ORCA_ROUTE
    assert by_key["dichloromethane"]["parameterisation"] == "24a"


def test_p4c_identity_changed_refuses_delta(tmp_path, obabel):
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    jobs = tmp_path / "jobs"

    def runner(ctx):
        work = Path(ctx["work_dir"])
        work.mkdir(parents=True, exist_ok=True)
        xyz = work / "decoy.xyz"
        xyz.write_text(
            "6\nmethanol decoy\n"
            "C    0.000000    0.000000    0.000000\n"
            "O    1.400000    0.000000    0.000000\n"
            "H   -0.500000    0.900000    0.000000\n"
            "H   -0.500000   -0.900000    0.000000\n"
            "H    0.500000    0.000000    0.900000\n"
            "H    1.700000    0.400000    0.800000\n"
        )
        dest = Path(ctx["artifacts_dir"]) / f"{ctx['inchikey']}_cosmo.solute.orcacosmo"
        dest.write_text("dummy-surface\n")
        return {"orcacosmo": dest, "opt_xyz": xyz}

    record = cl.submit_solute_dft_job(
        "CCO",
        ["dichloromethane"],
        reference="water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        solvents_dir=solvents,
        ln_gamma=lambda *a, **k: 1.0,
        runner=runner,
        background=False,
    )
    assert record["status"] == "failed"
    assert record["error_code"] == "identity_changed"
    assert record.get("result") in (None, {})
    dest = artifacts / f"{record['inchikey']}_cosmo.solute.orcacosmo"
    assert not dest.is_file()
    assert cl.orca_solute_cosmo_path(
        record["inchikey"], artifacts_dir=artifacts,
    ) is None

    calls: list[object] = []

    def refuse_reuse(ctx):
        calls.append(ctx)
        raise RuntimeError("failed-identity leftover must not bind the artifact store")

    second = cl.submit_solute_dft_job(
        "CCO",
        ["dichloromethane"],
        reference="water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        solvents_dir=solvents,
        ln_gamma=lambda *a, **k: 1.0,
        runner=refuse_reuse,
        background=False,
    )
    assert calls, "second submit must not reuse a leftover surface"
    assert second.get("reused") is not True
    assert second.get("result") in (None, {})
    if second.get("result"):
        for row in second["result"].get("results") or []:
            assert row.get("delta_logd") is None


@pytest.mark.parametrize("ending", ["leaves", "is killed"])
def test_a_job_whose_process_has_ended_reads_as_interrupted(ending):
    pytest.importorskip("rdkit")
    program = (
        "import sys, threading\n"
        "from dissolve import cosmo_logp\n"
        "running = threading.Event()\n"
        "def never_ends(ctx):\n"
        "    running.set()\n"
        "    threading.Event().wait()\n"
        "job = cosmo_logp.submit_solute_dft_job('CCO', runner=never_ends)\n"
        "running.wait()\n"
        "print(job['handle'], cosmo_logp.solute_dft_job_status(job['handle'])['status'], flush=True)\n"
        "sys.stdin.readline()\n"
    )
    session = subprocess.Popen([sys.executable, "-c", program], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                               env={**os.environ, "PYTHONPATH": str(Path(cl.__file__).parents[1])})
    try:
        handle, own_view = session.stdout.readline().split()
        assert own_view == "running"
        alive = cl.solute_dft_job_status(handle)
        assert (alive["status"], alive["success"], alive["error_code"]) == ("running", True, None)
        if ending == "leaves":
            session.communicate("\n", timeout=_FOREVER_S)
    finally:
        session.kill()
        session.wait()
    stored = cl._job_path(handle).read_bytes()
    ended = cl.solute_dft_job_status(handle)
    assert (ended["status"], ended["success"], ended["error_code"]) == ("failed", False, "job_interrupted")
    assert "submit it again" in ended["error"]
    assert cl._job_path(handle).read_bytes() == stored
    (cl._job_path(handle).parent / "job.lock").unlink()  # as a job from before there was a lock: nothing is known
    assert cl.solute_dft_job_status(handle)["status"] == "running"


def test_a_file_system_without_locks_leaves_a_job_without_one(monkeypatch, tmp_path):
    def no_locks(*_args):
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(cl.fcntl, "flock", no_locks)
    cl._hold_job("solute_x", tmp_path).close()
    assert not list(tmp_path.rglob("job.lock")) and not cl._job_is_abandoned("solute_x", tmp_path)


@pytest.mark.parametrize("kind", ["solute", "solvent"])
@pytest.mark.parametrize("error, error_code", [
    (cl.CosmoIdentityError("another molecule"), "identity_changed"),
    (cl.CosmoDependencyError("no ORCA"), "orca_unavailable"),
    (RuntimeError("ORCA stopped"), "{}_dft_failed"),
])
def test_a_failed_job_never_reads_as_successful(tmp_path, kind, error, error_code):
    pytest.importorskip("rdkit")
    options = dict(jobs_dir=tmp_path / "jobs", artifacts_dir=tmp_path / "orca", background=False,
                   runner=lambda ctx: (_ for _ in ()).throw(error))
    record = cl.submit_solute_dft_job("CCO", **options) if kind == "solute" else cl.submit_solvent_dft_job(
        "1-octanol", **options)
    for seen in (record, cl.solute_dft_job_status(record["handle"], jobs_dir=tmp_path / "jobs")):
        assert (seen["status"], seen["success"]) == ("failed", False)
        assert seen["error_code"] == error_code.format(kind)


_STAND_IN_ORCA = """import pathlib, re, sys
name = sys.argv[1]
text = pathlib.Path(name).read_text()
if "COSMORS" in text:
    pathlib.Path(name.replace(".inp", ".solute.orcacosmo")).write_text("a surface\\n")
else:
    atoms = re.search(r"\\* xyz 0 1\\n(.*?)\\*", text, re.S).group(1)
    print("CARTESIAN COORDINATES (ANGSTROEM)\\n" + "-" * 33 + "\\n" + atoms)
    print("FINAL SINGLE POINT ENERGY      -154.700000000000")
    print({ending!r})
"""


@pytest.mark.parametrize("ending, converged", [
    ("***        THE OPTIMIZATION HAS CONVERGED     ***", True),
    ("The optimization did not converge but reached the maximum number of optimization cycles.", False),
])
def test_a_geometry_that_did_not_converge_gives_no_surface(tmp_path, monkeypatch, obabel, ending, converged):
    """The whole job with a stand-in ORCA that exits 0 either way."""
    orca = tmp_path / "orca"
    orca.write_text(f"#!{sys.executable}\n" + _STAND_IN_ORCA.format(ending=ending))
    orca.chmod(0o755)
    monkeypatch.setenv("ORCA_BIN", str(orca))
    artifacts, jobs = tmp_path / "surfaces", tmp_path / "jobs"
    record = cl.submit_solute_dft_job("CCO", jobs_dir=jobs, artifacts_dir=artifacts, background=False)
    assert record["status"] == ("done" if converged else "failed"), record["error"]
    assert record["success"] is converged
    assert bool(cl.orca_solute_cosmo_path(record["inchikey"], artifacts_dir=artifacts)) is converged
    if not converged:
        assert record["error_code"] == "solute_dft_failed"
        assert "ORCA optimisation did not converge" in record["error"]


def test_p4c_fifth_orca_slot_blocks_on_flock(tmp_path, monkeypatch):
    slots = tmp_path / "slots"
    waiting = threading.Event()
    real_flock = fcntl.flock

    def flock(file, operation):
        if operation == fcntl.LOCK_EX:  # without LOCK_NB: this call returns only once the lock is free
            waiting.set()
        return real_flock(file, operation)

    monkeypatch.setattr(fcntl, "flock", flock)
    held = []
    for _ in range(4):
        cm = cl.acquire_dft_slot(blocking=False, slots_dir=slots)
        held.append(cm)
        cm.__enter__()
    try:
        try:
            with cl.acquire_dft_slot(blocking=False, slots_dir=slots):
                raise AssertionError("fifth slot must not start")
        except BlockingIOError:
            pass
        blocked = []

        def waiter():
            with cl.acquire_dft_slot(blocking=True, slots_dir=slots):
                blocked.append("acquired")
                waiting.set()  # also reached when it did not have to wait, which the next check then shows

        thread = threading.Thread(target=waiter, daemon=True)
        thread.start()
        assert waiting.wait(timeout=_FOREVER_S)
        assert blocked == []
        assert thread.is_alive()
        held[0].__exit__(None, None, None)
        held.pop(0)
        thread.join(timeout=_FOREVER_S)
        assert blocked == ["acquired"]
    finally:
        for cm in held:
            try:
                cm.__exit__(None, None, None)
            except Exception:
                pass


def test_p4c_missing_solvent_orca_is_named_and_does_not_fake_24a(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    jobs = tmp_path / "jobs"
    record = cl.submit_solute_dft_job(
        "CCO",
        ["toluene"],
        reference="water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        solvents_dir=solvents,
        runner=lambda ctx: (_ for _ in ()).throw(RuntimeError("no solvent DFT")),
        background=False,
    )
    assert record["error_code"] == "solvent_orca_unavailable"
    assert record["dft_ran"] is False
    assert record["validation_status"] == cl.VALIDATION_NO_BASIS
    xylene = cl.submit_solute_dft_job(
        "CCO",
        ["xylene"],
        reference="water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        solvents_dir=solvents,
        runner=lambda ctx: (_ for _ in ()).throw(RuntimeError("no xylene DFT")),
        background=False,
    )
    assert xylene["error_code"] == "solvent_not_available"
    assert "o-xylene" not in str(xylene).lower()
    assert xylene["dft_ran"] is False


def _p4d_fake_runner(artifacts: Path):
    def runner(ctx):
        dest = Path(ctx["artifacts_dir"]) / "octanol_cosmo.solute.orcacosmo"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("dummy-octanol-surface\n")
        assert "%pal" not in str(ctx)
        return {"orcacosmo": dest}
    return runner


def test_p4d_wave0_octanol_job_does_not_block_and_stamps_24a(tmp_path):
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    jobs = tmp_path / "jobs"
    db = Path(__file__).resolve().parents[1] / "src" / "dissolve" / "data" / "contaminants.duckdb"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    submitted = cl.submit_solvent_dft_job(
        "octanol",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        runner=_p4d_fake_runner(artifacts),
        background=True,
    )
    assert submitted.get("handle")
    assert submitted["status"] in {"queued", "running", "done"}
    assert submitted["dft_ran"] is False
    assert submitted["reused"] is False
    assert submitted["estimate"]["n_atoms"] >= 9
    assert submitted["estimate"]["pal"] is False
    assert submitted["estimate"]["maxcore_mb"] == 1500
    record = _ended_job(submitted["handle"], jobs)
    assert record["status"] == "done"
    assert record["dft_ran"] is True
    assert record["reused"] is False
    assert record["error_code"] is None
    assert record["route"] == cl.ORCA_ROUTE
    assert record["parameterisation"] == "24a"
    assert record["parameterisation"] != "2002"
    surface = artifacts / "octanol_cosmo.solute.orcacosmo"
    assert surface.is_file()
    stamped = surface.read_text()
    assert "route=orca" in stamped
    assert "parameterisation=24a" in stamped
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after
    assert before.startswith("866d769b")
    reused = cl.submit_solvent_dft_job(
        "1-octanol",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        runner=lambda ctx: (_ for _ in ()).throw(RuntimeError("reuse must not DFT")),
        background=False,
    )
    assert reused["reused"] is True
    assert reused["dft_ran"] is False
    assert reused["status"] == "done"
    coverage = cl.solvent_route_coverage(solvents_dir=solvents)
    assert coverage["n_orca"] == 5
    computed = cl.compute_delta_logd(
        cl.DEP_SMILES, ["1-octanol"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.5,
    )
    row = computed["results"][0]
    assert row["success"] is True
    assert row["route"] == cl.ORCA_ROUTE
    assert row["parameterisation"] == "24a"
    assert row["parameterisation"] != "2002"


def test_a_computed_octanol_surface_is_served_without_cosmobase(tmp_path):
    """Neither the check against a literature logP nor a solute's job needs the licensed file of the same solvent."""
    pytest.importorskip("rdkit")
    artifacts, _solvents = _dummy_p3_dirs(tmp_path)
    folders = dict(artifacts_dir=artifacts, solvents_dir=tmp_path / "no-cosmobase")
    assert cl.resolve_solvent("octanol", **folders)["error_code"] == "solvent_not_available"
    cl.submit_solvent_dft_job("octanol", jobs_dir=tmp_path / "jobs", artifacts_dir=artifacts,
                              runner=_p4d_fake_runner(artifacts), background=False)
    octanol = cl.resolve_solvent("n-octanol", **folders)
    assert octanol["success"] is True and octanol["cosmobase"]["available"] is False
    assert octanol["orca"] == {"available": True, "route": cl.ORCA_ROUTE, "parameterisation": "24a"}
    sanity = cl.octanol_water_sanity(cl.DEP_SMILES, 2.5, ln_gamma=lambda *a, **k: 0.0, **folders)
    assert sanity["success"] is True and sanity["route"] == cl.ORCA_ROUTE
    job = cl.submit_solute_dft_job(cl.DEP_SMILES, ["octanol"], jobs_dir=tmp_path / "jobs", background=False,
                                   ln_gamma=lambda *a, **k: 0.0, **folders)
    assert job["held_solvents"] == ["1-octanol"] and job["refusals"] == []
    assert cl.resolve_solvent("toluene", **folders)["error_code"] == "solvent_not_available"


def test_p4d_identity_changed_refuses_and_does_not_serve_delta(tmp_path, obabel):
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    jobs = tmp_path / "jobs"

    def runner(ctx):
        work = Path(ctx["work_dir"])
        work.mkdir(parents=True, exist_ok=True)
        xyz = work / "decoy.xyz"
        xyz.write_text(
            "6\nmethanol decoy\n"
            "C    0.000000    0.000000    0.000000\n"
            "O    1.400000    0.000000    0.000000\n"
            "H   -0.500000    0.900000    0.000000\n"
            "H   -0.500000   -0.900000    0.000000\n"
            "H    0.500000    0.000000    0.900000\n"
            "H    1.700000    0.400000    0.800000\n"
        )
        dest = Path(ctx["artifacts_dir"]) / "octanol_cosmo.solute.orcacosmo"
        dest.write_text("dummy-surface\n")
        (Path(ctx["artifacts_dir"]) / "octanol_cosmo.solvent.orcacosmo").write_text(
            "dummy-solvent-surface\n"
        )
        return {"orcacosmo": dest, "opt_xyz": xyz}

    record = cl.submit_solvent_dft_job(
        "1-octanol",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        runner=runner,
        background=False,
    )
    assert record["status"] == "failed"
    assert record["error_code"] == "identity_changed"
    assert record.get("result") in (None, {})
    leftover = artifacts / "octanol_cosmo.solute.orcacosmo"
    assert not leftover.is_file()
    assert not (artifacts / "octanol_cosmo.solvent.orcacosmo").is_file()
    assert cl.orca_solvent_cosmo_path(
        "1-octanol", artifacts_dir=artifacts,
    ) is None

    calls: list[object] = []

    def refuse_reuse(ctx):
        calls.append(ctx)
        raise RuntimeError("failed-identity leftover must not bind the solvent library")

    second = cl.submit_solvent_dft_job(
        "1-octanol",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        runner=refuse_reuse,
        background=False,
    )
    assert calls, "second submit must not reuse a leftover 1-octanol surface"
    assert second.get("reused") is not True
    assert second.get("status") != "done"
    assert second.get("error_code") == "solvent_dft_failed"
    still_2002 = cl.compute_delta_logd(
        cl.DEP_SMILES, ["1-octanol"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.5,
    )
    row = still_2002["results"][0]
    assert row["route"] == cl.COSMOBASE_ROUTE
    assert row["parameterisation"] == "2002"
    assert row["parameterisation"] != "24a"
    sanity = cl.octanol_water_sanity(
        cl.DEP_SMILES, 0.0,
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.5,
    )
    assert sanity["success"] is False
    assert sanity["error_code"] == "octanol_orca_unavailable"
    assert sanity.get("parameterisation") != "24a"
    assert sanity.get("parameterisation") != cl.ORCA_PARAMETERISATION


def test_identity_changed_discards_solvent_lookup_alias_leftover(tmp_path):
    """Lookup-alias leftover after identity_changed must not bind as ORCA 24a."""
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    jobs = tmp_path / "jobs"
    alias = artifacts / "octanol_cosmo.solvent.orcacosmo"

    def plant_alias_then_refuse(ctx):
        Path(ctx["artifacts_dir"]).mkdir(parents=True, exist_ok=True)
        alias.write_text("dummy-lookup-alias\n")
        raise cl.CosmoIdentityError("identity_changed")

    record = cl.submit_solvent_dft_job(
        "1-octanol",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        runner=plant_alias_then_refuse,
        background=False,
    )
    assert record["status"] == "failed"
    assert record["error_code"] == "identity_changed"
    assert not alias.is_file()
    assert not (artifacts / "octanol_cosmo.solute.orcacosmo").is_file()
    assert cl.orca_solvent_cosmo_path("1-octanol", artifacts_dir=artifacts) is None

    calls: list[object] = []

    def never_runner(ctx):
        calls.append(ctx)
        raise RuntimeError("lookup-alias leftover must not bind as 24a reuse")

    second = cl.submit_solvent_dft_job(
        "1-octanol",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        runner=never_runner,
        background=False,
    )
    assert calls, "second submit must not reuse a lookup-alias leftover"
    assert second.get("reused") is not True
    assert second.get("status") != "done"
    assert second.get("error_code") == "solvent_dft_failed"
    still_2002 = cl.compute_delta_logd(
        cl.DEP_SMILES, ["1-octanol"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.5,
    )
    row = still_2002["results"][0]
    assert row["route"] == cl.COSMOBASE_ROUTE
    assert row["parameterisation"] == "2002"
    assert row["parameterisation"] != "24a"
    sanity = cl.octanol_water_sanity(
        cl.DEP_SMILES, 0.0,
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.5,
    )
    assert sanity["success"] is False
    assert sanity["error_code"] == "octanol_orca_unavailable"
    assert sanity.get("parameterisation") != "24a"
    assert sanity.get("route") != cl.ORCA_ROUTE


def test_identity_changed_discards_solute_stem_alias_leftover(tmp_path):
    """Stage-1 stem alias leftover after identity_changed must not bind as reuse."""
    pytest.importorskip("rdkit")
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    (artifacts / "dep_cosmo.solute.orcacosmo").unlink()
    jobs = tmp_path / "jobs"
    stem_alias = artifacts / "dep_cosmo.solute.orcacosmo"

    def plant_stem_then_refuse(ctx):
        Path(ctx["artifacts_dir"]).mkdir(parents=True, exist_ok=True)
        stem_alias.write_text("dummy-stem-alias\n")
        raise cl.CosmoIdentityError("identity_changed")

    record = cl.submit_solute_dft_job(
        cl.DEP_SMILES,
        ["dichloromethane"],
        reference="water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        solvents_dir=solvents,
        ln_gamma=lambda *a, **k: 1.0,
        runner=plant_stem_then_refuse,
        background=False,
    )
    assert record["status"] == "failed"
    assert record["error_code"] == "identity_changed"
    assert not stem_alias.is_file()
    assert not (
        artifacts / f"{cl.DEP_INCHIKEY}_cosmo.solute.orcacosmo"
    ).is_file()
    assert cl.orca_solute_cosmo_path(
        cl.DEP_INCHIKEY, artifacts_dir=artifacts,
    ) is None

    calls: list[object] = []

    def never_runner(ctx):
        calls.append(ctx)
        raise RuntimeError("solute stem-alias leftover must not bind as 24a reuse")

    second = cl.submit_solute_dft_job(
        cl.DEP_SMILES,
        ["dichloromethane"],
        reference="water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        solvents_dir=solvents,
        ln_gamma=lambda *a, **k: 1.0,
        runner=never_runner,
        background=False,
    )
    assert calls, "second submit must not reuse a solute stem-alias leftover"
    assert second.get("reused") is not True
    assert second.get("status") != "done"
    still_2002 = cl.compute_delta_logd(
        cl.DEP_SMILES, ["dichloromethane"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 1.0,
    )
    row = still_2002["results"][0]
    assert row["route"] == cl.COSMOBASE_ROUTE
    assert row["parameterisation"] == "2002"
    assert row["parameterisation"] != "24a"


def test_p4d_wave1_and_xylene_do_not_start_dft(tmp_path, held_files_only):
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    jobs = tmp_path / "jobs"
    toluene = cl.submit_solvent_dft_job(
        "toluene",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        runner=lambda ctx: (_ for _ in ()).throw(RuntimeError("wave 1 must not DFT")),
        background=False,
    )
    assert toluene["error_code"] == "solvent_library_wave_not_started"
    assert toluene["dft_ran"] is False
    assert toluene["handle"] is None
    xylene = cl.submit_solvent_dft_job(
        "xylene",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        runner=lambda ctx: (_ for _ in ()).throw(RuntimeError("xylene must not DFT")),
        background=False,
    )
    assert xylene["error_code"] == "solvent_not_available"
    assert "o-xylene" not in str(xylene).lower()
    assert xylene["dft_ran"] is False
    still_2002 = cl.compute_delta_logd(
        cl.DEP_SMILES, ["1-octanol"],
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.5,
    )
    row = still_2002["results"][0]
    assert row["route"] == cl.COSMOBASE_ROUTE
    assert row["parameterisation"] == "2002"
    assert row["parameterisation"] != "24a"
    coverage = cl.solvent_route_coverage(solvents_dir=solvents)
    assert coverage["n_orca"] == 5
    water = cl.submit_solvent_dft_job(
        "water",
        jobs_dir=jobs,
        artifacts_dir=artifacts,
        runner=lambda ctx: (_ for _ in ()).throw(RuntimeError("held water must reuse")),
        background=False,
    )
    assert water["reused"] is True
    assert water["dft_ran"] is False


def test_p4e_octanol_water_sanity_is_not_a_gate_and_never_validated(tmp_path, held_files_only):
    artifacts, solvents = _dummy_p3_dirs(tmp_path)
    db = Path(__file__).resolve().parents[1] / "src" / "dissolve" / "data" / "contaminants.duckdb"
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    missing = cl.octanol_water_sanity(
        cl.DEP_SMILES, 0.0,
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    assert missing["success"] is False
    assert missing["error_code"] == "octanol_orca_unavailable"
    assert missing["parameterisation"] != "24a"
    assert missing["parameterisation"] != cl.ORCA_PARAMETERISATION
    assert missing["is_gate"] is False
    assert missing["role"] == "sanity_check"
    assert missing["validated_ok"] is False
    assert missing["validation_status"] == cl.VALIDATION_NO_BASIS
    assert missing["dft_ran"] is False

    _touch(
        artifacts / "octanol_cosmo.solute.orcacosmo",
        "route=orca\nparameterisation=24a\n",
    )
    zero = cl.octanol_water_sanity(
        cl.DEP_SMILES, 0.0,
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    assert zero["success"] is True
    assert zero["basis"] == "concentration"  # as a literature logP is: equal activity coefficients are not a logP of 0
    assert zero["computed_logp"] == pytest.approx(math.log10(18.07 / 157.7)) == pytest.approx(-0.941, abs=1e-3)
    assert zero["residual"] == zero["computed_logp"]
    assert zero["route"] == cl.ORCA_ROUTE
    assert zero["parameterisation"] == cl.ORCA_PARAMETERISATION
    assert zero["is_gate"] is False
    assert zero["role"] == "sanity_check"
    assert zero["validated_ok"] is False
    assert zero["validation_status"] == cl.VALIDATION_NO_BASIS
    assert zero["dft_ran"] is False

    far = cl.octanol_water_sanity(
        cl.DEP_SMILES, 12.0,
        solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
    )
    assert far["success"] is True
    assert far["residual"] == far["computed_logp"] - 12.0
    assert far["validated_ok"] is False
    assert far["is_gate"] is False
    assert far["validation_status"] == cl.VALIDATION_NO_BASIS

    for bad in (float("nan"), float("inf"), "not-a-number"):
        refused = cl.octanol_water_sanity(
            cl.DEP_SMILES, bad,
            solvents_dir=solvents, artifacts_dir=artifacts, ln_gamma=lambda *a, **k: 0.0,
        )
        assert refused["success"] is False
        assert refused["error_code"] == "invalid_literature_logp"
        assert refused["validated_ok"] is False
        assert refused["is_gate"] is False

    xylene = cl.resolve_solvent("xylene", solvents_dir=solvents)
    assert xylene["success"] is False
    assert xylene["error_code"] == "solvent_not_available"
    assert "o-xylene" not in str(xylene).lower()

    coverage = cl.solvent_route_coverage(solvents_dir=solvents)
    assert coverage["n_orca"] == 5
    after = hashlib.sha256(db.read_bytes()).hexdigest()
    assert before == after
    assert before.startswith("866d769b")


def test_duckdb_pin_unmoved():
    digest = hashlib.sha256(contaminants._ASSET.read_bytes()).hexdigest()
    assert digest == contaminants._ASSET_SHA256
    assert digest.startswith("866d769b")


def test_contaminants_asset_matches_pin():
    assert hashlib.sha256(contaminants._ASSET.read_bytes()).hexdigest() == contaminants._ASSET_SHA256


# --- from test_campaign_basis.py: campaign_basis.v1 projection: held switches join without a campaign rerun.
_PAIR_CAMPAIGN = tea_ranking.SHIPPED_CAMPAIGN / "run_definition.json"


_SECONDS_PER_PAIR = 6991.363639038995 / 462


def _minimal_v2(**overrides):
    definition = {
        "schema": tea_ranking.CAMPAIGN_DEFINITION_SCHEMA_V2,
        "fixed_fields": {
            "target_plastic_percent": 55.0,
            "processing_capacity": 20_000.0,
            "energy_case": "C1",
            "precipitation_temperature_c": 35.0,
            "solvent_loss_pct": 0.01,
            "feedstock_distance_km": 0.0,
            "dissolution_capacity": 3.0,
            "labor_cost": 120_000.0,
        },
        "setpoint_rule": {
            "dissolution_temperature_c": (
                "lowest stored grid node from 25 through 160 C"
            ),
        },
        "pair_definitions": [
            {"config_sent": {"target_plastic": "LDPE", "solvent": "toluene"}},
            {"config_sent": {"target_plastic": "HDPE", "solvent": "dodecane"}},
        ],
    }
    definition.update(overrides)
    return definition


def test_pair_campaign_projects_and_is_not_incomplete():
    run = json.loads(_PAIR_CAMPAIGN.read_text(encoding="utf-8"))
    projected = tea_ranking.project_campaign_basis_v1(run)
    basis = projected["campaign_basis"]
    assert projected["campaign_basis_projection"] == "campaign_basis.v1"
    assert basis["complete"] is True
    assert basis["n_pairs"] == 462
    roles = basis["field_role"]
    assert roles["target_mass_percent"] == {
        "role": "held", "value": 55.0, "projection": "fixed_fields",
    }
    assert roles["processing_capacity_mt_per_yr"]["value"] == pytest.approx(20_000)
    assert roles["energy_case"]["value"] == "C1"
    assert roles["target_polymer"]["role"] == "varied"
    assert roles["solvent"]["role"] == "varied"
    assert roles["dissolution_temperature_c"]["role"] == "derived"
    assert roles["solvent_price_usd_per_kg"]["role"] == "derived"
    assert roles["burn_leftover_plastic"] == {
        "role": "held",
        "value": False,
        "projection": "worker_production",
    }
    assert "burn_leftover_plastic" not in (run.get("fixed_fields") or {})
    twelve = {public for _internal, public in tea._DESIGN_POINT_PUBLIC_FIELDS}
    assert twelve <= set(roles)


def test_sixty_fifteen_c2_is_exactly_three_held_mismatches():
    run = json.loads(_PAIR_CAMPAIGN.read_text(encoding="utf-8"))
    projected = tea_ranking.project_campaign_basis_v1(run)
    result = tea_ranking.held_field_mismatches(
        projected,
        {
            "target_mass_percent": 60.0,
            "processing_capacity_mt_per_yr": 15_000.0,
            "energy_case": "C2",
        },
        seconds_per_pair=_SECONDS_PER_PAIR,
    )
    assert result["error_code"] == "campaign_basis_mismatch"
    fields = [row["field"] for row in result["mismatches"]]
    assert fields == [
        "target_mass_percent",
        "processing_capacity_mt_per_yr",
        "energy_case",
    ]
    by_field = {row["field"]: row for row in result["mismatches"]}
    assert by_field["target_mass_percent"]["campaign_value"] == pytest.approx(55)
    assert by_field["target_mass_percent"]["requested_value"] == pytest.approx(60)
    assert by_field["processing_capacity_mt_per_yr"]["campaign_value"] == pytest.approx(
        20_000
    )
    assert by_field["energy_case"]["campaign_value"] == "C1"
    assert by_field["energy_case"]["requested_value"] == "C2"
    assert "burn_leftover_plastic" not in fields
    quote = result["live_rerun_quote"]
    assert quote["n_pairs"] == 462
    assert quote["estimated_wall_seconds"] == pytest.approx(6991.363639038995)


def test_burn_true_is_switch_mismatch_not_a_ranking():
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {"burn_leftover_plastic": True},
    )
    assert result["error_code"] == "campaign_basis_mismatch"
    assert result["mismatches"] == [
        {
            "field": "burn_leftover_plastic",
            "campaign_value": False,
            "requested_value": True,
            "delta": {"campaign": False, "requested": True},
        }
    ]


@pytest.mark.parametrize(
    ('value', 'key', 'value_2', 'value_3', 'value_4'),
    [
        pytest.param('irr', 'irr', 0.15, 0.1, 0.15, id='irr'),
        pytest.param('income_tax', 'income_tax', 0.3, 0.21, 0.3, id='income_tax'),
        pytest.param('operating_days', 'operating_days', 300.0, 350.4, 300.0, id='operating_days'),
        pytest.param('labor_burden', 'labor_burden', 0.5, 0.9, 0.5, id='labor_burden'),
        pytest.param('finance_interest', 'finance_interest', 0.12, 0.08, 0.12, id='finance_interest'),
        pytest.param('finance_years', 'finance_years', 15, 10, 15, id='finance_years'),
        pytest.param('finance_fraction', 'finance_fraction', 0.4, 0.0, 0.4, id='finance_fraction'),
        pytest.param('startup_months', 'startup_months', 6, 3, 6, id='startup_months'),
        pytest.param('startup_FOCfrac', 'startup_FOCfrac', 0.5, 1, 0.5, id='startup_FOCfrac'),
        pytest.param('startup_VOCfrac', 'startup_VOCfrac', 0.5, 0.75, 0.5, id='startup_VOCfrac'),
        pytest.param('startup_salesfrac', 'startup_salesfrac', 0.8, 0.5, 0.8, id='startup_salesfrac'),
        pytest.param('WC_over_FCI', 'WC_over_FCI', 0.1, 0.05, 0.1, id='wc_over_fci'),
        pytest.param('warehouse', 'warehouse', 0.08, 0.04, 0.08, id='warehouse'),
        pytest.param('site_development', 'site_development', 0.18, 0.09, 0.18, id='site_development'),
        pytest.param('additional_piping', 'additional_piping', 0.09, 0.045, 0.09, id='additional_piping'),
        pytest.param('proratable_costs', 'proratable_costs', 0.2, 0.1, 0.2, id='proratable_costs'),
        pytest.param('field_expenses', 'field_expenses', 0.2, 0.1, 0.2, id='field_expenses'),
        pytest.param('construction', 'construction', 0.4, 0.2, 0.4, id='construction'),
        pytest.param('contingency', 'contingency', 0.8, 0.4, 0.8, id='contingency'),
        pytest.param('other_indirect_costs', 'other_indirect_costs', 0.2, 0.1, 0.2, id='other_indirect_costs'),
        pytest.param('property_insurance', 'property_insurance', 0.014, 0.007, 0.014, id='property_insurance'),
        pytest.param('maintenance', 'maintenance', 0.06, 0.03, 0.06, id='maintenance'),
    ],
)
def test_override_is_coefficient_mismatch(value, key, value_2, value_3, value_4):
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {key: value_2},
    )
    assert result["error_code"] == "campaign_basis_mismatch"
    row = result["mismatches"][0]
    assert row["field"] == value
    assert row["campaign_value"] == pytest.approx(value_3)
    assert row["requested_value"] == pytest.approx(value_4)


@pytest.mark.parametrize(
    ('value', 'value_2', 'value_3', 'key', 'value_4'),
    [
        pytest.param('depreciation', 'MACRS7', 'MACRS5', 'depreciation', 'MACRS5', id='depreciation_override_is_coefficient_mismatch'),
        pytest.param('steam_power_depreciation', 'MACRS20', 'MACRS7', 'steam_power_depreciation', 'MACRS7', id='steam_power'),
    ],
)
def test_depreciation_override_is_coefficient_mismatch_2(value, value_2, value_3, key, value_4):
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {key: value_4},
    )
    assert result["error_code"] == "campaign_basis_mismatch"
    row = result["mismatches"][0]
    assert row["field"] == value
    assert row["campaign_value"] == value_2
    assert row["requested_value"] == value_3


@pytest.mark.parametrize(
    ('key', 'value'),
    [
        pytest.param('depreciation', 'MACRS7', id='default_depreciation'),
        pytest.param('steam_power_depreciation', 'MACRS20', id='default_steam_power_depreciation'),
        pytest.param('lang_factor', None, id='none_lang_factor'),
    ],
)
def test_matching_is_not_a_held_mismatch(key, value):
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {key: value},
    )
    assert result["mismatches"] == []
    assert "error_code" not in result


def test_duration_override_is_coefficient_mismatch():
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {"duration": [2025, 2045]},
    )
    assert result["error_code"] == "campaign_basis_mismatch"
    row = result["mismatches"][0]
    assert row["field"] == "duration"
    assert tuple(row["campaign_value"]) == (2025, 2055)
    assert tuple(row["requested_value"]) == (2025, 2045)


def test_matching_default_duration_is_not_a_held_mismatch():
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {"duration": [2025, 2055]},
    )
    assert result["mismatches"] == []
    assert "error_code" not in result


def test_construction_schedule_override_is_coefficient_mismatch():
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {"construction_schedule": [0.5, 0.5]},
    )
    assert result["error_code"] == "campaign_basis_mismatch"
    row = result["mismatches"][0]
    assert row["field"] == "construction_schedule"
    assert tuple(row["campaign_value"]) == (0.08, 0.60, 0.32)
    assert tuple(row["requested_value"]) == (0.5, 0.5)


def test_matching_default_construction_schedule_is_not_a_held_mismatch():
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {"construction_schedule": [0.08, 0.60, 0.32]},
    )
    assert result["mismatches"] == []
    assert "error_code" not in result


def test_lang_factor_override_is_coefficient_mismatch():
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {"lang_factor": 3.0},
    )
    assert result["error_code"] == "campaign_basis_mismatch"
    assert [row["field"] for row in result["mismatches"]] == ["lang_factor"]
    row = result["mismatches"][0]
    assert row["campaign_value"] is None
    assert row["requested_value"] == pytest.approx(3.0)


def test_polymer_only_is_not_a_held_mismatch():
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected, {"target_polymer": "LDPE", "solvent": "Toluene"},
    )
    assert result["mismatches"] == []
    assert "error_code" not in result


def test_matching_held_values_are_not_mismatch():
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected,
        {
            "target_mass_percent": 55.0,
            "processing_capacity_mt_per_yr": 20_000.0,
            "energy_case": "C1",
            "burn_leftover_plastic": False,
            "irr": 0.10,
        },
    )
    assert result["mismatches"] == []


def test_held_values_come_from_the_run_definition_not_a_constant():
    definition = _minimal_v2()
    definition["fixed_fields"]["target_plastic_percent"] = 50.0
    projected = tea_ranking.project_campaign_basis_v1(definition)
    result = tea_ranking.held_field_mismatches(
        projected, {"target_mass_percent": 55.0},
    )
    assert result["mismatches"][0]["campaign_value"] == pytest.approx(50)
    assert result["mismatches"][0]["requested_value"] == pytest.approx(55)


def test_missing_v2_pieces_are_incomplete_not_mismatch():
    with pytest.raises(tea_ranking.CampaignBasisIncomplete) as caught:
        tea_ranking.project_campaign_basis_v1({"schema": "other"})
    assert caught.value.error_code == "campaign_basis_incomplete"
    assert set(caught.value.details["missing"]) == {
        "schema", "fixed_fields", "setpoint_rule", "pair_definitions",
    }


def test_wrong_schema_is_incomplete_even_with_the_rest():
    definition = _minimal_v2(
        schema="dissolve.ldpe_feed_quality_campaign_definition.v1",
    )
    with pytest.raises(tea_ranking.CampaignBasisIncomplete) as caught:
        tea_ranking.project_campaign_basis_v1(definition)
    assert "schema" in caught.value.details["missing"]


def test_absence_of_switches_in_fixed_fields_is_not_incomplete():
    definition = _minimal_v2()
    assert "burn_leftover_plastic" not in definition["fixed_fields"]
    projected = tea_ranking.project_campaign_basis_v1(definition)
    assert projected["campaign_basis"]["complete"] is True
    assert projected["campaign_basis"]["field_role"]["sell_leftover_plastic"][
        "value"
    ] is False


def test_two_switch_request_names_both_fields():
    projected = tea_ranking.project_campaign_basis_v1(_minimal_v2())
    result = tea_ranking.held_field_mismatches(
        projected,
        {
            "sell_leftover_plastic": True,
            "precipitation_configuration": "solvent mixing",
        },
    )
    fields = [row["field"] for row in result["mismatches"]]
    assert fields == [
        "sell_leftover_plastic",
        "precipitation_configuration",
    ]
    assert "burn_leftover_plastic" not in fields


def test_declared_switch_in_fixed_fields_is_held_not_stamped():
    definition = _minimal_v2()
    definition["fixed_fields"]["burn_leftover_plastic"] = True
    projected = tea_ranking.project_campaign_basis_v1(definition)
    role = projected["campaign_basis"]["field_role"]["burn_leftover_plastic"]
    assert role == {
        "role": "held",
        "value": True,
        "projection": "fixed_fields",
    }
    result = tea_ranking.held_field_mismatches(
        projected, {"burn_leftover_plastic": False},
    )
    assert result["error_code"] == "campaign_basis_mismatch"
    assert result["mismatches"][0]["campaign_value"] is True
    assert result["mismatches"][0]["requested_value"] is False


# --- from test_campaign_consume.py: Bind a registered campaign to lookup without ingesting JSONL into cache.
_SEALED = tea_ranking.SHIPPED_CAMPAIGN


_CANONICAL = (
    "ef62efb3a708d782ce58cac3295cc9de71b0a7e8d076f6ca79f1ba5830a29636"
)


_APPEND_LOG = (
    "8b11ee68ce9948418872d892076bf275cb8b0dc1f95e72b0af80bbd2ac1eee3a"
)


_OTHER = "ab" * 32


def _data_campaign_consume(raw: str) -> dict:
    envelope = json.loads(raw)
    assert set(envelope) == {"display", "data"}
    assert isinstance(envelope["data"], dict)
    return envelope["data"]


def _write_registry(tmp_path: Path, entries: dict) -> Path:
    path = tmp_path / "campaign_registry.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def _sealed_entry() -> dict:
    manifest = _SEALED / "manifest.json"
    return {
        "manifest_path": str(manifest),
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "append_log_aliases": [_APPEND_LOG],
    }


def _lookup(monkeypatch, registry_path: Path, **kwargs):
    monkeypatch.setenv(
        tea_ranking.REGISTRY_ENV, str(registry_path),
    )
    return _data_campaign_consume(tea.lookup_admitted_process_records(**kwargs))


def _minimal_definition(**overrides):
    definition = {
        "schema": tea_ranking.CAMPAIGN_DEFINITION_SCHEMA_V2,
        "fixed_fields": {
            "target_plastic_percent": 55.0,
            "processing_capacity": 20_000.0,
            "energy_case": "C1",
            "precipitation_temperature_c": 35.0,
            "solvent_loss_pct": 0.01,
            "feedstock_distance_km": 0.0,
            "dissolution_capacity": 3.0,
            "labor_cost": 120_000.0,
        },
        "setpoint_rule": {
            "dissolution_temperature_c": (
                "lowest stored grid node from 25 through 160 C"
            ),
        },
        "pair_definitions": [
            {
                "config_sent": {
                    "target_plastic": "LDPE",
                    "solvent": "toluene",
                    "dissolution_temperature_c": 95.0,
                },
            },
        ],
        "runtime_engine_versions": {"python": "3.12.0"},
    }
    definition.update(overrides)
    return definition


def _mini_campaign(
    tmp_path: Path,
    *,
    definition=None,
    rows=None,
    complete: bool = True,
    include_results: bool = True,
):
    root = tmp_path / "mini_campaign"
    root.mkdir()
    run_definition = definition if definition is not None else _minimal_definition()
    canonical = tea_ranking.canonical_json_digest(run_definition)
    run_path = root / "run_definition.json"
    run_path.write_text(json.dumps(run_definition), encoding="utf-8")
    if rows is None:
        rows = [
            {
                "campaign_fingerprint": canonical,
                "polymer": "LDPE",
                "solvent_public_identity": "2,4-Pentanedione",
                "pair_id": "p1",
                "config_sent": {"solvent": "toluene"},
            },
        ]
    rows_path = root / "process_rows.jsonl"
    rows_path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    if include_results:
        (root / "results.jsonl").write_text(
            json.dumps({
                "campaign_fingerprint": "ff" * 32,
                "should_not": "be_consumed",
            }) + "\n",
            encoding="utf-8",
        )
    manifest = {
        "campaign_fingerprint": canonical,
        "append_log_fingerprint": "cc" * 32,
        "complete": complete,
        "counts": {"attempted": len(rows)},
        "census": {"pair_count": len(run_definition["pair_definitions"])},
        "aggregate_pair_wall_seconds": 10.0 * max(len(rows), 1),
        "artifact_sha256": {
            "run_definition_json": hashlib.sha256(
                run_path.read_bytes()
            ).hexdigest(),
            "process_rows_jsonl": hashlib.sha256(
                rows_path.read_bytes()
            ).hexdigest(),
        },
    }
    manifest_path = root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
    entry = {
        "manifest_path": str(manifest_path),
        "manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "append_log_aliases": [],
    }
    return {
        "root": root,
        "canonical": canonical,
        "entry": entry,
        "run_path": run_path,
        "rows_path": rows_path,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "definition": run_definition,
    }


def test_unset_registry_registers_only_the_shipped_campaign(monkeypatch, tmp_path):
    monkeypatch.delenv(tea_ranking.REGISTRY_ENV, raising=False)
    data = _data_campaign_consume(tea.lookup_admitted_process_records(
        source="campaign",
        campaign_fingerprint=_OTHER,
    ))
    assert data["success"] is False
    assert data["error_code"] == "campaign_not_registered"
    assert data["n_registered"] == 1
    assert data["supplied"] == _OTHER
    shipped = _data_campaign_consume(tea.lookup_admitted_process_records(
        source="campaign", campaign_fingerprint=_CANONICAL, target_polymer="LDPE",
    ))
    assert (shipped["success"], shipped["campaign_fingerprint"]) == (True, _CANONICAL)
    assert shipped["n_rows_consumed"] >= 1


def test_missing_fingerprint_is_first(monkeypatch, tmp_path):
    registry = _write_registry(tmp_path, {_CANONICAL: _sealed_entry()})
    data = _lookup(
        monkeypatch, registry, source="campaign", target_polymer="LDPE",
    )
    assert data["success"] is False
    assert data["error_code"] == "missing_campaign_fingerprint"
    assert "n_registered" not in data


def test_append_log_alias_is_mismatch_not_unregistered(monkeypatch, tmp_path):
    registry = _write_registry(tmp_path, {_CANONICAL: _sealed_entry()})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=_APPEND_LOG,
    )
    assert data["success"] is False
    assert data["error_code"] == "campaign_fingerprint_mismatch"
    assert data["supplied"] == _APPEND_LOG
    assert data["canonical"] == _CANONICAL
    assert data["note"] == "append-log"


def test_unknown_digest_is_unregistered_when_another_is_registered(
    monkeypatch, tmp_path,
):
    registry = _write_registry(tmp_path, {_CANONICAL: _sealed_entry()})
    data = _lookup(
        monkeypatch, registry, source="campaign", campaign_fingerprint=_OTHER,
    )
    assert data["error_code"] == "campaign_not_registered"
    assert data["n_registered"] == 1
    assert data["supplied"] == _OTHER


def test_legal_sealed_bind_does_not_ingest_cache(monkeypatch, tmp_path):
    registry = _write_registry(tmp_path, {_CANONICAL: _sealed_entry()})
    before = len(tea._records())
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=_CANONICAL,
    )
    assert data["success"] is True
    assert data["source"] == "campaign"
    assert data["campaign_fingerprint"] == _CANONICAL
    assert data["append_log_fingerprint"] == _APPEND_LOG
    assert data["campaign_basis_projection"] == "campaign_basis.v1"
    assert data["campaign_basis"]["complete"] is True
    assert data["campaign_basis"]["n_pairs"] == 462
    assert data["n_rows_consumed"] == 462
    assert data["ingested_into_admitted_cache"] is False
    assert "records" not in data
    assert len(data["comparison_rows"]) == 462
    assert "engine_envelope" not in data["comparison_rows"][0]
    roles = data["campaign_basis"]["field_role"]
    assert roles["target_mass_percent"]["value"] == pytest.approx(55)
    assert roles["burn_leftover_plastic"]["value"] is False
    assert len(tea._records()) == before == 24
    assert "matching_row_count" not in data


def test_polymer_filter_dumps_matching_rows(monkeypatch, tmp_path):
    registry = _write_registry(tmp_path, {_CANONICAL: _sealed_entry()})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=_CANONICAL,
        target_polymer="LDPE",
    )
    assert data["success"] is True
    assert data["matching_row_count"] == 60
    assert len(data["comparison_rows"]) == 60
    assert {row["polymer"] for row in data["comparison_rows"]} == {"LDPE"}
    assert "records" not in data
    assert len(tea._records()) == 24


def test_sixty_fifteen_c2_is_held_mismatch_not_a_ranking(monkeypatch, tmp_path):
    registry = _write_registry(tmp_path, {_CANONICAL: _sealed_entry()})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=_CANONICAL,
        process_config={
            "target_mass_percent": 60.0,
            "processing_capacity_mt_per_yr": 15_000.0,
        },
        energy_cases=["C2"],
    )
    assert data["success"] is False
    assert data["error_code"] == "campaign_basis_mismatch"
    fields = [row["field"] for row in data["mismatches"]]
    assert fields == [
        "target_mass_percent",
        "processing_capacity_mt_per_yr",
        "energy_case",
    ]
    assert data["n_held_mismatches"] == 3
    quote = data["live_rerun_quote"]
    assert quote["n_pairs"] == 462
    assert quote["estimated_wall_seconds"] == pytest.approx(6991.363639038995)


def test_worker_names_bind_on_consume(monkeypatch, tmp_path):
    registry = _write_registry(tmp_path, {_CANONICAL: _sealed_entry()})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=_CANONICAL,
        process_config={
            "target_plastic_percent": 60.0,
            "processing_capacity": 15_000.0,
            "energy_case": "C2",
        },
    )
    assert data["error_code"] == "campaign_basis_mismatch"
    fields = [row["field"] for row in data["mismatches"]]
    assert fields == [
        "target_mass_percent",
        "processing_capacity_mt_per_yr",
        "energy_case",
    ]


def test_burn_true_is_switch_mismatch_on_lookup(monkeypatch, tmp_path):
    registry = _write_registry(tmp_path, {_CANONICAL: _sealed_entry()})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=_CANONICAL,
        process_config={"burn_leftover_plastic": True},
    )
    assert data["error_code"] == "campaign_basis_mismatch"
    assert data["mismatches"][0]["field"] == "burn_leftover_plastic"
    assert data["mismatches"][0]["campaign_value"] is False
    assert data["mismatches"][0]["requested_value"] is True


def test_flipped_jsonl_byte_is_artifact_integrity_mismatch(monkeypatch, tmp_path):
    mini = _mini_campaign(tmp_path)
    payload = mini["rows_path"].read_bytes()
    mini["rows_path"].write_bytes(payload[:-1] + bytes([payload[-1] ^ 0x01]))
    registry = _write_registry(tmp_path, {mini["canonical"]: mini["entry"]})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
    )
    assert data["error_code"] == "campaign_artifact_integrity_mismatch"
    assert data["artifact"] == "process_rows.jsonl"


def test_run_definition_field_change_is_artifact_integrity_mismatch(
    monkeypatch, tmp_path,
):
    mini = _mini_campaign(tmp_path)
    definition = json.loads(mini["run_path"].read_text(encoding="utf-8"))
    definition["runtime_engine_versions"]["python"] = "0.0.0"
    mini["run_path"].write_text(json.dumps(definition), encoding="utf-8")
    registry = _write_registry(tmp_path, {mini["canonical"]: mini["entry"]})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
    )
    assert data["error_code"] == "campaign_artifact_integrity_mismatch"
    assert data["artifact"] == "run_definition.json"


def test_lockstep_artifact_and_manifest_without_registry_is_manifest_mismatch(
    monkeypatch, tmp_path,
):
    mini = _mini_campaign(tmp_path)
    payload = mini["rows_path"].read_bytes()
    mini["rows_path"].write_bytes(payload + b"\n")
    manifest = json.loads(mini["manifest_path"].read_text(encoding="utf-8"))
    manifest["artifact_sha256"]["process_rows_jsonl"] = hashlib.sha256(
        mini["rows_path"].read_bytes()
    ).hexdigest()
    mini["manifest_path"].write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf-8",
    )
    registry = _write_registry(tmp_path, {mini["canonical"]: mini["entry"]})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
    )
    assert data["error_code"] == "campaign_manifest_integrity_mismatch"


def test_stale_canonical_after_python_change_is_fingerprint_mismatch(
    monkeypatch, tmp_path,
):
    mini = _mini_campaign(tmp_path)
    stale = mini["canonical"]
    definition = json.loads(mini["run_path"].read_text(encoding="utf-8"))
    definition["runtime_engine_versions"]["python"] = "3.11.0"
    mini["run_path"].write_text(json.dumps(definition), encoding="utf-8")
    new_digest = tea_ranking.canonical_json_digest(definition)
    assert new_digest != stale
    manifest = json.loads(mini["manifest_path"].read_text(encoding="utf-8"))
    manifest["artifact_sha256"]["run_definition_json"] = hashlib.sha256(
        mini["run_path"].read_bytes()
    ).hexdigest()
    manifest["campaign_fingerprint"] = new_digest
    mini["manifest_path"].write_text(
        json.dumps(manifest, sort_keys=True), encoding="utf-8",
    )
    entry = dict(mini["entry"])
    entry["manifest_sha256"] = hashlib.sha256(
        mini["manifest_path"].read_bytes()
    ).hexdigest()
    registry = _write_registry(tmp_path, {stale: entry})
    data = _lookup(
        monkeypatch, registry, source="campaign", campaign_fingerprint=stale,
    )
    assert data["error_code"] == "campaign_fingerprint_mismatch"
    assert data["supplied"] == stale
    assert data["computed"] == new_digest
    assert data["manifest"] == new_digest


def test_duplicate_registry_key_is_ambiguous(monkeypatch, tmp_path):
    digest = "aa" * 32
    path = tmp_path / "dup.json"
    path.write_text(
        "{"
        f'"{digest}": {{"manifest_path": "/x", "manifest_sha256": "{"0" * 64}"}}, '
        f'"{digest}": {{"manifest_path": "/y", "manifest_sha256": "{"1" * 64}"}}'
        "}",
        encoding="utf-8",
    )
    data = _lookup(
        monkeypatch, path, source="campaign", campaign_fingerprint=digest,
    )
    assert data["error_code"] == "ambiguous_campaign_registry"


def test_alias_claimed_by_two_canonicals_is_ambiguous(monkeypatch, tmp_path):
    alias = "dd" * 32
    entries = {
        "aa" * 32: {
            "manifest_path": "/a",
            "manifest_sha256": "0" * 64,
            "append_log_aliases": [alias],
        },
        "bb" * 32: {
            "manifest_path": "/b",
            "manifest_sha256": "1" * 64,
            "append_log_aliases": [alias],
        },
    }
    registry = _write_registry(tmp_path, entries)
    data = _lookup(
        monkeypatch, registry, source="campaign", campaign_fingerprint="aa" * 32,
    )
    assert data["error_code"] == "ambiguous_campaign_registry"


def test_default_lookup_stays_on_the_admitted_cache(monkeypatch, tmp_path):
    monkeypatch.delenv(tea_ranking.REGISTRY_ENV, raising=False)
    data = _data_campaign_consume(tea.lookup_admitted_process_records(target_polymer="LDPE"))
    assert data["success"] is True
    assert data["engine_mode"] == "cache"
    assert data["record_count"] >= 1
    assert len(tea._records()) == 24


def test_public_solvent_identity_matches_aliases(monkeypatch, tmp_path):
    mini = _mini_campaign(tmp_path)
    registry = _write_registry(tmp_path, {mini["canonical"]: mini["entry"]})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
        solvent="acetylacetone",
    )
    assert data["success"] is True
    assert data["matching_row_count"] == 1
    lowercase_only = (
        "acetylacetone".casefold() == "2,4-Pentanedione".casefold()
    )
    assert lowercase_only is False


def test_results_jsonl_is_not_consumed(monkeypatch, tmp_path):
    mini = _mini_campaign(tmp_path, include_results=True)
    registry = _write_registry(tmp_path, {mini["canonical"]: mini["entry"]})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
    )
    assert data["success"] is True
    assert data["n_rows_consumed"] == 1
    assert len(data["comparison_rows"]) == 1


def test_mixed_row_fingerprint_is_mismatch(monkeypatch, tmp_path):
    definition = _minimal_definition()
    canonical = tea_ranking.canonical_json_digest(definition)
    mini = _mini_campaign(
        tmp_path,
        definition=definition,
        rows=[
            {
                "campaign_fingerprint": canonical,
                "polymer": "LDPE",
                "solvent_public_identity": "Toluene",
                "pair_id": "p1",
            },
            {
                "campaign_fingerprint": "ee" * 32,
                "polymer": "HDPE",
                "solvent_public_identity": "Toluene",
                "pair_id": "p2",
            },
        ],
    )
    registry = _write_registry(tmp_path, {mini["canonical"]: mini["entry"]})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
    )
    assert data["error_code"] == "campaign_fingerprint_mismatch"
    assert data["pair_id"] == "p2"


def test_incomplete_campaign_refuses_unless_named(monkeypatch, tmp_path):
    mini = _mini_campaign(tmp_path, complete=False)
    registry = _write_registry(tmp_path, {mini["canonical"]: mini["entry"]})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
    )
    assert data["error_code"] == "campaign_incomplete"
    allowed = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
        allow_partial_campaign=True,
    )
    assert allowed["success"] is True


def test_derived_temperature_not_produced_is_mismatch(monkeypatch, tmp_path):
    mini = _mini_campaign(tmp_path)
    registry = _write_registry(tmp_path, {mini["canonical"]: mini["entry"]})
    data = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
        dissolution_temperature_c=1.0,
    )
    assert data["error_code"] == "campaign_basis_mismatch"
    assert data["mismatches"][-1]["field"] == "dissolution_temperature_c"
    matching = _lookup(
        monkeypatch,
        registry,
        source="campaign",
        campaign_fingerprint=mini["canonical"],
        dissolution_temperature_c=95.0,
    )
    assert matching["success"] is True


def _plastchem_release(root, *, status="complete", logp=None, name="release", solvents=("dodecane", "toluene")):
    """A five-contaminant release in the campaign's delivery schema: one failed calculation, two solvents, PE and PP."""
    import csv, gzip, hashlib
    rel = root / name
    rel.mkdir()
    header = ["input_inchikey", "name", "smiles", "cas", "plastchem_id", "molecular_weight_g_mol", "tier",
              "campaign_status_at_snapshot", "perceived_inchikey", "failure_mode", "exclusion_reason"]
    people = [("AAAA-A", "Alphaester", "C", "111-11-1", "1"), ("BBBB-B", "Betaamide", "N", "", "2"),
              ("CCCC-C", "Gammaol", "O", "", "3"), ("DDDD-D", "Deltaone", "CC", "", "4")]
    with gzip.open(rel / "contaminants.csv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for key, name, smiles, cas, pid in people:
            writer.writerow([key, name, smiles, cas, pid, "100", "main", "converged", key, "", ""])
        writer.writerow(["EEEE-E", "Epsilonate", "OC", "", "5", "90", "main", "failed", "", "scf_not_converged", ""])
    logp = logp or {"AAAA-A": 0.8, "BBBB-B": -0.3, "CCCC-C": 0.5, "DDDD-D": 0.4}
    # RT: A one phase, C unresolved, D two phases at 5 wt%; high (120 °C): all one phase
    lle = {"AAAA-A": ("single_liquid_phase", True, 100.0, True), "BBBB-B": ("single_liquid_phase", True, 100.0, True),
           "CCCC-C": ("grid_or_tie_line_unresolved", False, None, None), "DDDD-D": ("two_liquid_phases", True, 5.0, False)}
    con = duckdb.connect()
    part = [(key, solvent, polymer, convention, value + (0.1 if convention == "existing" else 0.0), "predicted")
            for key, value in logp.items() for solvent in solvents for polymer in ("pe", "pp")
            for convention in ("normalized", "existing")]
    con.execute("CREATE TABLE p (input_inchikey VARCHAR, product_solvent_key VARCHAR, campaign_polymer VARCHAR, "
                "convention VARCHAR, logP_concentration DOUBLE, status VARCHAR)")
    con.executemany("INSERT INTO p VALUES (?, ?, ?, ?, ?, ?)", part)
    con.execute(f"COPY p TO '{rel / 'partition.parquet'}' (FORMAT parquet)")
    rows = [(key, solvent, "RT", 298.15, *lle[key]) for key in lle for solvent in solvents]
    rows += [(key, solvent, "high", 393.15, "single_liquid_phase", True, 100.0, True)
             for key in lle for solvent in solvents]
    con.execute("CREATE TABLE l (input_inchikey VARCHAR, product_solvent_key VARCHAR, temperature_regime VARCHAR, "
                "temperature_K DOUBLE, status VARCHAR, value_validated BOOLEAN, solute_wt_percent_solubility DOUBLE, "
                "above_15_wt_percent BOOLEAN)")
    con.executemany("INSERT INTO l VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(f"COPY l TO '{rel / 'binary-lle.parquet'}' (FORMAT parquet)")
    (rel / "polymer-product-map.csv").write_text(
        "product_polymer_key,campaign_polymer,shared_model_multiple_materials,conformer_count,"
        "legacy_solubility_available,mapping_note\n"
        "LDPE,pe,True,31,True,shared\nHDPE,pe,True,31,True,shared\nPP,pp,False,25,True,exact\n")
    files = {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for path in rel.iterdir()}
    (rel / "manifest.json").write_text(json.dumps({"status": status, "cohort_sha256": "test", "files": files}))
    return rel


def test_plastchem_promotion_checks_the_release_and_refuses_a_preview(tmp_path):
    rel = _plastchem_release(tmp_path, status="partial_preview_not_a_release")
    with pytest.raises(ValueError, match="not complete"):
        plastchem_release.promote_opencosmo_release(rel, tmp_path / "asset.duckdb")
    info = plastchem_release.promote_opencosmo_release(rel, tmp_path / "asset.duckdb", allow_preview=True)
    assert (info["contaminants"], info["computed"], info["partition"], info["lle"]) == (5, 4, 16, 16)
    (rel / "polymer-product-map.csv").write_text("tampered\n")
    with pytest.raises(ValueError, match="does not match the release manifest"):
        plastchem_release.promote_opencosmo_release(rel, tmp_path / "asset.duckdb", allow_preview=True)


def test_plastchem_screen_serves_one_polymer_one_solvent(tmp_path, monkeypatch):
    asset = tmp_path / "asset.duckdb"
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_ASSET", str(asset))
    missing = _data(contaminants.screen_contaminant_partitioning("LDPE", "dodecane"))
    assert missing["error_code"] == "plastchem_data_unavailable"
    plastchem_release.promote_opencosmo_release(_plastchem_release(tmp_path), asset)
    plastchem_store._LOCAL.__dict__.pop("plastchem", None)
    every = _data(contaminants.screen_contaminant_partitioning("PE", "dodecane"))  # PE means LDPE
    assert every["polymer"] == "LDPE" and every["polymer_model"].startswith("pe oligomer ensemble (31")
    assert every["miscibility_regime"] == "rt" and every["polymer_state"]["status"] != "dissolving"
    verdicts = {row["contaminant"]: row["leaching_verdict"] for row in every["rows"]}
    assert verdicts == {"Alphaester": "leaches", "Betaamide": "stays in polymer",
                        "Gammaol": "undetermined", "Deltaone": "not miscible"}
    assert every["rows"][0]["contaminant"] == "Alphaester" and every["verdict_counts"]["leaches"] == 1
    named = _data(contaminants.screen_contaminant_partitioning(
        "LDPE", "Toluene", ["111-11-1", "betaamide", "CCCC-C", "plastchem 4", "Epsilonate", "nonsense"]))
    assert sorted(row["contaminant"] for row in named["rows"]) == ["Alphaester", "Betaamide", "Deltaone", "Gammaol"]
    assert named["unsupported_contaminants"] == ["nonsense"]
    assert named["not_computed_contaminants"][0]["reason"] == "scf_not_converged"
    as_json = _data(contaminants.screen_contaminant_partitioning("LDPE", "dodecane", '["Alphaester", "1,6-nope"]'))
    assert [row["contaminant"] for row in as_json["rows"]] == ["Alphaester"]
    assert as_json["unsupported_contaminants"] == ["1,6-nope"]  # a comma inside a name is not a separator
    packed = tmp_path / "temperature.parquet"  # logP at 120 °C comes from the temperature extension (2026-10-23)
    plastchem_release.promote_temperature_release(_temperature_cut(tmp_path, asset), packed, served=asset)
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_TEMPERATURE_ASSET", str(packed))
    hot = _data(contaminants.screen_contaminant_partitioning("LDPE", "dodecane", ["Alphaester"], temperature_c=120.0))
    assert hot["miscibility_regime"] == "high" and hot["rows"][0]["leaching_verdict"] == "polymer dissolves"
    assert hot["logp_temperature_c"] == 120.0 and hot["rows"][0]["logp_solvent_over_polymer"] == 1.18
    assert _data(contaminants.screen_contaminant_partitioning("LDPE", "anisole"))["error_code"] == "solvent_not_in_panel"
    assert _data(contaminants.screen_contaminant_partitioning("PET", "dodecane"))["error_code"] == "polymer_not_in_release"


def test_plastchem_screen_states_the_partition_size_and_bounds_extremes(tmp_path, monkeypatch):
    """LDPE into dodecane put every contaminant at logP -0.17 to -0.11, and the answer read "stays in polymer" for all.
    The strict-sign verdict stays (owner, 2026-09-24); the size is shown with it, and past ±6 only the bound."""
    asset = tmp_path / "asset.duckdb"
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_ASSET", str(asset))
    extremes = {"AAAA-A": 19.45, "BBBB-B": -0.15, "CCCC-C": -24.0, "DDDD-D": 0.004}
    plastchem_release.promote_opencosmo_release(_plastchem_release(tmp_path, logp=extremes), asset)
    plastchem_store._LOCAL.__dict__.pop("plastchem", None)
    out = _data(contaminants.screen_contaminant_partitioning("LDPE", "dodecane"))
    rows = {row["contaminant"]: row for row in out["rows"]}
    assert rows["Betaamide"]["leaching_verdict"] == "stays in polymer"
    assert (rows["Betaamide"]["logp_solvent_over_polymer"], rows["Betaamide"]["partition_coefficient_k"]) == (-0.15, 0.71)
    assert (rows["Alphaester"]["logp_solvent_over_polymer"], rows["Alphaester"]["partition_coefficient_k"]) == ("> 6", "> 10^6")
    assert (rows["Gammaol"]["logp_solvent_over_polymer"], rows["Gammaol"]["partition_coefficient_k"]) == ("< -6", "< 10^-6")
    assert rows["Deltaone"]["logp_solvent_over_polymer"] == 0.004  # never rounded to a zero that contradicts its sign
    assert out["rows"][0]["contaminant"] == "Alphaester"  # ranked by the number, not the bound
    assert out["logp_range"] == {"min": "< -6", "median": -0.073, "max": "> 6", "count": 4}
    assert out["logp_range_by_verdict"]["stays in polymer"] == {"min": "< -6", "median": "< -6", "max": -0.15, "count": 2}
    assert out["near_even_count"] == 2
    assert "19.45" not in json.dumps(out) and "24.0" not in json.dumps(out)


def test_plastchem_contaminants_are_found_by_common_abbreviation(tmp_path, monkeypatch):
    """"Does DEHP leach from HDPE" came back with DEHP unsupported: PlastChem names it Bis(2-ethylhexyl) phthalate
    (2026-09-24). Common additive abbreviations map by CAS number to the release's own entry."""
    asset = tmp_path / "asset.duckdb"
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_ASSET", str(asset))
    rel = _plastchem_release(tmp_path)
    import gzip
    text = gzip.decompress((rel / "contaminants.csv.gz").read_bytes()).decode().replace(",111-11-1,", ",117-81-7,")
    (rel / "contaminants.csv.gz").write_bytes(gzip.compress(text.encode()))
    _reseal(rel)
    info = plastchem_release.promote_opencosmo_release(rel, asset)
    assert info["abbreviations"] == "1"  # only DEHP's CAS is in this release
    plastchem_store._LOCAL.__dict__.pop("plastchem", None)
    out = _data(contaminants.screen_contaminant_partitioning("LDPE", "dodecane", ["DEHP", "dehp", "BPA"]))
    assert [row["contaminant"] for row in out["rows"]] == ["Alphaester"]  # DEHP twice is still one contaminant
    assert out["unsupported_contaminants"] == ["BPA"] and "built from C, H, N and O," in out["coverage"]
    assert info["elements"] == "C,H,N,O" and "containing fluorine, chlorine" in out["coverage"]  # read from the asset


def _reseal(rel):
    """Rewrite a test release's manifest after editing one of its files."""
    import hashlib
    manifest = json.loads((rel / "manifest.json").read_text())
    manifest["files"] = {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                         for path in rel.iterdir() if path.name != "manifest.json"}
    (rel / "manifest.json").write_text(json.dumps(manifest))


def _temperature_cut(root, asset, *, skip=(), name="partition_by_temperature.duckdb", final=False, declared=None):
    """A cut of the temperature extension for a test asset, in the delivery schema: each served logP plus 0.02 per 5 °C
    step, and at 25 °C 0.07 off the served value, so an answer at 25 °C read from the cut instead of the served table
    would show. Toluene boils at 110.6 °C, dodecane at 216.3 °C. `skip` leaves contaminants out (a partial cut, or with
    `final` the run's last cut, which names them as outside the run's structure set unless `declared` says otherwise)."""
    served = duckdb.connect(str(asset), read_only=True)
    cells = served.execute("""SELECT p.id, c.inchikey, p.solvent, p.polymer, p.logp FROM partition p
                              JOIN contaminants c USING (id) WHERE c.computed""").fetchall()
    served.close()
    boiling = {"dodecane": 216.3, "toluene": 110.6}
    path = root / name
    con = duckdb.connect(str(path))
    con.execute("CREATE TABLE partition_by_temperature (id INTEGER, solvent VARCHAR, polymer VARCHAR, "
                "temperature_c SMALLINT, logp_x100 SMALLINT, above_boiling_point BOOLEAN)")
    con.executemany("INSERT INTO partition_by_temperature VALUES (?, ?, ?, ?, ?, ?)", [
        (cid, solvent, polymer, t, round(logp * 100) + (7 if t == 25 else 2 * (t - 25) // 5), t > boiling[solvent])
        for cid, key, solvent, polymer, logp in cells if key not in skip for t in range(25, 165, 5)])
    con.execute("CREATE TABLE solvents (solvent VARCHAR, normal_boiling_point_c DOUBLE, molar_volume_cm3_mol DOUBLE)")
    con.executemany("INSERT INTO solvents VALUES (?, ?, ?)", [(s, b, 100.0) for s, b in boiling.items()])
    meta = {"release": "4" if final else "1", "status": "final" if final else "partial",
            "chunks_complete": "2" if final else "1", "chunks_total": "2",
            "contaminants": str(len({cid for cid, key, *_ in cells if key not in skip})),
            "served_db_sha256": hashlib.sha256(asset.read_bytes()).hexdigest()}
    if final or declared is not None:
        meta.update(served_not_in_run=json.dumps(sorted(skip if declared is None else declared)),
                    structure_set="the test set (all but Deltaone)")
    con.execute("CREATE TABLE metadata (key VARCHAR, value VARCHAR)")
    con.executemany("INSERT INTO metadata VALUES (?, ?)", sorted(meta.items()))
    con.close()
    return path


def test_temperature_extension_is_packed_only_whole_and_against_the_release_it_was_cut_from(tmp_path):
    """The temperature extension (25-160 °C, 2026-10-23) arrives as cuts of 141 MB and more; the asset packs one into a
    zstd Parquet keyed by InChIKey, and refuses a cut made against another served release or one missing a cell."""
    asset = tmp_path / "asset.duckdb"
    plastchem_release.promote_opencosmo_release(_plastchem_release(tmp_path), asset)
    cut = _temperature_cut(tmp_path, asset)
    out = tmp_path / "temperature.parquet"
    info = plastchem_release.promote_temperature_release(cut, out, served=asset)
    assert (info["rows"], info["contaminants"], info["status"]) == (4 * 2 * 2 * 28, 4, "partial")
    con = duckdb.connect()
    meta = {k.decode(): v.decode() for k, v in con.execute(
        "SELECT key, value FROM parquet_kv_metadata(?)", [str(out)]).fetchall()}
    assert json.loads(meta["solvent_boiling_points_c"]) == {"dodecane": 216.3, "toluene": 110.6}
    assert meta["release_sha256"] == hashlib.sha256(cut.read_bytes()).hexdigest()
    keys = [key for (key,) in con.execute("SELECT inchikey FROM read_parquet(?)", [str(out)]).fetchall()]
    assert keys == sorted(keys)  # a few contaminants read a few row groups
    other = tmp_path / "other"
    other.mkdir()
    plastchem_release.promote_opencosmo_release(_plastchem_release(other, logp={"AAAA-A": 1.0}), other / "asset.duckdb")
    with pytest.raises(ValueError, match="was cut against served asset"):
        plastchem_release.promote_temperature_release(cut, tmp_path / "x.parquet", served=other / "asset.duckdb")
    edit = duckdb.connect(str(cut))  # one cell moved to another temperature: the row count still matches
    edit.execute("UPDATE partition_by_temperature SET temperature_c = 65 WHERE id = 1 AND solvent = 'toluene' "
                 "AND polymer = 'pp' AND temperature_c = 60")
    edit.close()
    with pytest.raises(ValueError, match="1 contaminants in partition_by_temperature.duckdb lack part of the 112-cell"):
        plastchem_release.promote_temperature_release(cut, tmp_path / "x.parquet", served=asset)
    assert not (tmp_path / "x.parquet").exists() and not (tmp_path / "x.tmp").exists()


def test_plastchem_screen_reads_logp_at_the_requested_temperature_and_25_c_from_the_served_table(tmp_path, monkeypatch):
    """The owner asked for the 25-160 °C logP in the same tools (2026-10-23). 25 °C answers stay byte-identical: they
    never read the extension, whose 25 °C values here are 0.07 off. Another grid temperature reads it; a temperature
    off the 5 °C grid is refused with its neighbours, never interpolated."""
    asset = tmp_path / "asset.duckdb"
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_ASSET", str(asset))
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_TEMPERATURE_ASSET", str(tmp_path / "absent.parquet"))
    plastchem_release.promote_opencosmo_release(_plastchem_release(tmp_path), asset)
    plastchem_store._LOCAL.__dict__.pop("plastchem", None)
    screen, lookup = contaminants.screen_contaminant_partitioning, contaminants.lookup_plastchem_contaminants
    before = (screen("LDPE", "toluene"), screen("PP", None, ["Alphaester", "Gammaol"]), lookup(["Alphaester"], "toluene"))
    assert _data(screen("LDPE", "toluene", temperature_c=60))["error_code"] == "logp_temperature_unavailable"
    packed = tmp_path / "temperature.parquet"
    plastchem_release.promote_temperature_release(_temperature_cut(tmp_path, asset), packed, served=asset)
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_TEMPERATURE_ASSET", str(packed))
    assert (screen("LDPE", "toluene", temperature_c=25.0), screen("PP", None, ["Alphaester", "Gammaol"]),
            lookup(["Alphaester"], "toluene", temperature_c=25.0)) == before
    hot = _data(screen("LDPE", "toluene", temperature_c=60))
    assert {row["contaminant"]: row["logp_solvent_over_polymer"] for row in hot["rows"]} == {
        "Alphaester": 0.94, "Betaamide": -0.16, "Gammaol": 0.64, "Deltaone": 0.54}
    assert (hot["logp_temperature_c"], hot["at_or_above_solvent_boiling_point"],
            hot["not_at_temperature_contaminants"]) == (60.0, False, [])
    assert "neutral species at 60 °C" in hot["method"] and hot["logp_temperature_release"]["status"] == "partial"
    looked = _data(lookup(["Alphaester"], "toluene", temperature_c=60))
    assert looked["rows"][0]["in_solvent"]["logp_solvent_over_polymer"] == {"HDPE/LDPE": 0.94, "PP": 0.94}
    for value, nearest in ((37, [35, 40]), (20, [25]), (170, [160])):
        refused = _data(screen("LDPE", "toluene", temperature_c=value))
        assert refused["error_code"] == "temperature_not_on_logp_grid"
        assert refused["nearest_grid_temperatures_c"] == nearest
    assert _data(lookup(["Alphaester"], "toluene", temperature_c=37.5))["error_code"] == "temperature_not_on_logp_grid"
    assert _data(screen("LDPE", "toluene", temperature_c=math.nan))["error_code"] == "invalid_temperature"
    other = tmp_path / "other"  # packed against another served release: refused, not read with the wrong ids
    other.mkdir()
    plastchem_release.promote_opencosmo_release(_plastchem_release(other, logp={"AAAA-A": 1.0}), other / "asset.duckdb")
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_ASSET", str(other / "asset.duckdb"))
    plastchem_store._LOCAL.__dict__.pop("plastchem", None)
    assert _data(screen("LDPE", "toluene", temperature_c=60))["error_code"] == "logp_temperature_release_mismatch"


def test_a_contaminant_the_temperature_extension_lacks_is_named_and_a_boiling_solvent_is_left_out(tmp_path, monkeypatch):
    """A partial cut covers some contaminants: above 25 °C the others are listed, with no row and no 25 °C value in
    their place. A solvent that boils at or below the temperature is left out unless asked for, as the solubility
    screens do (owner, 2026-10-23): one solvent is refused with its boiling point and the highest grid temperature
    below it; a ranking drops it and lists it; require_atmospheric false gives the values for the liquid under
    pressure, flagged. Toluene boils at 110.6 °C here, dodecane at 216.3 °C."""
    asset = tmp_path / "asset.duckdb"
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_ASSET", str(asset))
    plastchem_release.promote_opencosmo_release(_plastchem_release(tmp_path), asset)
    packed = tmp_path / "temperature.parquet"
    plastchem_release.promote_temperature_release(_temperature_cut(tmp_path, asset, skip={"DDDD-D"}), packed, served=asset)
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_TEMPERATURE_ASSET", str(packed))
    plastchem_store._LOCAL.__dict__.pop("plastchem", None)
    screen, lookup = contaminants.screen_contaminant_partitioning, contaminants.lookup_plastchem_contaminants
    refused = _data(screen("LDPE", "toluene", temperature_c=120))
    assert refused["error_code"] == "solvent_boils_below_temperature"
    assert (refused["solvent_normal_boiling_point_c"], refused["highest_grid_temperature_below_boiling_point_c"]) == (
        110.6, 110)
    assert refused["require_atmospheric"] is None and "require_atmospheric false" in refused["error"]
    assert _data(lookup(["Alphaester"], "toluene", temperature_c=120))["error_code"] == "solvent_boils_below_temperature"
    hot = _data(screen("LDPE", "toluene", temperature_c=120, require_atmospheric=False))
    assert sorted(row["contaminant"] for row in hot["rows"]) == ["Alphaester", "Betaamide", "Gammaol"]
    assert hot["not_at_temperature_contaminants"] == [{"contaminant": "Deltaone", "inchikey": "DDDD-D"}]
    assert hot["not_at_temperature_count"] == 1 and json.loads(screen(
        "LDPE", "toluene", temperature_c=120, require_atmospheric=False))["display"].endswith(
        " leach. 1 more is not in the temperature extension yet.")
    assert hot["at_or_above_solvent_boiling_point"] is True and "toluene boils at 110.6 °C" in hot["boiling_point_note"]
    assert hot["pressure_basis"].startswith("Pressure allowed")
    below = _data(screen("LDPE", "toluene", temperature_c=110))  # the grid point under the boiling point
    assert below["at_or_above_solvent_boiling_point"] is False and below["pressure_basis"].startswith("1 atm")
    ranked = _data(screen("LDPE", None, ["Alphaester", "Deltaone"], temperature_c=120))
    assert ranked["solvents_excluded_for_boiling_point"] == [{"solvent": "toluene", "normal_boiling_point_c": 110.6}]
    assert {row["solvent"] for row in ranked["rows"]} == {"dodecane"} and ranked["solvents_screened"] == 1
    assert "require_atmospheric false includes them" in ranked["boiling_point_note"]
    assert ranked["not_at_temperature_contaminants"] == [{"contaminant": "Deltaone", "inchikey": "DDDD-D"}]
    pressed = _data(screen("LDPE", None, ["Alphaester", "Deltaone"], temperature_c=120, require_atmospheric=False))
    assert {(row["solvent"], row["at_or_above_solvent_boiling_point"]) for row in pressed["rows"]} == {
        ("dodecane", False), ("toluene", True)}
    assert pressed["solvents_excluded_for_boiling_point"] == [] and pressed["solvents_at_or_above_boiling_point"] == {
        "toluene": 110.6}
    looked = _data(lookup(["Alphaester", "Deltaone"], "toluene", temperature_c=120, require_atmospheric=False))
    assert {row["contaminant"]: row["in_solvent"]["logp_solvent_over_polymer"] for row in looked["rows"]} == {
        "Alphaester": {"HDPE/LDPE": 1.18, "PP": 1.18}, "Deltaone": None}
    assert looked["not_at_temperature_contaminants"] == [{"contaminant": "Deltaone", "inchikey": "DDDD-D"}]
    assert (looked["not_at_temperature_count"], ranked["not_at_temperature_count"]) == (1, 1)
    assert _data(screen("LDPE", "dodecane", temperature_c=120))["at_or_above_solvent_boiling_point"] is False
    assert _data(screen("LDPE", "toluene", temperature_c=120, require_atmospheric="no"))["error_code"] == (
        "invalid_require_atmospheric")


def test_contaminants_the_temperature_extension_lacks_are_all_counted_and_the_first_50_named():
    """A full screen of release 2 lacked 3,490 contaminants, about 400 KB of names the agent never saw: all are counted,
    the first 50 named, and a note says how many more."""
    release = (Path("unused.parquet"), {"release": "2", "status": "partial", "contaminants": "5379"})
    missing = [{"contaminant": f"C{i:02d}", "inchikey": f"K{i:02d}"} for i in range(60)]
    fields = contaminants._temperature_fields(release, 60, None, missing, None)
    assert fields["not_at_temperature_count"] == 60 and fields["not_at_temperature_contaminants"] == missing[:50]
    assert fields["not_at_temperature_note"].startswith("60 of the contaminants asked about are not in temperature "
                                                        "release 2 yet")
    few = contaminants._temperature_fields(release, 60, None, missing[:3], None)
    assert few["not_at_temperature_count"] == 3 and "not_at_temperature_note" not in few


def test_a_final_temperature_cut_holds_every_contaminant_the_served_asset_computed(tmp_path, monkeypatch):
    """Every contaminant released has logP at 25-160 °C (owner, 2026-10-24: "every contaminant released should have
    25-160C"). Release 4, the run's final cut, lacked one served contaminant, Acid fuchsine FB (withdrawn in v14), and
    named it; since v14 the packer refuses a final cut that lacks a served contaminant, named or not, or that names one
    as outside the run, while a partial cut may lack some and name only those. The whole final cut packs, and its
    answers above 25 °C lack nothing."""
    asset = tmp_path / "asset.duckdb"
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_ASSET", str(asset))
    plastchem_release.promote_opencosmo_release(_plastchem_release(tmp_path), asset)
    packed = tmp_path / "temperature.parquet"
    for cut, lacks, names in ((_temperature_cut(tmp_path, asset, skip={"DDDD-D"}, final=True, name="named.duckdb"), 1, 1),
                              (_temperature_cut(tmp_path, asset, skip={"DDDD-D"}, final=True, declared=(),
                                                name="silent.duckdb"), 1, 0),
                              (_temperature_cut(tmp_path, asset, final=True, declared={"DDDD-D"}, name="whole.duckdb"), 0, 1)):
        with pytest.raises(ValueError, match=f"is final but lacks {lacks} of the contaminants the served asset computed "
                                             f"and names {names} as outside the run"):
            plastchem_release.promote_temperature_release(cut, packed, served=asset)
    with pytest.raises(ValueError, match=r"held.duckdb \(partial\) names 1 served contaminants as outside the run but "
                                         "lacks 1"):
        plastchem_release.promote_temperature_release(
            _temperature_cut(tmp_path, asset, skip={"DDDD-D"}, declared={"AAAA-A"}, name="held.duckdb"), packed, served=asset)
    assert not packed.exists()
    partial = plastchem_release.promote_temperature_release(
        _temperature_cut(tmp_path, asset, skip={"DDDD-D"}, declared={"DDDD-D"}, name="partial.duckdb"), packed, served=asset)
    final = plastchem_release.promote_temperature_release(_temperature_cut(tmp_path, asset, final=True), packed, served=asset)
    assert [(info["status"], info["contaminants"]) for info in (partial, final)] == [("partial", 3), ("final", 4)]
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_TEMPERATURE_ASSET", str(packed))
    plastchem_store._LOCAL.__dict__.pop("plastchem", None)
    ranked = json.loads(contaminants.screen_contaminant_partitioning("LDPE", None, ["Alphaester", "Deltaone"],
                                                                     temperature_c=60))
    assert ranked["data"]["logp_temperature_release"]["status"] == "final"
    assert ranked["data"]["not_at_temperature_count"] == 0 and "not_at_temperature_reason" not in ranked["data"]
    assert {row["contaminant"] for row in ranked["data"]["rows"]} == {"Alphaester", "Deltaone"}
    assert "25 °C only" not in ranked["display"] and " yet" not in ranked["display"]


def test_answers_call_what_a_final_cut_lacks_computed_at_25_c_only_and_say_why():
    """Release 4 lacked Acid fuchsine FB, outside the v14 structure set the run computed: "not in the temperature
    extension yet" would have promised a value that never comes. What a final cut lacks is called computed at 25 °C
    only, with the set the run computed as the cause; a partial cut's keep "yet". One contaminant reads "is"."""
    final = (Path("unused.parquet"), {"release": "4", "status": "final", "contaminants": "8868",
                                      "structure_set": "the test set (all but Deltaone)"})
    missing = [{"contaminant": f"C{i:02d}", "inchikey": f"K{i:02d}"} for i in range(60)]
    assert contaminants._temperature_fields(final, 60, None, missing[:1], None)["not_at_temperature_reason"] == (
        "computed at 25 °C only: the temperature run computed the test set (all but Deltaone), which does not include it.")
    assert contaminants._temperature_fields(final, 60, None, missing, None)["not_at_temperature_note"] == (
        "60 of the contaminants asked about are computed at 25 °C only (not in temperature release 4, the final one); "
        "the first 50 are named.")
    partial = (Path("unused.parquet"), {"release": "3", "status": "partial", "contaminants": "6675"})
    assert "not_at_temperature_reason" not in contaminants._temperature_fields(partial, 60, None, missing, None)
    assert [contaminants._not_in_extension(release, n) for release, n in ((final, 1), (final, 2), (partial, 1))] == [
        "is computed at 25 °C only.", "are computed at 25 °C only.", "is not in the temperature extension yet."]


def test_ethanol_is_left_out_at_120_c_by_default_and_dmso_is_not():
    """On the shipped assets: ethanol (78.2 °C) leaves a 120 °C ranking for bisphenol A and comes back with
    require_atmospheric false; one-solvent ethanol at 120 °C is refused with 75 °C as the highest grid point below its
    boiling point; DMSO (189 °C) at 120 °C is answered as before."""
    screen = contaminants.screen_contaminant_partitioning
    ranked = _data(screen("LDPE", None, ["bisphenol A"], temperature_c=120))
    left_out = {item["solvent"]: item["normal_boiling_point_c"] for item in ranked["solvents_excluded_for_boiling_point"]}
    assert left_out["ethanol"] == 78.2 and "ethanol" not in {row["solvent"] for row in ranked["rows"]}
    assert ranked["solvents_screened"] + len(left_out) == 32
    pressed = _data(screen("LDPE", None, ["bisphenol A"], temperature_c=120, require_atmospheric=False))
    assert pressed["solvents_screened"] == 32 and "ethanol" in {row["solvent"] for row in pressed["rows"]}
    refused = _data(screen("LDPE", "ethanol", ["bisphenol A"], temperature_c=120))
    assert refused["error_code"] == "solvent_boils_below_temperature"
    assert refused["highest_grid_temperature_below_boiling_point_c"] == 75
    dmso = _data(screen("PET", "dimethyl sulfoxide", ["bisphenol A"], temperature_c=120))
    assert dmso["at_or_above_solvent_boiling_point"] is False and len(dmso["rows"]) == 1


def test_equal_logps_are_ranked_by_release_id_whatever_the_number_of_threads():
    """Above 25 °C logP is stored to 0.01, so one screen of the library holds thousands of equal values."""
    con = plastchem_store._plastchem()
    ids = dict(con.execute("SELECT inchikey, id FROM contaminants").fetchall())
    screen = contaminants.screen_contaminant_partitioning
    answers = []
    try:
        for threads in (1, 4, 4):
            con.execute(f"SET threads={threads}")
            answers.append([screen("LDPE", "toluene", temperature_c=60),
                            screen("PP", "ethanol", ["antioxidants", "BHT", "slip agents"]),
                            screen("PP", None, ["parabens"], temperature_c=60)])
    finally:
        con.execute("RESET threads")
    assert answers[0] == answers[1] == answers[2]
    library, families, _ranking = map(_data, answers[0])
    equal = defaultdict(list)
    for row in library["rows"]:
        if isinstance(row["logp_solvent_over_polymer"], float):  # not a bound, which stands for many values
            equal[row["leaching_verdict"], row["logp_solvent_over_polymer"]].append(ids[row["inchikey"]])
    assert max(map(len, equal.values())) > 20
    assert all(tied == sorted(tied) for tied in equal.values())
    missing = [ids[row["inchikey"]] for row in families["not_computed_contaminants"]]
    assert len(missing) == 3 and missing == sorted(missing)


def test_a_logp_of_exactly_zero_is_ranked_as_a_value():
    rows = _data(contaminants.screen_contaminant_partitioning("LDPE", "ethanol", temperature_c=60))["rows"]
    stay = [row["logp_solvent_over_polymer"] for row in rows if row["leaching_verdict"] == "stays in polymer"]
    values = [value for value in stay if isinstance(value, float)]  # the rest are bounds below -6, at the end
    assert values.count(0.0) > 1 and values[0] == 0.0
    assert values == sorted(values, reverse=True) == stay[:len(values)]

    listed = [{"leaching_verdict": "stays in polymer", "logp_solvent_over_polymer": value} for value in (None, -1.0, 0.0)]
    contaminants._sort_by_verdict(listed)
    assert [row["logp_solvent_over_polymer"] for row in listed] == [0.0, -1.0, None]


def test_the_shipped_temperature_extension_belongs_to_the_served_release():
    """The packed extension names the served asset it was cut against; a new served release needs a new cut packed
    with it (the screens refuse a mismatch). Its 25 °C values agree with the served table to the stored 0.01."""
    meta = {k.decode(): v.decode() for k, v in duckdb.connect().execute(
        "SELECT key, value FROM parquet_kv_metadata(?)",
        [str(plastchem_store._PLASTCHEM_TEMPERATURE_ASSET)]).fetchall()}
    assert meta["served_db_sha256"] == hashlib.sha256(plastchem_store._PLASTCHEM_ASSET.read_bytes()).hexdigest()
    assert json.loads(meta["logp_grid_c"]) == list(contaminants._LOGP_GRID_C)
    con = duckdb.connect()
    con.execute(f"ATTACH '{plastchem_store._PLASTCHEM_ASSET}' AS s (READ_ONLY)")
    worst, cells = con.execute(
        """SELECT max(abs(t.logp_x100 / 100.0 - p.logp)), count(*) FROM read_parquet(?) t
           JOIN s.partition p ON p.id = t.id AND p.polymer = t.polymer AND p.solvent = t.solvent
           WHERE t.temperature_c = 25""", [str(plastchem_store._PLASTCHEM_TEMPERATURE_ASSET)]).fetchone()
    assert cells == int(meta["contaminants"]) * 320 and worst < 0.0051


def test_every_contaminant_the_served_asset_computed_ships_with_logp_at_25_to_160_c():
    """Owner, 2026-10-24: "every contaminant released should have 25-160C". The shipped extension is a final cut that
    holds each contaminant the served asset computed, and no other, at every temperature, solvent and polymer."""
    path = str(plastchem_store._PLASTCHEM_TEMPERATURE_ASSET)
    con = duckdb.connect()
    meta = {k.decode(): v.decode() for k, v in con.execute(
        "SELECT key, value FROM parquet_kv_metadata(?)", [path]).fetchall()}
    assert meta["status"] == "final" and json.loads(meta["served_not_in_run"]) == []
    con.execute(f"ATTACH '{plastchem_store._PLASTCHEM_ASSET}' AS s (READ_ONLY)")
    computed = {i for (i,) in con.execute("SELECT id FROM s.contaminants WHERE computed").fetchall()}
    shipped = {i for (i,) in con.execute("SELECT DISTINCT id FROM read_parquet(?)", [path]).fetchall()}
    rows = con.execute("SELECT count(*) FROM read_parquet(?)", [path]).fetchone()[0]
    assert shipped == computed and int(meta["contaminants"]) == len(computed)
    assert rows == len(computed) * len(contaminants._LOGP_GRID_C) * 32 * 10


def test_plastchem_extension_release_adds_solvents_for_the_same_contaminants(tmp_path, monkeypatch):
    """The 39 common solvents arrive as a second release (A-10). The asset serves the union, and refuses an extension
    that repeats a served solvent or describes other contaminants or polymers."""
    asset = tmp_path / "asset.duckdb"
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_ASSET", str(asset))
    base = _plastchem_release(tmp_path)
    ext = _plastchem_release(tmp_path, name="ext39", solvents=("anisole",))
    info = plastchem_release.promote_opencosmo_release(base, asset, extensions=[ext])
    assert (info["solvents"], info["partition"], info["computed"]) == (3, 24, 4)
    assert [(r["release"], r["solvents"]) for r in json.loads(info["releases"])] == [("release", 2), ("ext39", 1)]
    plastchem_store._LOCAL.__dict__.pop("plastchem", None)
    added = _data(contaminants.screen_contaminant_partitioning("LDPE", "anisole"))
    assert added["solvent"] == "anisole" and added["evaluated"] == 4
    missing = _data(contaminants.screen_contaminant_partitioning("LDPE", "benzene"))
    assert missing["error_code"] == "solvent_not_in_panel" and "3-solvent panel" in missing["error"]
    clash = _plastchem_release(tmp_path, name="clash", solvents=("toluene", "benzene"))
    with pytest.raises(ValueError, match="clash repeats solvents release already serves: toluene"):
        plastchem_release.promote_opencosmo_release(base, tmp_path / "clash.duckdb", extensions=[clash])
    other = _plastchem_release(tmp_path, name="other", solvents=("benzene",))
    (other / "polymer-product-map.csv").write_text(
        "product_polymer_key,campaign_polymer,shared_model_multiple_materials,conformer_count,"
        "legacy_solubility_available,mapping_note\nPP,pp,False,25,True,exact\n")
    _reseal(other)
    with pytest.raises(ValueError, match="other/polymer-product-map.csv differs from the base release"):
        plastchem_release.promote_opencosmo_release(base, tmp_path / "other.duckdb", extensions=[other])
    preview = _plastchem_release(tmp_path, name="preview", solvents=("benzene",), status="partial_preview_not_a_release")
    with pytest.raises(ValueError, match="not complete"):
        plastchem_release.promote_opencosmo_release(base, tmp_path / "preview.duckdb", extensions=[preview])


def test_pfas_acronyms_reach_the_workbook_screens():
    """"Which wash solvents remove PFOA from LDPE" came back unsupported: the workbook names its 26 PFAS in full
    (2026-09-24). Standard acronyms now resolve to the workbook's own entries."""
    lookup = contaminant_workbook._contaminant_lookup()
    assert all(contaminants._key(acronym) in lookup for acronym in contaminant_workbook._PFAS_ACRONYMS)
    assert lookup[contaminants._key("PFOA")].name == "Perfluorooctanoic Acid"
    assert lookup[contaminants._key("F-53B")].family == "PFAS"
    data = _data(contaminant_workbook.screen_contaminant_leaching("LDPE", ["PFOA", "PFOS"]))
    assert data["supported_contaminants"] == ["Perfluorooctanoic Acid", "Perfluorooctanesulfonic acid"]


def test_a_workbook_refusal_points_to_the_plastchem_screen():
    """"For HDPE containing bisphenol A, compare removal by washing with removal by dissolution" stopped at the
    workbook's refusal, though the PlastChem screen computes BPA (2026-09-24). The refusal now names what it covers."""
    data = _data(contaminant_workbook.compare_contaminant_removal_modes("HDPE", ["bisphenol A", "unobtainium"]))
    assert data["error_code"] == "unsupported_contaminants"
    assert data["plastchem_partitioning_covers"] == ["bisphenol A"]
    assert "screen_contaminant_partitioning covers bisphenol A" in data["error"]


def _plastchem_family_rows(family: str) -> dict[str, str]:
    """name -> inchikey of a family's computed members in the served release."""
    con = contaminants._plastchem()
    members = plastchem_store._plastchem_family(family)["members"]
    return dict(con.execute("SELECT name, inchikey FROM contaminants WHERE computed AND inchikey IN (SELECT unnest(?))",
                            [members]).fetchall())


def _family_counts(name):
    """(computed members, members not computed, entries outside the release) of one PlastChem family: what a family
    screen must report, from the family table and the asset rather than numbers that move with each release."""
    family = next(f for f in contaminants._family_table() if f["name"] == name)
    computed = {key for (key,) in contaminants._plastchem().execute(
        "SELECT inchikey FROM contaminants WHERE computed AND inchikey IN (SELECT unnest(?))", [family["members"]]).fetchall()}
    return len(computed), len(set(family["members"]) - computed), len(family["outside_release"])


def test_a_family_name_screens_every_computed_member():
    """Nobody knows the names of 5,830 contaminants (owner, 2026-09-24): "bisphenols" was unsupported, so a user had
    to name each one. A family name now screens every member the release computed, and says what it lacks."""
    out = _data(contaminants.screen_contaminant_partitioning("PC", "ethanol", ["bisphenols"]))
    screened, not_computed, outside = _family_counts("Bisphenols")
    assert out["unsupported_contaminants"] == [] and out["evaluated"] == screened > 24  # 24 before the halogen tier
    assert {row["family"] for row in out["rows"]} == {"Bisphenols"}
    # tetrabromo- and tetrachlorobisphenol A were outside the CHNO release; the halogen tier (A-11) computed them.
    # Bisphenol AF converged in ORCA but its LLE was unfinished at the A-11 frozen snapshot (a pending member until
    # promotion-v3); the coverage campaign's harvest finished it (A-13, promotion-v4), so it is screened now.
    assert {"Bisphenol A", "Tetrabromobisphenol A", "Tetrachlorobisphenol A", "Bisphenol AF"} <= {
        row["contaminant"] for row in out["rows"]}
    assert not [item for item in out["not_computed_contaminants"] if item["contaminant"] == "Bisphenol AF"]
    (family,) = out["family_coverage"]
    assert (family["family"], family["screened"], family["not_computed"], family["outside_release"]) == (
        "Bisphenols", screened, not_computed, outside)
    # bisphenol S, a thiobis-cresol and the dibromo sulfonyl bisphenol were "contains sulfur" until the coverage
    # campaign held sulfur (promotion-v4). The campaign computed the first two by promotion-v8, and they are screened;
    # what is still outside is "not computed yet", on its work list (a count that falls as the campaign computes it);
    # bromine is no reason either
    assert {"4,4'-Sulfonyldiphenol", "4,4'-Thiobis(6-tert-butyl-m-cresol)"} <= {row["contaminant"] for row in out["rows"]}
    assert set(family["outside_release_by_reason"]) <= {"not computed yet"}
    assert sum(family["outside_release_by_reason"].values()) == outside
    assert not any("fluorine" in example or "bromine" in example for example in family["outside_release_examples"])
    # the ways a question names a family are one family; a compound is still a compound
    same = [_data(contaminants.screen_contaminant_partitioning("PC", "ethanol", [name]))["evaluated"]
            for name in ("Phthalates", "the phthalate family", "ortho-phthalates", "all phthalates")]
    assert same == [_family_counts("Phthalates")[0]] * 4
    one = _data(contaminants.screen_contaminant_partitioning("PC", "ethanol", ["benzophenone"]))
    assert [row["contaminant"] for row in one["rows"]] == ["Benzophenone"] and "family_coverage" not in one
    # a family and a member named with it are screened once
    both = _data(contaminants.screen_contaminant_partitioning("PP", "ethanol", ["antioxidants", "BHT", "slip agents"]))
    assert both["evaluated"] == _family_counts("Antioxidants")[0] + _family_counts("Slip agents")[0]
    assert [f["family"] for f in both["family_coverage"]] == ["Antioxidants", "Slip agents"]
    assert "family (phthalates, terephthalates, bisphenols" in both["coverage"]


def test_family_members_are_what_their_plain_names_say():
    """PlastChem's "phenolic antioxidants" group is mostly bisphenols and lacks BHT, its benzotriazole group mixes UV
    absorbers with corrosion inhibitors, and its "Antioxidant" label also tags methanol. The plain names are held to
    what they say (2026-09-24)."""
    antioxidants = _plastchem_family_rows("antioxidants")
    for name in ("Butylated Hydroxytoluene", "2,4-Di-tert-butylphenol", "Alpha-Tocopherol", "Propyl gallate",
                 "N-(1,3-Dimethylbutyl)-N'-phenyl-p-phenylenediamine", "2,2,4-Trimethyl-1,2-dihydroquinoline"):
        assert name in antioxidants, name
    for name in ("Bisphenol A", "Methanol", "Acetic Acid", "2,2-Bis(2-hydroxyphenyl)propane", "UV-328",
                 "3H-Dibenz[f,ij]isoquinoline-2,7-dione, 3-methyl-6-[(4-methylphenyl)amino]-"):
        assert name not in antioxidants, name
    uv = _plastchem_family_rows("UV stabilizers")
    for name in ("UV-328", "Drometrizole", "Octabenzone", "Bis(2,2,6,6-tetramethyl-4-piperidyl) sebacate", "Octocrylene"):
        assert name in uv, name
    for name in ("1H-Benzotriazole", "5-Methyl-1H-benzotriazole", "Benzophenone"):
        assert name not in uv, name
    slip = set(_plastchem_family_rows("slip agents"))
    assert {"Erucamide", "Oleamide"} <= slip and not {"Formamide", "Acetamide"} & slip
    benzophenones = set(_plastchem_family_rows("benzophenones"))
    assert "Michler's ketone" in benzophenones and not {"1,4-Benzoquinone", "Acetophenone"} & benzophenones
    con = contaminants._plastchem()
    first_line = contaminants.screen_contaminant_partitioning.__doc__.splitlines()[0]
    for family in contaminants._family_table():
        assert family["term"] in first_line, family["name"]  # the agent sees every family in the tool description
        for alias in (family["name"], family["term"], *family["aliases"]):
            assert not con.execute("SELECT 1 FROM aliases WHERE alias = ?", [contaminants._key(alias)]).fetchone()
        for example in family["examples"]:  # what the family picker shows resolves as typed
            hits = _data(contaminants.screen_contaminant_partitioning("LDPE", "ethanol", [example]))["rows"]
            assert len(hits) == 1 and hits[0]["inchikey"] in family["members"], (family["name"], example)


def test_a_workbook_refusal_points_to_a_plastchem_family():
    data = _data(contaminant_workbook.compare_contaminant_removal_modes("HDPE", ["bisphenols"]))
    assert data["error_code"] == "unsupported_contaminants"
    assert data["plastchem_partitioning_covers"] == ["bisphenols"]


def test_contaminant_families_for_pickers():
    """The web app's family picker lists what each family screens: the PlastChem families with their computed
    members, then PFAS, which only the workbook screens serve."""
    families = contaminants.contaminant_families()
    names = ["Phthalates", "Terephthalates", "Bisphenols", "Alkylphenols", "Antioxidants", "UV stabilizers",
             "Benzophenones", "Aromatic amines", "Slip agents", "Salicylates", "Parabens",
             "Organophosphates", "Siloxanes and silanes",  # the coverage campaign's families (A-13, promotion-v4)
             "Azo dyes",  # A-13 charter item 8c, promotion-v5
             "Benzothiazoles"]  # A-13 charter item 8c, promotion-v6
    assert [(f["name"], f["count"], f["source"]) for f in families] == [
        *[(name, _family_counts(name)[0], "plastchem") for name in names], ("PFAS", 26, "workbook")]
    assert all(f["count"] == len(f["members"]) > 0 for f in families)
    phthalates = families[0]
    assert "Bis(2-ethylhexyl) phthalate" in phthalates["members"] and phthalates["examples"] == ["DEHP", "DBP", "BBP"]


def test_the_azo_dye_family_holds_azo_compounds_not_their_benzidine_precursors():
    """PlastChem's azodyes group also holds 3,3'-dimethoxy- and 3,3'-dimethylbenzidine, the dyes' precursors, which
    carry no azo linkage. The Azo dyes family (A-13 charter item 8c, promotion-v5) takes the group's azo compounds
    only, and its basis says so in words ("with a azo core" before azo had its own phrase)."""
    table = {f["name"]: f for f in contaminants._family_table()}
    assert table["Azo dyes"]["basis"] == "PlastChem group azodyes; with an azo linkage (C-N=N-C)"
    assert table["Benzophenones"]["basis"].endswith("with a benzophenone core")  # other structures read as before
    names = {name for (name,) in contaminants._plastchem().execute(
        "SELECT name FROM contaminants WHERE inchikey IN (SELECT unnest(?))", [table["Azo dyes"]["members"]]).fetchall()}
    assert {"Sudan I", "Para Red", "Azobenzene"} <= names
    assert not {"3,3'-Dimethoxybenzidine", "3,3'-Dimethylbenzidine"} & names
    out = _data(contaminants.screen_contaminant_partitioning("PP", "ethanol", ["azo dyes"]))
    assert out["evaluated"] == _family_counts("Azo dyes")[0] >= 27 and out["unsupported_contaminants"] == []


def test_the_benzothiazole_family_holds_the_ring_not_its_benzisothiazole_isomer():
    """PlastChem's benzothiazole group also holds 1,2-benzisothiazole, whose ring joins N and S directly. The
    Benzothiazoles family (A-13 charter item 8c, promotion-v6) takes the group's compounds with the benzothiazole ring
    itself, the 2(3H)-thione tautomers included (2-mercaptobenzothiazole)."""
    table = {f["name"]: f for f in contaminants._family_table()}
    assert table["Benzothiazoles"]["basis"] == "PlastChem group benzothiazole; with a benzothiazole core"
    names = {name for (name,) in contaminants._plastchem().execute(
        "SELECT name FROM contaminants WHERE inchikey IN (SELECT unnest(?))", [table["Benzothiazoles"]["members"]]).fetchall()}
    assert {"Benzothiazole", "2-Mercaptobenzothiazole", "2(3H)-Benzothiazolethione, 3-methyl-"} <= names
    assert "1,2-Benzisothiazole" not in names
    out = _data(contaminants.screen_contaminant_partitioning("PP", "ethanol", ["benzothiazoles"]))
    assert out["evaluated"] == _family_counts("Benzothiazoles")[0] >= 9 and out["unsupported_contaminants"] == []


def test_family_builder_refuses_ambiguous_names_and_says_why_members_are_missing(tmp_path, monkeypatch):
    """The family builder reads the PlastChem workbook's layout: section headers, then column names, then entries."""
    openpyxl = pytest.importorskip("openpyxl")
    asset = tmp_path / "asset.duckdb"
    plastchem_release.promote_opencosmo_release(_plastchem_release(tmp_path), asset)
    columns = ["plastchem_ID", "cas", "pubchem_name", "isomeric_smiles", "canonical_smiles", "inchikey",
               "molecular_weight", "inorganic_compounds", "organometallics", "UVCBs", "polymers", "mixtures", "esters"]
    entries = [  # the release computes AAAA-A and DDDD-D; the rest are PlastChem entries it lacks
        (1, "111-11-1", "Alphaester", "CCOC(C)=O", None, "AAAA-A", 88, None, None, None, None, None, 1),
        (4, "", "Deltaone", "CC(C)=O", None, "DDDD-D", 58, None, None, None, None, None, 1),
        (9, "", "Thioester", "CCSC(C)=O", None, "SSSS-S", 104, None, None, None, None, None, 1),
        (10, "", "Ester blend", None, None, None, None, None, None, 1, None, None, 1),
        (11, "", "Not an ester", "CCO", None, "ZZZZ-Z", 46, None, None, None, None, None, None),
    ]
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Full database"
    sheet.append(["Identifiers"] + [None] * (len(columns) - 1))
    sheet.append(columns)
    for entry in entries:
        sheet.append(list(entry))
    workbook = tmp_path / "plastchem.xlsx"
    book.save(workbook)
    spec = {"name": "Esters", "term": "esters", "group": "esters", "aliases": ("ester",), "description": "esters",
            "examples": ("Alphaester",)}
    out = tmp_path / "families.json"
    assert plastchem_release.build_families(workbook, out, asset=asset, specs=[spec]) == {"Esters": 2}
    (family,) = json.loads(out.read_text())["families"]
    assert [(item["name"], item["reason"]) for item in family["outside_release"]] == [
        ("Ester blend", "a mixture or polymer, not one structure"), ("Thioester", "contains sulfur")]
    with pytest.raises(ValueError, match="names a contaminant"):
        plastchem_release.build_families(workbook, out, asset=asset, specs=[{**spec, "aliases": ("alphaester",)}])
    with pytest.raises(ValueError, match="does not resolve to a family member"):
        plastchem_release.build_families(workbook, out, asset=asset, specs=[{**spec, "examples": ("Betaamide",)}])


def test_family_builder_takes_a_matching_structure_outside_the_plastchem_group(tmp_path):
    """PlastChem's orthophthalates group leaves out ortho-phthalate diesters such as bis(2-ethylbutyl) phthalate, so the
    phthalate family missed 48 computed ones (2026-10-07). A family now also takes, outside its group, an entry whose
    structure matches: Deltaone, a phthalate diester outside the group, joins; a tetrachlorophthalate and a trimellitate
    stay out; a matching entry the release lacks is listed with its reason."""
    openpyxl = pytest.importorskip("openpyxl")
    asset = tmp_path / "asset.duckdb"
    plastchem_release.promote_opencosmo_release(_plastchem_release(tmp_path), asset)
    columns = ["plastchem_ID", "cas", "pubchem_name", "isomeric_smiles", "canonical_smiles", "inchikey",
               "molecular_weight", "inorganic_compounds", "organometallics", "UVCBs", "polymers", "mixtures",
               "orthophthalates"]
    entries = [  # the release computes AAAA-A and DDDD-D
        (1, "", "Alphaester", "CCCCOC(=O)c1ccccc1C(=O)O", None, "AAAA-A", 222, None, None, None, None, None, 1),
        (4, "", "Deltaone", "CCC(CC)COC(=O)c1ccccc1C(=O)OCC(CC)CC", None, "DDDD-D", 334, None, None, None, None, None,
         None),
        (6, "", "Heptyl undecyl phthalate", "CCCCCCCCCCCOC(=O)c1ccccc1C(=O)OCCCCCCC", None, "PPPP-P", 418, None, None,
         None, None, None, None),
        (7, "", "Dipropyl tetrachlorophthalate", "CCCOC(=O)c1c(Cl)c(Cl)c(Cl)c(Cl)c1C(=O)OCCC", None, "TTTT-T", 388,
         None, None, None, None, None, None),
        (8, "", "Trimellitate diester", "CCCCC(CC)COC(=O)c1ccc(C(=O)O)cc1C(=O)OCC(CC)CCCC", None, "MMMM-M", 434, None,
         None, None, None, None, None),
    ]
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Full database"
    sheet.append(["Identifiers"] + [None] * (len(columns) - 1))
    sheet.append(columns)
    for entry in entries:
        sheet.append(list(entry))
    workbook = tmp_path / "plastchem.xlsx"
    book.save(workbook)
    spec = {"name": "Phthalates", "term": "phthalates", "group": "orthophthalates",
            "or_any": ("ortho_phthalate_diester",), "aliases": ("phthalate",), "description": "phthalates",
            "examples": ("Deltaone",)}
    out = tmp_path / "families.json"
    assert plastchem_release.build_families(workbook, out, asset=asset, specs=[spec]) == {"Phthalates": 2}
    (family,) = json.loads(out.read_text())["families"]
    assert [(item["name"], item["reason"]) for item in family["outside_release"]] == [
        ("Heptyl undecyl phthalate", "not computed yet")]  # in the coverage campaign's work list (A-13)
    assert family["basis"] == "PlastChem group orthophthalates, or outside it the structure ortho phthalate diester"


def _reseal(rel, rows=None, files=None):
    """Rewrite a test release's contaminant rows ({inchikey: {column: value}}) and extra files, then its manifest."""
    import csv, gzip, hashlib
    with gzip.open(rel / "contaminants.csv.gz", "rt", newline="") as handle:
        reader = csv.DictReader(handle)
        header, cohort = reader.fieldnames, list(reader)
    for row in cohort:
        row.update((rows or {}).get(row["input_inchikey"], {}))
    with gzip.open(rel / "contaminants.csv.gz", "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=header)
        writer.writeheader()
        writer.writerows(cohort)
    for name, text in (files or {}).items():
        (rel / name).write_text(text)
    manifest = json.loads((rel / "manifest.json").read_text())
    manifest["files"] = {path.name: {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                         for path in rel.iterdir() if path.name != "manifest.json"}
    (rel / "manifest.json").write_text(json.dumps(manifest))
    return rel


_PARENT_ALIASES = "plastchem_id,alias,kind,form,input_inchikey,offered,note\n"


def test_a_joined_cas_field_answers_to_each_number_and_tbbpa_finds_it(tmp_path, monkeypatch):
    """PlastChem joins several CAS numbers with ";" on 40 rows of the release (Tetrabromobisphenol A is
    "25639-54-7;79-94-7"), and only the joined string was an alias: 79-94-7 and 66 other single numbers found nothing
    (2026-10-08). Each number answers now, and an abbreviation maps by each number ("TBBPA", 79-94-7). An abbreviation
    whose number two contaminants hold is refused rather than given to either."""
    import gzip
    asset = tmp_path / "asset.duckdb"
    monkeypatch.setenv("DISSOLVE_PLASTCHEM_ASSET", str(asset))
    rel = _plastchem_release(tmp_path)
    text = gzip.decompress((rel / "contaminants.csv.gz").read_bytes()).decode()
    (rel / "contaminants.csv.gz").write_bytes(gzip.compress(text.replace(",111-11-1,", ",25639-54-7;79-94-7,").encode()))
    _reseal(rel)
    info = plastchem_release.promote_opencosmo_release(rel, asset)
    assert info["abbreviations"] == "1"  # TBBPA: the other abbreviations' numbers are not in this release
    plastchem_store._LOCAL.__dict__.pop("plastchem", None)
    out = _data(contaminants.lookup_plastchem_contaminants(["79-94-7", "25639-54-7", "25639-54-7;79-94-7", "TBBPA"]))
    assert [row["contaminant"] for row in out["rows"]] == ["Alphaester"] and out["unsupported_contaminants"] == []
    shared = tmp_path / "shared"
    shared.mkdir()
    rel = _plastchem_release(shared)
    text = gzip.decompress((rel / "contaminants.csv.gz").read_bytes()).decode()
    text = text.replace(",111-11-1,", ",25639-54-7;79-94-7,").replace(",Betaamide,N,,", ",Betaamide,N,79-94-7,")
    (rel / "contaminants.csv.gz").write_bytes(gzip.compress(text.encode()))
    _reseal(rel)
    with pytest.raises(ValueError, match="names more than one contaminant: 79-94-7"):
        plastchem_release.promote_opencosmo_release(rel, shared / "asset.duckdb")


def test_a_salt_is_served_through_its_parent_by_name_cas_and_plastchem_id(tmp_path):
    """A-13: a PlastChem salt, ion or hydrate whose neutral parent the campaign computed (potassium laurate and lauric
    acid) is served through the parent's row. The release lists the entry in the parent's plastchem_id and carries its
    name and CAS in parent-aliases.csv; each ID answers on its own, so "plastchem 4" still finds Deltaone once the row
    also lists 44 (before, the joined "plastchem 4;44" was the only alias). The publication-label refusals hold."""
    rel = _reseal(_plastchem_release(tmp_path), rows={"DDDD-D": {"plastchem_id": "4;44;45"}}, files={
        "parent-aliases.csv": _PARENT_ALIASES + "44,Sodium deltaonate,name,salt,DDDD-D,yes,\n"
                                                "44,444-44-4,cas,salt,DDDD-D,yes,\n"
                                                "44,Betaamide,name,salt,DDDD-D,no,also names BBBB-B; not offered\n"
                                                "45,Phthalate,name,ion,DDDD-D,yes,\n"})
    asset = tmp_path / "asset.duckdb"
    info = plastchem_release.promote_opencosmo_release(rel, asset)
    # "Phthalate" (PlastChem's phthalate ion, served through its acid) is a family's name: withheld, so "phthalate"
    # keeps meaning the Phthalates family (the family builder refuses an alias that names a contaminant)
    assert info["parent_aliases"] == "2" and info["aliases_withheld_as_family_names"] == "Phthalate"
    con = duckdb.connect(str(asset), read_only=True)
    named = {alias: cid for alias, cid in con.execute("SELECT alias, id FROM aliases").fetchall()}
    delta = con.execute("SELECT id FROM contaminants WHERE inchikey = 'DDDD-D'").fetchone()[0]
    beta = con.execute("SELECT id FROM contaminants WHERE inchikey = 'BBBB-B'").fetchone()[0]
    assert [named.get(alias) for alias in ("sodium deltaonate", "444-44-4", "plastchem 4", "plastchem 44")] == [delta] * 4
    assert "plastchem 4;44;45" not in named and named["betaamide"] == beta  # the not-offered alias changed nothing
    assert "phthalate" not in named and named["plastchem 45"] == delta
    con.close()
    for index, (text, message) in enumerate((("44,Betaamide,name,salt,DDDD-D,yes,\n", "would also name another contaminant"),
                                             ("44,Sodium zetaate,name,salt,ZZZZ-Z,yes,\n", "which the release lacks"))):
        root = tmp_path / f"refused{index}"
        root.mkdir()
        bad = _reseal(_plastchem_release(root), files={"parent-aliases.csv": _PARENT_ALIASES + text})
        with pytest.raises(ValueError, match=message):
            plastchem_release.promote_opencosmo_release(bad, root / "asset.duckdb")


def test_a_salt_joins_its_parents_family_through_the_release(tmp_path):
    """A-13 8b: the family builder took only an entry's own InChIKey and matched patterns only on single-fragment SMILES,
    so a salt served through its parent joined no family. An entry now joins through the row whose plastchem_id lists
    it, and the patterns are matched on that served structure: the sodium phenolate of a hindered phenol is an
    antioxidant through its parent. Counterfactual: when the row does not list the salt, the salt joins nothing (its own
    SMILES has two fragments, so no pattern can be matched on it) and the family's example no longer resolves."""
    openpyxl = pytest.importorskip("openpyxl")
    columns = ["plastchem_ID", "cas", "pubchem_name", "isomeric_smiles", "canonical_smiles", "inchikey",
               "molecular_weight", "inorganic_compounds", "organometallics", "UVCBs", "polymers", "mixtures"]
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Full database"
    sheet.append(["Identifiers"] + [None] * (len(columns) - 1))
    sheet.append(columns)
    sheet.append([44, "444-44-4", "Sodium deltaphenolate", "[Na+].CC1=CC(C(C)(C)C)=C([O-])C(C(C)(C)C)=C1", None,
                  "SALT-S", 242, None, None, None, None, None])
    workbook = tmp_path / "plastchem.xlsx"
    book.save(workbook)
    spec = {"name": "Antioxidants", "term": "antioxidants", "any": ("hindered_phenol",), "aliases": ("antioxidant",),
            "description": "antioxidants", "examples": ("Deltaone",)}
    bht = "CC1=CC(=C(C(=C1)C(C)(C)C)O)C(C)(C)C"
    for listed, expected in (("4;44", {"Antioxidants": 1}), ("4", None)):
        root = tmp_path / listed.replace(";", "_")
        root.mkdir()
        rel = _reseal(_plastchem_release(root), rows={"DDDD-D": {"plastchem_id": listed, "smiles": bht}})
        asset = root / "asset.duckdb"
        plastchem_release.promote_opencosmo_release(rel, asset)
        out = root / "families.json"
        if expected:
            assert plastchem_release.build_families(workbook, out, asset=asset, specs=[spec]) == expected
            (family,) = json.loads(out.read_text())["families"]
            assert family["members"] == ["DDDD-D"] and family["outside_release"] == []
        else:
            with pytest.raises(ValueError, match="does not resolve to a family member"):
                plastchem_release.build_families(workbook, out, asset=asset, specs=[spec])
            assert plastchem_release.build_families(workbook, out, asset=asset, specs=[{**spec, "examples": ()}]) == {
                "Antioxidants": 0}
            (family,) = json.loads(out.read_text())["families"]
            assert family["members"] == [] and family["outside_release"] == []


def test_a_counter_ions_group_does_not_carry_its_family_to_the_parent(tmp_path):
    """PlastChem flags melamine phosphate an organophosphate for its counter-ion. Served through its parent (A-13 8b),
    the salt would have put melamine, urea and bisphenol A in the Organophosphates family; an element family requires
    the served structure to hold its element. Counterfactual: without the requirement the parent joins."""
    openpyxl = pytest.importorskip("openpyxl")
    columns = ["plastchem_ID", "cas", "pubchem_name", "isomeric_smiles", "canonical_smiles", "inchikey",
               "molecular_weight", "inorganic_compounds", "organometallics", "UVCBs", "polymers", "mixtures",
               "organophosphates"]
    book = openpyxl.Workbook()
    sheet = book.active
    sheet.title = "Full database"
    sheet.append(["Identifiers"] + [None] * (len(columns) - 1))
    sheet.append(columns)
    sheet.append([44, "", "Melamine phosphate", "NC1=NC(N)=NC(N)=N1.OP(O)(O)=O", None, "SALT-S", 224, None, None, None,
                  None, None, 1])
    sheet.append([46, "", "Trimethyl phosphate", "COP(=O)(OC)OC", None, "PPPP-P", 140, None, None, None, None, None, 1])
    workbook = tmp_path / "plastchem.xlsx"
    book.save(workbook)
    rel = _reseal(_plastchem_release(tmp_path), rows={"DDDD-D": {"plastchem_id": "4;44", "smiles": "NC1=NC(N)=NC(N)=N1"},
                                                      "AAAA-A": {"plastchem_id": "1;46", "smiles": "COP(=O)(OC)OC"}})
    asset = tmp_path / "asset.duckdb"
    plastchem_release.promote_opencosmo_release(rel, asset)
    spec = {"name": "Organophosphates", "term": "organophosphates", "group": "organophosphates", "elements": ("P",),
            "aliases": ("organophosphate",), "description": "organophosphates", "examples": ("Alphaester",)}
    out = tmp_path / "families.json"
    assert plastchem_release.build_families(workbook, out, asset=asset, specs=[spec]) == {"Organophosphates": 1}
    (family,) = json.loads(out.read_text())["families"]
    assert family["members"] == ["AAAA-A"] and family["basis"] == "PlastChem group organophosphates; containing phosphorus"
    without = {key: value for key, value in spec.items() if key != "elements"}
    assert plastchem_release.build_families(workbook, out, asset=asset, specs=[without]) == {"Organophosphates": 2}


def test_a_familys_missing_entries_say_why_by_the_coverage_campaigns_rules():
    """A-13 computes every simulable PlastChem structure, lightest first, so "not in the campaign's input list" stopped
    being true: a neutral closed-shell molecule of held elements is "not computed yet". A radical, an isotope-labelled
    entry, a large flexible molecule and an element without openCOSMO-RS parameters are never computed, and say so."""
    from rdkit import Chem

    base = {"inorganic_compounds": False, "organometallics": False, "UVCBs": False, "polymers": False, "mixtures": False}
    held = frozenset({"C", "H", "N", "O", "S", "P", "Si"})
    cases = {
        "CC1(C)CC(O)CC(C)(C)N1[O]": "a radical (open-shell)",  # Tempol, a nitroxide
        "C" * 60: "larger than 700 g/mol and too flexible for one conformer",  # hexacontane, 843 g/mol, 57 rotors
        "c1ccc2c(c1)c1ccccc1c1ccccc1c1ccccc1c1ccccc1c1ccccc1c1ccccc1c1ccccc21": "not computed yet",  # rigid, 913 g/mol
        "[2H]C([2H])([2H])O": "isotope-labelled (excluded by owner decision)",
        "OB(O)c1ccccc1": "contains boron",
        "CCOP(=O)(OCC)OCC": "not computed yet",  # phosphorus is held since the coverage campaign
    }
    for smiles, reason in cases.items():
        assert plastchem_release._outside_reason(dict(base, smiles=smiles), Chem.MolFromSmiles(smiles), held) == reason, smiles
    # counterfactual: before phosphorus was held, the phosphate's reason was its element
    assert plastchem_release._outside_reason(dict(base, smiles="CCOP(=O)(OCC)OCC"), Chem.MolFromSmiles("CCOP(=O)(OCC)OCC"),
                                             frozenset("CHNO")) == "contains phosphorus"


def test_the_coverage_sentence_names_what_the_release_leaves_out_and_how_salts_are_found():
    """promotion-v4 holds S, P and Si, which left boron alone outside the release, and every screen's coverage read
    "Additives containing  or boron are outside it" (2026-10-08): the list was joined for two or more elements. One
    element now reads alone and none drops the clause; a release that lists salts with their neutral parent says so,
    and the served one finds sodium benzoate as benzoic acid."""
    v4 = contaminants._plastchem_coverage({"elements": "C,H,N,O,F,Cl,Br,I,S,P,Si", "parent_aliases": "448"})
    assert "Additives containing boron are outside it." in v4 and "containing  or" not in v4
    assert "(sodium benzoate, say) is found as that neutral parent" in v4
    v2 = contaminants._plastchem_coverage({"elements": "C,H,N,O,F,Cl,Br,I"})
    assert "containing sulfur, phosphorus, silicon or boron are outside it." in v2 and "sodium benzoate" not in v2
    every = contaminants._plastchem_coverage({"elements": "C,H,N,O,F,Cl,Br,I,S,P,Si,B"})
    assert "outside" not in every and every.endswith(". The workbook screens cover 26 PFAS.")
    out = _data(contaminants.screen_contaminant_partitioning("PP", "ethanol", ["sodium benzoate"]))
    assert [row["contaminant"] for row in out["rows"]] == ["Benzoic Acid"] and out["unsupported_contaminants"] == []
    assert "neutral parent" in out["coverage"] and "containing  or" not in out["coverage"]


def test_the_phthalate_family_holds_the_releases_ortho_phthalate_diesters():
    """The family the agent screens for "phthalates" takes the diesters PlastChem's group leaves out, and still not a
    ring-halogenated phthalate, a trimellitate or a fused-ring diester."""
    found = _data(contaminants.lookup_plastchem_contaminants("phthalates"))
    names = {row["contaminant"] for row in found["rows"]}
    assert {"Bis(2-ethylbutyl) phthalate", "Butyl cyclohexyl phthalate", "Bis(2-ethylhexyl) phthalate",
            "Phthalic acid"} <= names
    assert not names & {"Diallyl tetrabromophthalate", "1,2,4-Benzenetricarboxylic Acid 1,2-Bis(2-ethylhexyl) Ester",
                        "Diisobutyl Perylenedicarboxylate"}
    assert found["computed"] == _family_counts("Phthalates")[0] > 42  # PlastChem's group alone gave 42


def test_screened_rows_and_lookups_carry_each_contaminants_smiles():
    """"What's the SMILES of each of these?" after a slip-agent screen came back "the system output does not include
    SMILES" (owner, 2026-09-25), though the release records one for every contaminant. Screen rows carry it now, and a
    lookup gives identities without a polymer or solvent."""
    screened = _data(contaminants.screen_contaminant_partitioning("PP", "ethanol", ["erucamide"]))
    assert screened["rows"][0]["smiles"] == "CCCCCCCC/C=C\\CCCCCCCCCCCC(=O)N"
    found = _data(contaminants.lookup_plastchem_contaminants(["slip agents", "BHT", "unobtainium"]))
    assert (found["found"], found["computed"], found["unsupported_contaminants"]) == (9, 9, ["unobtainium"])
    bht = next(row for row in found["rows"] if row["contaminant"] == "Butylated Hydroxytoluene")
    assert bht["smiles"] == "CC1=CC(=C(C(=C1)C(C)(C)C)O)C(C)(C)C" and bht["families"] == ["Alkylphenols", "Antioxidants"]
    assert bht["cas"] == "128-37-0" and bht["molecular_weight_g_mol"] == 220.35
    assert [f["family"] for f in found["family_coverage"]] == ["Slip agents"]
    assert all(row["smiles"] for row in found["rows"])
    terephthalates = _data(contaminants.lookup_plastchem_contaminants("terephthalates"))
    # the trimellitates waited in tier 2 (500-700 g/mol) until A-11 computed every tier-2 structure that converged
    assert (terephthalates["found"], terephthalates["computed"]) == (21, 21)
    tri = next(row for row in terephthalates["rows"] if row["contaminant"] == "Tris(2-ethylhexyl) trimellitate")
    assert tri["computed"] is True and tri["campaign_status"] == "converged" and tri["smiles"]
    empty = _data(contaminants.lookup_plastchem_contaminants([]))
    assert empty["error_code"] == "no_contaminants_named"
    from dissolve import agent
    assert agent.source_basis_for("lookup_plastchem_contaminants", {}, {}) == "plastchem_identity"
    prompt = " ".join(agent.SYSTEM_PROMPT.split())
    assert "table column headed SMILES, each in backticks" in prompt and "lookup_plastchem_contaminants" in prompt


def test_a_contaminant_in_one_solvent_needs_no_polymer():
    """"What is their logD or logP in xylene?" after a slip-agent answer came back as a question: which polymer, and
    which xylene (owner, 2026-09-25). The release has each contaminant's miscibility with a solvent, which needs no
    polymer, and a logP against every polymer; the lookup now gives both, and a solvent the panel lacks names its close
    relatives."""
    refused = _data(contaminants.lookup_plastchem_contaminants("slip agents", solvent="xylene"))
    assert refused["error_code"] == "solvent_not_in_panel" and refused["closest_panel_solvents"] == ["o-xylene"]
    assert "Close panel solvents: o-xylene." in refused["error"]
    screen = _data(contaminants.screen_contaminant_partitioning("PP", "xylenes", ["erucamide"]))
    assert screen["closest_panel_solvents"] == ["o-xylene"]  # the screen names them too
    found = _data(contaminants.lookup_plastchem_contaminants("slip agents", solvent="o-xylene"))
    assert found["solvent"] == "o-xylene" and "one per polymer model" in found["solvent_method"]
    erucamide = next(row for row in found["rows"] if row["contaminant"] == "Erucamide")["in_solvent"]
    assert [m["temperature_c"] for m in erucamide["miscibility"]] == [25.0, 120.0]
    assert erucamide["miscibility"][0]["miscible_at_15_wt_pct"] is True
    assert set(erucamide["logp_solvent_over_polymer"]) == {"EVOH", "NYLON6", "NYLON66", "PC", "HDPE/LDPE", "PET", "PP",
                                                          "PS", "PVC", "PVDF"}
    assert erucamide["logp_solvent_over_polymer"]["PP"] == 1.31
    assert all("in_solvent" in row for row in found["rows"])
    plain = _data(contaminants.lookup_plastchem_contaminants("erucamide"))
    assert "in_solvent" not in plain["rows"][0] and "solvent" not in plain  # identity alone without a solvent
    from dissolve import agent
    assert "needs no polymer" in " ".join(agent.SYSTEM_PROMPT.split())
    assert agent.source_basis_for("lookup_plastchem_contaminants", {}, {"solvent": "o-xylene"}) == "opencosmo_24a"


def test_a_hot_wash_runs_at_a_grid_node_10_c_below_the_boiling_point():
    """Ethanol boils at 78.2 °C. A wash first failed at the 1 °C cap (not a grid node: review finding A06-R1), then ran at
    75 °C, 3 °C from boiling. It now runs at the hottest stored node at least 10 °C below boiling (owner D1)."""
    from dissolve import contaminant_workbook as screens
    from dissolve.contracts import parse_tool_result as parse
    data = parse(screens.screen_contaminant_leaching(
        target_polymer="LDPE", contaminants=["PFOA"], solvents=["ethanol"]))["data"]
    row = next(row for row in data["candidate_solvents"] if row["solvent"] == "ethanol")
    assert (row["operating_temperature_c"], row["boiling_margin_c"]) == (65.0, 13.2)
    assert "10 °C below the boiling point" in row["operating_temperature_basis"]
    assert row["target_polymer_status"] != "unsupported_pair"
    assert row["passes"] is True and row["verdict"] == "pass"


def test_a_wash_that_clashes_with_its_neighbour_gives_way_to_the_next_compatible_pair():
    """Triethylamine passes as a wash beside a 25 °C triethylamine dissolution at another temperature: that pair is
    excluded and the next compatible pair in the one safety-first order is used, at any position."""
    payload = _plan_contaminant_planner_embed(_TRIPLE, contaminants="PFAS", contaminant_route="wash")
    removal = payload["contaminant_removal"]
    assert removal["wash"]["excluded"]["adjacent_temperature_clash"] == 1
    assert removal["wash"]["chosen"]["solvent"] != "triethylamine"
    (wash,) = [item for item in payload["steps"] if item.get("step_kind") == "wash"]
    assert wash["solvent"] == removal["wash"]["chosen"]["solvent"]


def test_one_call_ranks_every_panel_solvent_for_named_contaminants():
    """"Which solvents can be used to separate bisphenol A from EVOH?" took 20 one-solvent calls on the hosted site
    and hit the 30-round limit with no answer (2026-10-05). Leaving the solvent out now ranks all 32 panel solvents in
    one call, and every row equals the one-solvent screen's row for that solvent."""
    out = _data(contaminants.screen_contaminant_partitioning("EVOH", contaminants=["bisphenol A"]))
    assert out["mode"] == "solvent_ranking" and out["solvents_screened"] == 32 and out["evaluated"] == 32
    ranked = out["solvents_where_it_leaches"]["Bisphenol A"]
    assert ranked[0] == "dimethyl sulfoxide" and {"acetone", "ethanol", "methanol"} <= set(ranked)
    assert out["polymer_dissolves_in"] == ["isopropylamine", "triethylamine"]
    assert [row["leaching_verdict"] for row in out["rows"]][: len(ranked)] == ["leaches"] * len(ranked)
    for row in out["rows"]:
        one = _data(contaminants.screen_contaminant_partitioning("EVOH", row["solvent"], ["bisphenol A"]))["rows"][0]
        assert {key: row[key] for key in one} == one, row["solvent"]
    listed = _data(contaminants.screen_contaminant_partitioning("EVOH", ["ethanol", "1-butanol", "acetone"],
                                                                "bisphenol A"))
    assert listed["solvents_screened"] == 2 and listed["unsupported_solvents"] == ["1-butanol"]
    assert _data(contaminants.screen_contaminant_partitioning("EVOH"))["error_code"] == \
        "contaminants_needed_to_rank_solvents"
    first_line = contaminants.screen_contaminant_partitioning.__doc__.splitlines()[0]
    assert "leave the solvent out" in first_line  # the agent sees only this line


def test_a_solvent_outside_the_panel_is_refused_with_the_whole_panel():
    out = _data(contaminants.lookup_plastchem_contaminants(["bisphenol A"], "1-butanol"))
    assert out["error_code"] == "solvent_not_in_panel" and len(out["panel_solvents"]) == 32
    assert all(solvent in out["error"] for solvent in out["panel_solvents"])


def _comma_names() -> list[str]:
    """Every name with a comma that the curated data and the polymers have, and one in fifty of PlastChem's."""
    release = [row[0] for row in contaminants._plastchem().execute(
        "SELECT DISTINCT alias FROM aliases WHERE alias LIKE '%,%' ORDER BY alias").fetchall()]
    assert max(name.count(",") for name in release) == C._MOST_COMMAS
    polymers = [name for record in thermodynamics.POLYMER_IDENTITIES.values() for name in record.get("aliases", ())]
    curated = [*C._contaminant_lookup(), *sorted(C._workbook().solvent_labels), *polymers]
    return [name for name in curated if "," in name] + release[::50]


def test_a_name_with_commas_stays_whole_in_comma_separated_text():
    names = _comma_names()
    assert {"1,2-propanediol", "n,n-dimethylformamide", "nylon 6,6", "ammonium 4,8-dioxa-3h-perfluorononanoate",
            "sodium dodecafluoro-3h-4, 8-dioxanonanoate"} <= set(names) and len(names) > 80
    for name in names:
        assert C._items(name) == [name]
        assert C._items(f"PFOA,{name}, toluene") == ["PFOA", name, "toluene"]
    assert C._items("nylon 6, nylon 6,6") == ["nylon 6", "nylon 6,6"]
    assert C._items("1,2-propanediol,2,3-dihydropyran") == ["1,2-propanediol", "2,3-dihydropyran"]


def test_text_without_such_a_name_is_split_at_every_comma_and_lists_are_not_split():
    names = [*C._contaminant_lookup(), *sorted(C._workbook().solvent_labels), "PFAS", "unobtainium"]
    plain = [name for name in names if "," not in name]
    for first, second in zip(plain, plain[1:]):
        assert C._items(f" {first},, {second} ,") == [first, second]
    assert C._items(["1", "2-propanediol", "water, ethanol"]) == ["1", "2-propanediol", "water, ethanol"]
    assert C._items('["1,2-propanediol", "water, ethanol"]') == ["1,2-propanediol", "water, ethanol"]


@pytest.mark.parametrize(("text", "as_list"), [
    ({"solvents": "ethanol, 1,2-propanediol"}, {"solvents": ["ethanol", "1,2-propanediol"]}),
    ({"other_polymers": "nylon 6,6"}, {"other_polymers": ["nylon 6,6"]}),
    ({"contaminants": "2,3,3,3-Tetrafluoro-2-(heptafluoropropoxy)propanoic acid, PFOA"},
     {"contaminants": ["2,3,3,3-Tetrafluoro-2-(heptafluoropropoxy)propanoic acid", "PFOA"]}),
    ({"contaminants": "1,6-hexanediyl dioleate"}, {"contaminants": ["1,6-hexanediyl dioleate"]}),  # PlastChem has it
])
def test_the_removal_screens_answer_alike_for_text_and_for_a_list(text, as_list):
    asked = {"target_polymer": "PVC", "contaminants": ["PFOA"], "solvents": ["ethanol"]}
    for screen in (C.screen_contaminant_leaching, C.screen_contaminant_strap_removal):
        assert screen(**{**asked, **text}) == screen(**{**asked, **as_list})
