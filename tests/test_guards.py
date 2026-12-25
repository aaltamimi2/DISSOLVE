"""Each guard in guards.py stops the real call it is there for. A guard that no longer fires would let every test that
relies on it pass while guarding nothing."""
from __future__ import annotations

import sys
import time

import pytest
from guards import block_conformers, block_network, block_processes, forbid_live_tea
from standin_tea import patch_everywhere

from dissolve import cosmo_logp, pubchem_readers, safety, tea


def _uncached_plant() -> dict:
    """The config of a stored plant with a capacity nobody stored."""
    config = dict(next(row for row in tea._records() if str(row.get("label")).casefold() == "ldpe-route-c1")["config"])
    config["processing_capacity"] *= 1.37
    return config


def _evaluate_live(config: dict) -> None:
    tea.evaluate_process(
        mode="evaluate", engine_mode="live", confirm_live_tea=True,
        process_config={public: config[name] for name, public in tea._DESIGN_POINT_PUBLIC_FIELDS})


def test_a_live_plant_run_starts_a_process_and_is_blocked(monkeypatch):
    monkeypatch.setattr(tea, "_live_tea_blocker", lambda: None)
    patch_everywhere(monkeypatch, tea, "live_engine_status", lambda: {"available": True, "live_provenance": {
        "expected_process_model_sha256": "", "worker_source_path": tea.tea_worker.__file__,
        "expected_worker_source_sha256": "", "expected_runtime_versions": {}}})
    commands = block_processes(monkeypatch)
    with pytest.raises(AssertionError, match="must not start a process"):
        _evaluate_live(_uncached_plant())
    assert len(commands) == 1 and tea.tea_worker.__file__ in commands[0]


def test_a_live_plant_run_and_a_default_record_are_forbidden(monkeypatch):
    monkeypatch.setattr(tea, "_live_tea_blocker", lambda: None)
    forbid_live_tea(monkeypatch)
    with pytest.raises(AssertionError, match="must not start BioSTEAM"):
        _evaluate_live(_uncached_plant())
    with pytest.raises(AssertionError, match="must not start BioSTEAM"):
        tea._reference_design_point_contract(_uncached_plant())


def test_a_pubchem_fetch_is_blocked(monkeypatch):
    monkeypatch.setattr(time, "sleep", lambda _seconds: None)  # between its retries
    pubchem_readers._heading.cache_clear()
    pubchem_readers._pubchem.cache_clear()
    hosts = block_network(monkeypatch)
    try:
        safety.fetch_solvent_safety_by_cid(1140)  # turns the failure into an answer, so only the list shows it
    finally:
        pubchem_readers._heading.cache_clear()
        pubchem_readers._pubchem.cache_clear()
    assert hosts


def test_an_activity_coefficient_run_is_blocked(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "opencosmorspy", None)  # so it must run in another interpreter
    monkeypatch.setenv(cosmo_logp.COSMO_PYTHON_ENV, sys.executable)
    surfaces = [tmp_path / name for name in ("solute.orcacosmo", "solvent.orcacosmo")]
    for surface in surfaces:
        surface.write_text("surface\n")
    commands = block_processes(monkeypatch)
    with pytest.raises(AssertionError, match="must not start a process"):
        cosmo_logp.ln_gamma_infinite_dilution(*surfaces)
    assert len(commands) == 1 and commands[0][0] == sys.executable


def test_a_conformer_search_is_blocked(monkeypatch):
    embedded = block_conformers(monkeypatch)
    with pytest.raises(AssertionError, match="must not embed a 3D structure"):
        cosmo_logp.generate_conformers("CCO", n_embed=2)
    assert len(embedded) == 1


def test_a_checkouts_own_live_environment_is_where_two_names_point(monkeypatch, tmp_path):
    """Tests hide a checkout's .venv-tea and vendor/plastics by pointing these names at nothing; both must be read."""
    monkeypatch.delenv("DISSOLVE_TEA_PYTHON", raising=False)
    monkeypatch.delenv("DISSOLVE_PLASTICS_PATH", raising=False)
    interpreter = tmp_path / "python"
    interpreter.write_text("")
    (tmp_path / "plastics").mkdir()
    patch_everywhere(monkeypatch, tea, "_REPO_TEA_PYTHON", interpreter)
    monkeypatch.setattr(tea.tea_polymer_parameters, "VENDORED_PLASTICS", tmp_path)
    assert tea.live_engine_status()["reason"] == "worker_interpreter_missing"  # found, but no program yet
    interpreter.chmod(0o755)
    assert tea.live_engine_status()["reason"] == "process_model_missing"  # both found, the model folder is empty
    monkeypatch.setattr(tea.tea_polymer_parameters, "VENDORED_PLASTICS", tmp_path / "none")
    assert tea.live_engine_status()["reason"] == "plastics_path_required"
