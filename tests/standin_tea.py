"""A stand-in for the live TEA engine, placed where the package starts it: at the start of the worker process.

Everything before that point (the readiness check, the factor selection, the worker's input, the check of its answer) is
the package's own code, so a test that forbids or plans a live run keeps working wherever that code lives. A test file
uses it by naming the fixture, which then covers all of its tests:

    tea_engine = standin_tea.tea_engine
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from dissolve import tea, tea_live, tea_polymer_parameters, tea_sweep_store, tea_worker

_WORKER_FILE = Path(tea_worker.__file__).name
PROCESS_MODEL = "# stands in for the process model\n"

# This machine's own live engine, read before any test hides it.
OWN_PYTHON = shutil.which(tea_live._configured_tea_python())
OWN_PLASTICS = tea_polymer_parameters.resolve_plastics_path()
if OWN_PLASTICS and not (OWN_PLASTICS / "plastics" / "strap" / "property_package.py").is_file():
    OWN_PLASTICS = None
_OWN_ENGINE = "needs this machine's own live TEA engine: "
needs_own_plastics = pytest.mark.skipif(OWN_PLASTICS is None, reason=_OWN_ENGINE + "the unpublished plastics package")
needs_own_engine = pytest.mark.skipif(
    OWN_PLASTICS is None or not OWN_PYTHON, reason=_OWN_ENGINE + "the plastics package and its Python 3.12")


def write_pe_package(root: Path, *, pe_rho: str | None = "0.5 * (880 + 960)", process_model: str | None = None) -> Path:
    """The files of the plastics package that the readiness check reads, agreeing with the parameter table on PE in
    toluene (unless ``pe_rho`` says otherwise)."""
    strap = root / "plastics" / "strap"
    strap.mkdir(parents=True)
    rho_line = f"        rho={pe_rho},\n" if pe_rho is not None else ""
    (strap / "property_package.py").write_text(f'''
STRAP_chemicals_outline = bst.ChemicalsOutline([
    bst.ChemicalDraft(
        "PE",
        formula="C2H4",
{rho_line}        Cp=0.5 * (1.330 + 2.400),
        Tm=0.5 * (115 + 135) + 273.15,
    ),
    bst.ChemicalDraft("PEoligomer", search_ID="1-Hexene"),
])
''', encoding="utf-8")
    (strap / "dissolution_steps.py").write_text("""
def PE_Toluene_dissolution():
    return DissolutionStep(
        'PE', 'PEoligomer', 'Toluene', None, 0.03,
        0.5, 368.15, 0.5
    )
""", encoding="utf-8")
    (strap / "precipitation_steps.py").write_text("""
def PE_Toluene_precipitation():
    return PrecipitationStep(
        'Toluene', 'PE', 'PEoligomer',
        0, 0.8, 0.4, 308.15, 0.5,
        None,
    )
""", encoding="utf-8")
    if process_model is not None:
        (strap / "process_model.py").write_text(process_model, encoding="utf-8")
    return root


def patch_everywhere(monkeypatch, module, name: str, replacement: Any) -> None:
    """``monkeypatch.setattr(module, name, replacement)`` in every dissolve module that holds the same object under that
    name, so that a function which moves to another module is still replaced where it is looked up."""
    original = getattr(module, name)
    for key, other in list(sys.modules.items()):
        if key.split(".")[0] == "dissolve" and vars(other).get(name) is original:
            monkeypatch.setattr(other, name, replacement)


class _Finished:
    """What ``subprocess.run`` needs of a process: this one has already ended and printed its answer."""

    def __init__(self, args, answer: Callable[[Optional[float]], str]):
        self.args, self.returncode, self._answer = args, 0, answer

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def communicate(self, input=None, timeout=None):
        return self._answer(timeout), ""

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        return None


class StandInEngine:
    """The live engine as the package sees it: installed, ready, and started only when a test planned it.

    ``run``        what a started simulation returns: a function of (worker config, timeout). None: none may start.
    ``sent``       the worker config of every simulation that was started, in order.
    ``readiness``  what the worker returns when the readiness check asks it to refuse a polymer (text is printed as it
                   is). None: the worker's own refusal.
    ``versions``   what the interpreter says it has installed.
    """

    def __init__(self, root: Path, monkeypatch):
        self.run: Callable[[dict, float], dict] | None = None
        self.readiness: Callable[[dict, float], dict | str] | None = None
        self.sent: list[dict[str, Any]] = []
        self.versions = {"python": "3.12.13", **tea_live._expected_live_runtime_versions()}
        self.plastics = write_pe_package(root / "plastics-root", process_model=PROCESS_MODEL)
        self.shipped_model_sha256 = tea.cache_payload()["generator"]["process_model_sha256"]
        self.model_sha256 = hashlib.sha256(PROCESS_MODEL.encode()).hexdigest()
        # A real program, so that a start which goes round the patched Popen still leaves a trace.
        self.python = root / "python"
        self.python.write_text('#!/bin/sh\necho "$@" >> "$0.started"\nexit 1\n', encoding="utf-8")
        self.python.chmod(0o755)
        self.unplanned = 0
        self._aside = False
        self._monkeypatch = monkeypatch
        self._install(root)

    def _install(self, root: Path) -> None:
        patch = self._monkeypatch
        patch_everywhere(patch, tea, "_REPO_TEA_PYTHON", root / "no-venv-tea" / "python")
        patch_everywhere(patch, tea_polymer_parameters, "VENDORED_PLASTICS", root / "no-vendored-plastics")
        for name in ("DISSOLVE_TEA_STORED_RESULTS", tea_sweep_store.URL_ENV):  # this machine's own settings
            patch.delenv(name, raising=False)
        patch.setenv("DISSOLVE_TEA_PYTHON", str(self.python))
        patch.setenv("DISSOLVE_PLASTICS_PATH", str(self.plastics))
        self._expect_model(self.model_sha256)
        real_popen = subprocess.Popen

        def popen(args, *more, **kwargs):
            if self._is_mine(args):
                return _Finished(args, lambda timeout: self._answer(args, timeout))
            return real_popen(args, *more, **kwargs)

        patch.setattr(subprocess, "Popen", popen)

    def _expect_model(self, sha256: str) -> None:
        self._monkeypatch.setitem(tea.cache_payload()["generator"], "process_model_sha256", sha256)

    def take_down(self) -> None:
        """The engine is not installed: the folder of the process model is not set."""
        self._monkeypatch.delenv("DISSOLVE_PLASTICS_PATH")

    def stand_aside(self) -> None:
        """This test starts real programs: with this machine's own live engine, if it has one."""
        self._aside = True
        self._expect_model(self.shipped_model_sha256)
        for name, value in (("DISSOLVE_TEA_PYTHON", OWN_PYTHON), ("DISSOLVE_PLASTICS_PATH", OWN_PLASTICS)):
            if value:
                self._monkeypatch.setenv(name, str(value))
            else:
                self._monkeypatch.delenv(name)

    def _is_mine(self, args) -> bool:
        words = [str(args)] if isinstance(args, (str, bytes)) else [str(word) for word in args]
        return not self._aside and (words[0] == str(self.python) or any(word.endswith(_WORKER_FILE) for word in words))

    def _answer(self, args, timeout) -> str:
        """What the started program prints."""
        if not any(str(word).endswith(_WORKER_FILE) for word in args):
            return json.dumps(self.versions)
        config = json.loads(args[-1])
        if set(config) == {"target_plastic"}:
            answer = (self.readiness or (lambda config, _timeout: tea_worker.run(config)))(config, timeout)
            return answer if isinstance(answer, str) else json.dumps(answer)
        self.sent.append(config)
        if self.run is None:
            self.unplanned += 1
            pytest.fail(f"a live TEA run was started: {config.get('target_plastic')} in {config.get('solvent')}")
        result = dict(self.run(config, timeout))
        if result.get("success") is True:
            expected = config["_live_provenance_expectations"]
            result.setdefault("live_provenance", {"status": "verified", **{
                name: expected[name] for name in ("worker_source_path", "worker_source_sha256")}})
        return json.dumps(result)

    def check(self) -> None:
        assert not self.unplanned, f"{self.unplanned} live TEA runs were started that this test did not plan"
        started = Path(f"{self.python}.started")
        assert not started.exists(), f"the TEA interpreter was started outside subprocess.Popen: {started.read_text()}"


def _forget_engine_state() -> None:
    tea_live._LIVE_CHILD_HANDSHAKE_CACHE.clear()
    tea._sweep_engine_fingerprint.cache_clear()
    tea_sweep_store.reset()


@pytest.fixture(autouse=True)
def tea_engine(monkeypatch, tmp_path_factory):
    """TEA answers only when the live engine works, so every test gets a working stand-in and never this checkout's own
    engine. A simulation that the test did not plan fails it, even when the code under test swallows the error."""
    engine = StandInEngine(tmp_path_factory.mktemp("tea-engine"), monkeypatch)
    _forget_engine_state()
    yield engine
    _forget_engine_state()
    engine.check()
