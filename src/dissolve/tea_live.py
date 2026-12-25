"""The live BioSTEAM engine: whether it can run here, and one plant run in its own interpreter."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from . import tea_polymer_parameters, tea_worker
from .tea_records import cache_payload, _governed_live_lca_application, _supplied_lca_application


_TEA_WORKER_PYTHON_ENV = "DISSOLVE_TEA_PYTHON"
_LIVE_PROCESS_MODEL_RELATIVE_PATH = Path("plastics/strap/process_model.py")
_LIVE_BIOREFINERIES_VERSION = "2.34.10"
_LIVE_RUNTIME_DISTRIBUTIONS = ("biosteam", "thermosteam", "biorefineries")

#: The live-TEA worker environment a source checkout sets up next to the code (kept out of git).
_REPO_TEA_PYTHON = Path(__file__).resolve().parents[2] / ".venv-tea" / "bin" / "python"


def _configured_tea_python() -> str:
    """DISSOLVE_TEA_PYTHON, else the checkout's .venv-tea interpreter, else ''."""
    configured = str(os.getenv(_TEA_WORKER_PYTHON_ENV) or "").strip()
    if configured:
        return os.path.expanduser(configured)
    return str(_REPO_TEA_PYTHON) if _REPO_TEA_PYTHON.exists() else ""


def _tea_worker_python() -> str:
    """The isolated worker interpreter: the configured one, else this interpreter."""
    return _configured_tea_python() or sys.executable


def _tea_worker_source_provenance() -> tuple[dict[str, Any], Optional[str]]:
    """Bind child execution to the same worker source imported by the parent."""
    worker_path = Path(str(tea_worker.__file__)).resolve()
    provenance: dict[str, Any] = {"worker_source_path": str(worker_path)}
    try:
        digest = hashlib.sha256(
            tea_polymer_parameters._read_strap_bytes(worker_path)
        ).hexdigest()
    except tea_polymer_parameters.PackageInspectionError as error:
        provenance["unreadable_source"] = str(error.path)
        return provenance, str(error)
    provenance["expected_worker_source_sha256"] = digest
    return provenance, None


def _tea_worker_environment() -> dict[str, str]:
    """Expose this source tree and the optional process model to the worker."""
    environment = os.environ.copy()
    python_paths = [str(Path(__file__).resolve().parents[1])]
    if (plastics := tea_polymer_parameters.resolve_plastics_path()) is not None:
        python_paths.append(str(plastics))
        environment["DISSOLVE_PLASTICS_PATH"] = str(plastics)
    python_paths.extend(
        item for item in environment.get("PYTHONPATH", "").split(os.pathsep)
        if item
    )
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(python_paths))
    environment["PYTHONNOUSERSITE"] = "1"
    return environment


def _expected_live_runtime_versions() -> dict[str, str]:
    """Read cache simulator pins plus the compatible Biorefineries release."""
    generator = cache_payload().get("generator") or {}
    expected = {
        "biosteam": str(generator.get("biosteam_version") or "").strip(),
        "thermosteam": str(generator.get("thermosteam_version") or "").strip(),
        "biorefineries": _LIVE_BIOREFINERIES_VERSION,
    }
    missing = [name for name, version in expected.items() if not version]
    if missing:
        raise RuntimeError(
            "TEA cache lacks live runtime provenance for: " + ", ".join(missing)
        )
    return expected


def _python_meets_live_requirement(version: str) -> bool:
    """True when a resolved interpreter version is 3.12 or newer."""
    parts = str(version or "").split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        return False
    return (major, minor) >= (3, 12)


def _probe_live_runtime_versions(
    worker_python: str,
) -> tuple[Optional[dict[str, str]], Optional[str]]:
    """Resolve distributions in the selected worker without importing BioSTEAM."""
    probe = (
        "import json, platform\n"
        "from importlib.metadata import version\n"
        "print(json.dumps({"
        "'python': platform.python_version(),"
        + ",".join(
            f"'{name}': version('{name}')"
            for name in _LIVE_RUNTIME_DISTRIBUTIONS
        )
        + "}))"
    )
    try:
        completed = subprocess.run(
            [worker_python, "-c", probe],
            capture_output=True, text=True, timeout=15,
            env=_tea_worker_environment(),
            cwd=str(Path(__file__).resolve().parents[1]),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, f"Worker dependency probe could not run: {error}"
    if completed.returncode:
        detail = (completed.stderr or completed.stdout or "").strip()[-1_000:]
        return None, "Worker dependency probe failed" + (
            f": {detail}" if detail else "."
        )
    try:
        resolved = json.loads(completed.stdout)
    except (json.JSONDecodeError, TypeError):
        return None, "Worker dependency probe returned invalid JSON."
    if not isinstance(resolved, dict) or any(
        not str(resolved.get(name) or "").strip()
        for name in ("python", *_LIVE_RUNTIME_DISTRIBUTIONS)
    ):
        return None, "Worker dependency probe returned incomplete version data."
    return {
        name: str(resolved[name]).strip()
        for name in ("python", *_LIVE_RUNTIME_DISTRIBUTIONS)
    }, None


def _live_process_model_provenance(path: str) -> tuple[dict[str, Any], Optional[str]]:
    """Hash the configured physics source against the admitted cache pin."""
    expected = str(
        (cache_payload().get("generator") or {}).get("process_model_sha256") or ""
    ).strip().casefold()
    model_path = (
        Path(path).expanduser().resolve() / _LIVE_PROCESS_MODEL_RELATIVE_PATH
    )
    provenance: dict[str, Any] = {
        "process_model_path": str(model_path),
        "expected_process_model_sha256": expected or None,
    }
    if not expected:
        return provenance, "TEA cache lacks a process-model SHA-256 pin."
    if not model_path.is_file():
        return provenance, f"Configured process model does not exist: {model_path}"
    try:
        tea_polymer_parameters._parse_strap_source(model_path)
        actual = hashlib.sha256(
            tea_polymer_parameters._read_strap_bytes(model_path)
        ).hexdigest()
    except tea_polymer_parameters.PackageInspectionError as error:
        provenance["unreadable_source"] = str(error.path)
        return provenance, str(error)
    provenance["process_model_sha256"] = actual
    if actual != expected:
        return provenance, (
            "Configured process model does not match the admitted TEA cache: "
            f"expected {expected}, resolved {actual} at {model_path}."
        )
    return provenance, None


def _live_cited_package_provenance(path: str) -> tuple[dict[str, Any], Optional[str]]:
    """Hash the package files the expert table cites, not only process_model.py."""
    root = Path(path).expanduser().resolve()
    try:
        cited = tea_polymer_parameters.cited_strap_source_provenance(root)
    except tea_polymer_parameters.PackageInspectionError as error:
        return {
            "cited_package_sources": {},
            "cited_package_missing": [],
            "unreadable_source": str(error.path),
            "unreadable_reason": error.diagnostic_reason,
        }, str(error)
    provenance = {
        "cited_package_sources": cited["sources"],
        "cited_package_missing": list(cited["missing"]),
    }
    if cited["missing"]:
        return provenance, (
            "Expert-table package sources are missing under "
            f"{root}: " + ", ".join(cited["missing"]) + "."
        )
    try:
        tea_polymer_parameters.inspect_cited_strap_sources(root)
    except tea_polymer_parameters.PackageInspectionError as error:
        provenance["unreadable_source"] = str(error.path)
        provenance["unreadable_reason"] = error.diagnostic_reason
        return provenance, str(error)
    return provenance, None


def _unavailable(reason: str, detail: str, provenance_status: str = "", **provenance: Any) -> dict[str, Any]:
    """The status of an engine that cannot run, with what is known of its sources and how far they were verified."""
    status = {"available": False, "reason": reason, "detail": detail}
    if provenance_status:
        status["live_provenance"] = {"status": provenance_status, **provenance}
    return status


def _process_model_problem(provenance: Mapping[str, Any]) -> tuple[str, str]:
    """The reason a process model was not accepted, and how far it was verified."""
    if provenance.get("expected_process_model_sha256") is None:
        return "cache_provenance_missing", "unverifiable"
    if provenance.get("unreadable_source"):
        return "process_model_unreadable", "unverifiable"
    if provenance.get("process_model_sha256") is None:
        return "process_model_missing", "unverifiable"
    return "process_model_checksum_mismatch", "mismatch"


def _handshake_status(verified: dict[str, Any]) -> dict[str, Any]:
    """The last check: a worker started as a run starts it, and refusing a polymer it has no model for."""
    handshake = live_child_handshake({"status": "verified", **verified})
    error_type = handshake.get("error_type")
    started = _child_handshake_started(handshake)
    provenance = {
        **verified,
        "child_handshake_target": LIVE_CHILD_HANDSHAKE_TARGET,
        "child_handshake_error_type": error_type,
        "child_handshake_ok": started,
    }
    if started:
        return {
            "available": True,
            "reason": None,
            "detail": f"subprocess engine ready; child handshake {LIVE_CHILD_HANDSHAKE_TARGET} {error_type}",
            "live_provenance": {"status": "verified", **provenance},
        }
    error = str(handshake.get("error") or error_type or "")
    return _unavailable(
        "invalid_worker_output" if error_type == "invalid_worker_output" else "worker_child_handshake_failed",
        "Live worker child did not start. Readiness launches the documented runpy path with refused target "
        f"{LIVE_CHILD_HANDSHAKE_TARGET}; expected named JSON unsupported_live_target, got {error_type!r}"
        + (f": {error[:300]}" if error else "."),
        "unverifiable", **provenance,
    )


def live_engine_status() -> dict[str, Any]:
    """Whether a live run can start now, and if not the first thing that is missing or does not match."""
    plastics = tea_polymer_parameters.resolve_plastics_path()
    path = str(plastics) if plastics is not None else ""
    configured_python = bool(_configured_tea_python())
    worker_python = _tea_worker_python()
    if not configured_python and sys.version_info < (3, 12):
        return _unavailable(
            "python_version",
            "Live BioSTEAM execution requires Python 3.12 or newer. "
            f"This process is Python {platform.python_version()}. "
            "Build the worker environment with ./dissolve (.venv-tea: "
            "requirements-tea.txt, biosteam==2.52.17, thermosteam==0.52.16) "
            "or set DISSOLVE_TEA_PYTHON to one, and put unpublished plastics "
            "0.1.4 in vendor/plastics or DISSOLVE_PLASTICS_PATH. "
            "Public plastics 0.1.3 is incompatible.",
        )
    if configured_python and shutil.which(worker_python) is None:
        return _unavailable(
            "worker_interpreter_missing",
            f"{_TEA_WORKER_PYTHON_ENV} must identify an executable Python interpreter.",
        )
    if not path:
        return _unavailable(
            "plastics_path_required",
            "Set DISSOLVE_PLASTICS_PATH to the hash-verifiable unpublished plastics model root.",
        )
    known, model_error = _live_process_model_provenance(path)
    if model_error:
        reason, verified = _process_model_problem(known)
        return _unavailable(reason, model_error, verified, **known)
    cited, cited_error = _live_cited_package_provenance(path)
    known = {**known, **cited}
    if cited_error:
        return _unavailable(
            cited.get("unreadable_reason") or "cited_package_source_missing", cited_error, "unverifiable", **known,
        )
    try:
        expected_versions = _expected_live_runtime_versions()
    except RuntimeError as error:
        return _unavailable("cache_provenance_missing", str(error), "unverifiable", **known)
    known["expected_runtime_versions"] = expected_versions
    resolved_versions, probe_error = _probe_live_runtime_versions(worker_python)
    if probe_error:
        return _unavailable("worker_environment_probe_failed", probe_error, "unverifiable", **known)
    assert resolved_versions is not None
    known["resolved_runtime_versions"] = resolved_versions
    if not _python_meets_live_requirement(resolved_versions["python"]):
        return _unavailable(
            "python_version",
            "Live BioSTEAM execution requires Python 3.12 or newer. "
            f"DISSOLVE_TEA_PYTHON resolved Python {resolved_versions['python']}.",
            "mismatch", **known,
        )
    worker, worker_error = _tea_worker_source_provenance()
    known.update(worker)
    if worker_error:
        return _unavailable("worker_source_unreadable", worker_error, "unverifiable", **known)
    mismatches = [
        f"{name} expected {expected}, resolved {resolved_versions[name]}"
        for name, expected in expected_versions.items() if resolved_versions[name] != expected
    ]
    if mismatches:
        return _unavailable(
            "runtime_version_mismatch",
            "Live BioSTEAM dependency versions do not match the admitted TEA cache: " + "; ".join(mismatches) + ".",
            "mismatch", **known,
        )
    return _handshake_status(known)


# Live BioSTEAM never runs in this process. The 3.12 interpreter is a
# subprocess that runpy-executes tea_worker.py across a JSON boundary.
# Importing dissolve.tea_worker (or python -m dissolve.tea_worker) in that
# interpreter loads dissolve.__init__ → registry → thermodynamics → duckdb.
# ModuleNotFoundError: duckdb there is a wrong entry point, not a missing
# live-TEA dependency. duckdb belongs to the parent engine.
LIVE_TEA_EXECUTION_PATH = (
    "Live TEA is a two-environment path: this process never imports BioSTEAM; "
    "DISSOLVE_TEA_PYTHON runs src/dissolve/tea_worker.py as a subprocess via "
    "runpy (JSON boundary). Do not import dissolve.tea_worker or use "
    "python -m dissolve.tea_worker in that interpreter — that pulls the "
    "parent engine and fails with ModuleNotFoundError: duckdb, which is not "
    "a live-TEA dependency."
)


def _inspect_plastics_package(
    root: Optional[Path], layout: Optional[dict[str, Any]],
) -> tuple[Optional[frozenset[str]], Optional[tea_polymer_parameters.PackageInspectionError]]:
    """The chemicals the plastics package defines, and what stopped the inspection, if anything did."""
    if root is None:
        return None, None
    package_ids = None
    try:
        package_ids = tea_polymer_parameters.package_chemical_ids(root)
        tea_polymer_parameters.inspect_ready_claim_sources(root)
    except tea_polymer_parameters.PackageInspectionError as error:
        return package_ids, error
    except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as error:
        source = (layout or {}).get("property_package_path")
        return package_ids, tea_polymer_parameters.PackageInspectionError(Path(str(source)) if source else root, error)
    return package_ids, None


def _live_environment_problems(
    configured_python: str,
    plastics: str,
    layout: Optional[dict[str, Any]],
    inspection_error: Optional[Exception],
    status: dict[str, Any],
) -> list[str]:
    """Why live plants cannot run here, in the words the doctor prints."""
    why: list[str] = []
    if sys.version_info < (3, 12) and not configured_python:
        why.append(
            f"this process is Python {platform.python_version()}, "
            "which is below 3.12, there is no .venv-tea (./dissolve builds it), "
            "and DISSOLVE_TEA_PYTHON is unset"
        )
    elif configured_python and shutil.which(os.path.expanduser(configured_python)) is None:
        why.append(f"DISSOLVE_TEA_PYTHON={configured_python} is not an executable")
    if not plastics:
        why.append("the plastics model is not in vendor/plastics and DISSOLVE_PLASTICS_PATH is unset")
    elif layout is None or layout.get("layout") == "unrecognised":
        why.append(f"the plastics package is missing under {plastics}")
    elif layout.get("layout") == "inner_package_dir":
        why.append(
            "DISSOLVE_PLASTICS_PATH points at the inner package directory; "
            "set it to the parent so `import plastics.strap` works"
        )
    if inspection_error is not None:
        why.append(str(inspection_error))
    if not why and not status.get("available") and status.get("detail"):
        why.append(str(status["detail"]))
    return why


def live_environment_report() -> dict[str, Any]:
    """Diagnose the two-environment live TEA path without importing BioSTEAM.

    The default repo interpreter is 3.11; live execution needs 3.12 plus
    unpublished plastics 0.1.4. Doctor uses this so that fact is visible
    before anyone rediscovers it at the moment of failure.
    """
    status = live_engine_status()
    configured_python = _configured_tea_python()
    root = tea_polymer_parameters.resolve_plastics_path()
    plastics = str(root) if root is not None else ""
    layout = (
        tea_polymer_parameters.plastics_layout_diagnosis(root)
        if root is not None else None
    )
    package_ids, inspection_error = _inspect_plastics_package(root, layout)
    why = _live_environment_problems(configured_python, plastics, layout, inspection_error, status)
    reason = status.get("reason")
    available = bool(status.get("available")) and inspection_error is None
    if inspection_error is not None:
        reason = inspection_error.diagnostic_reason
    elif (
        reason == "python_version" and not configured_python
        and layout is not None and layout.get("layout") == "inner_package_dir"
    ):
        reason = "plastics_path_inner_package_dir"
    provenance = status.get("live_provenance") or {}
    return {
        "check_status": "pass" if available else "fail",
        "available": available,
        "reason": reason,
        "why_unavailable": None if available else "; ".join(why) or str(status.get("detail") or reason),
        "unavailable_reasons": why,
        "detail": status.get("detail"),
        "parent_python": platform.python_version(),
        "parent_meets_live_requirement": sys.version_info >= (3, 12),
        "live_requires_python": ">=3.12",
        "DISSOLVE_TEA_PYTHON": configured_python or None,
        "DISSOLVE_PLASTICS_PATH": plastics or None,
        "plastics_layout": layout,
        "package_chemical_id_count": None if package_ids is None else len(package_ids),
        "admitted_live_targets": list(tea_polymer_parameters.live_grid_targets()),
        "refused_grid_targets": sorted(
            name for name, row in tea_polymer_parameters.POLYMERS.items()
            if row.admission != tea_polymer_parameters.ADMISSION_LIVE
        ),
        "parameter_surface": "src/dissolve/tea_polymer_parameters.py",
        "execution_path": LIVE_TEA_EXECUTION_PATH,
        "child_handshake_ok": provenance.get("child_handshake_ok"),
        "child_handshake_error_type": provenance.get("child_handshake_error_type"),
        "live_engine": {
            key: status[key]
            for key in ("available", "reason", "detail")
            if key in status
        },
    }


LIVE_CHILD_HANDSHAKE_TARGET = "PU"
_LIVE_CHILD_HANDSHAKE_CACHE: dict[tuple[str, ...], dict[str, Any]] = {}


def _child_handshake_started(result: dict[str, Any]) -> bool:
    """True when the documented child started and wrote named JSON."""
    return (
        result.get("success") is False
        and result.get("error_type") == "unsupported_live_target"
        and str(result.get("target_plastic") or "").upper()
        == LIVE_CHILD_HANDSHAKE_TARGET
    )


def live_child_handshake(
    provenance: dict[str, Any],
    *,
    timeout_seconds: int = 30,
) -> dict[str, Any]:
    """Launch the exact runpy child readiness claims to be ready.

    A refused target binds bootstrap and JSON without BioSTEAM. Hashes
    and dependency probes are not a substitute: they declared the
    5c0f4be child ready while it died before writing JSON.
    """
    key = (
        _tea_worker_python(),
        str(provenance.get("worker_source_path") or ""),
        str(provenance.get("expected_worker_source_sha256") or ""),
        _configured_tea_python(),
        str(tea_polymer_parameters.resolve_plastics_path() or ""),
    )
    cached = _LIVE_CHILD_HANDSHAKE_CACHE.get(key)
    if cached is not None:
        return cached
    result = _launch_live_worker(
        {"target_plastic": LIVE_CHILD_HANDSHAKE_TARGET},
        timeout_seconds=timeout_seconds,
        environment=_tea_worker_environment(),
        provenance={
            "worker_source_path": provenance["worker_source_path"],
            "expected_worker_source_sha256": provenance[
                "expected_worker_source_sha256"
            ],
        },
    )
    if _child_handshake_started(result):
        _LIVE_CHILD_HANDSHAKE_CACHE[key] = result
    return result


# Execute the exact file whose digest the parent has admitted.
# ``-m dissolve.tea_worker`` imports the package registry first,
# leaking unrelated engine dependencies into the isolated TEA
# environment before the worker can reach its JSON boundary.
# Executing that file as a script is also unsafe: its package
# directory becomes sys.path[0] and shadows the scientific
# ``thermo`` package with the sibling dissolve module. A -c
# bootstrap keeps the source root as sys.path[0], while runpy
# still sets __file__ to the admitted path for the handshake.
LIVE_WORKER_RUNPY_BOOTSTRAP = (
    "import runpy,sys;"
    "worker_path=sys.argv.pop(1);"
    "runpy.run_path(worker_path,run_name='__main__')"
)


def live_worker_runpy_argv(
    worker_config: dict[str, Any],
    *,
    python: Optional[str] = None,
    worker_path: Optional[str] = None,
) -> list[str]:
    """Exact argv ``_launch_live_worker`` uses. Tests must reuse this.

    A refused target (PU) binds bootstrap and JSON without BioSTEAM.
    """
    return [
        python or _tea_worker_python(),
        "-c",
        LIVE_WORKER_RUNPY_BOOTSTRAP,
        worker_path or str(Path(str(tea_worker.__file__)).resolve()),
        json.dumps(worker_config),
    ]


def _launch_live_worker(
    worker_config: dict[str, Any],
    *,
    timeout_seconds: int,
    environment: dict[str, str],
    provenance: dict[str, Any],
) -> dict[str, Any]:
    """Run one fresh worker and verify its source handshake."""
    try:
        completed = subprocess.run(
            live_worker_runpy_argv(
                worker_config,
                worker_path=provenance["worker_source_path"],
            ),
            capture_output=True, text=True, timeout=timeout_seconds,
            env=environment,
            cwd=str(Path(__file__).resolve().parents[1]),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": "BioSTEAM subprocess timed out",
            "error_type": "timeout",
        }
    except OSError as error:
        return {
            "success": False,
            "error": f"BioSTEAM worker interpreter could not start: {error}",
            "error_type": "worker_interpreter_unavailable",
        }
    stdout = (completed.stdout or "")[:10_000_000]
    stderr = (completed.stderr or "")[-2_000:]
    try:
        result = json.loads(stdout)
    except json.JSONDecodeError:
        return {
            "success": False,
            "error": "BioSTEAM worker returned invalid JSON",
            "error_type": "invalid_worker_output",
            "stderr": stderr,
        }
    if result.get("success") is True:
        child_provenance = result.get("live_provenance") or {}
        child_worker_path = str(
            child_provenance.get("worker_source_path") or ""
        )
        child_worker_sha256 = str(
            child_provenance.get("worker_source_sha256") or ""
        ).casefold()
        expected_worker_path = provenance["worker_source_path"]
        expected_worker_sha256 = provenance["expected_worker_source_sha256"]
        if (
            child_provenance.get("status") != "verified"
            or child_worker_path != expected_worker_path
            or child_worker_sha256 != expected_worker_sha256
        ):
            return {
                "success": False,
                "error": (
                    "Live worker response did not bind to the parent worker "
                    "source: expected "
                    f"{expected_worker_path} ({expected_worker_sha256}), "
                    f"resolved {child_worker_path or '(missing)'} "
                    f"({child_worker_sha256 or '(missing)'})."
                ),
                "error_type": "worker_source_mismatch",
                "live_provenance": {
                    **provenance,
                    "status": "mismatch",
                    "resolved_worker_source_path": child_worker_path or None,
                    "resolved_worker_source_sha256": (
                        child_worker_sha256 or None
                    ),
                },
            }
    if completed.returncode and result.get("success") is not True:
        result.setdefault("stderr", stderr)
    result.setdefault("live_provenance", provenance)
    return result


def _live(config: dict[str, Any], timeout_seconds: int) -> dict[str, Any]:
    status = _checked_live_status()
    if not status["available"]:
        return {
            "success": False,
            "error": status["detail"],
            "error_type": status["reason"],
            **(
                {"live_provenance": status["live_provenance"]}
                if status.get("live_provenance") else {}
            ),
        }
    environment = _tea_worker_environment()
    provenance = status["live_provenance"]
    lca_application = _supplied_lca_application if "lca_cfs" in config else _governed_live_lca_application
    try:
        lca_cfs, factor_bases, transport_offsets, factor_provenance = lca_application(config)
    except (RuntimeError, ValueError) as error:
        return {
            "success": False,
            "error": str(error),
            "error_type": "lca_factor_basis_unavailable",
            "live_provenance": provenance,
        }
    worker_config = {
        **config,
        "lca_cfs": lca_cfs,
        "_lca_factor_bases": factor_bases,
        "_lca_factor_provenance": factor_provenance,
        "_lca_solvent_transport_offsets": transport_offsets,
        "_live_provenance_expectations": {
            "process_model_sha256": provenance[
                "expected_process_model_sha256"
            ],
            "worker_source_path": provenance["worker_source_path"],
            "worker_source_sha256": provenance[
                "expected_worker_source_sha256"
            ],
            "runtime_versions": provenance["expected_runtime_versions"],
            "cited_package_sha256": {
                name: str(
                    ((provenance.get("cited_package_sources") or {}).get(name) or {})
                    .get("sha256") or ""
                )
                for name in tea_polymer_parameters.CITED_STRAP_SOURCE_NAMES
            },
        },
    }
    result = _launch_live_worker(
        worker_config,
        timeout_seconds=timeout_seconds,
        environment=environment,
        provenance=provenance,
    )
    gap_kind = str(
        (result.get("solvent_model_gap") or {}).get("kind") or ""
    )
    admitted_engine = str(
        config.get("_admitted_engine_solvent") or ""
    ).strip()
    if (
        gap_kind in {"invalid_engine_alias", "engine_identity_not_recognized"}
        and admitted_engine
    ):
        retry_config = {
            **worker_config,
            "_engine_solvent": admitted_engine,
            "_allow_cas_safe_alias": True,
            "_solvent_identity_retry": True,
        }
        result = _launch_live_worker(
            retry_config,
            timeout_seconds=timeout_seconds,
            environment=environment,
            provenance=provenance,
        )
        result["solvent_identity_retry"] = {
            "trigger": gap_kind,
            "initial_engine_solvent": config.get("_engine_solvent"),
            "admitted_engine_solvent": admitted_engine,
        }
    return result


#: Where the running tool call keeps the live engine's status once it was found working; None outside a tool call.
_LIVE_CHECK: ContextVar[dict[str, Any] | None] = ContextVar("live_tea_check", default=None)


@contextmanager
def one_live_check() -> Iterator[None]:
    """Within the block, or the function it decorates, a live engine found working is not checked again.

    The check hashes the process model and starts the worker's interpreter, and one tool call can ask about dozens of
    plants. Every tool call checks anew, and each simulation still verifies the sources and versions it runs on."""
    if _LIVE_CHECK.get() is not None:
        yield
        return
    token = _LIVE_CHECK.set({})
    try:
        yield
    finally:
        _LIVE_CHECK.reset(token)


def _checked_live_status() -> dict[str, Any]:
    """live_engine_status(), or what it said earlier in this tool call if the engine worked then."""
    held = _LIVE_CHECK.get()
    if held:
        return copy.deepcopy(held)
    status = live_engine_status()
    if held is not None and status.get("available"):
        held.update(copy.deepcopy(status))
    return status


def _require_live_parameter_standing(
    result: dict[str, Any], config: dict[str, Any],
) -> dict[str, Any]:
    """Refuse to serve a live number whose process standing is missing.

    The parameter surface is the authority, not the worker's word.
    Overlay standing from the table on every live success. A provisional
    result without ``process_parameter_status`` is not served — same
    shape as gate_tea (number + standing) and D-8 (structural flag).
    """
    polymer = str(
        config.get("target_plastic") or result.get("target_plastic") or ""
    )
    row = tea_polymer_parameters.polymer_row(polymer)
    if row is None or row.admission != tea_polymer_parameters.ADMISSION_LIVE:
        result.update({
            "success": False,
            "error": (
                "Live TEA produced a number for a polymer that is not "
                "admitted on the parameter surface; refusing to serve it."
            ),
            "error_type": "live_parameter_standing_missing",
        })
        result.pop("tea", None)
        return result
    solvent = str(
        result.get("engine_solvent")
        or config.get("solvent")
        or result.get("solvent")
        or ""
    )
    attached = tea_polymer_parameters.attach_live_parameter_standing(
        result,
        row,
        solvent=solvent,
        config=config,
        plastics_root=tea_polymer_parameters.resolve_plastics_path(),
    )
    if (
        attached.get("can_cite_as_validated_process") is False
        and not attached.get("process_parameter_status")
    ):
        attached.update({
            "success": False,
            "error": (
                "Live TEA produced a provisional number without "
                "process_parameter_status; refusing to serve an unlabelled "
                "result."
            ),
            "error_type": "live_parameter_standing_missing",
        })
        attached.pop("tea", None)
    return attached
