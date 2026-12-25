"""Shared by the tools that draw their own figures: where saved requests go, which Python can draw, and showing the result.

The agent's .venv does not include matplotlib, so a figure is drawn by the first Python on the machine that has it; the .venv-tea
that ./dissolve builds is one. Opening the figure in the user's viewer can be switched off with DISSOLVE_NO_OPEN (the tests do).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

from .tea_live import _REPO_TEA_PYTHON

RESULTS_DIR_ENV = "DISSOLVE_PATHWAY_RESULTS_DIR"


def _matplotlib_here() -> bool:
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        return False
    return True


@lru_cache(maxsize=1)
def _python_with_matplotlib() -> str | None:
    """A Python on this machine that can draw the figure: the agent's own, else the first one found with matplotlib."""
    if _matplotlib_here():
        return sys.executable
    for name in ("python3", "python", str(_REPO_TEA_PYTHON)):
        exe = shutil.which(name)
        if exe and subprocess.run([exe, "-c", "import matplotlib"], capture_output=True).returncode == 0:
            return exe
    return None


def _open_file(path: Path) -> bool:
    """Show a file in the user's default viewer. Never raises; False when it could not be opened."""
    if os.environ.get("DISSOLVE_NO_OPEN"):
        return False
    try:
        if sys.platform == "darwin":
            command = ["open", str(path)]
        elif sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
            return True
        else:
            command = ["xdg-open", str(path)]
        return subprocess.run(command, capture_output=True, timeout=15).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


#: A deployment with no place for figure files (the hosted site) sets DISSOLVE_PATHWAY_FIGURES=off: the pathway and tornado
#: tools then save no figure data and draw nothing, and say so. Everything else in their answers is unchanged.
FIGURES_ENV = "DISSOLVE_PATHWAY_FIGURES"
FIGURES_OFF_NOTE = ("figures are switched off on this deployment, so nothing was saved or drawn; a local DISSOLVE install "
                    "draws them")


def figures_switched_off() -> bool:
    return (os.environ.get(FIGURES_ENV) or "").strip().casefold() in {"off", "0", "false", "no"}


def _results_dir() -> Path:
    """The folder saved requests and their figures go to."""
    return Path(os.environ.get(RESULTS_DIR_ENV) or Path.home() / ".dissolve" / "pathway_results")


def save_snapshot(prefix: str, latest: str, payload: dict[str, Any]) -> str | None:
    """Save a request for drawing, under a time-stamped name of its own and as ``latest``.

    Returns the path of the time-stamped file, or None when figures are off or the folder cannot be written: a plotting aid
    must never fail the analysis.
    """
    if figures_switched_off():
        return None
    try:
        directory = _results_dir()
        directory.mkdir(parents=True, exist_ok=True)
        text = json.dumps(payload, indent=1, default=str)
        snapshot = directory / f"{prefix}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
        snapshot.write_text(text)
        (directory / latest).write_text(text)
        return str(snapshot)
    except (OSError, ValueError):
        return None


def draw_saved(data_file: str | None, suffix: str, draw: Callable[[Path, Path], Any], module_file: str,
               flags: Sequence[str] = (), *, by_hand: str = "") -> tuple[Path | None, str]:
    """Draw a saved request into a file beside it, named with ``suffix``, with a Python that has matplotlib: by calling ``draw``
    in this process when it can, else by running the plotting module's file with ``flags`` in another Python.

    Returns the figure and an empty note, or None and the reason nothing was drawn. ``by_hand`` ends the note that asks for
    matplotlib with another way to get the figure.
    """
    if figures_switched_off():
        return None, FIGURES_OFF_NOTE
    if not data_file:
        return None, "the results folder could not be written, so nothing was drawn"
    source = Path(data_file)
    figure = source.with_name(f"{source.stem}{suffix}")
    exe = _python_with_matplotlib()
    if exe is None:
        return None, ("no Python with matplotlib was found: install it (python3 -m pip install matplotlib) and ask again"
                      + by_hand)
    try:
        if exe == sys.executable:
            draw(source, figure)
            return figure, ""
        done = subprocess.run([exe, module_file, str(source), "--out", str(figure), *flags], capture_output=True, text=True,
                              timeout=180)
        if done.returncode != 0:
            return None, f"the plot could not be drawn: {done.stderr.strip()[-300:]}"
    except Exception as error:  # a plotting aid must never fail the analysis
        return None, f"the plot could not be drawn: {type(error).__name__}: {error}"
    return figure, ""
