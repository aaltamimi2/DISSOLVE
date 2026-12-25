"""Blocks for what a test must never start. They sit below the code under test, in the standard library, so code that
moves or is renamed cannot slip past them. Tools turn many exceptions into an error answer, so each block also returns
the list of attempts: a test must check that the list is empty."""
from __future__ import annotations

import socket
import subprocess

import pytest
from standin_tea import patch_everywhere

from dissolve import tea


def block_processes(monkeypatch) -> list:
    """No process starts (live TEA, ORCA and openCOSMO-RS each run in one). Returns the commands that were tried."""
    attempts: list = []

    def blocked(command, *_args, **_kwargs):
        attempts.append(command)
        raise AssertionError(f"this test must not start a process: {command}")

    monkeypatch.setattr(subprocess, "Popen", blocked)
    return attempts


def block_network(monkeypatch) -> list:
    """No connection opens and no host name is looked up. Returns the hosts that were tried."""
    attempts: list = []

    def blocked(*address, **_kwargs):
        attempts.append(address[:2])
        raise AssertionError(f"this test must not use the network: {address[:2]}")

    monkeypatch.setattr(socket, "getaddrinfo", blocked)
    monkeypatch.setattr(socket.socket, "connect", lambda _socket, address: blocked(address))
    return attempts


def block_conformers(monkeypatch) -> list:
    """No 3D structure is embedded, the first step of a quantum chemistry run. Returns the molecules that were tried."""
    pytest.importorskip("rdkit")
    from rdkit.Chem import AllChem, rdDistGeom

    attempts: list = []

    def blocked(molecule, *_args, **_kwargs):
        attempts.append(molecule)
        raise AssertionError("this test must not embed a 3D structure")

    for module in (AllChem, rdDistGeom):
        for name in ("EmbedMolecule", "EmbedMultipleConfs"):
            monkeypatch.setattr(module, name, blocked)
    return attempts


def forbid_live_tea(monkeypatch) -> None:
    """A stored TEA answer may ask neither the live engine nor the one default record of a polymer and solvent."""
    def forbidden(*_args, **_kwargs):
        raise AssertionError("a stored TEA answer must not start BioSTEAM")

    patch_everywhere(monkeypatch, tea, "_live", forbidden)
    patch_everywhere(monkeypatch, tea, "_record_for_pair", forbidden)
