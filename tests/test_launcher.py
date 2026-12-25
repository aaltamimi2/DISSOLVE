"""The launcher `dissolve`, run on a copy with a stand-in uv: nothing is installed or downloaded."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("OPENROUTER_API_KEY", "GOOGLE_API_KEY", "ANTHROPIC_API_KEY", "META_MUSE_API_KEY")
SETTINGS = ("PATH", "DISSOLVE_NO_OPEN")
# "uv venv ... DIR" makes the environment; every call is logged
_UV = """#!/bin/bash
echo "$*" >> "$LOG"
[ -z "${UV_FAILS:-}" ] || [ "$1" != pip ] || exit 1
[ "$1" != venv ] || { mkdir -p "${@: -1}/bin"; printf '#!/bin/bash\\n' > "${@: -1}/bin/python"; chmod +x "${@: -1}/bin/python"; }
"""


@pytest.fixture
def launch(tmp_path):
    """Runs the launcher with the given environment. Returns what it did with uv, the keys the CLI got, and its messages."""
    clone, log = tmp_path / "clone", tmp_path / "uv.log"
    for folder in (clone / ".venv" / "bin", tmp_path / "bin", tmp_path / "home" / ".dissolve"):
        folder.mkdir(parents=True)
    for name in ("dissolve", "requirements-tea.txt"):
        shutil.copy(ROOT / name, clone / name)
    stand_ins = {tmp_path / "bin" / "uv": _UV, clone / ".venv/bin/python": "#!/bin/bash\n",
                 clone / ".venv/bin/dissolve": "#!/bin/bash\nenv\n"}
    for path, text in stand_ins.items():
        path.write_text(text)
        path.chmod(0o755)

    def run(**env):
        log.write_text("")
        env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path / "home"), "LOG": str(log), **env}
        done = subprocess.run(["bash", str(clone / "dissolve")], capture_output=True, text=True,
                              env={name: value for name, value in env.items() if value is not None})
        assert done.returncode in (0, 1 if "UV_FAILS" in env else 0), done.stderr
        shown = dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)
        run.uv = log.read_text().splitlines()
        did = [line.split()[0] for line in run.uv]
        run.settings = {key: shown.get(key) for key in SETTINGS}
        return did, {key: shown[key] for key in KEYS if key in shown}, done.stderr
    run.clone, run.credentials = clone, tmp_path / "home" / ".dissolve" / "credentials.env"
    return run


def test_the_tea_environment_follows_its_pins(launch):
    """It is built when it is missing and updated when requirements-tea.txt changes, and left alone otherwise."""
    pins, tea = launch.clone / "requirements-tea.txt", launch.clone / ".venv-tea"
    assert launch()[0] == ["sync", "venv", "pip"]
    assert launch()[0] == ["sync"]
    pins.write_text(pins.read_text() + "chemicals==1.5.3\n")
    did, _keys, said = launch(UV_FAILS="1")
    assert did == ["sync", "pip"] and "live-TEA" in said
    assert launch()[0] == ["sync", "pip"]  # an install that failed is tried again
    assert launch()[0] == ["sync"]
    shutil.rmtree(tea)
    assert launch()[0] == ["sync", "venv", "pip"]


def test_the_int8_encoder_brings_its_runtime(launch):
    for encoder, extra in (({}, ""), ({"DISSOLVE_BGE_ONNX_INT8": "/models/a b.onnx"}, " --extra rag90")):
        launch(**encoder)
        assert launch.uv[0] == f"sync --project {launch.clone} --locked --quiet{extra}"


def test_the_credentials_file_fills_in_what_is_not_exported(launch):
    launch.credentials.write_text("# keys\nOPENROUTER_API_KEY=file-router\nexport GOOGLE_API_KEY='file google'\n"
                                  "PATH=$PATH:/opt/orca\nDISSOLVE_NO_OPEN=file\n")
    both = {"OPENROUTER_API_KEY": "file-router", "GOOGLE_API_KEY": "file google"}
    assert launch()[1] == both
    assert launch.settings["PATH"].endswith(":/opt/orca") and launch.settings["DISSOLVE_NO_OPEN"] == "file"
    assert launch(OPENROUTER_API_KEY="mine")[1] == {**both, "OPENROUTER_API_KEY": "mine"}
    assert launch(OPENROUTER_API_KEY="", GOOGLE_API_KEY="it's $mine\n too")[1] == {**both, "GOOGLE_API_KEY": "it's $mine"}
    assert launch(ANTHROPIC_API_KEY="mine")[1] == {**both, "ANTHROPIC_API_KEY": "mine"}
    launch(DISSOLVE_NO_OPEN="mine")
    assert launch.settings["DISSOLVE_NO_OPEN"] == "mine"


def test_an_odd_credentials_file_or_a_missing_home_does_not_stop_the_start(launch):
    for odd in ("[ -d /no/such/orca ] && export ORCA_BIN=/no/such/orca\n", "\r\n", "DISSOLVE_NO_OPEN=ab$undefined\n", "X='open\n"):
        launch.credentials.write_text("GOOGLE_API_KEY=file\n" + odd)
        assert launch(OPENROUTER_API_KEY="mine")[1] == {"OPENROUTER_API_KEY": "mine", "GOOGLE_API_KEY": "file"}, odd
    assert launch(OPENROUTER_API_KEY="mine", HOME=None)[0] == ["sync"]


def test_a_missing_key_is_said_only_when_there_is_none(launch):
    assert "no model key" in launch()[2]
    for key in KEYS:
        did, keys, said = launch(**{key: "mine"})
        assert (keys, "no model key" in said) == ({key: "mine"}, False)
