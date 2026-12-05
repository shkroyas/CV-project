"""Checks how the Makefile picks up laptop settings (no GPU, no internet, no packages). Run:
    python tests/test_make_env.py

- a filled value in .env reaches the scripts make runs
- a blank value in .env is not exported (an empty NEPALINOTE_WORK would make the pipeline write into the cwd)
- a blank value in .env does not hide a value already exported in the shell
- secrets are reported as set/missing by `make env`, never printed
- `make help` still lists only the Makefile's targets when .env exists
- PY defaults to the project's .venv python (absolute path, recipes `cd pipeline`) and to python3 without one
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET = "hf_TESTVALUEdoNotPrint"


def run_make(tmp: Path, env_file: str | None, extra_env: dict | None = None, venv: bool = False) -> str:
    shutil.copy(ROOT / "Makefile", tmp / "Makefile")
    (tmp / ".env").unlink(missing_ok=True)
    if env_file is not None:
        (tmp / ".env").write_text(env_file)
    shutil.rmtree(tmp / ".venv", ignore_errors=True)
    if venv:
        (tmp / ".venv" / "bin").mkdir(parents=True)
        (tmp / ".venv" / "bin" / "python").write_text("")
    env = {k: v for k, v in os.environ.items()
           if k not in ("HF_TOKEN", "WANDB_API_KEY", "WANDB_ENTITY", "NEPALINOTE_WORK", "PY")}
    env.update(extra_env or {})
    out = subprocess.run(["make", "-s", "env"], cwd=tmp, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout


def line(out: str, key: str) -> str:
    for ln in out.splitlines():
        if ln.startswith(key + ":"):
            return ln.split(":", 1)[1].strip()
    raise AssertionError(f"`make env` printed no '{key}:' line:\n{out}")


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="notecheck_make_"))
    try:
        filled = f"HF_TOKEN={SECRET}\nWANDB_ENTITY=team-x\nNEPALINOTE_WORK=/data/My Drive/notecheck_work\n"
        out = run_make(tmp, filled)
        assert SECRET not in out, "make env printed a secret"
        assert line(out, "HF_TOKEN") == "set", out
        assert line(out, "WANDB_API_KEY") == "missing", out
        assert line(out, "WANDB_ENTITY") == "set", out
        assert line(out, "NEPALINOTE_WORK") == "/data/My Drive/notecheck_work", out

        blank = "HF_TOKEN=\nWANDB_API_KEY=\nWANDB_ENTITY=\nNEPALINOTE_WORK=\n"
        out = run_make(tmp, blank)
        assert line(out, "HF_TOKEN") == "missing", out
        assert line(out, "NEPALINOTE_WORK") == "(unset: pipeline uses work/)", out

        out = run_make(tmp, blank, {"NEPALINOTE_WORK": "/from/shell", "HF_TOKEN": SECRET})
        assert line(out, "NEPALINOTE_WORK") == "/from/shell", out
        assert line(out, "HF_TOKEN") == "set", out
        helptext = subprocess.run(["make", "-s", "help"], cwd=tmp, capture_output=True, text=True).stdout
        assert helptext.startswith("help\t"), f"make help lists other files' lines:\n{helptext}"

        out = run_make(tmp, None)
        assert line(out, "PY") == "python3", out
        out = run_make(tmp, None, venv=True)
        assert line(out, "PY") == str(tmp / ".venv" / "bin" / "python"), out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("make env checks OK (.env loading, blank values, secrets hidden, PY selection)")


if __name__ == "__main__":
    main()
