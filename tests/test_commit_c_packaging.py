"""Commit C packaging checks: numpy dependency declared and wheel metadata."""
from __future__ import annotations

import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

from conftest import ROOT, fresh_dir


def test_pyproject_declares_numpy_dependency():
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    deps = data["project"].get("dependencies", [])
    assert any(dep.split(">=")[0].split("==")[0].strip() == "numpy" for dep in deps), deps


def test_wheel_metadata_declares_numpy():
    work = fresh_dir("commitC_wheel")
    r = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(ROOT), "--no-deps",
         "--wheel-dir", str(work)],
        cwd=str(ROOT), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1000:]
    wheels = list(work.glob("waterwhite-*.whl"))
    assert len(wheels) == 1
    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
        assert "waterwhite/join.py" in names
        assert "waterwhite/tokenization.py" in names
        meta_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
        metadata = zf.read(meta_name).decode()
    assert "Requires-Dist: numpy" in metadata, metadata[-800:]
