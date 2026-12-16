from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

WORK = ROOT / ".work" / "tests"


def fresh_dir(name: str) -> Path:
    p = WORK / name
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    return p


def hand_table() -> dict:
    return json.loads((ROOT / "fixture" / "hand_table.json").read_text())
