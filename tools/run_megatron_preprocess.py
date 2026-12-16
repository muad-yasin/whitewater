#!/usr/bin/env python3
"""Run Megatron-LM core_v0.20.0 tools/preprocess_data.py unchanged as an
external subprocess, with the Python 3.14 torch.compile shim already loaded by
PYTHONPATH sitecustomize."""
import runpy, sys
from pathlib import Path
repo = Path(__file__).resolve().parents[1] / ".deps" / "Megatron-LM"
sys.path.insert(0, str(repo))
sys.argv[0] = str(repo / "tools" / "preprocess_data.py")
runpy.run_path(str(repo / "tools" / "preprocess_data.py"), run_name="__main__")
