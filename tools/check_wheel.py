#!/usr/bin/env python3
"""Commit C clean-wheel test: build wheel, install in fresh venv, exercise
waterwhite.join and waterwhite.tokenization on real indexed data."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".work" / "wheel_test"
PYCODE = r'''
import json, sys, tempfile
from pathlib import Path
import numpy
from waterwhite.tokenization import write_megatron_indexed, read_megatron_indexed
from waterwhite.join import (replay_segment_settings, save_arrays, digest_arrays,
                             CacheSet, build_blending_indices)
work = Path(tempfile.mkdtemp())
# Real indexed shard data: three documents with distinct token lengths.
bin1, idx1 = work / "s1.bin", work / "s1.idx"
bin2, idx2 = work / "s2.bin", work / "s2.idx"
write_megatron_indexed(bin1, idx1, [[1, 2, 3, 4, 5] + [0], [6, 7, 8] + [0], [9] * 7 + [0]])
write_megatron_indexed(bin2, idx2, [[10, 11] + [0], [12, 13, 14, 15] + [0]])
docs = read_megatron_indexed(bin1, idx1)
assert len(docs.tokens) == 3
assert docs.token_starts == [0, 6, 10] and docs.token_ends == [6, 10, 18]
settings = {
  "sequence_length": 4, "add_extra_token_to_sequence": 1,
  "random_seed": 7,
  "shards": [
    {"shard_id": "s1", "idx_path": str(idx1), "num_samples": 6},
    {"shard_id": "s2", "idx_path": str(idx2), "num_samples": 6},
  ],
  "blend": {"weights": [0.5, 0.5], "size": 6},
}
arrays = replay_segment_settings(settings, {"s1": str(idx1), "s2": str(idx2)})
assert "datasets/s1/document_index.npy" in arrays
assert "blend/dataset_index.npy" in arrays
paths = save_arrays(arrays, work / "cache")
cs = CacheSet(paths)
rows = cs.resolve_sample(settings, ["s1", "s2"], 0)
assert rows and all(r["token_end"] > r["token_start"] for r in rows)
di, dsi = build_blending_indices([0.5, 0.5], 6)
assert len(di) == 6 and len(dsi) == 6
digests = digest_arrays(arrays)
assert all(len(v) == 64 for v in digests.values())
print(json.dumps({"ok": True, "numpy": numpy.__version__,
                  "roles": len(digests), "sample0": rows}))
'''


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    dist = WORK / "dist"
    dist.mkdir()
    env = {**os.environ, "PYTHONPATH": ""}
    # Build the wheel with the project's declared setuptools backend.
    r = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", str(ROOT), "--no-deps",
         "--wheel-dir", str(dist)],
        cwd=str(ROOT), env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    wheels = list(dist.glob("waterwhite-*.whl"))
    assert len(wheels) == 1, wheels
    wheel = wheels[0]
    with zipfile.ZipFile(wheel) as zf:
        metadata_name = next(n for n in zf.namelist()
                             if n.endswith(".dist-info/METADATA"))
        metadata = zf.read(metadata_name).decode()
    assert "Requires-Dist: numpy" in metadata, metadata[-1000:]
    # Fresh venv, no system site packages; install wheel + declared deps.
    venv_dir = WORK / "venv"
    v = subprocess.run([sys.executable, "-m", "venv", str(venv_dir)],
                       capture_output=True, text=True)
    assert v.returncode == 0, v.stderr
    vpy = venv_dir / "bin" / "python"
    inst = subprocess.run(
        [str(vpy), "-m", "pip", "install", str(wheel)],
        capture_output=True, text=True)
    assert inst.returncode == 0, (inst.stdout[-1000:], inst.stderr[-2000:])
    # Import and exercise real indexed data from inside the fresh venv.
    run = subprocess.run([str(vpy), "-c", PYCODE],
                         capture_output=True, text=True)
    assert run.returncode == 0, (run.stdout[-1000:], run.stderr[-2000:])
    result = {
        "wheel": wheel.name,
        "metadata_requires_numpy": True,
        "venv": str(venv_dir.relative_to(ROOT)),
        "exercise": json.loads(run.stdout.strip().splitlines()[-1]),
        "all_passed": True,
    }
    (WORK / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
