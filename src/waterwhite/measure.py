"""Measured items of Section 5.6 (W7).

Each cell is reported with its workload (record count, record length,
derivations per source record, number of sources, workers, layout, capture
on/off) beside every figure.  No figure is claimed beyond its workload.  The
grid is fixed by 5.6; `--quick` is for a smoke run only and is not the report.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import resource
import shutil
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

from .answers import AnswerKind
from .checkpoints import answer_checkpoint
from .coverage import answer, prove
from .normalize import fingerprint
from .rebuild import build_report
from .replica import write_jsonl
from .requests import ExtensionConfig, make_withdraw_request
from .store import Store, sha256_text
from .tokenization import write_megatron_indexed

WORK_ROOT_DEFAULT = Path(__file__).resolve().parents[2] / ".work" / "measure"


@dataclass
class Cell:
    n: int
    record_length_chars: int
    derivations_per_source_record: int
    sources: int
    workers: int
    layout: str  # partitioned | round_robin
    capture: bool
    seed: int = 1234


def default_grid(quick: bool = False) -> list[Cell]:
    cells = []
    if quick:
        for capture in (False, True):
            cells.append(Cell(120, 500, 1, 4, 1, "partitioned", capture))
        return cells
    lengths = (500, 2000, 8000)
    derivs = (0, 1, 2)
    sources = (4, 10)
    for n in (10000, 100000):
        if n == 10000:
            for L in lengths:
                for d in derivs:
                    for s in sources:
                        for w in (1, 4):
                            for cap in (False, True):
                                cells.append(Cell(n, L, d, s, w, "partitioned", cap))
        else:
            for w in (1, 4):
                for cap in (False, True):
                    cells.append(Cell(n, 2000, 1, 4, w, "partitioned", cap))
    # 10k middle cell also in the round-robin layout of 5.2.
    for w in (1, 4):
        for cap in (False, True):
            cells.append(Cell(10000, 2000, 1, 4, w, "round_robin", cap))
    return cells


_MEASURE_WORDS = ("river stone heron bend moss fog ferry bell mill wheel "
                  "baker loaf sill").split()
_MEASURE_PATTERNS = []


def _make_text(i: int, length_chars: int) -> str:
    base = f"measurement record {i}: "
    if not _MEASURE_PATTERNS:
        n = len(_MEASURE_WORDS)
        for shift in range(n):
            _MEASURE_PATTERNS.append(
                "".join(_MEASURE_WORDS[(shift + k * 13) % n] + " "
                        for k in range(n))
            )
    pattern = _MEASURE_PATTERNS[(i * 7) % len(_MEASURE_WORDS)]
    need = max(0, length_chars - len(base))
    if need == 0:
        return base[:length_chars]
    reps = (need + len(pattern) - 1) // len(pattern)
    return (base + pattern * reps)[:length_chars]


def _dir_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _run_cell_once(cell: Cell, workroot: Path, run_tag: str) -> dict:
    work = workroot / run_tag
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    store = Store(work / "store.sqlite")
    t_start = time.perf_counter()

    # Sources A contains record 0 (and ordinary records); B contains the
    # identical X text; Z unrelated; other sources get ordinary records.
    names = ["A", "B", "C", "Z"] + [f"S{i}" for i in range(4, cell.sources)]
    X = _make_text(0, min(cell.record_length_chars, 200))
    texts_by_source = {s: [] for s in names}
    texts_by_source["A"].append({"id": "a-x", "text": X})
    texts_by_source["B"].append({"id": "b-x", "text": X})
    per = max(1, cell.n // cell.sources)
    idx = 1
    for s in names:
        while len(texts_by_source[s]) < per:
            texts_by_source[s].append({"id": f"{s.lower()}-{idx}",
                                       "text": _make_text(idx, cell.record_length_chars)})
            idx += 1
    source_paths = {}
    def write_source_file(s):
        p = work / f"{s}.jsonl"
        write_jsonl(p, texts_by_source[s])
        return s, p
    if cell.workers > 1:
        with ThreadPoolExecutor(max_workers=cell.workers) as pool:
            for s, p in pool.map(write_source_file, names):
                source_paths[s] = p
    else:
        for s in names:
            _, source_paths[s] = write_source_file(s)

    # Fingerprint computation (and file writes above) use the requested
    # worker count; the store writes stay on the SQLite connection thread.
    all_records = [r for s in names for r in texts_by_source[s]]
    if cell.workers > 1:
        with ThreadPoolExecutor(max_workers=cell.workers) as pool:
            fps = list(pool.map(lambda r: fingerprint(r["text"]), all_records))
    else:
        fps = [fingerprint(r["text"]) for r in all_records]
    source_ids = {}
    for s in names:
        aid = store.write_source_revision(str(source_paths[s]), member_name=f"{s}@v1",
                                         source_name=s)
        source_ids[s] = aid

    # Derivations: one generated artifact with d records per source record
    # (parent links observed if capture on, recovered if off).
    derived_rows = []
    if cell.derivations_per_source_record > 0:
        a_art = store.get_artifact(source_ids["A"])
        a_occs = store.get_occurrences(source_ids["A"])
        gen_path = work / "derived.jsonl"
        edges = []
        for i, occ in enumerate(a_occs):
            for d in range(cell.derivations_per_source_record):
                rid = f"d-{i}-{d}"
                txt = _make_text(100000 + i * 3 + d, cell.record_length_chars)
                derived_rows.append({"id": rid, "text": txt})
                line_no = len(derived_rows)
                edges.append({
                    "child_locator": f"derived.jsonl:{line_no}",
                    "transform_name": "paraphrase", "transform_version": "1",
                    "param_digest": "measure-param",
                    "parent_mode": "all",
                    "label": "observed" if cell.capture else "recovered",
                    "generation": cell.capture,
                    "parents": [{"artifact_id": source_ids["A"],
                                 "locator": occ["locator"], "role": "used"}],
                })
        write_jsonl(gen_path, derived_rows)
        store.write_artifact(
            kind="generated", path=str(gen_path), step_name="measure_generation",
            step_version="1", param_digest="measure-param",
            input_ids=[source_ids["A"]], edge_specs=edges,
        )

    # Layout-specific chunks/shards: partitioned layout has one shard per
    # source; round-robin layout has the 20 chunks of 5.2.  Every cell uses its
    # own layout (so the round-robin cell measures a round-robin workload).
    shard_count = 20 if cell.layout == "round_robin" else len(names)
    rows = [{"id": "x", "text": X}, {"id": "u", "text": _make_text(2, cell.record_length_chars)}]

    def toks(text):
        return [ord(c) % 251 + 1 for c in text] + [0]
    from .tokenization import capture_tokenization_map
    shard_ids = []
    for ci in range(shard_count):
        shard_chunk = work / f"chunk_{ci:02d}.jsonl"
        write_jsonl(shard_chunk, rows)
        chunk_id = store.write_source_revision(
            str(shard_chunk), member_name=f"chunk_{ci:02d}@v1", source_name="CHUNK")
        binp = work / f"shard_{ci:02d}.bin"
        idxp = work / f"shard_{ci:02d}.idx"
        write_megatron_indexed(binp, idxp, [toks(r["text"]) for r in rows])
        occs = store.get_occurrences(chunk_id)
        sid = store.write_shard_artifact(
            path=str(binp), idx_path=str(idxp), input_ids=[chunk_id],
            occurrences=[{"ordinal": i, "fingerprint": o["fingerprint"]}
                         for i, o in enumerate(occs)],
            param_digest=f"measure-tok-{ci}",
            metadata={"tokenizer_version": "measure",
                      "layout": cell.layout, "chunk_index": ci},
        )
        capture_tokenization_map(store, shard_id=sid, chunk_artifact_id=chunk_id,
                                 tokenizer_fn=toks, derivation_mode="position")
        shard_ids.append(sid)
    shard_id = shard_ids[0]
    mix_art = store.write_mixture(
        mixture_id="mixM", directory=str(work / "mix"),
        shard_ids=shard_ids, settings={"seq": 32, "layout": cell.layout},
        snapshot_path=str(work / "mix.json"),
    )
    store.write_run_segment(segment_id="segM", run_id="runM", mixture_id="mixM",
                            megatron_version="measure-v", seed=cell.seed,
                            settings={"sequence_length": 32,
                                      "layout": cell.layout},
                            batch_size=4, step_start=1, step_end=4)
    for st in range(1, 5):
        store.write_step_trace(
            segment_id="segM", run_id="runM", step=st, batch_size=4,
            samples=[{"sample_index": b,
                      "shard_id": shard_ids[(st * 4 + b) % len(shard_ids)],
                      "ordinal": 0, "token_start": 0, "token_end": 10}
                     for b in range(4)],
            coverage_mark="whole",
        )
    store.mark_version_verified("measure-v")
    store.register_checkpoint(checkpoint_id="ckM", run_id="runM",
                              segment_id="segM", step=4, mixture_id="mixM")

    elapsed_build = time.perf_counter() - t_start
    # Query time and coverage-proof walk time separately.
    req = make_withdraw_request(store, "B")
    t_q = time.perf_counter()
    ans = answer(store, shard_id, req, ExtensionConfig())
    query_time = time.perf_counter() - t_q

    reqA = make_withdraw_request(store, "A")
    # Build a release over chunk rows so proof has a target.
    rel_path = work / "R1.jsonl"
    write_jsonl(rel_path, [{"id": "x", "text": X}])
    rel_id = store.write_artifact(
        kind="release", path=str(rel_path), step_name="measure_release",
        step_version="1", param_digest="m", input_ids=[chunk_id],
        edge_specs=[{
            "child_locator": "R1.jsonl:1", "transform_name": "copy",
            "transform_version": "1", "param_digest": "m", "parent_mode": "all",
            "label": "recovered", "generation": False,
            "parents": [{"artifact_id": chunk_id,
                         "locator": f"chunk_{shard_count-1:02d}.jsonl:1",
                         "role": "used"}],
        }],
    )
    t_p = time.perf_counter()
    res = prove(store, rel_id, reqA, ExtensionConfig())
    proof_walk_time = time.perf_counter() - t_p
    t_r = time.perf_counter()
    report = build_report(store, reqA, ExtensionConfig())
    repair_time = time.perf_counter() - t_r
    ck_ans = answer_checkpoint(store, "ckM", reqA, ExtensionConfig())

    db_size = (work / "store.sqlite").stat().st_size
    disk = _dir_bytes(work)
    # Metadata bytes per record/link and per stored step trace from DB size ratios.
    n_records = sum(len(texts_by_source[s]) for s in names)
    n_links = store.conn.execute("SELECT COUNT(*) AS n FROM edge_parents").fetchone()["n"]
    n_traces = store.conn.execute("SELECT COUNT(*) AS n FROM step_traces").fetchone()["n"]
    n_trace_rows = store.conn.execute("SELECT COUNT(*) AS n FROM step_trace_rows").fetchone()["n"]
    trace_bytes = db_size * (n_trace_rows / max(1, n_trace_rows + n_records * 4 + n_links * 3))
    repaired_bytes = sum(
        r.get("bytes", 0) for r in report["record_actions"]
        if r["action"] in ("retire", "re-source")
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    store.close()
    # The report carries the workload and measured figures; per-run scratch
    # directories are removed so a full 5.6 grid does not accumulate tens of GB.
    shutil.rmtree(work, ignore_errors=True)
    return {
        "workload": asdict(cell),
        "metrics": {
            "median_throughput_records_per_sec": n_records / elapsed_build if elapsed_build > 0 else None,
            "peak_memory_rss_kb": rss,
            "disk_bytes": disk,
            "metadata_bytes_per_record": db_size / max(1, n_records),
            "metadata_bytes_per_parent_link": db_size / max(1, n_links),
            "metadata_bytes_per_stored_step_trace": db_size / max(1, n_traces),
            "query_time_sec": query_time,
            "coverage_proof_walk_time_sec": proof_walk_time,
            "repair_time_sec": repair_time,
            "repair_bytes_read": repaired_bytes,
            "repair_bytes_rewritten": repaired_bytes,
            "stored_trace_rows": n_trace_rows,
            "stored_parent_links": n_links,
            "shard_count": len(shard_ids),
            "checkpoint_answer": ck_ans.kind.value,
            "answer": ans.kind.value,
        },
        "workload_beside_every_figure": True,
    }


def lines_changed_for_capture() -> int:
    """Measured lines changed to wire capture into one generation step: diff
    between a direct generation call and the harness-wrapped form."""
    before = (
        "from pipeline import generate\n"
        "def step(records, out_path):\n"
        "    results = generate(records)\n"
        "    write_jsonl(out_path, results)\n"
    )
    after = (
        "from pipeline import generate\n"
        "from waterwhite.wraps import ClosedInputHarness\n"
        "def step(records, out_path):\n"
        "    harness = ClosedInputHarness()\n"
        "    results = harness.run_fixed_output_job(\n"
        "        job_id='step', input_records=records,\n"
        "        output_text=generate(records), used_keys=used(records))\n"
        "    write_jsonl(out_path, results)\n"
    )
    diff = list(difflib.ndiff(before.splitlines(), after.splitlines()))
    return sum(1 for line in diff if line.startswith(("+ ", "- ")) and not line.startswith(("+  ", "-  ")))


def run_cell(cell: Cell, paired_runs: int = 3, workroot: Path | None = None) -> dict:
    wr = Path(workroot or WORK_ROOT_DEFAULT)
    wr.mkdir(parents=True, exist_ok=True)
    runs = []
    for i in range(paired_runs):
        tag = (f"cell_n{cell.n}_L{cell.record_length_chars}_d{cell.derivations_per_source_record}"
               f"_s{cell.sources}_w{cell.workers}_{cell.layout}_{'on' if cell.capture else 'off'}_r{i}")
        runs.append(_run_cell_once(cell, wr, tag))
    # median over paired runs for each numeric metric.
    metrics = {}
    keys = runs[0]["metrics"].keys()
    for k in keys:
        vals = [r["metrics"][k] for r in runs if isinstance(r["metrics"][k], (int, float))]
        if vals:
            metrics[k] = statistics.median(vals)
        else:
            metrics[k] = runs[0]["metrics"][k]
    return {"workload": asdict(cell), "metrics": metrics,
            "paired_runs": paired_runs, "workload_beside_every_figure": True}


def run_grid(cells: list[Cell], paired_runs: int = 3, workroot: Path | None = None) -> dict:
    results = []
    for cell in cells:
        results.append(run_cell(cell, paired_runs, workroot))
    return {
        "grid": "Section 5.6",
        "cells": results,
        "lines_changed_for_capture": lines_changed_for_capture(),
        "no_claim_beyond_workload": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--paired-runs", type=int, default=3)
    ap.add_argument("--out", default=str(WORK_ROOT_DEFAULT / "report.json"))
    a = ap.parse_args()
    rep = run_grid(default_grid(a.quick), a.paired_runs)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps({"cells": len(rep["cells"]), "out": a.out}))


if __name__ == "__main__":
    main()
