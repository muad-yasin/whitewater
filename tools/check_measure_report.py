#!/usr/bin/env python3
"""Validate the Section 5.6 measurement report (W7: workload beside figures)."""
from __future__ import annotations
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from waterwhite.measure import default_grid

def main():
    report_path = ROOT / ".work/measure/report.json"
    if not report_path.exists():
        report_path = ROOT / "measure_report.json"
    assert report_path.exists(), "no measurement report found in .work or repo"
    report = json.loads(report_path.read_text())
    cells_out = report["cells"]
    expected = default_grid(False)
    assert len(cells_out) == len(expected) == 80, (len(cells_out), len(expected))
    assert report.get("no_claim_beyond_workload") is True
    assert report.get("lines_changed_for_capture", 0) > 0
    required = [
        "median_throughput_records_per_sec", "peak_memory_rss_kb",
        "disk_bytes", "metadata_bytes_per_record",
        "metadata_bytes_per_parent_link", "metadata_bytes_per_stored_step_trace",
        "query_time_sec", "coverage_proof_walk_time_sec", "repair_time_sec",
        "repair_bytes_read", "repair_bytes_rewritten", "shard_count",
    ]
    seen = set()
    for cell in cells_out:
        wl = cell["workload"]
        key = (wl["n"], wl["record_length_chars"],
               wl["derivations_per_source_record"], wl["sources"], wl["workers"],
               wl["layout"], wl["capture"])
        assert key not in seen, key
        seen.add(key)
        assert cell["paired_runs"] == 3
        assert isinstance(cell.get("workload"), dict)
        assert isinstance(cell.get("metrics"), dict)
        for k in required:
            assert k in cell["metrics"] and cell["metrics"][k] is not None, (key, k)
        if wl["n"] == 100000:
            assert wl["record_length_chars"] == 2000 and wl["derivations_per_source_record"] == 1 and wl["sources"] == 4
        if wl["layout"] == "round_robin":
            assert wl["n"] == 10000 and wl["record_length_chars"] == 2000
            assert cell["metrics"]["shard_count"] == 20
        else:
            assert cell["metrics"]["shard_count"] == wl["sources"]
    assert len(seen) == 80
    out = {
        "cells": len(cells_out), "expected_cells": 80,
        "paired_runs_each": 3, "round_robin_cells": sum(
            1 for c in cells_out if c["workload"]["layout"] == "round_robin"),
        "workload_beside_every_figure": True,
        "all_required_figures_present": True,
        "lines_changed_for_capture": report["lines_changed_for_capture"],
        "all_passed": True,
    }
    out_path = ROOT / ".work/measure/check_result.json"
    if out_path.parent.exists():
        out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
