#!/usr/bin/env python3
"""Validate the corrected Section 5.6 measurement report (Astra audit Commit D).

The original experimental report (measure_report.json) is preserved unchanged
as evidence; this validates the corrected report, which has real source and
derivation workloads, real layout shards, real capture-on store metrics and
capture-off absence of evidence.  Every figure is checked beside its workload.
"""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from waterwhite.measure import NA, default_grid


def _validate_report(report_path: Path):
    assert report_path.exists(), f"no corrected measurement report found: {report_path}"
    report = json.loads(report_path.read_text())
    cells_out = report["cells"]
    expected = default_grid(False)
    assert len(cells_out) == len(expected) == 80, (len(cells_out), len(expected))
    assert report.get("no_claim_beyond_workload") is True
    assert report.get("workload_beside_every_figure") is not False
    assert report.get("paired_capture_content_match") is True
    assert report.get("capture_off_evidence_absent") is True
    assert report.get("paired_capture_mismatches") == []
    assert report.get("lines_changed_for_capture") == 6, report.get("lines_changed_for_capture")
    required_numeric = [
        "median_throughput_records_per_sec", "peak_memory_rss_kb",
        "disk_bytes", "repair_time_sec",
        "repair_bytes_read", "repair_bytes_rewritten", "shard_count",
        "source_record_count", "derived_record_count", "matched_parent_pairs",
        "distinct_shard_document_count", "stores_opened",
        "capture_store_bytes", "stored_parent_links", "stored_trace_rows",
        "identical_pair_count",
    ]
    required_capture_on = [
        "metadata_bytes_per_record", "metadata_bytes_per_parent_link",
        "metadata_bytes_per_stored_step_trace", "query_time_sec",
        "coverage_proof_walk_time_sec", "repair_report_elapsed_sec",
    ]
    required_off_na = [
        "metadata_bytes_per_record", "metadata_bytes_per_parent_link",
        "metadata_bytes_per_stored_step_trace", "query_time_sec",
        "coverage_proof_walk_time_sec", "repair_report_elapsed_sec",
    ]
    seen = set()
    cells_by_base: dict[tuple, dict] = {}
    for cell in cells_out:
        wl = cell["workload"]
        assert cell.get("workload_beside_every_figure") is True, wl
        key = (wl["n"], wl["record_length_chars"],
               wl["derivations_per_source_record"], wl["sources"], wl["workers"],
               wl["layout"], wl["capture"])
        assert key not in seen, key
        seen.add(key)
        assert cell["paired_runs"] == 3
        m = cell["metrics"]
        for k in required_numeric:
            assert k in m and isinstance(m[k], (int, float)) and not isinstance(m[k], bool), (key, k, m.get(k))
        assert m["source_record_count"] == wl["n"], (key, m["source_record_count"])
        assert m["derived_record_count"] == wl["n"] * wl["derivations_per_source_record"], key
        assert m["matched_parent_pairs"] == m["derived_record_count"], key
        assert m["distinct_shard_document_count"] == wl["n"], key
        counts = m["shard_document_counts"]
        assert isinstance(counts, list) and sum(counts) == wl["n"] and all(c > 0 for c in counts), (key, counts)
        if wl["layout"] == "round_robin":
            assert wl["n"] == 10000 and wl["record_length_chars"] == 2000
            assert m["shard_count"] == 20 and len(counts) == 20, key
        else:
            assert m["shard_count"] == wl["sources"] == len(counts), key
        for k in ("source_sha256", "shard_sha256"):
            assert isinstance(m[k], str) and len(m[k]) == 64, (key, k)
        if wl["derivations_per_source_record"] > 0:
            assert isinstance(m["derived_sha256"], str) and len(m["derived_sha256"]) == 64, key
        else:
            assert m["derived_sha256"] == "", key
        assert m["repair_bytes_read"] > 0, key
        assert m["repair_bytes_rewritten"] >= 0, key
        assert m["repair_bytes_read"] != m["repair_bytes_rewritten"], (
            key, "repair read and rewritten bytes must be separate actual figures")
        if wl["capture"]:
            assert m["stores_opened"] == 1, key
            assert m["capture_store_bytes"] > 0, key
            assert m["stored_parent_links"] >= wl["n"] * wl["derivations_per_source_record"] + wl["n"], key
            assert m["stored_trace_rows"] == 16, (key, m["stored_trace_rows"])
            for k in required_capture_on:
                assert isinstance(m[k], (int, float)) and not isinstance(m[k], bool), (key, k, m.get(k))
            for k in ("metadata_bytes_per_record", "metadata_bytes_per_parent_link",
                      "metadata_bytes_per_stored_step_trace"):
                assert m[k] > 0, (key, k)
            assert m["query_time_sec"] >= 0 and m["coverage_proof_walk_time_sec"] >= 0, key
            assert m["repair_report_elapsed_sec"] >= 0, key
            assert m["answer"] in ("contains", "does_not_contain", "may_contain", "not_covered"), key
            assert m["checkpoint_answer"] in ("contains", "does_not_contain", "may_contain", "not_covered"), key
        else:
            assert m["stores_opened"] == 0, key
            assert m["capture_store_bytes"] == 0, key
            assert m["stored_parent_links"] == 0, key
            assert m["stored_trace_rows"] == 0, key
            for k in required_off_na:
                assert m[k] == NA, (key, k, m.get(k))
            assert m["answer"] == NA and m["checkpoint_answer"] == NA, key
        if wl["n"] == 100000:
            assert wl["record_length_chars"] == 2000 and wl["derivations_per_source_record"] == 1 and wl["sources"] == 4
        base = key[:-1]
        cells_by_base.setdefault(base, {})[wl["capture"]] = m
    assert len(seen) == 80
    # Independent paired off/on workload equality check.
    for base, pair in cells_by_base.items():
        assert False in pair and True in pair, base
        off, on = pair[False], pair[True]
        for k in ("source_record_count", "derived_record_count",
                  "matched_parent_pairs", "source_sha256", "derived_sha256",
                  "shard_sha256", "shard_document_counts",
                  "repair_bytes_read", "repair_bytes_rewritten"):
            assert off[k] == on[k], (base, k, off[k], on[k])
    assert (ROOT / "measure_report.json").exists(), "original experimental report must be preserved"
    out = {
        "report": str(report_path),
        "cells": len(cells_out), "expected_cells": 80,
        "paired_runs_each": 3,
        "round_robin_cells": sum(1 for c in cells_out if c["workload"]["layout"] == "round_robin"),
        "workload_beside_every_figure": True,
        "all_required_figures_present": True,
        "capture_off_evidence_absent": True,
        "paired_capture_content_match": True,
        "real_derivations_across_sources": True,
        "real_layout_shards": True,
        "repair_read_and_rewritten_separate": True,
        "query_proof_na_for_capture_off": True,
        "original_measure_report_preserved": "measure_report.json",
        "lines_changed_for_capture": report["lines_changed_for_capture"],
        "all_passed": True,
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    if args.report:
        paths = [Path(args.report)]
    else:
        committed = ROOT / "measure_report_corrected.json"
        paths = [committed]
        work = ROOT / ".work/measure/report_corrected.json"
        if work.exists():
            paths.append(work)
    outs = []
    for path in paths:
        outs.append(_validate_report(path))
    if len(paths) > 1:
        def _canonical_digest(path: Path) -> str:
            obj = json.loads(path.read_text())
            canonical = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                   ensure_ascii=False)
            return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        hashes = {_canonical_digest(p) for p in paths}
        assert len(hashes) == 1, (
            "stale .work corrected report differs from committed "
            "measure_report_corrected.json")
    out = outs[0]
    out["validated_reports"] = [str(p) for p in paths]
    out["committed_report_preferred"] = True
    out_path = ROOT / ".work/measure/check_result.json"
    if out_path.parent.exists():
        out_path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
