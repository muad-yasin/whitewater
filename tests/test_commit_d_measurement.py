"""Astra audit Commit D: corrected Section 5.6 measurement method."""
from __future__ import annotations

from unittest.mock import patch
from conftest import fresh_dir
from waterwhite import measure
from waterwhite.measure import NA, Cell, lines_changed_for_capture, run_cell, run_grid


def test_lines_changed_for_capture_counts_all_changed_lines():
    # 5 added + 1 removed = 6 actual changed lines (indented lines included).
    assert lines_changed_for_capture() == 6


def test_capture_off_has_no_evidence_store_and_real_workload_counts():
    off_cell = Cell(40, 200, 2, 4, 1, "partitioned", False)
    on_cell = Cell(40, 200, 2, 4, 1, "partitioned", True)
    off = run_cell(off_cell, paired_runs=1, workroot=fresh_dir("m_d_off"))
    on = run_cell(on_cell, paired_runs=1, workroot=fresh_dir("m_d_on"))
    om, onm = off["metrics"], on["metrics"]
    # Real counts and hashes across sources and shards, matched capture off/on.
    assert om["source_record_count"] == 40
    assert om["derived_record_count"] == 80  # 2 derivations per source record
    assert om["matched_parent_pairs"] == 80
    assert om["shard_document_counts"] == [10, 10, 10, 10]
    assert sum(om["shard_document_counts"]) == 40
    for k in ("source_record_count", "derived_record_count",
              "matched_parent_pairs", "source_sha256", "derived_sha256",
              "shard_sha256", "shard_document_counts",
              "repair_bytes_read", "repair_bytes_rewritten"):
        assert om[k] == onm[k], k
    assert om["repair_bytes_read"] > 0
    assert om["repair_bytes_read"] != om["repair_bytes_rewritten"]
    # Capture off never opens the store or records evidence.
    assert om["stores_opened"] == 0
    assert om["capture_store_bytes"] == 0
    assert om["stored_parent_links"] == 0
    assert om["stored_trace_rows"] == 0
    assert om["query_time_sec"] == NA
    assert om["coverage_proof_walk_time_sec"] == NA
    assert om["metadata_bytes_per_record"] == NA
    assert om["metadata_bytes_per_parent_link"] == NA
    assert om["metadata_bytes_per_stored_step_trace"] == NA
    assert om["answer"] == NA and om["checkpoint_answer"] == NA
    # Capture on builds a real store with real parent links and traces.
    assert onm["stores_opened"] == 1
    assert onm["capture_store_bytes"] > 0
    assert onm["stored_parent_links"] >= 40 * 2 + 40
    assert onm["stored_trace_rows"] == 16
    assert onm["query_time_sec"] >= 0
    assert onm["coverage_proof_walk_time_sec"] >= 0
    assert onm["metadata_bytes_per_record"] > 0
    assert onm["metadata_bytes_per_parent_link"] > 0
    assert onm["answer"] in ("contains", "does_not_contain", "may_contain", "not_covered")


def test_round_robin_workload_has_20_real_distinct_shards():
    res = run_cell(
        Cell(40, 120, 1, 4, 1, "round_robin", False),
        paired_runs=1, workroot=fresh_dir("m_d_rr_off"),
    )
    m = res["metrics"]
    assert m["shard_count"] == 20
    assert len(m["shard_document_counts"]) == 20
    assert sum(m["shard_document_counts"]) == 40
    assert all(c > 0 for c in m["shard_document_counts"])
    assert m["distinct_shard_document_count"] == 40
    assert m["stores_opened"] == 0


def test_grid_pairs_capture_off_and_on_content():
    cells = [
        Cell(30, 120, 1, 4, 1, "partitioned", False),
        Cell(30, 120, 1, 4, 1, "partitioned", True),
    ]
    rep = run_grid(cells, paired_runs=1, workroot=fresh_dir("m_d_grid"))
    assert rep["paired_capture_content_match"] is True
    assert rep["paired_capture_mismatches"] == []
    assert rep["capture_off_evidence_absent"] is True


def test_auditor_call_instrumentation_is_preserved():
    cell = Cell(40, 120, 1, 4, 1, "partitioned", True)
    with patch.object(measure, "write_megatron_indexed",
                      wraps=measure.write_megatron_indexed) as writer, \
         patch.object(measure, "Store", wraps=measure.Store) as store:
        res = run_cell(cell, paired_runs=1, workroot=fresh_dir("m_d_hooks"))
    assert store.call_count == 1
    assert [len(call.args[2]) for call in writer.call_args_list] == [10, 10, 10, 10]
    assert res["metrics"]["stored_parent_links"] >= 40 + 40
