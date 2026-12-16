"""M5: Check 10 reading rules/recorder and measurement harness smoke tests."""
from __future__ import annotations

from conftest import ROOT, fresh_dir
from waterwhite.baseline import (CORE_QUESTIONS, BaselineCombinationSubject,
                                 Check10Recorder, FileLevelManifestSubject,
                                 PositionsOnlyTraceSubject,
                                 load_reading_rules)
from waterwhite.measure import Cell, lines_changed_for_capture, run_cell
from waterwhite.replica import FixtureReplica
from waterwhite.requests import make_withdraw_request
from waterwhite.store import Store


def test_check10_reading_rules_before_runs_and_failed_attempt_not_answer():
    rules = load_reading_rules()
    assert set(rules["subjects"]) == set(Check10Recorder.SUBJECTS)
    assert rules["outcomes"]["no_answer_failed_run"]
    rec = Check10Recorder(rules)
    assert rec.is_complete() is False
    rec.failed_attempt("dolma_toolkit", ["python", "-m", "dolma"], "ImportError")
    # Failed attempt is recorded with command/output and is not an answer.
    assert rec.attempts and rec.attempts[0]["counts_as_answer"] is False
    assert any(r.outcome == "no_answer_failed_run" for r in rec.records)
    rep = rec.report()
    assert rep["check10_open"] is True
    assert rep["no_superiority_claim"] is True
    assert len(CORE_QUESTIONS) == 9


def test_reference_points_and_outcome_records():
    work = fresh_dir("m5_ref")
    store = Store(work / "store.sqlite")
    rep = FixtureReplica(store, work, ROOT / "fixture" / "sources")
    ids = rep.build_fixture()
    reqA = make_withdraw_request(store, "A")
    manifest = FileLevelManifestSubject(store)
    o1 = manifest.record("check7_requests", "contains", ids["R1"], reqA)
    assert o1.outcome == "right"
    o2 = manifest.record("check7_requests", "does not contain", ids["R2"], reqA)
    assert o2.outcome == "right"
    o3 = manifest.record("check8_checkpoints", None)
    assert o3.outcome == "cannot_answer" and o3.missing_field
    trace = PositionsOnlyTraceSubject(store)
    t1 = trace.record("check1_exposure_join")
    assert t1.outcome == "cannot_answer"
    assert "own output" in t1.own_output_mark
    for q in ("check3_tokenization_links", "check5_coverage_gate", "check9_repair"):
        out = trace.record(q)
        assert out.outcome == "cannot_answer" and out.missing_field


def test_measure_harness_smoke_reports_workload():
    cell = Cell(n=40, record_length_chars=120, derivations_per_source_record=1,
                sources=4, workers=1, layout="partitioned", capture=True)
    work = fresh_dir("m5_measure")
    res = run_cell(cell, paired_runs=1, workroot=work)
    assert res["workload"]["n"] == 40
    assert res["workload"]["record_length_chars"] == 120
    assert res["metrics"]["metadata_bytes_per_record"] > 0
    assert res["metrics"]["coverage_proof_walk_time_sec"] >= 0
    assert res["metrics"]["query_time_sec"] >= 0
    assert lines_changed_for_capture() > 0


def test_reading_rules_cover_all_questions_for_reference_points():
    rules = load_reading_rules()
    for subj in ("file_level_manifest", "positions_only_trace"):
        for q, _ in CORE_QUESTIONS:
            assert q in rules["subjects"][subj]["reading_rules"], (subj, q)


def test_measure_round_robin_layout_has_20_shards():
    cell = Cell(n=40, record_length_chars=120,
                derivations_per_source_record=0, sources=4, workers=4,
                layout="round_robin", capture=True)
    res = run_cell(cell, paired_runs=1, workroot=fresh_dir("m5_measure_rr"))
    assert res["workload"]["layout"] == "round_robin"
    assert res["metrics"]["shard_count"] == 20


def test_baseline_combination_checkpoint_uses_trace_and_tie_rule():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("m5_combination")
    trace = PositionsOnlyTraceSubject(store)
    combo = BaselineCombinationSubject(
        "dolma_plus_positions_trace", trace, "dolma_toolkit", store=store)

    def lookup(shard_id, ordinal, span):
        # synthetic run: shard3 ordinal0 is T derived from A; shard1 ord1 is U (Z)
        if shard_id == ids["shard3"] and ordinal == 0:
            return {"sources": ["A"]}
        if shard_id == ids["shard1"] and ordinal == 1:
            return {"sources": ["Z"]}
        return {"missing_field": "derived-from link for generated record"}

    o6 = combo.answer_checkpoint_exposure("ck6", reqA, lookup,
                                          expected="does not contain")
    assert o6.outcome == "right", o6.to_dict()
    assert "own output" in o6.own_output_mark
    o9 = combo.answer_checkpoint_exposure("ck9", reqA, lookup,
                                          expected="contains")
    assert o9.outcome == "right", o9.to_dict()
    o_missing = combo.answer_checkpoint_exposure(
        "Y", reqA, lambda s, o, sp: None, expected="does not contain")
    assert o_missing.outcome == "cannot_answer"
    assert "tie" in o_missing.missing_field
