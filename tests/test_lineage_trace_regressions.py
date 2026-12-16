"""Commit A regressions: lineage gaps, trace detail validation, partial prefix."""
from __future__ import annotations

import json

import pytest

from conftest import fresh_dir
from waterwhite.answers import AnswerKind
from waterwhite.checkpoints import (answer_checkpoint, checkpoint_history,
                                     checkpoint_summary)
from waterwhite.errors import LoudCheckError
from waterwhite.rebuild import restart_points
from waterwhite.requests import ExtensionConfig, make_withdraw_request


def _blob(a):
    return json.dumps(a.to_dict(), ensure_ascii=False)


def test_longer_chain_missing_parent_named_and_not_proven():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("lineage_longer_chain")
    ext = ExtensionConfig()
    store.register_checkpoint(
        checkpoint_id="E", run_id="runY", segment_id="segY", step=12,
        parent_checkpoint_id="D", mixture_id="mixY")
    assert answer_checkpoint(store, "E", reqA, ext).kind == AnswerKind.CONTAINS
    with store.conn:
        store.conn.execute("DELETE FROM checkpoints WHERE checkpoint_id='ck9'")
    ans = answer_checkpoint(store, "E", reqA, ext)
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert "ck9" in _blob(ans) and "missing parent checkpoint" in _blob(ans)
    hist, gaps = checkpoint_history(store, "E", with_gaps=True)
    assert hist and any(g["type"] == "missing_parent_checkpoint" and
                        g["checkpoint"] == "ck9" for g in gaps)
    rp = restart_points(store, reqA, ext, run_id="runD")
    assert not (rp["exposure_free_restart"].get("checkpoint") == "D" and
                rp["exposure_free_restart"]["proven"])
    assert rp["exposure_free_restart"]["kind"] == "from_scratch"
    assert rp["exposure_free_restart"]["proven"] is False


def test_lineage_cycle_named_without_contains_and_contains_kept_with_gap():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("lineage_cycle_clean")
    ext = ExtensionConfig()
    with store.conn:
        store.conn.execute(
            "UPDATE checkpoints SET parent_checkpoint_id='Y' "
            "WHERE checkpoint_id='ck6'")
    ans = answer_checkpoint(store, "Y", reqA, ext)
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert "cycle" in _blob(ans)
    hist, gaps = checkpoint_history(store, "Y", with_gaps=True)
    assert any(g["type"] == "cycle" for g in gaps)
    assert checkpoint_summary(store, "Y", reqA, ext).get("lineage_gaps")

    store2, rep2, reqA2, ids2 = build_synthetic_run("lineage_cycle_contains")
    with store2.conn:
        store2.conn.execute(
            "UPDATE checkpoints SET parent_checkpoint_id='ck9' "
            "WHERE checkpoint_id='ck6'")
    ans2 = answer_checkpoint(store2, "ck9", reqA2, ext)
    assert ans2.kind == AnswerKind.CONTAINS, ans2.to_dict()
    assert any("cycle" in n for n in ans2.notes), ans2.notes


def test_missing_ancestor_segment_named_contains_kept_with_gap():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("lineage_missing_segment")
    ext = ExtensionConfig()
    with store.conn:
        store.conn.execute("DELETE FROM run_segments WHERE segment_id='seg1'")
    ck9 = answer_checkpoint(store, "ck9", reqA, ext)
    assert ck9.kind == AnswerKind.CONTAINS, ck9.to_dict()
    assert any("missing segment seg1" in n for n in ck9.notes), ck9.notes
    y = answer_checkpoint(store, "Y", reqA, ext)
    assert y.kind == AnswerKind.MAY_CONTAIN, y.to_dict()
    assert "missing segment seg1" in _blob(y)
    ck6 = answer_checkpoint(store, "ck6", reqA, ext)
    assert ck6.kind == AnswerKind.NOT_COVERED
    assert ck6.reason == "record missing"


def _make_step(store, ids, partial, row_shard="shard3", row_ordinal=0):
    store.write_run_segment(
        segment_id="T1", run_id="TR", mixture_id="mix2",
        megatron_version="core_v0.20.0", seed=9,
        settings={"sequence_length": 4}, batch_size=1,
        step_start=1, step_end=1,
    )
    rows = [dict(sample_index=0, shard_id=ids[row_shard],
                 ordinal=row_ordinal, token_start=0,
                 token_end=3 if partial else 5)]
    other = {}
    if partial:
        other = dict(
            coverage_mark="partial:3/5",
            uncovered_range=dict(sample_index=0, sample_token_start=3,
                                 sample_token_end=5, cut_position=3))
    tid = store.write_step_trace(
        segment_id="T1", run_id="TR", step=1, batch_size=1,
        samples=rows, **other)
    store.register_checkpoint(
        checkpoint_id="T1", run_id="TR", segment_id="T1",
        step=1, mixture_id="mix2")
    return tid


def test_missing_or_incomplete_trace_detail_rows_never_prove_absence():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("trace_missing_detail")
    ext = ExtensionConfig()
    tid = _make_step(store, ids, partial=False)
    assert answer_checkpoint(store, "T1", reqA, ext).kind == AnswerKind.CONTAINS
    with store.conn:
        store.conn.execute("DELETE FROM step_trace_rows WHERE trace_id=?", (tid,))
    ans = answer_checkpoint(store, "T1", reqA, ext)
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert "missing token rows" in _blob(ans)


def test_trace_invalid_span_and_missing_sample_rows_untraced():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("trace_invalid_span")
    ext = ExtensionConfig()
    # Empty span row cannot count as positive token coverage.
    _make_step(store, ids, partial=False)
    with store.conn:
        store.conn.execute(
            "UPDATE step_trace_rows SET token_end=token_start WHERE sample_index=0")
    ans = answer_checkpoint(store, "T1", reqA, ext)
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert "missing token rows" in _blob(ans) or "invalid token rows" in _blob(ans)


def test_partial_step_covered_prefix_contains_but_clean_prefix_stays_may_contain():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("trace_partial_prefix")
    ext = ExtensionConfig()
    _make_step(store, ids, partial=True)
    ans = answer_checkpoint(store, "T1", reqA, ext)
    assert ans.kind == AnswerKind.CONTAINS, ans.to_dict()
    assert any("uncovered range in step 1" in n for n in ans.notes), ans.notes

    store2, rep2, reqA2, ids2 = build_synthetic_run("trace_partial_clean")
    _make_step(store2, ids2, partial=True, row_shard="shard1", row_ordinal=1)
    ans2 = answer_checkpoint(store2, "T1", reqA2, ext)
    assert ans2.kind == AnswerKind.MAY_CONTAIN, ans2.to_dict()
    assert "uncovered range in step 1" in _blob(ans2)


def test_consumed_samples_mismatch_remains_loud_stop():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("trace_loud_still")
    _make_step(store, ids, partial=False)
    with store.conn:
        store.conn.execute(
            "UPDATE step_traces SET consumed_samples=0 WHERE run_id='TR' AND step=1")
    with pytest.raises(LoudCheckError) as e:
        answer_checkpoint(store, "T1", reqA, ExtensionConfig())
    assert e.value.code == "loud_trace_count"


def _write_partial_rows(store, ids, rows, mark="partial:3/5",
                        ur=None):
    store.write_run_segment(
        segment_id="P1", run_id="PR", mixture_id="mix2",
        megatron_version="core_v0.20.0", seed=9,
        settings={"sequence_length": 4}, batch_size=1,
        step_start=1, step_end=1,
    )
    if ur is None:
        ur = dict(sample_index=0, sample_token_start=3,
                  sample_token_end=5, cut_position=3)
    store.write_step_trace(
        segment_id="P1", run_id="PR", step=1, batch_size=1,
        samples=rows, coverage_mark=mark, uncovered_range=ur)
    store.register_checkpoint(
        checkpoint_id="P1", run_id="PR", segment_id="P1",
        step=1, mixture_id="mix2")


def test_partial_tail_only_affected_record_is_never_contains():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("partial_tail_only")
    rows = [
        # covered prefix: clean U in shard1 ordinal1 (3 tokens)
        dict(sample_index=0, shard_id=ids["shard1"], ordinal=1,
             token_start=0, token_end=3),
        # uncovered tail: T in shard3 ordinal0 (2 tokens after the cut)
        dict(sample_index=0, shard_id=ids["shard3"], ordinal=0,
             token_start=0, token_end=2),
    ]
    _write_partial_rows(store, ids, rows)
    ans = answer_checkpoint(store, "P1", reqA, ExtensionConfig())
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert "uncovered range in step 1" in _blob(ans)
    assert ans.kind != AnswerKind.CONTAINS


def test_partial_row_crossing_cut_counts_only_covered_prefix():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("partial_row_crosses_cut")
    rows = [
        dict(sample_index=0, shard_id=ids["shard3"], ordinal=0,
             token_start=0, token_end=5),  # T starts at token 0, cut at 3
    ]
    _write_partial_rows(store, ids, rows)
    ans = answer_checkpoint(store, "P1", reqA, ExtensionConfig())
    assert ans.kind == AnswerKind.CONTAINS, ans.to_dict()
    assert any("uncovered range in step 1" in n for n in ans.notes), ans.notes
    # The chain records the clipped covered span, not the uncovered tail.
    assert ans.chain[-1]["token_end"] - ans.chain[-1]["token_start"] == 3


def test_partial_rows_beyond_uncovered_range_are_not_used():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("partial_rows_beyond_range")
    rows = [
        dict(sample_index=0, shard_id=ids["shard1"], ordinal=1,
             token_start=0, token_end=3),
        # This row extends past the recorded sample end (5) into the tail.
        dict(sample_index=0, shard_id=ids["shard3"], ordinal=0,
             token_start=0, token_end=4),
    ]
    _write_partial_rows(store, ids, rows)
    ans = answer_checkpoint(store, "P1", reqA, ExtensionConfig())
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert "rows exceed uncovered range" in _blob(ans)


def test_partial_inconsistent_coverage_metadata_downgrades_rows():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("partial_inconsistent_meta")
    rows = [
        dict(sample_index=0, shard_id=ids["shard3"], ordinal=0,
             token_start=0, token_end=5),
    ]
    # mark says cut 3, uncovered_range says cut 4: inconsistent -> no counting.
    _write_partial_rows(
        store, ids, rows, mark="partial:3/5",
        ur=dict(sample_index=0, sample_token_start=4,
                sample_token_end=5, cut_position=4))
    ans = answer_checkpoint(store, "P1", reqA, ExtensionConfig())
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert "inconsistent partial coverage" in _blob(ans)
