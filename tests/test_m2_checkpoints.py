"""M2: Checkpoint exposure join, cache states, Check 1/2/4/8 rules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy
import pytest

from conftest import ROOT, fresh_dir, hand_table
from waterwhite.answers import AnswerKind
from waterwhite.checkpoints import answer_checkpoint, checkpoint_summary
from waterwhite.coverage import answer
from waterwhite.errors import LoudCheckError
from waterwhite.join import (CacheSet, build_blending_indices,
                             digest_arrays, register_segment_traces,
                             replay_segment_settings, save_arrays)
from waterwhite.replica import FixtureReplica, write_jsonl
from waterwhite.requests import ExtensionConfig, make_withdraw_request
from waterwhite.store import Store
from waterwhite.tokenization import (capture_tokenization_map,
                                     write_megatron_indexed)


def simple_tokenizer(text: str) -> list[int]:
    return [ord(c) % 251 + 1 for c in text] + [0]


def make_shard(store, work, name, parent_artifacts, records, source_occ_lookup=None):
    """Create a chunk artifact recovered from parent artifacts, then a tokenized
    shard and wrapper position map."""
    chunk = work / f"{name}.jsonl"
    from waterwhite.recovery import recover_copy_records
    chunk_id = recover_copy_records(
        store, input_artifact_ids=parent_artifacts, output_path=chunk,
        records=records, step_name=f"chunk_{name}",
    )
    occs = store.get_occurrences(chunk_id)
    tokens = [simple_tokenizer(r["text"]) for r in records]
    bin_path = work / f"{name}.bin"
    idx_path = work / f"{name}.idx"
    write_megatron_indexed(bin_path, idx_path, tokens)
    shard_id = store.write_shard_artifact(
        path=str(bin_path), idx_path=str(idx_path), input_ids=[chunk_id],
        occurrences=[{"ordinal": i, "fingerprint": occ["fingerprint"]}
                     for i, occ in enumerate(occs)],
        param_digest=f"tok-{name}", metadata={"tokenizer_version": "simple"},
    )
    capture_tokenization_map(store, shard_id=shard_id, chunk_artifact_id=chunk_id,
                             tokenizer_fn=simple_tokenizer, derivation_mode="position")
    return shard_id, [r["text"] for r in records]


def build_synthetic_run(work_name="m2_run"):
    work = fresh_dir(work_name)
    store = Store(work / "store.sqlite")
    rep = FixtureReplica(store, work, ROOT / "fixture" / "sources")
    rep.ingest_sources()
    rep.build_generations()
    rep.build_releases()
    A, B, C, Z = rep.ids["A"], rep.ids["B"], rep.ids["C"], rep.ids["Z"]
    gen_t = rep.ids["gen:T"]
    texts = json.loads((ROOT / "fixture/hand_table.json").read_text())
    X = json.loads((ROOT / "fixture/sources/A.jsonl").read_text().splitlines()[0])["text"]
    U = json.loads((ROOT / "fixture/sources/Z.jsonl").read_text().splitlines()[0])["text"]
    V = json.loads((ROOT / "fixture/sources/Z.jsonl").read_text().splitlines()[1])["text"]
    T = json.loads(Path(store.get_artifact(gen_t)["path"]).read_text().splitlines()[0])["text"]

    shard1, _ = make_shard(store, work, "shard1", [B, Z],
                           [{"id": "bx", "text": X}, {"id": "u", "text": U}, {"id": "v", "text": V}])
    shard2, _ = make_shard(store, work, "shard2", [B, Z],
                           [{"id": "u", "text": U}, {"id": "v", "text": V}, {"id": "bx", "text": X}])
    shard3, _ = make_shard(store, work, "shard3", [gen_t, Z],
                           [{"id": "t", "text": T}, {"id": "u", "text": U}, {"id": "v", "text": V}])

    mix1_art = store.write_mixture(mixture_id="mix1", directory=str(work / "mix1"),
                                   shard_ids=[shard1, shard2], settings={"seq": 32},
                                   snapshot_path=str(work / "mix1.json"))
    mix2_art = store.write_mixture(mixture_id="mix2", directory=str(work / "mix2"),
                                   shard_ids=[shard1, shard2, shard3], settings={"seq": 32},
                                   snapshot_path=str(work / "mix2.json"))
    mixD_art = store.write_mixture(mixture_id="mixD", directory=str(work / "mixD"),
                                   shard_ids=[shard1, shard2], settings={"seq": 32},
                                   snapshot_path=str(work / "mixD.json"))
    mixY_art = store.write_mixture(mixture_id="mixY", directory=str(work / "mixY"),
                                   shard_ids=[shard1, shard2, shard3], settings={"seq": 32},
                                   snapshot_path=str(work / "mixY.json"))

    # Map ordinals: shard1 [0]=X(B), [1]=U, [2]=V; shard2 [0]=U,[1]=V,[2]=X(B)
    # shard3 [0]=T, [1]=U, [2]=V
    def rows_for(shard_id, ordinal, sample):
        return {"sample_index": sample, "shard_id": shard_id,
                "ordinal": ordinal, "token_start": 0, "token_end": 10}

    store.write_run_segment(segment_id="seg1", run_id="runE", mixture_id="mix1",
                            megatron_version="core_v0.20.0", seed=7,
                            settings={"sequence_length": 32},
                            batch_size=4, step_start=1, step_end=6, sample_offset=0)
    for step in range(1, 7):
        samples = [rows_for(shard1, 1, b) for b in range(4)]  # U in shard1 (clean)
        store.write_step_trace(segment_id="seg1", run_id="runE", step=step,
                               batch_size=4, samples=samples, coverage_mark="whole")
    store.register_checkpoint(checkpoint_id="ck6", run_id="runE", segment_id="seg1",
                              step=6, parent_checkpoint_id=None, mixture_id="mix1")

    store.write_run_segment(segment_id="seg2", run_id="runE", mixture_id="mix2",
                            megatron_version="core_v0.20.0", seed=7,
                            settings={"sequence_length": 32},
                            batch_size=4, step_start=7, step_end=12, sample_offset=0)
    for step in range(7, 10):
        if step == 7:
            samples = [rows_for(shard1, 1, 0), rows_for(shard1, 1, 1),
                       rows_for(shard3, 0, 2), rows_for(shard1, 1, 3)]
        else:
            samples = [rows_for(shard1, 1, b) for b in range(4)]
        if step == 8:
            store.write_step_trace(segment_id="seg2", run_id="runE", step=step,
                                   batch_size=4, samples=samples,
                                   coverage_mark="half",
                                   uncovered_range={"sample_index": 3,
                                                    "sample_token_start": 5,
                                                    "sample_token_end": 10,
                                                    "cut_position": 5})
        else:
            store.write_step_trace(segment_id="seg2", run_id="runE", step=step,
                                   batch_size=4, samples=samples, coverage_mark="whole")
    store.register_checkpoint(checkpoint_id="ck9", run_id="runE", segment_id="seg2",
                              step=9, parent_checkpoint_id="ck6", mixture_id="mix2")

    store.write_run_segment(segment_id="segD", run_id="runD", mixture_id="mixD",
                            megatron_version="core_v0.20.0", seed=8,
                            settings={"sequence_length": 32},
                            batch_size=4, step_start=10, step_end=12, sample_offset=0)
    for step in range(10, 13):
        samples = [rows_for(shard1, 1, b) for b in range(4)]
        store.write_step_trace(segment_id="segD", run_id="runD", step=step,
                               batch_size=4, samples=samples, coverage_mark="whole")
    store.register_checkpoint(checkpoint_id="D", run_id="runD", segment_id="segD",
                              step=12, parent_checkpoint_id="ck9", mixture_id="mixD")

    store.write_run_segment(segment_id="segY", run_id="runY", mixture_id="mixY",
                            megatron_version="core_v0.20.0", seed=9,
                            settings={"sequence_length": 32},
                            batch_size=4, step_start=7, step_end=12, sample_offset=0)
    for step in range(7, 13):
        samples = [rows_for(shard1, 1, b) for b in range(4)]
        store.write_step_trace(segment_id="segY", run_id="runY", step=step,
                               batch_size=4, samples=samples, coverage_mark="whole")
    store.register_checkpoint(checkpoint_id="Y", run_id="runY", segment_id="segY",
                              step=12, parent_checkpoint_id="ck6", mixture_id="mixY")
    store.mark_version_verified("core_v0.20.0", f9_verified=True, f6_verified=True,
                                note="Check 1 verified fixture version")
    reqA = make_withdraw_request(store, "A")
    return store, rep, reqA, {"shard1": shard1, "shard2": shard2, "shard3": shard3,
                              "ck6": "ck6", "ck9": "ck9", "D": "D", "Y": "Y",
                              "mix1": mix1_art, "mix2": mix2_art}


def test_check8_checkpoints_match_hand_table():
    store, rep, reqA, ids = build_synthetic_run("m2_check8")
    table = hand_table()["check8_checkpoints_withdraw_A"]
    for key, cid in (("checkpoint 6", "ck6"), ("checkpoint 9", "ck9"),
                     ("D", "D"), ("Y", "Y")):
        ans = answer_checkpoint(store, cid, reqA, ExtensionConfig())
        exp = table[key]
        assert ans.kind.value == exp["answer"], (key, ans.to_dict())
        if exp["answer"] == "contains":
            assert any(exp["basis"] in n for n in ans.notes), (key, ans.notes)
    # Check 1: step 8 untraced while checkpoint 9 keeps contains.
    ans9 = answer_checkpoint(store, "ck9", reqA, ExtensionConfig())
    assert ans9.kind == AnswerKind.CONTAINS
    assert any("uncovered range in step 8" in n for n in ans9.notes)
    # Unregistered checkpoint not covered, not registered.
    unreg = answer_checkpoint(store, "nope", reqA, ExtensionConfig())
    assert unreg.kind == AnswerKind.NOT_COVERED
    assert unreg.reason == "not registered"
    # checkpoint summary: steps and first exposure, no count while extension off.
    summary = checkpoint_summary(store, "ck9", reqA, ExtensionConfig())
    assert summary["first_exposure"] == 7
    assert "count" not in summary and "exposure_count" not in summary


def test_check5_faults_delete_trace_and_half_coverage():
    store, rep, reqA, ids = build_synthetic_run("m2_check5_faults")
    # Delete trace of step 3 in segment 1.
    with store.conn:
        tid = store.conn.execute(
            "SELECT trace_id FROM step_traces WHERE run_id='runE' AND step=3"
        ).fetchone()["trace_id"]
        store.conn.execute("DELETE FROM step_trace_rows WHERE trace_id=?", (tid,))
        store.conn.execute("DELETE FROM step_traces WHERE trace_id=?", (tid,))
    ck6 = answer_checkpoint(store, "ck6", reqA, ExtensionConfig())
    assert ck6.kind == AnswerKind.MAY_CONTAIN
    assert "step 3" in ck6.reason
    ck9 = answer_checkpoint(store, "ck9", reqA, ExtensionConfig())
    assert ck9.kind == AnswerKind.CONTAINS
    assert any("step 3" in n for n in ck9.notes)
    D = answer_checkpoint(store, "D", reqA, ExtensionConfig())
    assert D.kind == AnswerKind.CONTAINS
    Y = answer_checkpoint(store, "Y", reqA, ExtensionConfig())
    assert Y.kind == AnswerKind.MAY_CONTAIN

    # Fresh run: make step 4 half-covered.
    store2, rep2, reqA2, ids2 = build_synthetic_run("m2_check5_half")
    with store2.conn:
        store2.conn.execute(
            "UPDATE step_traces SET coverage_mark='half', uncovered_range_json=? "
            "WHERE run_id='runE' AND step=4",
            (json.dumps({"sample_index": 3, "sample_token_start": 5,
                         "sample_token_end": 10, "cut_position": 5}),),
        )
    ck6b = answer_checkpoint(store2, "ck6", reqA2, ExtensionConfig())
    assert ck6b.kind == AnswerKind.MAY_CONTAIN
    assert "uncovered range in step 4" in ck6b.reason
    ck9b = answer_checkpoint(store2, "ck9", reqA2, ExtensionConfig())
    assert ck9b.kind == AnswerKind.CONTAINS
    assert answer_checkpoint(store2, "D", reqA2, ExtensionConfig()).kind == AnswerKind.CONTAINS
    assert answer_checkpoint(store2, "Y", reqA2, ExtensionConfig()).kind == AnswerKind.MAY_CONTAIN


def test_check4_trace_count_loud_check():
    store, rep, reqA, ids = build_synthetic_run("m2_trace_loud")
    with store.conn:
        store.conn.execute(
            "UPDATE step_traces SET consumed_samples=3 WHERE run_id='runE' AND step=2"
        )
    with pytest.raises(LoudCheckError) as e:
        answer_checkpoint(store, "ck6", reqA, ExtensionConfig())
    assert e.value.code == "loud_trace_count"


def _build_replay_fixture(work_name, changed_seed=False, withhold_all=False):
    """Build a small run with real cache/replay path for Check 2 semantics."""
    work = fresh_dir(work_name)
    store = Store(work / "store.sqlite")
    rep = FixtureReplica(store, work, ROOT / "fixture" / "sources")
    rep.ingest_sources()
    rep.build_generations()
    B, Z, gen_t = rep.ids["B"], rep.ids["Z"], rep.ids["gen:T"]
    X = json.loads((ROOT / "fixture/sources/A.jsonl").read_text().splitlines()[0])["text"]
    T = json.loads(Path(store.get_artifact(gen_t)["path"]).read_text().splitlines()[0])["text"]
    shard_id, _ = make_shard(store, work, "shardR", [B, Z],
                             [{"id": "bx", "text": X}, {"id": "t", "text": T}])
    # T here does not match gen_t? T matches gen_t via recover_copy_records.
    # Actually gen_t not in parent list; add it if needed below.
    mix_art = store.write_mixture(mixture_id="mixR", directory=str(work / "mixR"),
                                  shard_ids=[shard_id], settings={"seq": 32},
                                  snapshot_path=str(work / "mixR.json"))
    idx_path = json.loads(store.get_artifact(shard_id)["metadata"])["idx_path"]
    seed = 11
    settings = {
        "sequence_length": 3,
        "add_extra_token_to_sequence": 1,
        "random_seed": seed,
        "shards": [{"shard_id": shard_id, "idx_path": idx_path, "num_samples": 8}],
        "blend": None,
    }
    arrays = replay_segment_settings(settings, {shard_id: idx_path})
    digests = digest_arrays(arrays)
    cache_paths = save_arrays(arrays, work / "cache")
    if withhold_all:
        settings_recorded = None
        digests_recorded = None
        cache_files_recorded = None
    elif changed_seed:
        settings_recorded = dict(settings)
        settings_recorded["random_seed"] = seed + 1
        digests_recorded = digests
        cache_files_recorded = cache_paths  # files withheld from disk below
        for p in cache_paths.values():
            Path(p).unlink()
        cache_files_recorded = None
    else:
        settings_recorded = settings
        digests_recorded = digests
        cache_files_recorded = cache_paths
    store.write_run_segment(segment_id="segR", run_id="runR", mixture_id="mixR",
                            megatron_version="core_v0.20.0",
                            seed=settings_recorded.get("random_seed") if settings_recorded else None,
                            settings=settings_recorded,
                            cache_dir=str(work / "cache"),
                            cache_digests=digests_recorded,
                            cache_files=cache_files_recorded,
                            batch_size=4, step_start=1, step_end=2)
    store.mark_version_verified("core_v0.20.0")
    store.register_checkpoint(checkpoint_id="ckR", run_id="runR", segment_id="segR",
                              step=2, mixture_id="mixR")
    req = make_withdraw_request(store, "A")
    return store, req


def test_check2_cache_states_replay_and_missing_trace():
    # (i) replay from settings and seed matches withheld digests byte for byte.
    store, req = _build_replay_fixture("m2_cache_replay", changed_seed=False)
    # Withhold cache files: unlink after writing segment record.
    seg = store.get_segment("segR")
    cache_files = json.loads(seg["cache_files_json"])
    for p in cache_files.values():
        Path(p).unlink()
    res = register_segment_traces(store, "segR")
    assert res["traces_written"] == 2
    assert res["missing"] is None
    ans = answer_checkpoint(store, "ckR", req, ExtensionConfig())
    # Either contains (if T consumed) or does not contain; must not be missing-trace.
    assert "data-order trace missing" not in ans.to_dict().get("reason", "")

    # (ii) changed seed: replay rejected, checkpoints may contain naming
    # "data-order trace missing", mixture answer stands.
    store2, req2 = _build_replay_fixture("m2_cache_badseed", changed_seed=True)
    res2 = register_segment_traces(store2, "segR")
    assert res2["traces_written"] == 0
    assert "data-order trace missing" in res2["missing"]
    ans2 = answer_checkpoint(store2, "ckR", req2, ExtensionConfig())
    assert ans2.kind == AnswerKind.MAY_CONTAIN
    assert "data-order trace missing" in ans2.reason
    mix_id = json.loads(store2.get_segment("segR")["metadata"] or "{}")
    mix = store2.get_mixture("mixR")
    mix_ans = answer(store2, mix["artifact_id"], req2, ExtensionConfig())
    assert mix_ans.kind != AnswerKind.NOT_COVERED

    # (iii) caches, settings and recorded digests withheld: no replay attempted.
    store3, req3 = _build_replay_fixture("m2_cache_allmissing", withhold_all=True)
    res3 = register_segment_traces(store3, "segR")
    assert res3["traces_written"] == 0
    assert "data-order trace missing" in res3["missing"]
    ans3 = answer_checkpoint(store3, "ckR", req3, ExtensionConfig())
    assert ans3.kind == AnswerKind.MAY_CONTAIN
    assert "data-order trace missing" in ans3.reason


def test_index_builder_replay_shapes_and_blending():
    # Small check of exact index builder semantics against hand-computed values.
    sizes = numpy.array([5, 4, 6], dtype=numpy.int32)
    indices = numpy.arange(0, 3, dtype=numpy.int32)
    rng = numpy.random.RandomState(0)
    doc_idx = __import__("waterwhite.join", fromlist=["build_document_index"]).build_document_index(
        indices, 1, rng, False)
    assert sorted(doc_idx.tolist()) == [0, 1, 2]
    sample_idx = __import__("waterwhite.join", fromlist=["build_sample_idx"]).build_sample_idx(
        sizes, numpy.array([0, 1, 2], dtype=numpy.int32), 3, 1, 15, True, 1)
    assert sample_idx.shape == (5, 2)
    assert sample_idx[0, 0] == 0 and sample_idx[0, 1] == 0
    di, dsi = build_blending_indices([0.5, 0.5], 4)
    assert len(di) == 4 and len(dsi) == 4


def test_join_token_coordinates_are_global_shard_offsets():
    """Regression: Oracle Check 1 caught join returning document-local token
    coordinates instead of global shard token coordinates for ordinal > 0."""
    work = fresh_dir("m2_global_coords")
    binp, idxp = work / "multi.bin", work / "multi.idx"
    write_megatron_indexed(binp, idxp, [[1] * 10, [2] * 10])
    settings = {
        "sequence_length": 4, "add_extra_token_to_sequence": 1,
        "random_seed": 3,
        "shards": [{"shard_id": "s", "idx_path": str(idxp), "num_samples": 8}],
        "blend": None,
    }
    arrays = replay_segment_settings(settings, {"s": str(idxp)})
    paths = save_arrays(arrays, work / "cache")
    cs = CacheSet(paths)
    saw_doc1 = False
    for sample in range(4):
        rows = cs.resolve_sample(settings, ["s"], sample)
        for r in rows:
            if r["ordinal"] == 1:
                saw_doc1 = True
                assert r["token_start"] >= 10, r
                assert r["token_end"] <= 20, r
    assert saw_doc1
