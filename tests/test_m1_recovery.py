"""M1 (Check 3/4/6, L3/L5/L8, off-state) tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from conftest import ROOT, fresh_dir
from waterwhite.answers import AnswerKind
from waterwhite.coverage import answer
from waterwhite.errors import LoudCheckError, StoreWriteError
from waterwhite.normalize import fingerprint
from waterwhite.recovery import (import_legacy_text, recover_copy_records,
                                 recover_sanitize_step)
from waterwhite.replica import FixtureReplica, write_jsonl
from waterwhite.requests import ExtensionConfig, make_withdraw_request
from waterwhite.store import Store, occurrence_key, sha256_file
from waterwhite.tokenization import (build_position_map_rows,
                                     build_token_matching_rows,
                                     capture_tokenization_map,
                                     read_megatron_indexed,
                                     recover_tokenization_map,
                                     write_megatron_indexed)


def simple_tokenizer(text: str) -> list[int]:
    toks = [ord(c) % 251 + 1 for c in text]
    return toks + [0]  # EOD inside document span


def setup_sources(work: Path, name="src"):
    store = Store(work / "store.sqlite")
    rep = FixtureReplica(store, work, ROOT / "fixture" / "sources")
    rep.ingest_sources()
    return store, rep


def test_l3_candidates_and_unrecorded_translation_may_contain():
    work = fresh_dir("m1_l3")
    store, rep = setup_sources(work)
    A, B, C = rep.ids["A"], rep.ids["B"], rep.ids["C"]
    # copy step over A and B: X appears twice from different origins
    out = work / "copied.jsonl"
    aid = recover_copy_records(
        store, input_artifact_ids=[A, B], output_path=out,
        records=[{"id": "x", "text": json.loads((ROOT / "fixture/sources/A.jsonl").read_text().splitlines()[0])["text"]}],
        step_name="unobserved_shuffle",
    )
    req = make_withdraw_request(store, "A")
    ans = answer(store, aid, req, ExtensionConfig())
    assert ans.kind == AnswerKind.MAY_CONTAIN
    fl = ans.failing_link or {}
    assert fl.get("candidate_keys") and fl.get("sources") == ["A", "B"], fl
    assert {e.get("member") for e in fl.get("candidates", [])} == {"A@v1", "B@v1"}, fl
    edge = store.get_edges_for_child(store.get_occurrences(aid)[0]["occurrence_key"])[0]
    assert edge["label"] == "candidates"
    # unrecorded translation: text not fingerprint-matching parent -> unknown
    out2 = work / "translated.jsonl"
    aid2 = recover_copy_records(
        store, input_artifact_ids=[A], output_path=out2,
        records=[{"id": "t2", "text": "Eine ganz neue Übersetzung ohne Link."}],
        step_name="unobserved_translation",
    )
    ans2 = answer(store, aid2, req, ExtensionConfig())
    assert ans2.kind == AnswerKind.MAY_CONTAIN
    assert answer(store, aid2, req, ExtensionConfig()).kind != AnswerKind.DOES_NOT_CONTAIN


def test_sanitizer_recovery_and_drops():
    work = fresh_dir("m1_sanitize")
    store, rep = setup_sources(work)
    A = rep.ids["A"]
    req = make_withdraw_request(store, "A")
    # Construct a raw input with a skipped empty/unparseable line and a control char.
    raw = work / "raw.jsonl"
    raw.write_text(
        json.dumps({"id": "r1", "text": "hello world"}) + "\n"
        + "\n"
        + "not json\n"
        + json.dumps({"id": "r2", "text": "keep\u0001this"}) + "\n",
        encoding="utf-8",
    )
    raw_id = store.write_source_revision(str(raw), member_name="RAW@v1", source_name="RAW", allow_raw_lines=True)
    out = work / "clean.jsonl"
    write_jsonl(out, [{"id": "r1", "text": "hello world"}, {"id": "r2", "text": "keepthis"}])
    log = work / "sanitize.log"
    log.write_text(
        json.dumps({"line": 2, "reason": "empty"}) + "\n"
        + json.dumps({"line": 3, "reason": "unparseable"}) + "\n",
        encoding="utf-8",
    )
    aid = recover_sanitize_step(store, input_artifact_id=raw_id, output_path=out,
                                sanitizer_log_path=log)
    drops = store.get_drops(raw_id)
    assert {d["reason"] for d in drops} == {"empty", "unparseable"}
    assert len(drops) == 2
    # Each output record is linked by recovered edges.
    for occ in store.get_occurrences(aid):
        edge = store.get_edges_for_child(occ["occurrence_key"])[0]
        assert edge["label"] == "recovered"
    # Unknown sanitizer version degrades to unknown, never false absence.
    out2 = work / "clean2.jsonl"
    write_jsonl(out2, [{"id": "r1", "text": "hello world"}])
    aid2 = recover_sanitize_step(store, input_artifact_id=raw_id, output_path=out2,
                                 sanitizer_log_path=log, sanitizer_version="unknown-v9")
    occ2 = store.get_occurrences(aid2)[0]
    assert store.get_edges_for_child(occ2["occurrence_key"])[0]["label"] == "unknown"


def test_tokenization_position_token_matching_and_recovery_maps():
    work = fresh_dir("m1_token")
    store, rep = setup_sources(work)
    A = rep.ids["A"]
    # Build a chunk JSONL with a twin pair and normal record.
    chunk = work / "chunk1.jsonl"
    rows = [
        {"id": "c1", "text": json.loads((ROOT / "fixture/sources/A.jsonl").read_text().splitlines()[0])["text"]},
        {"id": "c2", "text": "A different sentence here."},
        {"id": "c3", "text": "A different sentence here."},
    ]
    write_jsonl(chunk, rows)
    # Build chunk artifact with occurrences and recovered edges to A/Z for provenance
    # Ingest as source revision artifact so occurrences exist.
    chunk_aid = store.write_source_revision(str(chunk), member_name="chunk1@v1", source_name="CHUNK")
    doc_tokens = [simple_tokenizer(r["text"]) for r in rows]
    bin_path = work / "shard1.bin"
    idx_path = work / "shard1.idx"
    write_megatron_indexed(bin_path, idx_path, doc_tokens)
    docs = read_megatron_indexed(bin_path, idx_path)
    assert docs.total_tokens == sum(len(d) for d in doc_tokens)
    occs = store.get_occurrences(chunk_aid)
    # Add a skipped line in chunk? Test position count with 3 surviving lines.
    shard_id = store.write_shard_artifact(
        path=str(bin_path), idx_path=str(idx_path), input_ids=[chunk_aid],
        occurrences=[{"ordinal": i, "fingerprint": occ["fingerprint"]}
                     for i, occ in enumerate(occs)],
        param_digest="tok-v1", metadata={"tokenizer_version": "simple"},
    )
    lines = [{"occurrence_key": occ["occurrence_key"], "locator": occ["locator"],
              "fingerprint": occ["fingerprint"], "text": r["text"]}
             for occ, r in zip(occs, rows)]
    map_id = capture_tokenization_map(
        store, shard_id=shard_id, chunk_artifact_id=chunk_aid,
        tokenizer_fn=simple_tokenizer, derivation_mode="position",
        tokenizer_version="simple",
    )
    m = store.get_maps(shard_id)[0]
    map_rows = store.get_map_rows(m["map_id"])
    assert m["verification"] == "passed"
    assert len(map_rows) == 3
    assert map_rows[0]["token_end"] - map_rows[0]["token_start"] == len(doc_tokens[0])
    assert sum(r["token_end"] - r["token_start"] for r in map_rows) == docs.total_tokens
    # Twin pair: ordinals 1 and 2 are candidates with exactly the two occurrences.
    assert map_rows[1]["label"] == "candidates"
    assert map_rows[2]["label"] == "candidates"
    assert set(json.loads(map_rows[1]["candidate_keys"])) == {occs[1]["occurrence_key"], occs[2]["occurrence_key"]}
    # Token-matching map gives same candidates set.
    tm_rows, tm_ver, _ = build_token_matching_rows(lines, docs, simple_tokenizer)
    assert tm_ver == "passed"
    assert tm_rows[1]["label"] == "candidates"
    assert set(tm_rows[1]["candidate_keys"]) == set(json.loads(map_rows[1]["candidate_keys"]))
    # Recovery map goes to separate namespace, never overwrites wrapper map.
    rec_map_id = recover_tokenization_map(
        store, shard_id=shard_id, chunk_artifact_id=chunk_aid,
        tokenizer_fn=simple_tokenizer, derivation_mode="position",
        tokenizer_version="simple",
    )
    maps = store.get_maps(shard_id)
    assert {m["map_namespace"] for m in maps} == {"wrapper", "recovery"}
    # Swapping the twin lines in position recovery leaves labels and candidate sets unchanged.
    swapped = work / "chunk_swapped.jsonl"
    write_jsonl(swapped, [rows[0], rows[2], rows[1]])
    swap_aid = store.write_source_revision(str(swapped), member_name="chunk1s@v1", source_name="CHUNK")
    swap_shard = store.write_shard_artifact(
        path=str(bin_path), idx_path=str(idx_path), input_ids=[swap_aid],
        occurrences=[{"ordinal": i, "fingerprint": occ["fingerprint"]}
                     for i, occ in enumerate(store.get_occurrences(swap_aid))],
        param_digest="tok-v1", metadata={"tokenizer_version": "simple"},
    )
    # Verification fails for swapped if tokens at ordinals differ from lines? Here
    # lines 1 and 2 are swapped but twins so position mode verification passes
    # and the twin candidate sets stay the pair's occurrences.
    swap_lines = [{"occurrence_key": occ["occurrence_key"], "locator": occ["locator"],
                   "fingerprint": occ["fingerprint"], "text": r["text"]}
                  for occ, r in zip(store.get_occurrences(swap_aid), [rows[0], rows[2], rows[1]])]
    sw_rows, sw_ver, _ = build_position_map_rows(store, swap_shard, swap_lines, docs, simple_tokenizer)
    assert sw_ver == "passed"
    assert set(sw_rows[1]["candidate_keys"]) == set(sw_rows[2]["candidate_keys"])
    assert len(sw_rows[1]["candidate_keys"]) == 2


def test_shard_map_coverage_answers_and_missing_map_not_covered():
    work = fresh_dir("m1_shard_cover")
    store, rep = setup_sources(work)
    # Use a chunk copied from A's line1 (X) and B's line1: covered by withdraw A contains.
    A, B = rep.ids["A"], rep.ids["B"]
    chunk = work / "chunkA.jsonl"
    rows = [{"id": "ax", "text": json.loads((ROOT / "fixture/sources/A.jsonl").read_text().splitlines()[0])["text"]}]
    write_jsonl(chunk, rows)
    # Build chunk artifact as copy of A occurrence with recovered edge.
    chunk_aid = recover_copy_records(
        store, input_artifact_ids=[A], output_path=chunk, records=rows,
        step_name="chunk",
    )
    occs = store.get_occurrences(chunk_aid)
    tokens = [simple_tokenizer(rows[0]["text"])]
    bin_path, idx_path = work / "shard.bin", work / "shard.idx"
    write_megatron_indexed(bin_path, idx_path, tokens)
    shard_id = store.write_shard_artifact(
        path=str(bin_path), idx_path=str(idx_path), input_ids=[chunk_aid],
        occurrences=[{"ordinal": 0, "fingerprint": occs[0]["fingerprint"]}],
        param_digest="tok", metadata={"tokenizer_version": "simple"},
    )
    req = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    # No map yet -> shard not covered
    ans = answer(store, shard_id, req, ext)
    assert ans.kind == AnswerKind.NOT_COVERED
    assert ans.reason == "record missing"
    capture_tokenization_map(store, shard_id=shard_id, chunk_artifact_id=chunk_aid,
                             tokenizer_fn=simple_tokenizer, derivation_mode="position")
    ans = answer(store, shard_id, req, ext)
    assert ans.kind == AnswerKind.CONTAINS
    # Record-level request B with observed A + file-level B link: may contain.
    # Build artifact with two edges: one recovered to A (observed? recovered) and one file-level metadata B.
    reqB = make_withdraw_request(store, "B")
    outB = work / "mixed.jsonl"
    write_jsonl(outB, [{"id": "m", "text": "mixed record text"}])
    # Create artifact via store with two edges on one child: one to A, one file-level B.
    edge_obs = {
        "child_locator": "mixed.jsonl:1", "transform_name": "copy",
        "transform_version": "1", "param_digest": "p", "parent_mode": "all",
        "label": "recovered", "generation": False,
        "parents": [{"artifact_id": A, "locator": "A.jsonl:1", "role": "used"}],
    }
    edge_fl = {
        "child_locator": "mixed.jsonl:1", "transform_name": "copy",
        "transform_version": "1", "param_digest": "p", "parent_mode": "all",
        "label": "file-level", "generation": False, "parents": [],
        "metadata": {"file_family": "B-family", "source": "B"},
    }
    mix_id = store.write_artifact(kind="release", path=str(outB), step_name="mix",
                                  step_version="1", param_digest="p", input_ids=[A, B],
                                  edge_specs=[edge_obs, edge_fl])
    ansB = answer(store, mix_id, reqB, ext)
    assert ansB.kind == AnswerKind.MAY_CONTAIN


def test_legacy_import_file_family_reported():
    work = fresh_dir("m1_legacy")
    store, rep = setup_sources(work)
    p = work / "legacy_T.jsonl"
    write_jsonl(p, [{"id": "t-legacy", "text": json.loads((ROOT / "fixture/sources/A.jsonl").read_text().splitlines()[0])["text"]}])
    aid = import_legacy_text(store, path=p, member_name="legacy_T@v1",
                             source_name="A", file_family="qa-base-de-paraphrase-folders")
    req = make_withdraw_request(store, "A")
    ans = answer(store, aid, req, ExtensionConfig())
    assert ans.kind == AnswerKind.MAY_CONTAIN
    assert "qa-base-de-paraphrase-folders" in json.dumps(ans.to_dict())
    assert ans.failing_link["file_family"] == "qa-base-de-paraphrase-folders"


def test_store_write_map_requires_artifact_count_and_complete_ordinals():
    """C&C defect 1 / Check 4: refusing an under-declared map leaves no map
    and the query answers not covered; an incomplete ordinal set is refused."""
    work = fresh_dir("m1_write_map_count")
    store, rep = setup_sources(work)
    chunk = work / "two.jsonl"
    write_jsonl(chunk, [{"id": "1", "text": "one"}, {"id": "2", "text": "two"}])
    cid = store.write_source_revision(str(chunk), member_name="two@v1", source_name="C2T")
    occs = store.get_occurrences(cid)
    binp, idxp = work / "two.bin", work / "two.idx"
    write_megatron_indexed(binp, idxp,
                           [simple_tokenizer("one"), simple_tokenizer("two")])
    sid = store.write_shard_artifact(
        path=str(binp), idx_path=str(idxp), input_ids=[cid],
        occurrences=[{"ordinal": i, "fingerprint": occ["fingerprint"]}
                     for i, occ in enumerate(occs)],
    )
    digest = sha256_file(binp)
    row0 = {"ordinal": 0, "occurrence_key": occs[0]["occurrence_key"],
            "fingerprint": occs[0]["fingerprint"], "token_start": 0,
            "token_end": 4, "label": "recovered"}
    row1 = {"ordinal": 1, "occurrence_key": occs[1]["occurrence_key"],
            "fingerprint": occs[1]["fingerprint"], "token_start": 4,
            "token_end": 8, "label": "recovered"}
    with pytest.raises(StoreWriteError):
        store.write_map(artifact_id=sid, map_namespace="wrapper",
                        derivation_mode="position", verification="passed",
                        label="recovered", rows=[row0], declared_count=1,
                        artifact_digest=digest)
    assert store.get_maps(sid) == []
    with pytest.raises(StoreWriteError):
        store.write_map(artifact_id=sid, map_namespace="wrapper",
                        derivation_mode="position", verification="passed",
                        label="recovered", rows=[row0, row0], declared_count=2,
                        artifact_digest=digest)
    assert store.get_maps(sid) == []
    req = make_withdraw_request(store, "A")
    ans = answer(store, sid, req, ExtensionConfig())
    assert ans.kind == AnswerKind.NOT_COVERED
    assert ans.reason == "record missing"


def test_generating_model_off_logged_attribute_and_note():
    work = fresh_dir("m1_gen_off")
    store, rep = setup_sources(work)
    rep.build_generations()
    gen_t = rep.ids["gen:T"]
    # Model "none" is logged on the generation edge.
    occ = store.get_occurrences(gen_t)[0]
    edge = store.get_edges_for_child(occ["occurrence_key"])[0]
    log = store.get_harness_log(edge["harness_log_id"])
    assert log["entries_parsed"]["model"] == "none"
    assert edge["generation"] == 1
    # Under withdraw C, T derives through P to A (no C named); bounds established;
    # negative carries "generating-model exposure not assessed" while rule off.
    reqC = make_withdraw_request(store, "C")
    ans = answer(store, gen_t, reqC, ExtensionConfig())
    assert ans.kind == AnswerKind.DOES_NOT_CONTAIN
    assert any("generating-model exposure not assessed" in n for n in ans.notes)
    # Fault: mark P's bound not established -> may contain naming job-P.
    gen_p = rep.ids["gen:P"]
    occ_p = store.get_occurrences(gen_p)[0]
    edge_p = store.get_edges_for_child(occ_p["occurrence_key"])[0]
    with store.conn:
        store.conn.execute("UPDATE edges SET bound_established=0 WHERE edge_id=?", (edge_p["edge_id"],))
    ans2 = answer(store, gen_t, reqC, ExtensionConfig())
    assert ans2.kind == AnswerKind.MAY_CONTAIN
    assert "job-P" in json.dumps(ans2.to_dict()) or ans2.failing_link.get("job") == "job-P"


def test_store_integrity_refusals_and_loud_checks():
    work = fresh_dir("m1_store")
    store, rep = setup_sources(work)
    A = rep.ids["A"]
    # Declared count/digest mismatch refused and leaves nothing.
    with pytest.raises(StoreWriteError):
        store.write_source_revision(str(ROOT / "fixture/sources/A.jsonl"),
                                    member_name="bad@v1", declared_count=99)
    # write_map count mismatch refused no map left.
    chunk = work / "c.jsonl"
    write_jsonl(chunk, [{"id": "1", "text": "one"}])
    cid = store.write_source_revision(str(chunk), member_name="c@v1", source_name="C2")
    occ = store.get_occurrences(cid)[0]
    binp, idxp = work / "s.bin", work / "s.idx"
    write_megatron_indexed(binp, idxp, [simple_tokenizer("one")])
    sid = store.write_shard_artifact(path=str(binp), idx_path=str(idxp), input_ids=[cid],
                                    occurrences=[{"ordinal": 0, "fingerprint": occ["fingerprint"]}])
    digest = sha256_file(binp)
    rows = [{"ordinal": 0, "occurrence_key": occ["occurrence_key"],
             "fingerprint": occ["fingerprint"], "token_start": 0, "token_end": 6,
             "label": "recovered"}]
    with pytest.raises(StoreWriteError):
        store.write_map(artifact_id=sid, map_namespace="wrapper", derivation_mode="position",
                        verification="passed", label="recovered", rows=rows,
                        declared_count=2, artifact_digest=digest)
    assert store.get_maps(sid) == []
    with pytest.raises(StoreWriteError):
        store.write_map(artifact_id=sid, map_namespace="wrapper", derivation_mode="position",
                        verification="passed", label="observed", rows=rows,
                        declared_count=1, artifact_digest=digest)
    assert store.get_maps(sid) == []
    store.write_map(artifact_id=sid, map_namespace="wrapper", derivation_mode="position",
                    verification="passed", label="recovered", rows=rows,
                    declared_count=1, artifact_digest=digest)
    reqA = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    # Artifact digest mismatch loud stop: alter file bytes.
    before = binp.read_bytes()
    binp.write_bytes(before + b"\x00")
    with pytest.raises(LoudCheckError):
        answer(store, sid, reqA, ext)
    binp.write_bytes(before)
    # Map count altered outside API -> loud stop.
    with store.conn:
        store.conn.execute("UPDATE shard_maps SET declared_count=2 WHERE artifact_id=?", (sid,))
    with pytest.raises(LoudCheckError):
        answer(store, sid, reqA, ext)
    with store.conn:
        store.conn.execute("UPDATE shard_maps SET declared_count=1 WHERE artifact_id=?", (sid,))
    # Edge parent occurrence absent -> loud stop.
    # Add a bad edge directly on a fresh release artifact.
    outbad = work / "bad.jsonl"
    write_jsonl(outbad, [{"id": "b", "text": "bad text"}])
    bid = store.write_source_revision(str(outbad), member_name="bad2@v1", source_name="BAD")
    occb = store.get_occurrences(bid)[0]
    with store.conn:
        store.conn.execute(
            "INSERT INTO edges(child_key,transform_name,transform_version,param_digest,"
            "parent_mode,label,generation,bound_established) VALUES(?,?,?,?,?,?,?,?)",
            (occb["occurrence_key"], "copy", "1", "p", "all", "recovered", 0, 0),
        )
        eid = store.conn.execute("SELECT last_insert_rowid() AS i").fetchone()["i"]
        store.conn.execute("\n            INSERT INTO edge_parents(edge_id,parent_key,role,ord)\n            VALUES(?,?,?,?)", (eid, "missing-parent-key", "used", 0))
    with pytest.raises(LoudCheckError):
        answer(store, bid, reqA, ext)


def test_store_schema_indexes_for_closure_queries():
    """5.6 measurement found missing lookup indexes made closure queries
    O(n^2); schema v3 adds them."""
    work = fresh_dir("m1_indexes")
    store = Store(work / "store.sqlite")
    names = {r["name"] for r in store.conn.execute(
        "SELECT name FROM sqlite_master WHERE type='index'")}
    for idx in ("idx_edges_child", "idx_edges_log", "idx_edge_parents_edge",
                "idx_edge_parents_parent", "idx_occurrences_artifact",
                "idx_shard_map_rows_map", "idx_drops_artifact",
                "idx_trace_rows_trace"):
        assert idx in names, (idx, names)
    store.close()
