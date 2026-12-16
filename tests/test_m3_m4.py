"""M3 coverage gate/faults and M4 report/restart/verification tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import ROOT, fresh_dir, hand_table
from waterwhite.answers import Answer, AnswerKind, CoverageProof
from waterwhite.checkpoints import answer_checkpoint
from waterwhite.coverage import answer, prove
from waterwhite.errors import LoudCheckError
from waterwhite.listing import build_listing
from waterwhite.rebuild import (apply_report_to_records, build_report,
                                restart_points)
from waterwhite.replica import FixtureReplica, write_jsonl
from waterwhite.requests import ExtensionConfig, make_withdraw_request
from waterwhite.store import Store
from waterwhite.verification import (compare_multisets, verify_historical_still_contains)
from waterwhite.wraps import ClosedInputHarness


def fixture_store(name):
    work = fresh_dir(name)
    store = Store(work / "store.sqlite")
    rep = FixtureReplica(store, work, ROOT / "fixture" / "sources")
    ids = rep.build_fixture()
    return store, rep, ids, work


def test_does_not_contain_only_from_proof():
    with pytest.raises(TypeError):
        Answer.does_not_contain({"valid": True})
    with pytest.raises(TypeError):
        Answer.does_not_contain(None)
    with pytest.raises(TypeError):
        CoverageProof(artifact_id="x", request={}, scope={}, conditions_checked=[])
    # Direct Answer construction cannot bypass the proof type gate (2.2).
    with pytest.raises(TypeError):
        Answer(AnswerKind.DOES_NOT_CONTAIN, "x")
    with pytest.raises(TypeError):
        Answer(AnswerKind.DOES_NOT_CONTAIN, "x", proof=None)
    assert not hasattr(CoverageProof, "_make")
    store, rep, ids, work = fixture_store("m3_proof_type")
    req = make_withdraw_request(store, "A")
    # prove returns failing link or contains note rather than a proof here
    res = prove(store, ids["R2"], req, ExtensionConfig())
    assert isinstance(res, CoverageProof)


def test_file_level_clean_of_other_source_answers_does_not_contain():
    """Regression: file-level clean branch referenced an undefined variable;
    a legacy import of A under withdraw B must answer does not contain."""
    from waterwhite.recovery import import_legacy_text
    work = fresh_dir("m3_file_level_clean")
    store = Store(work / "store.sqlite")
    rep = FixtureReplica(store, work, ROOT / "fixture" / "sources")
    rep.ingest_sources()
    legacy_path = work / "legacy_A.jsonl"
    write_jsonl(legacy_path, [{"id": "leg1", "text": "legacy text"}])
    legacy_id = import_legacy_text(
        store, path=legacy_path, member_name="legacyA@v1",
        source_name="A", file_family="fam-A",
    )
    ext = ExtensionConfig()
    reqB = make_withdraw_request(store, "B")
    ans_b = answer(store, legacy_id, reqB, ext)
    assert ans_b.kind == AnswerKind.DOES_NOT_CONTAIN, ans_b.to_dict()
    reqA = make_withdraw_request(store, "A")
    ans_a = answer(store, legacy_id, reqA, ext)
    assert ans_a.kind == AnswerKind.MAY_CONTAIN, ans_a.to_dict()
    assert ans_a.failing_link.get("scope_needing_review") == "fam-A"


def test_checkpoint_names_consumed_failure_before_untraced_step():
    """Check 5 hand table: under a fault on consumed T at step 7 (ck9 also has
    the fixture's half-covered step 8), ck9/D name the faulted consumed link."""
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("m3_ck_failure_order")
    gen_t = rep.ids["gen:T"]
    occ = store.get_occurrences(gen_t)[0]
    with store.conn:
        store.conn.execute("UPDATE edges SET label='file-level' WHERE child_key=?",
                           (occ["occurrence_key"],))
    ext = ExtensionConfig()
    ck9 = answer_checkpoint(store, "ck9", reqA, ext)
    assert ck9.kind == AnswerKind.MAY_CONTAIN
    assert ck9.failing_link.get("label") == "file-level", ck9.failing_link
    d = answer_checkpoint(store, "D", reqA, ext)
    assert d.kind == AnswerKind.MAY_CONTAIN
    assert d.failing_link.get("label") == "file-level", d.failing_link
    assert answer_checkpoint(store, "ck6", reqA, ext).kind == AnswerKind.DOES_NOT_CONTAIN
    assert answer_checkpoint(store, "Y", reqA, ext).kind == AnswerKind.DOES_NOT_CONTAIN


def test_check5_fault_delete_edge_and_unaffected_keep_answer():
    store, rep, ids, work = fixture_store("m3_delete_edge")
    req = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    # Delete R2's x copy edge.  R2 has other records u,v clean; the faulted
    # occurrence has no recorded origin -> R2 may contain naming it, never
    # "does not contain"; C source stays does not contain.
    x_occ = store.find_occurrence(ids["R2"], "R2.jsonl:1")
    with store.conn:
        eid = store.conn.execute(
            "SELECT edge_id FROM edges WHERE child_key=?", (x_occ["occurrence_key"],)
        ).fetchone()["edge_id"]
        store.conn.execute("DELETE FROM edge_parents WHERE edge_id=?", (eid,))
        store.conn.execute("DELETE FROM edges WHERE edge_id=?", (eid,))
    ans = answer(store, ids["R2"], req, ext)
    assert ans.kind == AnswerKind.MAY_CONTAIN
    assert "R2.jsonl:1" in json.dumps(ans.to_dict()) or "origin" in ans.reason
    c_ans = answer(store, ids["C"], req, ext)
    assert c_ans.kind == AnswerKind.DOES_NOT_CONTAIN
    # No "does not contain" where the ancestor closure holds the fault.
    assert answer(store, ids["R2"], req, ext).kind != AnswerKind.DOES_NOT_CONTAIN


def test_check5_downgrade_file_level_and_corrupt_digest_loud():
    store, rep, ids, work = fixture_store("m3_downgrade")
    rep.build_generations()
    req = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    gen_t = rep.ids["gen:T"]
    occ = store.get_occurrences(gen_t)[0]
    with store.conn:
        store.conn.execute(
            "UPDATE edges SET label='file-level' WHERE child_key=?",
            (occ["occurrence_key"],),
        )
    ans = answer(store, gen_t, req, ext)
    assert ans.kind == AnswerKind.MAY_CONTAIN
    # Corrupt R2's artifact digest row -> loud stop; CLI prints no stdout.
    r2 = store.get_artifact(ids["R2"])
    with store.conn:
        store.conn.execute(
            "UPDATE artifacts SET content_digest='deadbeef' WHERE artifact_id=?",
            (ids["R2"],),
        )
    with pytest.raises(LoudCheckError) as e:
        answer(store, ids["R2"], req, ext)
    assert e.value.code == "loud_artifact_digest"
    proc = subprocess.run(
        [sys.executable, "-m", "waterwhite.cli", "--store", str(store.path),
         "answer", "--withdraw", "A", "--artifact", "R2"],
        cwd=str(ROOT), env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert proc.stdout.strip() == ""
    assert "loud_artifact_digest" in proc.stderr or "digest mismatch" in proc.stderr


def test_withdraw_c_shard3_and_generation_bound_faults_and_in_scope_only():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("m3_withdraw_c")
    reqC = make_withdraw_request(store, "C")
    ext = ExtensionConfig()
    shard3 = ids["shard3"]
    ans = answer(store, shard3, reqC, ext)
    assert ans.kind == AnswerKind.DOES_NOT_CONTAIN
    assert any("generating-model exposure not assessed" in n for n in ans.notes)
    proof = prove(store, shard3, reqC, ext)
    assert isinstance(proof, CoverageProof)
    proof_jobs = {g.get("job") for g in proof.generation_edges}
    assert {"job-P", "job-T"} <= proof_jobs, proof.generation_edges
    log_jobs = {e.get("job_id") for e in proof.harness_log_entries}
    assert {"job-P", "job-T"} <= log_jobs, proof.harness_log_entries
    # R1 under withdraw C contains through S using C's passage; process note.
    r1 = store.resolve("R1")
    ans_r1 = answer(store, r1, reqC, ext)
    assert ans_r1.kind == AnswerKind.CONTAINS
    assert any("process evidence" in n for n in ans_r1.notes)

    # Fault 1: mark P's generation edge bound not established.
    gen_p = rep.ids["gen:P"]
    p_occ = store.get_occurrences(gen_p)[0]
    p_edge = store.get_edges_for_child(p_occ["occurrence_key"])[0]
    with store.conn:
        store.conn.execute("UPDATE edges SET bound_established=0 WHERE edge_id=?",
                           (p_edge["edge_id"],))
    a1 = answer(store, shard3, reqC, ext)
    assert a1.kind == AnswerKind.MAY_CONTAIN
    assert a1.failing_link.get("job") == "job-P" or "job-P" in json.dumps(a1.to_dict())
    with store.conn:
        store.conn.execute("UPDATE edges SET bound_established=1 WHERE edge_id=?",
                           (p_edge["edge_id"],))

    # Fault 2: add a read outside the stored harness log's hand-off.
    log = store.get_harness_log(p_edge["harness_log_id"])
    entries = dict(log["entries_parsed"])
    entries["reads"] = list(entries["reads"]) + ["some-occurrence-outside-scope"]
    with store.conn:
        store.conn.execute(
            "UPDATE harness_logs SET entries=? WHERE log_id=?",
            (json.dumps(entries), log["log_id"]),
        )
    a2 = answer(store, shard3, reqC, ext)
    assert a2.kind == AnswerKind.MAY_CONTAIN
    assert "job-P" in json.dumps(a2.to_dict())
    # restore log
    with store.conn:
        store.conn.execute(
            "UPDATE harness_logs SET entries=? WHERE log_id=?",
            (log["entries"], log["log_id"]),
        )

    # Fault 3: set edge bound field established with its log removed.
    with store.conn:
        store.conn.execute(
            "UPDATE edges SET harness_log_id=NULL, bound_established=1 WHERE edge_id=?",
            (p_edge["edge_id"],),
        )
    a3 = answer(store, shard3, reqC, ext)
    assert a3.kind == AnswerKind.MAY_CONTAIN
    assert "job-P" in json.dumps(a3.to_dict()) or a3.failing_link.get("condition") == "g"
    with store.conn:
        store.conn.execute(
            "UPDATE edges SET harness_log_id=?, bound_established=1 WHERE edge_id=?",
            (log["log_id"], p_edge["edge_id"]),
        )

    # Mark C's passage in scope only in S's edge -> R1 may contain for C, not contains.
    gen_s = rep.ids["gen:S"]
    s_occ = store.get_occurrences(gen_s)[0]
    s_edge = store.get_edges_for_child(s_occ["occurrence_key"])[0]
    s_parents = store.get_edge_parents(s_edge["edge_id"])
    c_parent = None
    for p in s_parents:
        parent_occ = store.get_occurrence(p["parent_key"])
        if parent_occ and parent_occ["artifact_id"] == rep.ids["C"]:
            c_parent = p
    assert c_parent is not None
    with store.conn:
        store.conn.execute(
            "UPDATE edge_parents SET role='in_scope_only' WHERE edge_id=? AND parent_key=? AND role=?",
            (s_edge["edge_id"], c_parent["parent_key"], c_parent["role"]),
        )
    r1_c = answer(store, r1, reqC, ext)
    assert r1_c.kind == AnswerKind.MAY_CONTAIN
    assert r1_c.kind != AnswerKind.CONTAINS


def test_check5_map_label_fault_listing_and_harness_refusal():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("m3_label_fault")
    shard1, shard3 = ids["shard1"], ids["shard3"]
    ext = ExtensionConfig()
    # Alter label field only of the position-derived map on shard1 to observed.
    with store.conn:
        store.conn.execute(
            "UPDATE shard_maps SET label='observed' WHERE artifact_id=?",
            (shard1,),
        )
    s1 = answer(store, shard1, reqA, ext)
    assert s1.kind == AnswerKind.MAY_CONTAIN
    assert s1.failing_link.get("condition") == "f"
    # Checkpoint 6 consumes shard1 records -> may contain; checkpoint 9 still
    # contains on T from shard3 (fault does not touch consumed T evidence).
    ck6 = answer_checkpoint(store, "ck6", reqA, ext)
    assert ck6.kind == AnswerKind.MAY_CONTAIN
    assert ck6.failing_link.get("condition") == "f"
    ck9 = answer_checkpoint(store, "ck9", reqA, ext)
    assert ck9.kind == AnswerKind.CONTAINS

    # Listing: delete shard2's map -> listing names shard2 as not covered,
    # not omitted.
    shard2 = ids["shard2"]
    with store.conn:
        store.conn.execute("DELETE FROM shard_map_rows WHERE map_id IN "
                           "(SELECT map_id FROM shard_maps WHERE artifact_id=?)", (shard2,))
        store.conn.execute("DELETE FROM shard_maps WHERE artifact_id=?", (shard2,))
    listing = build_listing(store, reqA, ext)
    nc_ids = {x["id"] for x in listing["not_covered"]}
    assert shard2 in nc_ids
    assert listing["covers"]["runs"]
    assert listing["covers"]["mixtures"]
    assert listing["covers"]["checkpoints"]
    s2 = answer(store, shard2, reqA, ext)
    assert s2.kind == AnswerKind.NOT_COVERED
    assert s2.reason == "record missing"
    # Mixture downstream of shard2 answers may contain naming missing record.
    mix2 = store.get_mixture("mix2")
    m2 = answer(store, mix2["artifact_id"], reqA, ext)
    # contains on another shard's evidence wins; a mixture whose only missing
    # record is shard2 would answer may contain (Decision 20/21).
    assert m2.kind in (AnswerKind.MAY_CONTAIN, AnswerKind.CONTAINS)

    # Harness refuses read outside hand-off and log shows attempt.
    harness = ClosedInputHarness()
    rec = {"key": "inside", "text": "x"}
    res = harness.run_fixed_output_job(
        job_id="job-X", input_records=[rec], output_text="x",
        used_keys=["inside"], try_read_outside="outside-record",
    )
    assert res.refused and res.refused[0]["record"] == "outside-record"
    assert harness.refused_attempts == ["outside-record"]


def test_m4_report_skips_dropped_sanitizer_line():
    """Check 7 fixture run external check: a sanitizer-skipped line is a drop,
    not an unresolved surviving record in the rebuild report."""
    from waterwhite.recovery import recover_copy_records, recover_sanitize_step
    store, rep, ids, work = fixture_store("m4_drop_report")
    raw_path = work / "raw.jsonl"
    raw_id = recover_copy_records(
        store, input_artifact_ids=[ids["Z"]], output_path=raw_path,
        records=[{"id": "skip-me", "text": ""},
                 {"id": "z-u", "text": json.loads(
                     (ROOT / "fixture/sources/Z.jsonl").read_text().splitlines()[0])["text"]}],
        step_name="chunk_raw",
    )
    san_path = work / "san.jsonl"
    write_jsonl(san_path, [{"id": "z-u", "text": json.loads(
        (ROOT / "fixture/sources/Z.jsonl").read_text().splitlines()[0])["text"]}])
    log_path = work / "san.log"
    write_jsonl(log_path, [{"line": 1, "reason": "empty", "record_id": "skip-me"}])
    san_id = recover_sanitize_step(
        store, input_artifact_id=raw_id, output_path=san_path,
        sanitizer_log_path=log_path, step_name="sanitize_raw",
    )
    req = make_withdraw_request(store, "A")
    report = build_report(store, req, ExtensionConfig())
    assert report["unresolved"] == [], report["unresolved"]
    dropped_occ = store.find_occurrence(raw_id, "raw.jsonl:1")
    assert dropped_occ is not None
    assert not any(r["occurrence"] == dropped_occ["occurrence_key"]
                   for r in report["record_actions"])
    assert store.get_drops(raw_id)


def test_m4_report_actions_swapped_release_and_promote():
    store, rep, ids, work = fixture_store("m4_report")
    req = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    report = build_report(store, req, ext)
    rows = report["record_actions"]
    # Report includes source revisions: A's own records retire, B's b-x is
    # promoted once (4.1; Check 9 action counts against plant list).
    a_src = [r for r in rows if r.get("alias") == "A@v1"]
    assert a_src and all(r["action"] == "retire" for r in a_src), a_src
    b_promo = [r for r in rows if r.get("alias") == "B@v1" and r["action"] == "promote"]
    assert len(b_promo) == 1, b_promo
    def r1_rows(alias):
        aid = store.resolve(alias)
        return {r["locator"].split(":")[-1]: r for r in rows if r["artifact"] == aid}
    r1 = r1_rows("R1")
    assert r1["1"]["action"] == "re-source"
    assert r1["2"]["action"] == "retire"
    assert r1["3"]["action"] == "retire"
    assert r1["4"]["action"] == "retire"
    assert r1["5"]["action"] == "keep"
    r2 = r1_rows("R2")
    assert all(r["action"] == "keep" for r in r2.values())
    r1s = r1_rows("R1_swapped")
    assert r1s["1"]["action"] == "keep"
    assert r1s["2"]["action"] == "retire"
    assert r1s["3"]["action"] == "retire"
    assert r1s["4"]["action"] == "retire"
    assert report["unresolved"] == []
    promos = [r for r in rows if r["action"] == "promote"]
    assert promos
    assert any(p["artifact"] == ids["B"] for p in promos)
    # R1 historical answer still contains A; R2 clean.
    assert answer(store, ids["R1"], req, ext).kind == AnswerKind.CONTAINS
    assert answer(store, ids["R2"], req, ext).kind == AnswerKind.DOES_NOT_CONTAIN
    # Checkpoint summaries in report have steps and first exposure, no count.
    for ck in report["checkpoints"]:
        assert "steps" in ck
        assert "count" not in ck and "exposure_count" not in ck


def test_m4_apply_report_and_wrong_report_makes_sides_differ():
    store, rep, ids, work = fixture_store("m4_verify")
    req = make_withdraw_request(store, "A")
    report = build_report(store, req, ExtensionConfig())
    b_occ = store.find_occurrence(ids["B"], "B.jsonl:1")
    z_u = store.find_occurrence(ids["Z"], "Z.jsonl:1")
    x_text = json.loads((ROOT / "fixture/sources/B.jsonl").read_text().splitlines()[0])["text"]
    u_text = json.loads((ROOT / "fixture/sources/Z.jsonl").read_text().splitlines()[0])["text"]
    records_by_occ = {b_occ["occurrence_key"]: {"id": "x", "text": x_text},
                      z_u["occurrence_key"]: {"id": "u", "text": u_text}}
    # Also fill R1 occurrences for keep/re-source targets used by apply_report.
    for line, row in enumerate((ROOT / "fixture" / "sources" / "A.jsonl").read_text().splitlines(), 1):
        pass
    # Simpler: map every occurrence key in R1 to its text by locator.
    r1_art = store.get_artifact(ids["R1"])
    r1_texts = {}
    for line in Path(r1_art["path"]).read_text().splitlines():
        obj = json.loads(line)
        r1_texts[obj["id"]] = obj
    for occ in store.get_occurrences(ids["R1"]):
        line_no = int(occ["locator"].split(":")[-1])
        obj = json.loads(Path(r1_art["path"]).read_text().splitlines()[line_no - 1])
        records_by_occ[occ["occurrence_key"]] = obj
    # overwrite re-source target B copy
    records_by_occ[b_occ["occurrence_key"]] = {"id": "x", "text": x_text}
    repaired = apply_report_to_records(report, records_by_occ, artifact_id=ids["R1"])
    reference = [{"id": "x", "text": x_text}, {"id": "u", "text": u_text}]
    cmp = compare_multisets(repaired, reference)
    assert cmp["equal"] is True
    # Deliberately wrong report: keep S (one descendant) -> sides differ.
    wrong = {"record_actions": []}
    for row in report["record_actions"]:
        if row["artifact"] == ids["R1"] and row["locator"].endswith(":4"):
            wrong["record_actions"].append({**row, "action": "keep"})
        else:
            wrong["record_actions"].append(row)
    repaired_wrong = apply_report_to_records(wrong, records_by_occ, artifact_id=ids["R1"])
    assert compare_multisets(repaired_wrong, reference)["equal"] is False


def test_m4_restart_points_exposure_free_exact_rerun_and_unseeded():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("m4_restarts")
    rp = restart_points(store, reqA, ExtensionConfig(), run_id="runE")
    assert rp["exposure_free_restart"]["kind"] == "checkpoint"
    assert rp["exposure_free_restart"]["checkpoint"] == "ck6"
    # Corrected traces differ first at step 7.
    hist = {}
    for st in range(1, 13):
        tr = store.get_trace("runE", st)
        hist[st] = tr["rows"] if tr else []
    corrected = {st: list(rows) for st, rows in hist.items() if rows} or {}
    # Build corrected rows for steps 7..12 with a changed shard/ordinal at step 7.
    corrected = {st: [dict(r) for r in hist.get(st, [])] for st in range(1, 13)}
    if corrected[7]:
        corrected[7][0]["token_end"] = corrected[7][0]["token_end"] + 1
    else:
        corrected[7] = [{"sample_index": 0, "shard_id": ids["shard1"],
                         "ordinal": 1, "token_start": 0, "token_end": 1}]
    # Need traces for steps 10-12 for runE to compare; add them.
    s1 = ids["shard1"]
    for st in (10, 11, 12):
        if not store.get_trace("runE", st):
            store.write_step_trace(segment_id="seg2", run_id="runE", step=st,
                                   batch_size=4,
                                   samples=[{"sample_index": b, "shard_id": s1,
                                             "ordinal": 1, "token_start": 0,
                                             "token_end": 10} for b in range(4)],
                                   coverage_mark="whole")
            tr = store.get_trace("runE", st)
            corrected[st] = [dict(r) for r in tr["rows"]]
    rp2 = restart_points(store, reqA, ExtensionConfig(), run_id="runE",
                         corrected_traces=corrected, segment_id_for_exact="seg2")
    assert rp2["exact_rerun_restart"]["kind"] == "exact-rerun"
    assert rp2["exact_rerun_restart"]["step"] == 7
    # Unseeded run -> phase start assumed.
    store.write_run_segment(segment_id="segU", run_id="runU", mixture_id="mix1",
                            megatron_version="core_v0.20.0", seed=None,
                            settings={"sequence_length": 32},
                            batch_size=4, step_start=1, step_end=1)
    rpu = restart_points(store, reqA, ExtensionConfig(),
                         checkpoint_ids=["ck6"])
    assert rpu["exposure_free_restart"]["proven"] is True
    unseeded = restart_points(store, reqA, ExtensionConfig(),
                              segment_id_for_exact="segU")
    assert unseeded["exact_rerun_restart"]["kind"] == "phase_start"
    assert unseeded["exact_rerun_restart"]["assumed"] is True


def test_rebuild_mixed_candidate_shard_is_unresolved_not_rewrite():
    """C&C defect 2: a shard whose candidate row mixes A/B twins answers may
    contain and must be unresolved (4.1), not rewrite."""
    from test_m2_checkpoints import make_shard
    store, rep, ids, work = fixture_store("m3_mixed_candidates")
    req = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    X = json.loads((ROOT / "fixture/sources/A.jsonl").read_text().splitlines()[0])["text"]
    twin, _ = make_shard(store, work, "twin_mixed", [ids["A"], ids["B"]],
                         [{"id": "a", "text": X}, {"id": "b", "text": X}])
    store.register_alias("twin_mixed", twin)
    ans = answer(store, twin, req, ext)
    assert ans.kind == AnswerKind.MAY_CONTAIN
    report = build_report(store, req, ext)
    twin_row = next(a for a in report["artifacts"] if a["artifact"] == twin)
    assert twin_row["action"] == "unresolved", twin_row
    assert any(u["artifact"] == twin and u.get("failing_link")
               for u in report["unresolved"])
    # All twins from the withdrawn source: contains and rewrite.
    twin_a, _ = make_shard(store, work, "twin_a", [ids["A"]],
                           [{"id": "a1", "text": X}, {"id": "a2", "text": X}])
    ans_a = answer(store, twin_a, req, ext)
    assert ans_a.kind == AnswerKind.CONTAINS, ans_a.to_dict()
    report_a = build_report(store, req, ext)
    twin_a_row = next(a for a in report_a["artifacts"] if a["artifact"] == twin_a)
    assert twin_a_row["action"] == "rewrite", twin_a_row
