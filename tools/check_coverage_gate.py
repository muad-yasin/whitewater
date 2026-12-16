#!/usr/bin/env python3
"""External Check 5: coverage gate and single-fault outcomes on run E store.

Run with: PYTHONPATH=src python3 tools/check_coverage_gate.py
Each fault is applied to a fresh sqlite backup of the run E fixture store; the
hand_table.json expected outcomes (authored before the tool) are asserted.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterwhite.answers import AnswerKind
from waterwhite.checkpoints import answer_checkpoint
from waterwhite.coverage import answer
from waterwhite.listing import build_listing
from waterwhite.requests import ExtensionConfig, make_withdraw_request
from waterwhite.store import Store

WORK = ROOT / ".work" / "testing" / "check5"
RUN_E_DB = ROOT / ".work" / "testing" / "run_e" / "fixture_store" / "runE_store.sqlite"
HAND = json.loads((ROOT / "fixture" / "hand_table.json").read_text())


def copy_db(src, dst):
    dst = Path(dst)
    if dst.exists():
        dst.unlink()
    s = sqlite3.connect(str(src))
    d = sqlite3.connect(str(dst))
    s.backup(d)
    d.close()
    s.close()


def A(store, alias, req, ext):
    aid = store.resolve(alias)
    assert aid is not None, f"unknown alias {alias}"
    return answer(store, aid, req, ext)


def C(store, cid, req, ext):
    return answer_checkpoint(store, cid, req, ext)


def blob(ans):
    return json.dumps(ans.to_dict(), ensure_ascii=False)


def expect(ans, kind, name, contains_any=None, not_kind=None):
    assert ans.kind.value == kind, (name, ans.to_dict())
    if contains_any:
        b = blob(ans)
        assert any(s in b for s in contains_any), (name, contains_any, b)
    return ans


def cli(db, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-m", "waterwhite.cli", "--store", str(db), *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )


def baseline(store):
    reqA = make_withdraw_request(store, "A")
    reqC = make_withdraw_request(store, "C")
    ext = ExtensionConfig()
    out = {"A": {}, "C": {}, "checkpoints_A": {}, "checkpoints_C": {}}
    aliases = ["R1", "R1_swapped", "R2", "A@v1", "B@v1", "C@v1", "Z@v1",
               "gen:P", "gen:T", "gen:S", "dedup:A", "dedup:B",
               "shard1", "shard2", "shard3", "mix1", "mix2", "mixD", "mixY"]
    for a in aliases:
        out["A"][a] = A(store, a, reqA, ext).kind.value
        out["C"][a] = A(store, a, reqC, ext).kind.value
    for cid in ("ck6", "ck9", "D", "Y"):
        out["checkpoints_A"][cid] = C(store, cid, reqA, ext).kind.value
        out["checkpoints_C"][cid] = C(store, cid, reqC, ext).kind.value
    out["all_A"] = {}
    for art in store.all_artifacts():
        ans = answer(store, art["artifact_id"], reqA, ext)
        out["all_A"][art["artifact_id"]] = ans.kind.value
    # Compare explicit hand-table statements for unmutated withdraw A.
    expA = {
        "R1": "contains", "R1_swapped": "contains", "R2": "does not contain",
        "A@v1": "contains", "B@v1": "does not contain",
        "C@v1": "does not contain", "Z@v1": "does not contain",
        "gen:P": "contains", "gen:T": "contains", "gen:S": "contains",
        "dedup:A": "contains", "dedup:B": "does not contain",
        "shard1": "does not contain", "shard2": "does not contain",
        "shard3": "contains", "mix1": "does not contain",
        "mix2": "contains", "mixD": "does not contain", "mixY": "contains",
        "ck6": "does not contain", "ck9": "contains", "D": "contains",
        "Y": "does not contain",
    }
    actual = {**out["A"], **out["checkpoints_A"]}
    for k, want in expA.items():
        assert actual[k] == want, (k, actual[k], want)
    out["explicit_hand_table_ok"] = True
    return out


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    assert RUN_E_DB.exists(), "run tools/build_run_e_store.py first"
    store0 = Store(RUN_E_DB)
    try:
        base = baseline(store0)
        reqA0 = make_withdraw_request(store0, "A")
        reqC0 = make_withdraw_request(store0, "C")
        ext = ExtensionConfig()
        aliases = {a: store0.resolve(a) for a in
                   ("R1", "R1_swapped", "R2", "A@v1", "B@v1", "C@v1", "Z@v1",
                    "gen:P", "gen:T", "gen:S", "dedup:A", "dedup:B",
                    "shard1", "shard2", "shard3", "mix1", "mix2", "mixD", "mixY")}
        map3 = store0.get_maps(aliases["shard3"])[0]
    finally:
        store0.close()
    results = {"unmutated_withdraw_A": base["A"],
               "unmutated_withdraw_C": base["C"],
               "unmutated_checkpoints_A": base["checkpoints_A"],
               "all_artifacts_withdraw_A": base["all_A"]}
    results["unmutated_ok"] = base["explicit_hand_table_ok"]

    def fresh(name):
        db = WORK / f"{name}.sqlite"
        copy_db(RUN_E_DB, db)
        return db, Store(db)

    # 1. delete trace step 3 segment 1.
    db, st = fresh("delete_trace_step3")
    try:
        with st.conn:
            tid = st.conn.execute(
                "SELECT trace_id FROM step_traces WHERE run_id='runE' AND step=3"
            ).fetchone()["trace_id"]
            st.conn.execute("DELETE FROM step_trace_rows WHERE trace_id=?", (tid,))
            st.conn.execute("DELETE FROM step_traces WHERE trace_id=?", (tid,))
        reqA = make_withdraw_request(st, "A")
        expect(C(st, "ck6", reqA, ext), "may contain", "ck6", ["step 3"])
        a9 = expect(C(st, "ck9", reqA, ext), "contains", "ck9")
        assert "step 3" in blob(a9) and "whole-sample read assumed (F9, L9)" in a9.notes
        aD = expect(C(st, "D", reqA, ext), "contains", "D")
        assert "step 3" in blob(aD)
        expect(C(st, "Y", reqA, ext), "may contain", "Y", ["step 3"])
        for a in ("R1", "R2", "shard1", "mix1", "mix2"):
            assert A(st, a, reqA, ext).kind.value == base["A"][a], a
        results["delete_trace_step3_segment1"] = {
            "ck6": "may contain", "ck9": "contains", "D": "contains",
            "Y": "may contain", "shards/mixtures/releases": "unchanged",
        }
    finally:
        st.close()

    # 2. half coverage at step 4 segment 1.
    db, st = fresh("half_coverage_step4")
    try:
        tr = st.get_trace("runE", 4)
        last_rows = [r for r in tr["rows"] if r["sample_index"] == 3]
        total = sum(r["token_end"] - r["token_start"] for r in last_rows)
        cut = total // 2
        ur = {"sample_index": 3, "sample_token_start": cut,
              "sample_token_end": total, "cut_position": cut}
        with st.conn:
            st.conn.execute(
                "UPDATE step_traces SET coverage_mark='half', uncovered_range_json=?, "
                "consumed_samples=4, batch_size=4 "
                "WHERE run_id='runE' AND step=4",
                (json.dumps(ur),),
            )
        reqA = make_withdraw_request(st, "A")
        expect(C(st, "ck6", reqA, ext), "may contain", "ck6", ["uncovered range in step 4"])
        a9 = expect(C(st, "ck9", reqA, ext), "contains", "ck9")
        assert "step 4" in blob(a9)
        aD = expect(C(st, "D", reqA, ext), "contains", "D")
        assert "step 4" in blob(aD)
        expect(C(st, "Y", reqA, ext), "may contain", "Y", ["step 4"])
        results["half_coverage_step4_segment1"] = {
            "cut_position": cut, "consumed_samples": 4, "ck6": "may contain",
            "ck9": "contains", "D": "contains", "Y": "may contain",
        }
    finally:
        st.close()

    # 3. delete one edge (R2.jsonl:2 from Z@v1 Z.jsonl:1).
    db, st = fresh("delete_one_edge")
    try:
        r2 = aliases["R2"]
        occ = st.find_occurrence(r2, "R2.jsonl:2")
        assert occ is not None
        with st.conn:
            eid = st.conn.execute(
                "SELECT edge_id FROM edges WHERE child_key=?", (occ["occurrence_key"],)
            ).fetchone()["edge_id"]
            st.conn.execute("DELETE FROM edge_parents WHERE edge_id=?", (eid,))
            st.conn.execute("DELETE FROM edges WHERE edge_id=?", (eid,))
        reqA = make_withdraw_request(st, "A")
        expect(A(st, "R2", reqA, ext), "may contain", "R2", ["R2.jsonl:2"])
        for a in ("R1", "R1_swapped"):
            expect(A(st, a, reqA, ext), "contains", a)
        for a in ("A@v1", "B@v1", "C@v1", "Z@v1", "gen:P", "gen:T", "gen:S",
                  "dedup:A", "dedup:B", "shard1", "shard2", "shard3",
                  "mix1", "mix2", "mixD", "mixY"):
            assert A(st, a, reqA, ext).kind.value == base["A"][a], a
        results["delete_one_edge"] = {"R2": "may contain naming R2.jsonl:2",
                                      "others": "unchanged"}
    finally:
        st.close()

    # 4. delete shard1 wrapper map.
    db, st = fresh("delete_one_tokenization_map")
    try:
        s1 = aliases["shard1"]
        with st.conn:
            mids = [r["map_id"] for r in st.conn.execute(
                "SELECT map_id FROM shard_maps WHERE artifact_id=? AND map_namespace='wrapper'",
                (s1,))]
            assert mids
            st.conn.execute("DELETE FROM shard_map_rows WHERE map_id=?", (mids[0],))
            st.conn.execute("DELETE FROM shard_maps WHERE map_id=?", (mids[0],))
        reqA = make_withdraw_request(st, "A")
        a1 = expect(A(st, "shard1", reqA, ext), "not covered", "shard1")
        assert a1.reason == "record missing"
        expect(A(st, "shard2", reqA, ext), "does not contain", "shard2")
        expect(A(st, "shard3", reqA, ext), "contains", "shard3")
        expect(A(st, "mix1", reqA, ext), "may contain", "mix1", [s1, "missing"])
        expect(A(st, "mixD", reqA, ext), "may contain", "mixD", [s1, "missing"])
        expect(A(st, "mix2", reqA, ext), "contains", "mix2")
        expect(A(st, "mixY", reqA, ext), "contains", "mixY")
        expect(C(st, "ck6", reqA, ext), "may contain", "ck6", [s1, "missing"])
        expect(C(st, "ck9", reqA, ext), "contains", "ck9")
        expect(C(st, "D", reqA, ext), "contains", "D")
        expect(C(st, "Y", reqA, ext), "may contain", "Y", [s1, "missing"])
        for a in ("R1", "R1_swapped", "R2", "A@v1", "B@v1", "C@v1", "Z@v1"):
            assert A(st, a, reqA, ext).kind.value == base["A"][a], a
        listing = build_listing(st, reqA, ext)
        nc = {x["id"]: x for x in listing["not_covered"]}
        assert s1 in nc and nc[s1].get("reason") == "record missing", nc
        covers = listing["covers"]
        assert s1 not in covers.get("shards", [])
        assert aliases["shard2"] in covers.get("shards", [])
        assert aliases["shard3"] in covers.get("shards", [])
        for mid in ("mix1", "mix2", "mixD", "mixY"):
            assert mid in [x if isinstance(x, str) else x.get("id") for x in covers.get("mixtures", [])] or mid in json.dumps(covers.get("mixtures", [])), (mid, covers)
        for rid in ("runE", "runD", "runY"):
            assert rid in json.dumps(covers.get("runs", [])), (rid, covers)
        for cid in ("ck6", "ck9", "D", "Y"):
            assert cid in json.dumps(covers.get("checkpoints", [])), (cid, covers)
        results["delete_one_tokenization_map"] = {
            "shard1": "not covered (record missing)", "mix1/mixD": "may contain",
            "ck6/Y": "may contain", "shard2/shard3/ck9/D": "ok",
            "listing_not_covered_names_shard1": True,
        }
    finally:
        st.close()

    # 5. downgrade gen:T edge to file-level.
    db, st = fresh("downgrade_one_edge_file_level")
    try:
        gen_t = aliases["gen:T"]
        occ = st.find_occurrence(gen_t, "gen_T.jsonl:1")
        with st.conn:
            st.conn.execute("UPDATE edges SET label='file-level' WHERE child_key=?",
                            (occ["occurrence_key"],))
        reqA = make_withdraw_request(st, "A")
        expect(A(st, "gen:T", reqA, ext), "may contain", "gen:T", ["file-level"])
        for a in ("R1", "R1_swapped"):
            expect(A(st, a, reqA, ext), "contains", a)
        expect(A(st, "R2", reqA, ext), "does not contain", "R2")
        expect(A(st, "shard3", reqA, ext), "may contain", "shard3", ["file-level"])
        for a in ("mix2", "mixY"):
            expect(A(st, a, reqA, ext), "may contain", a)
        expect(C(st, "ck9", reqA, ext), "may contain", "ck9", ["file-level"])
        expect(C(st, "D", reqA, ext), "may contain", "D", ["file-level"])
        expect(C(st, "ck6", reqA, ext), "does not contain", "ck6")
        expect(C(st, "Y", reqA, ext), "does not contain", "Y")
        for a in ("A@v1", "B@v1", "C@v1", "Z@v1", "shard1", "shard2",
                  "mix1", "mixD", "dedup:A", "dedup:B"):
            assert A(st, a, reqA, ext).kind.value == base["A"][a], a
        results["downgrade_one_edge_file_level"] = {
            "gen:T": "may contain (file-level)", "shard3": "may contain",
            "mix2/mixY": "may contain", "ck9/D": "may contain",
            "ck6/Y": "does not contain", "R1/R1_swapped": "contains",
        }
    finally:
        st.close()

    # 6. corrupt R2 content_digest -> loud stop, others unchanged.
    db, st = fresh("corrupt_one_digest")
    try:
        r2 = aliases["R2"]
        with st.conn:
            st.conn.execute("UPDATE artifacts SET content_digest=? WHERE artifact_id=?",
                            ("0" * 64, r2))
        reqA = make_withdraw_request(st, "A")
        # Unaffected artifacts answer normally on same store.
        for a in ("R1", "R1_swapped", "A@v1", "B@v1", "C@v1", "Z@v1",
                  "gen:P", "gen:T", "gen:S", "dedup:A", "dedup:B",
                  "shard1", "shard2", "shard3", "mix1", "mix2", "mixD", "mixY"):
            assert A(st, a, reqA, ext).kind.value == base["A"][a], a
        for cid in ("ck6", "ck9", "D", "Y"):
            assert C(st, cid, reqA, ext).kind.value == base["checkpoints_A"][cid], cid
    finally:
        st.close()
    p = cli(db, "answer", "--withdraw", "A", "--artifact", "R2")
    assert p.returncode != 0 and p.stdout.strip() == "", (p.returncode, p.stdout)
    assert "loud_artifact_digest" in p.stderr and "mismatch" in p.stderr, p.stderr
    assert ("R2" in p.stderr) or (aliases["R2"] in p.stderr), p.stderr
    results["corrupt_one_digest"] = {
        "exit": p.returncode, "stdout_empty": True,
        "named": "loud_artifact_digest" in p.stderr,
        "others_unchanged": True,
    }

    # 7. label-only observed on shard3 position map.
    db, st = fresh("label_only_position_map_observed")
    try:
        s3 = aliases["shard3"]
        with st.conn:
            st.conn.execute(
                "UPDATE shard_maps SET label='observed' WHERE artifact_id=? AND map_namespace='wrapper'",
                (s3,),
            )
        reqA = make_withdraw_request(st, "A")
        a3 = expect(A(st, "shard3", reqA, ext), "may contain", "shard3")
        fl = a3.failing_link or {}
        assert fl.get("condition") == "f" and int(fl.get("map_id")) == int(map3["map_id"]), fl
        for a in ("mix2", "mixY"):
            expect(A(st, a, reqA, ext), "may contain", a)
        expect(C(st, "ck9", reqA, ext), "may contain", "ck9", ["2.2(f)", "condition"])
        expect(C(st, "D", reqA, ext), "may contain", "D", ["2.2(f)", "condition"])
        expect(C(st, "Y", reqA, ext), "may contain", "Y", ["2.2(f)", "condition"])
        expect(C(st, "ck6", reqA, ext), "does not contain", "ck6")
        for a in ("R1", "R1_swapped", "R2", "A@v1", "B@v1", "C@v1", "Z@v1",
                  "gen:P", "gen:T", "gen:S", "dedup:A", "dedup:B",
                  "shard1", "shard2"):
            assert A(st, a, reqA, ext).kind.value == base["A"][a], a
        results["label_only_position_map_observed"] = {
            "shard3": "may contain (condition f)", "map_id": map3["map_id"],
            "mix2/mixY/ck9/D/Y": "may contain", "ck6": "does not contain",
        }
    finally:
        st.close()

    # 8. record-level B with observed A and file-level B.
    db, st = fresh("record_level_B_with_A_and_B_file_level")
    try:
        A_id = aliases["A@v1"]
        out = WORK / "record_B_test.jsonl"
        out.write_text(json.dumps({"id": "r", "text": "x"}) + "\n")
        art = st.write_artifact(
            kind="record_test", path=str(out), step_name="two_links",
            step_version="1", param_digest="p", input_ids=[A_id],
            edge_specs=[
                {
                    "child_locator": "record_B_test.jsonl:1",
                    "transform_name": "copy_a", "transform_version": "1",
                    "param_digest": "p", "parent_mode": "all",
                    "label": "observed", "generation": False,
                    "parents": [{"artifact_id": A_id, "locator": "A.jsonl:1",
                                 "role": "used"}],
                },
                {
                    "child_locator": "record_B_test.jsonl:1",
                    "transform_name": "file_b", "transform_version": "1",
                    "param_digest": "p", "parent_mode": "all",
                    "label": "file-level", "generation": False,
                    "parents": [],
                    "metadata": {"file_family": "B.jsonl", "source": "B"},
                },
            ],
        )
        reqB = make_withdraw_request(st, "B")
        ans = answer(st, art, reqB, ext)
        expect(ans, "may contain", "record_B", ["file-level", "B.jsonl"])
        assert ans.kind != AnswerKind.CONTAINS
        results["record_level_B_with_A_observed_and_B_file_level"] = {
            "answer": "may contain", "failing_label": ans.failing_link.get("label")
            if ans.failing_link else None,
        }
    finally:
        st.close()

    # 9. withdraw C unmutated + faults.
    store_c = Store(RUN_E_DB)
    try:
        reqC = make_withdraw_request(store_c, "C")
        a3 = expect(A(store_c, "shard3", reqC, ext), "does not contain", "shard3/C")
        assert any("generating-model exposure not assessed" in n for n in a3.notes), a3.notes
        a1 = expect(A(store_c, "R1", reqC, ext), "contains", "R1/C")
        assert any("process evidence" in n for n in a1.notes), a1.notes
    finally:
        store_c.close()
    results["withdraw_C_unmutated"] = {
        "shard3": "does not contain (generating-model exposure not assessed)",
        "R1": "contains (process evidence)",
    }

    def withdraw_c_fault(name, mutate, expected_names):
        db, st = fresh(name)
        try:
            mutate(st)
            reqC = make_withdraw_request(st, "C")
            ext2 = ExtensionConfig()
            for a in ("shard3", "mix2", "mixY"):
                expect(A(st, a, reqC, ext2), "may contain", f"{name}/{a}",
                       expected_names)
            for cid in ("ck9", "D"):
                expect(C(st, cid, reqC, ext2), "may contain", f"{name}/{cid}",
                       expected_names)
            for cid in ("ck6", "Y"):
                expect(C(st, cid, reqC, ext2), "does not contain", f"{name}/{cid}")
            for a in ("R1", "R1_swapped"):
                expect(A(st, a, reqC, ext2), "contains", f"{name}/{a}")
            expect(A(st, "R2", reqC, ext2), "does not contain", f"{name}/R2")
            results[name] = {"checked": expected_names}
        finally:
            st.close()

    def mut_bound_unestablished(st):
        occ = st.find_occurrence(aliases["gen:P"], "gen_P.jsonl:1")
        with st.conn:
            st.conn.execute("UPDATE edges SET bound_established=0 WHERE child_key=?",
                            (occ["occurrence_key"],))

    def mut_log_outside(st):
        occ = st.find_occurrence(aliases["gen:P"], "gen_P.jsonl:1")
        edge = st.get_edges_for_child(occ["occurrence_key"])[0]
        log = st.get_harness_log(edge["harness_log_id"])
        entries = dict(log["entries_parsed"])
        b_occ = st.find_occurrence(aliases["B@v1"], "B.jsonl:1")
        entries["reads"] = list(entries["reads"]) + [b_occ["occurrence_key"]]
        with st.conn:
            st.conn.execute("UPDATE harness_logs SET entries=? WHERE log_id=?",
                            (json.dumps(entries), log["log_id"]))

    def mut_no_log(st):
        occ = st.find_occurrence(aliases["gen:P"], "gen_P.jsonl:1")
        with st.conn:
            st.conn.execute(
                "UPDATE edges SET bound_established=1, harness_log_id=NULL "
                "WHERE child_key=?", (occ["occurrence_key"],)
            )

    withdraw_c_fault("withdraw_C_P_bound_unestablished", mut_bound_unestablished,
                     ["job-P"])
    withdraw_c_fault("withdraw_C_P_log_read_outside_handoff", mut_log_outside,
                     ["job-P"])
    withdraw_c_fault("withdraw_C_P_bound_established_field_without_log", mut_no_log,
                     ["job-P", "harness log missing"])
    results["withdraw_C_model_entry_row_extension_off"] = {
        "status": "not run (extension row off per 5.5)",
    }

    # 10. withdraw C S passage in scope only.
    db, st = fresh("withdraw_C_S_passage_in_scope_only")
    try:
        gen_s = aliases["gen:S"]
        occ = st.find_occurrence(gen_s, "gen_S.jsonl:1")
        edges = st.get_edges_for_child(occ["occurrence_key"])
        assert edges
        eid = edges[0]["edge_id"]
        parents = st.get_edge_parents(eid)
        c_parent = None
        for p in parents:
            po = st.get_occurrence(p["parent_key"])
            if po and po["artifact_id"] == aliases["C@v1"]:
                c_parent = p
        assert c_parent is not None
        with st.conn:
            st.conn.execute(
                "UPDATE edge_parents SET role='in_scope_only' WHERE edge_id=? AND parent_key=?",
                (eid, c_parent["parent_key"]),
            )
        reqC = make_withdraw_request(st, "C")
        for a in ("R1", "R1_swapped"):
            ans = expect(A(st, a, reqC, ext), "may contain", f"S_in_scope/{a}")
            assert "gen:S" in blob(ans) or "job-S" in blob(ans) or "in scope" in blob(ans), blob(ans)
        ans_s = expect(A(st, "gen:S", reqC, ext), "may contain", "gen:S")
        assert "job-S" in blob(ans_s) or "in scope" in blob(ans_s), blob(ans_s)
        expect(A(st, "R2", reqC, ext), "does not contain", "R2/C")
        for a in ("shard1", "shard2", "shard3", "mix1", "mix2", "mixD", "mixY"):
            assert A(st, a, reqC, ext).kind.value == base["C"][a], a
        for cid in ("ck6", "ck9", "D", "Y"):
            assert C(st, cid, reqC, ext).kind.value == base["checkpoints_C"][cid], cid
        results["withdraw_C_S_passage_in_scope_only"] = {
            "R1/R1_swapped/gen:S": "may contain", "R2": "does not contain C",
            "shards/mixtures/checkpoints": "unchanged",
        }
    finally:
        st.close()

    # 11. unregistered checkpoint.
    st = Store(RUN_E_DB)
    try:
        reqA = make_withdraw_request(st, "A")
        ans = C(st, "ck-unregistered", reqA, ext)
        expect(ans, "not covered", "unregistered checkpoint")
        assert ans.reason == "not registered"
        results["unregistered_checkpoint_query"] = {
            "answer": ans.kind.value, "reason": ans.reason,
        }
    finally:
        st.close()

    results["all_passed"] = True
    (WORK / "check_result.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
