#!/usr/bin/env python3
"""External Check 1/2/8 (+ basic Check 7) on the built run E store.

Run after tools/build_run_e_store.py:
  PYTHONPATH=src python3 tools/check_run_e.py
Prints a JSON report and exits nonzero on a failed assertion.  Oracle logs are
read from .work/testing/run_e/oracle_logs (Megatron core_v0.20.0 output)."""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterwhite.answers import AnswerKind
from waterwhite.checkpoints import answer_checkpoint, checkpoint_summary
from waterwhite.coverage import answer
from waterwhite.join import register_segment_traces
from waterwhite.rebuild import build_report
from waterwhite.requests import ExtensionConfig, make_withdraw_request
from waterwhite.store import Store

WORK = ROOT / ".work" / "testing" / "run_e"
OUT = WORK / "fixture_store"
DB = OUT / "runE_store.sqlite"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_db(src: Path, dst: Path):
    if dst.exists():
        dst.unlink()
    s = sqlite3.connect(src)
    d = sqlite3.connect(dst)
    s.backup(d)
    d.close()
    s.close()


def load_json(p):
    return json.loads(Path(p).read_text())


def oracle_expected_rows(log, labels_to_aids, seg_id, cut_step=None, cut=0):
    out = []
    for st in log["steps"]:
        step = st["step"]
        rows = []
        for smp in st["samples"]:
            remaining = None
            if cut_step == step and smp["sample_index"] == 3:
                remaining = cut
            for r in smp["rows"]:
                sid = labels_to_aids[r["shard_id"]]
                start, end = int(r["token_start"]), int(r["token_end"])
                if remaining is not None:
                    if remaining <= 0:
                        continue
                    take = min(end - start, remaining)
                    end = start + take
                    remaining -= take
                rows.append({
                    "sample_index": int(smp["sample_index"]),
                    "shard_id": sid,
                    "ordinal": int(r["ordinal"]),
                    "token_start": start,
                    "token_end": end,
                })
        out.append((step, rows))
    return out


def row_key(r):
    return (int(r["sample_index"]), r["shard_id"], int(r["ordinal"]),
            int(r["token_start"]), int(r["token_end"]))


def check1_and_8(store):
    ids = load_json(OUT / "ids.json")
    aliases = ids["aliases"]
    labels_to_aids = {k: aliases[k] for k in ("shard1", "shard2", "shard3")}
    cut = ids["seeds"]["step8_cut_position"]
    jobs = [
        ("seg1", "runE", "runE_seg1", None),
        ("seg2", "runE", "runE_seg2", 8),
        ("segD", "runD", "runD", None),
        ("segY", "runY", "runY", None),
    ]
    results = {"oracle_steps": 0, "oracle_rows": 0,
               "segments": [], "skipped_sanitizer_line": None}
    for seg_id, run_id, job, cut_step in jobs:
        log = load_json(WORK / "oracle_logs" / f"{job}.json")
        expected = oracle_expected_rows(log, labels_to_aids, seg_id,
                                        cut_step=cut_step, cut=cut)
        seg = store.get_segment(seg_id)
        s, e = int(seg["step_start"]), int(seg["step_end"])
        assert len(expected) == e - s + 1
        for step, exp_rows in expected:
            tr = store.get_trace(run_id, step)
            assert tr is not None, f"missing trace {run_id} {step}"
            got = sorted(tr["rows"], key=row_key)
            want = sorted(exp_rows, key=row_key)
            assert [row_key(r) for r in got] == [row_key(r) for r in want], (
                f"oracle diff {seg_id} step {step}: got {len(got)} want {len(want)}"
            )
            assert int(tr["consumed_samples"]) == 4 and int(tr["batch_size"]) == 4
            assert len({r["sample_index"] for r in tr["rows"]}) == 4
            if cut_step == step:
                assert tr["coverage_mark"] == "half", tr["coverage_mark"]
                ur = tr.get("uncovered_range")
                assert ur and int(ur["cut_position"]) == cut
                assert int(ur["sample_index"]) == 3
                assert int(ur["sample_token_start"]) == cut
                assert int(ur["sample_token_end"]) == 33
            else:
                assert tr["coverage_mark"] == "whole", (seg_id, step, tr["coverage_mark"])
                assert not tr.get("uncovered_range")
            results["oracle_steps"] += 1
            results["oracle_rows"] += len(want)
        results["segments"].append({
            "segment": seg_id, "run": run_id, "steps": e - s + 1,
            "rows_equal_oracle": True,
        })
    # Skipped sanitizer line: raw shard3 chunk had 4 lines, line 2 dropped;
    # tokenized shard3 has exactly 3 documents at ordinals 0,1,2 with the
    # oracle's spans (T=91,U=75,V=61 total 227) and no shifted ordinal.
    drops = store.get_drops()
    skip_drops = [d for d in drops if d["locator"] == "shard3_raw.jsonl:2"]
    assert len(skip_drops) == 1 and skip_drops[0]["reason"] == "empty", drops
    shard3 = aliases["shard3"]
    map3 = store.get_maps(shard3)
    assert len(map3) == 1 and map3[0]["verification"] == "passed"
    assert map3[0]["label"] == "recovered" and map3[0]["declared_count"] == 3
    rows3 = store.get_map_rows(map3[0]["map_id"])
    assert [(r["ordinal"], r["token_start"], r["token_end"]) for r in rows3] == [
        (0, 0, 91), (1, 91, 166), (2, 166, 227)
    ]
    results["skipped_sanitizer_line"] = {
        "raw_lines": 4, "dropped_line": 2, "drop_reason": "empty",
        "docs_after": 3, "spans": [[r["token_start"], r["token_end"]] for r in rows3],
    }
    # Check 8 checkpoints against the hand-written table.
    table = load_json(ROOT / "fixture" / "hand_table.json")["check8_checkpoints_withdraw_A"]
    reqA = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    ck_results = {}
    for key, cid in (("checkpoint 6", "ck6"), ("checkpoint 9", "ck9"),
                     ("D", "D"), ("Y", "Y")):
        ans = answer_checkpoint(store, cid, reqA, ext)
        exp = table[key]
        assert ans.kind.value == exp["answer"], (key, ans.to_dict())
        if exp["answer"] == "contains":
            assert any(exp["basis"] in n for n in ans.notes), (key, ans.notes)
        if key == "checkpoint 9":
            assert any("uncovered range in step 8" in n for n in ans.notes), ans.notes
        ck_results[cid] = {"answer": ans.kind.value, "notes": ans.notes}
    summary = checkpoint_summary(store, "ck9", reqA, ext)
    assert summary["first_exposure"] == 7
    assert "count" not in summary and "exposure_count" not in summary
    # Basic Check 7 hand-table answers and R1 report actions.
    ht7 = load_json(ROOT / "fixture" / "hand_table.json")["check7_withdraw_A"]
    check7 = {}
    for alias in ("R1", "R2", "R1_swapped", "A@v1", "B@v1", "C@v1", "Z@v1"):
        ans = answer(store, store.resolve(alias), reqA, ext)
        assert ans.kind.value == ht7[alias]["answer"], (alias, ans.to_dict())
        check7[alias] = ans.kind.value
    r1 = store.resolve("R1")
    report = build_report(store, reqA, ext)
    r1_actions = {}
    for row in report["record_actions"]:
        if row["artifact"] == r1:
            line = row["locator"].split(":")[-1]
            r1_actions[line] = row["action"]
    expected_actions = {"1": "re-source", "2": "retire", "3": "retire",
                        "4": "retire", "5": "keep"}
    assert r1_actions == expected_actions, r1_actions
    promos = [r for r in report["record_actions"] if r["action"] == "promote"]
    assert promos and any(p["artifact"] == store.resolve("B@v1") for p in promos)
    assert report["unresolved"] == [], report["unresolved"][:3]
    results["check8"] = ck_results
    results["check7_basic"] = {"answers": check7, "r1_actions": r1_actions,
                               "promoted_b": True, "unresolved": 0}
    return results


def check2(store):
    ids = load_json(OUT / "ids.json")
    reqA = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    tmp = OUT / "check2_copies"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    out = {}

    def checkpoint_kinds(st):
        return {cid: answer_checkpoint(st, cid, reqA, ext).kind.value
                for cid in ("ck6", "ck9", "D", "Y")}

    def mixture_kinds(st):
        return {m: answer(st, st.resolve(m), reqA, ext).kind.value
                for m in ("mix1", "mix2", "mixD", "mixY")}

    expected_ck = {"ck6": "does not contain", "ck9": "contains",
                   "D": "contains", "Y": "does not contain"}
    expected_mix = {"mix1": "does not contain", "mix2": "contains",
                    "mixD": "does not contain", "mixY": "contains"}

    # (i) withhold caches only, keep settings and recorded digests.
    db1 = tmp / "store_i.sqlite"
    copy_db(DB, db1)
    st1 = Store(db1)
    try:
        with st1.conn:
            st1.conn.execute("DELETE FROM step_trace_rows")
            st1.conn.execute("DELETE FROM step_traces")
            for seg in st1.conn.execute("SELECT segment_id, cache_files_json FROM run_segments").fetchall():
                cf = json.loads(seg["cache_files_json"] or "{}")
                fake = {k: f"/nonexistent/withheld/{seg['segment_id']}/{k}" for k in cf}
                st1.conn.execute(
                    "UPDATE run_segments SET cache_files_json=? WHERE segment_id=?",
                    (json.dumps(fake), seg["segment_id"]),
                )
        replay_ok = {}
        for seg_id in ("seg1", "seg2", "segD", "segY"):
            res = register_segment_traces(st1, seg_id)
            assert not res.get("missing"), (seg_id, res)
            seg = st1.get_segment(seg_id)
            digests = json.loads(seg["cache_digests_json"])
            replay_dir = db1.parent / "replay" / seg_id
            assert replay_dir.exists(), replay_dir
            for role in digests:
                p = replay_dir / role
                assert p.exists(), p
                assert sha256_file(p) == digests[role], (seg_id, role)
            replay_ok[seg_id] = len(digests)
        # Replayed traces are identical to the original store's traces.
        seg_runs = {"seg1": "runE", "seg2": "runE", "segD": "runD", "segY": "runY"}
        for seg_id, run_id in seg_runs.items():
            s, e = (int(st1.get_segment(seg_id)["step_start"]),
                    int(st1.get_segment(seg_id)["step_end"]))
            for step in range(s, e + 1):
                t0 = store.get_trace(run_id, step)
                t1 = st1.get_trace(run_id, step)
                assert [row_key(r) for r in t0["rows"]] == [row_key(r) for r in t1["rows"]]
                assert t0["coverage_mark"] == t1["coverage_mark"]
                assert t0["uncovered_range_json"] == t1["uncovered_range_json"]
        assert checkpoint_kinds(st1) == expected_ck
        out["i_withhold_caches_only"] = {
            "replay_byte_identical": True, "roles": replay_ok,
            "checkpoints": checkpoint_kinds(st1), "mixtures": mixture_kinds(st1),
        }
    finally:
        st1.close()

    # (ii) withhold caches and change seed: replay rejected, digests differ.
    for mode in ("ii_change_seed", "iii_no_settings_digests"):
        db = tmp / f"store_{mode}.sqlite"
        copy_db(DB, db)
        st = Store(db)
        try:
            with st.conn:
                st.conn.execute("DELETE FROM step_trace_rows")
                st.conn.execute("DELETE FROM step_traces")
                for seg in st.conn.execute(
                    "SELECT segment_id, settings_json, cache_files_json, seed "
                    "FROM run_segments"
                ).fetchall():
                    cf = json.loads(seg["cache_files_json"] or "{}")
                    fake = {k: f"/nonexistent/withheld/{seg['segment_id']}/{k}" for k in cf}
                    if mode == "ii_change_seed":
                        settings = json.loads(seg["settings_json"]) or {}
                        settings["random_seed"] = int(settings.get("random_seed", 0)) + 1000
                        st.conn.execute(
                            "UPDATE run_segments SET cache_files_json=?, settings_json=?, seed=? "
                            "WHERE segment_id=?",
                            (json.dumps(fake), json.dumps(settings),
                             int(seg["seed"] or 0) + 1000, seg["segment_id"]),
                        )
                    else:
                        st.conn.execute(
                            "UPDATE run_segments SET cache_files_json=?, settings_json=NULL, "
                            "cache_digests_json='{}' WHERE segment_id=?",
                            (json.dumps(fake), seg["segment_id"]),
                        )
            missing = {}
            for seg_id in ("seg1", "seg2", "segD", "segY"):
                res = register_segment_traces(st, seg_id)
                assert res["traces_written"] == 0 and res.get("missing"), (seg_id, res)
                missing[seg_id] = res["missing"]
                if mode == "ii_change_seed":
                    assert "replay digest mismatch" in res["missing"], res
                else:
                    assert "no recorded digest" in res["missing"], res
            ck_answers = {}
            for cid in ("ck6", "ck9", "D", "Y"):
                ans = answer_checkpoint(st, cid, reqA, ext)
                assert ans.kind == AnswerKind.MAY_CONTAIN, (cid, ans.to_dict())
                assert "data-order trace missing" in json.dumps(ans.to_dict()), ans.to_dict()
                ck_answers[cid] = {"answer": ans.kind.value,
                                   "reason": ans.reason}
            mks = mixture_kinds(st)
            assert mks == expected_mix, mks
            out[mode] = {"missing": missing, "checkpoints": ck_answers,
                         "mixtures": mks}
        finally:
            st.close()
    return out


def main():
    store = Store(DB)
    try:
        report = {
            "check1_and_8": check1_and_8(store),
            "check2": check2(store),
            "all_passed": True,
        }
    finally:
        store.close()
    (OUT / "check_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
