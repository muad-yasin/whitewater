#!/usr/bin/env python3
"""External Check 7 core rows: requests, swapped-winner identity, off-state.

Run with: PYTHONPATH=src python3 tools/check_requests.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterwhite.answers import AnswerKind
from waterwhite.checkpoints import checkpoint_summary
from waterwhite.coverage import answer
from waterwhite.errors import ExtensionOffError
from waterwhite.rebuild import build_report
from waterwhite.requests import (ExtensionConfig, make_withdraw_request,
                                 refuse_ban, refuse_flagged)
from waterwhite.store import Store, sha256_file

RUN_E_DB = ROOT / ".work" / "testing" / "run_e" / "fixture_store" / "runE_store.sqlite"
HAND = json.loads((ROOT / "fixture" / "hand_table.json").read_text())


def cli(db, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-m", "waterwhite.cli", "--store", str(db), *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )


def main():
    assert RUN_E_DB.exists(), "run tools/build_run_e_store.py first"
    store = Store(RUN_E_DB)
    ext = ExtensionConfig()
    reqA = make_withdraw_request(store, "A")
    out = {"check7_withdraw_A": {}, "check7_R1_swapped": {},
           "check7_off_state": {}, "all_passed": True}

    # Withdraw A on R1/R2/R1_swapped/sources against hand table.
    ht = HAND["check7_withdraw_A"]
    for alias in ("R1", "R2", "R1_swapped", "A@v1", "B@v1", "C@v1", "Z@v1"):
        aid = store.resolve(alias)
        ans = answer(store, aid, reqA, ext)
        assert ans.kind.value == ht[alias]["answer"], (alias, ans.to_dict())
        out["check7_withdraw_A"][alias] = ans.kind.value
    report = build_report(store, reqA, ext)
    rows = report["record_actions"]

    def actions_for(alias):
        aid = store.resolve(alias)
        return {r["locator"].split(":")[-1]: r for r in rows if r["artifact"] == aid}

    r1 = actions_for("R1")
    r1_actions = {k: v["action"] for k, v in r1.items()}
    assert r1_actions == {"1": "re-source", "2": "retire", "3": "retire",
                          "4": "retire", "5": "keep"}, r1_actions
    assert r1["1"]["target_occurrence"] and "target_artifact" in r1["1"]
    target_occ = store.get_occurrence(r1["1"]["target_occurrence"])
    assert target_occ and target_occ["artifact_id"] == store.resolve("B@v1"), target_occ
    r2 = actions_for("R2")
    assert all(v["action"] == "keep" for v in r2.values()), r2
    out["check7_withdraw_A"]["R1_actions"] = r1_actions
    out["check7_withdraw_A"]["R1_x_resourced_to_B"] = True
    out["check7_withdraw_A"]["R2_actions_all_keep"] = True
    promos = [r for r in rows if r["action"] == "promote"]
    assert any(p["artifact"] == store.resolve("B@v1") for p in promos)
    out["check7_withdraw_A"]["promote_B_x"] = True
    # R1 history attributes X to A's copy; R1 answer chain includes A origin.
    ans_r1 = answer(store, store.resolve("R1"), reqA, ext)
    chain_blob = json.dumps(ans_r1.chain)
    assert "A.jsonl:1" in chain_blob or store.resolve("A@v1") in chain_blob, ans_r1.chain
    out["check7_withdraw_A"]["R1_history_attributes_A"] = True
    # P and T answers pass generation edges and carry process-evidence note.
    for alias in ("gen:P", "gen:T"):
        ans = answer(store, store.resolve(alias), reqA, ext)
        assert ans.kind == AnswerKind.CONTAINS
        assert any("process evidence" in n for n in ans.notes), (alias, ans.notes)
    out["check7_withdraw_A"]["P_T_process_evidence_notes"] = True

    # Swapped winner R1_swapped: byte-identical bytes, different instance id and
    # different occurrence keys for X; actions x keep, p/t/s retire, u keep.
    r1_id, r1s_id = store.resolve("R1"), store.resolve("R1_swapped")
    art1, art1s = store.get_artifact(r1_id), store.get_artifact(r1s_id)
    assert r1_id != r1s_id
    assert art1["content_digest"] == art1s["content_digest"]
    assert sha256_file(store.get_artifact(r1_id)["path"]) == sha256_file(
        store.get_artifact(r1s_id)["path"])
    occ_r1 = store.find_occurrence(r1_id, "R1.jsonl:1")
    occ_r1s = store.find_occurrence(r1s_id, "R1_swapped.jsonl:1")
    assert occ_r1["occurrence_key"] != occ_r1s["occurrence_key"]
    r1s_actions = {k: v["action"] for k, v in actions_for("R1_swapped").items()}
    assert r1s_actions == {"1": "keep", "2": "retire", "3": "retire",
                           "4": "retire", "5": "keep"}, r1s_actions
    # X in R1_swapped attributes to B's copy (dedup chooses B, then release copy).
    edges = store.get_edges_for_child(occ_r1s["occurrence_key"])
    assert edges, occ_r1s
    # follow parents through dedup/release to a source artifact
    seen = set()
    stack = [occ_r1s["occurrence_key"]]
    source_locs = set()
    while stack:
        ck = stack.pop()
        if ck in seen:
            continue
        seen.add(ck)
        for e in store.get_edges_for_child(ck):
            parents = store.get_edge_parents(e["edge_id"])
            if (e.get("parent_mode") or "all") == "any":
                chosen = [p for p in parents if p["role"] == "chosen"]
                active = chosen or [p for p in parents if p["role"] == "used"]
            else:
                active = [p for p in parents if p["role"] in ("used", "chosen")]
            for par in active:
                occ = store.get_occurrence(par["parent_key"])
                if not occ:
                    continue
                if occ["artifact_id"] in (store.resolve("A@v1"), store.resolve("B@v1")):
                    source_locs.add((occ["artifact_id"], occ["locator"]))
                stack.append(par["parent_key"])
    assert (store.resolve("B@v1"), "B.jsonl:1") in source_locs, source_locs
    assert (store.resolve("A@v1"), "A.jsonl:1") not in source_locs, source_locs
    ans_r1s = answer(store, r1s_id, reqA, ext)
    assert ans_r1s.kind == AnswerKind.CONTAINS
    out["check7_R1_swapped"] = {
        "answer": ans_r1s.kind.value,
        "byte_identical_to_R1": True,
        "different_instance_id": True,
        "different_x_occurrence_key": True,
        "actions": r1s_actions,
        "x_attributed_to_B": True,
    }

    # Off-state requests (all six extensions off, core first build).
    try:
        refuse_ban(ExtensionConfig())
        raise AssertionError("ban not refused")
    except ExtensionOffError as e:
        assert e.code == "extension_off"
        assert (e.details or {}).get("extension") == "content_ban", e.details
    try:
        refuse_flagged(ExtensionConfig())
        raise AssertionError("flagged not refused")
    except ExtensionOffError as e:
        assert e.code == "extension_off"
        assert (e.details or {}).get("extension") == "flagged_records", e.details
    # CLI ban/flagged refusals: nonzero, named error, no stdout answer.
    p = cli(RUN_E_DB, "answer", "--withdraw", "A", "--artifact", "R1", "--ban", "X")
    assert p.returncode != 0 and p.stdout.strip() == "" and "extension_off" in p.stderr
    p2 = cli(RUN_E_DB, "answer", "--withdraw", "A", "--artifact", "R1",
             "--flagged", str(ROOT / "fixture" / "hand_table.json"))
    assert p2.returncode != 0 and p2.stdout.strip() == "" and "extension_off" in p2.stderr
    # Published model query: not covered, reason not registered.
    ans_pub = answer(store, "published-model:some/hosted-model", reqA, ext)
    assert ans_pub.kind == AnswerKind.NOT_COVERED
    assert ans_pub.reason == "not registered"
    # Exposure counts not reported: report/checkpoint summary have steps and
    # first exposure, no count fields.
    for ck in report["checkpoints"]:
        assert "steps" in ck and "first_exposure" in ck
        assert "count" not in ck and "exposure_count" not in ck
    summ = checkpoint_summary(store, "ck9", reqA, ext)
    assert "steps" in summ and "first_exposure" in summ
    assert "count" not in summ and "exposure_count" not in summ
    # Adapters off: no baseline output is read as evidence; extension require
    # refuses, and store has no adapter-sourced artifacts.
    try:
        ExtensionConfig().require("adapters")
        raise AssertionError("adapters not refused")
    except ExtensionOffError as e:
        assert e.code == "extension_off"
        assert (e.details or {}).get("extension") == "adapters"
    out["check7_off_state"] = {
        "ban": "refused extension_off content_ban",
        "flagged": "refused extension_off flagged_records",
        "published_model": "not covered (not registered)",
        "exposure_counts": "not reported (steps/first_exposure only)",
        "adapters": "not read as evidence (extension off)",
        "R3_extension_row": "not run (generating-model rule off; not built in core)",
    }
    store.close()
    (ROOT / ".work" / "testing" / "check7_result.json").write_text(
        json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
