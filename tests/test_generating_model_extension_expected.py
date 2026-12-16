"""Phase B independent expected acceptance checks for the generating-model rule.

Authored from deliverable.md and fixture/check_generating_model_expected.json
before any on-state implementation exists (OWNER-002, W5).  The xfail markers
are removed when the extension implementation lands; the off-state test is
already green and must stay unchanged."""
from __future__ import annotations

import json

import pytest

from conftest import ROOT
from waterwhite.answers import AnswerKind
from waterwhite.checkpoints import answer_checkpoint
from waterwhite.coverage import answer
from waterwhite.rebuild import build_report
from waterwhite.replica import write_jsonl
from waterwhite.requests import ExtensionConfig, make_withdraw_request
from waterwhite.store import canonical_json, sha256_text
from waterwhite.wraps import ClosedInputHarness

EXPECTED = json.loads(
    (ROOT / "fixture" / "check_generating_model_expected.json").read_text())


def _record_texts():
    return {r["id"]: r["text"] for r in EXPECTED["fixture_R3"]["records"]}


def build_r3_store(work_name):
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run(work_name)
    work = store.path and __import__("pathlib").Path(store.path).parent
    texts = _record_texts()
    z = rep.ids["Z"]
    z_occ = store.find_occurrence(z, "Z.jsonl:1")
    gen = {}
    for key, model in (("G6", "ck6"), ("G9", "ck9"),
                       ("GU", "unregistered-hosted-model"), ("GM", None)):
        harness = ClosedInputHarness()
        rec = {"key": z_occ["occurrence_key"], "artifact_id": z,
               "locator": z_occ["locator"]}
        res = harness.run_fixed_output_job(
            job_id=f"job-{key}", input_records=[rec], output_text=texts[key],
            used_keys=[rec["key"]],
            model=model if model is not None else None,
            model_present=model is not None,
        )
        entries = res.log_entries([rec["key"]])
        if key == "GM":
            entries.pop("model", None)
            entries["model_present"] = False
        out = work / f"gen_{key}.jsonl"
        write_jsonl(out, [{"id": key, "text": texts[key]}])
        pd = sha256_text(canonical_json({"job": f"job-{key}", "v": 1}))
        aid = store.write_artifact(
            kind="generated", path=str(out), step_name="generate",
            step_version="1", param_digest=pd, input_ids=[z],
            edge_specs=[{
                "child_locator": f"{out.name}:1",
                "transform_name": "generate", "transform_version": "1",
                "param_digest": pd, "parent_mode": "all", "label": "observed",
                "generation": True,
                "parents": [{"artifact_id": z, "locator": z_occ["locator"],
                             "role": "used"}],
                "harness_log": entries,
            }],
            metadata={"job_id": f"job-{key}"},
        )
        store.register_alias(key, aid)
        gen[key] = aid
    r3_path = work / "R3.jsonl"
    write_jsonl(r3_path, [{"id": k, "text": texts[k]}
                          for k in ("G6", "G9", "GU", "GM")])
    pd = sha256_text(canonical_json({"release": "R3", "v": 1}))
    edges = []
    for i, key in enumerate(("G6", "G9", "GU", "GM"), start=1):
        occ = store.get_occurrences(gen[key])[0]
        edges.append({
            "child_locator": f"R3.jsonl:{i}",
            "transform_name": "release_merge", "transform_version": "1",
            "param_digest": pd, "parent_mode": "all", "label": "observed",
            "generation": False,
            "parents": [{"artifact_id": gen[key], "locator": occ["locator"],
                         "role": "used"}],
        })
    r3 = store.write_artifact(
        kind="release", path=str(r3_path), step_name="release_build",
        step_version="1", param_digest=pd,
        input_ids=[gen[k] for k in ("G6", "G9", "GU", "GM")],
        edge_specs=edges, metadata={"release_name": "R3"},
    )
    store.register_alias("R3", r3)
    return store, reqA, ids, gen, r3


def _blob(ans):
    return json.dumps(ans.to_dict(), ensure_ascii=False)


def test_off_state_core_answers_unchanged():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("gm_expected_off")
    reqC = make_withdraw_request(store, "C")
    ans = answer(store, ids["shard3"], reqC, ExtensionConfig())
    assert ans.kind == AnswerKind.DOES_NOT_CONTAIN
    assert any("generating-model exposure not assessed" in n for n in ans.notes)
    # model attribute stays logged on P's generation edge.
    gen_p = rep.ids["gen:P"]
    occ = store.get_occurrences(gen_p)[0]
    edge = store.get_edges_for_child(occ["occurrence_key"])[0]
    log = store.get_harness_log(edge["harness_log_id"])
    assert log["entries_parsed"]["model"] == "none"


def test_R3_extension_expected_answers_and_report():
    store, reqA, ids, gen, r3 = build_r3_store("gm_expected_r3")
    ext = ExtensionConfig(generating_model_rule=True)
    for key, exp in (("G6", "does not contain"), ("G9", "may contain"),
                     ("GU", "may contain"), ("GM", "may contain")):
        ans = answer(store, gen[key], reqA, ext)
        assert ans.kind.value == exp, (key, ans.to_dict())
        if key == "G9":
            blob = _blob(ans)
            assert "ck9" in blob and "checkpoint 9" in blob, blob
        if key == "GU":
            assert "unregistered-hosted-model" in _blob(ans)
        if key == "GM":
            blob = _blob(ans)
            assert "job-GM" in blob and "missing model entry" in blob, blob
    ans_r3 = answer(store, r3, reqA, ext)
    assert ans_r3.kind == AnswerKind.MAY_CONTAIN
    report = build_report(store, reqA, ext)
    unresolved_aliases = {u.get("alias") for u in report["unresolved"]}
    assert {"G9", "GU", "GM"} <= unresolved_aliases, unresolved_aliases
    assert "G6" not in unresolved_aliases
    r3_row = next(a for a in report["artifacts"] if a["artifact"] == r3)
    assert r3_row["action"] == "unresolved", r3_row


def test_check5_model_entry_row_extension_on():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("gm_expected_check5")
    reqC = make_withdraw_request(store, "C")
    ext_on = ExtensionConfig(generating_model_rule=True)
    # Unmutated on: model 'none' is allowed.
    ok = answer(store, ids["shard3"], reqC, ext_on)
    assert ok.kind == AnswerKind.DOES_NOT_CONTAIN
    assert not any("generating-model exposure not assessed" in n for n in ok.notes)
    # Remove model entry from job-P's stored harness log.
    gen_p = rep.ids["gen:P"]
    occ = store.get_occurrences(gen_p)[0]
    edge = store.get_edges_for_child(occ["occurrence_key"])[0]
    log = store.get_harness_log(edge["harness_log_id"])
    entries = dict(log["entries_parsed"])
    entries.pop("model", None)
    entries["model_present"] = False
    with store.conn:
        store.conn.execute("UPDATE harness_logs SET entries=? WHERE log_id=?",
                           (json.dumps(entries), log["log_id"]))
    ans = answer(store, ids["shard3"], reqC, ext_on)
    assert ans.kind == AnswerKind.MAY_CONTAIN
    blob = _blob(ans)
    assert "job-P" in blob and "missing model entry" in blob, blob


def test_recorded_contains_chain_wins_over_generating_model():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("gm_expected_contains")
    A = rep.ids["A"]
    a_occ = store.find_occurrence(A, "A.jsonl:1")
    work = __import__("pathlib").Path(store.path).parent
    harness = ClosedInputHarness()
    rec = {"key": a_occ["occurrence_key"], "artifact_id": A,
           "locator": a_occ["locator"]}
    res = harness.run_fixed_output_job(
        job_id="job-CHAIN", input_records=[rec], output_text="chain output",
        used_keys=[rec["key"]], model="ck9")
    out = work / "gen_CHAIN.jsonl"
    write_jsonl(out, [{"id": "chain", "text": "chain output"}])
    pd = sha256_text(canonical_json({"chain": 1}))
    aid = store.write_artifact(
        kind="generated", path=str(out), step_name="generate",
        step_version="1", param_digest=pd, input_ids=[A],
        edge_specs=[{
            "child_locator": "gen_CHAIN.jsonl:1",
            "transform_name": "generate", "transform_version": "1",
            "param_digest": pd, "parent_mode": "all", "label": "observed",
            "generation": True,
            "parents": [{"artifact_id": A, "locator": a_occ["locator"],
                         "role": "used"}],
            "harness_log": res.log_entries([rec["key"]]),
        }],
    )
    ans = answer(store, aid, reqA, ExtensionConfig(generating_model_rule=True))
    assert ans.kind == AnswerKind.CONTAINS, ans.to_dict()


def test_downstream_unresolved_artifact_never_clean():
    from waterwhite.recovery import recover_copy_records
    store, reqA, ids, gen, r3 = build_r3_store("gm_expected_downstream")
    work = __import__("pathlib").Path(store.path).parent
    gu_occ = store.get_occurrences(gen["GU"])[0]
    copy_path = work / "downstream_GU.jsonl"
    # A downstream copy holding GU (unresolved through its generating model).
    down = recover_copy_records(
        store, input_artifact_ids=[gen["GU"]], output_path=copy_path,
        records=[{"id": "gucopy", "text": _record_texts()["GU"]}],
        step_name="downstream_copy",
    )
    ext = ExtensionConfig(generating_model_rule=True)
    ans = answer(store, down, reqA, ext)
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    report = build_report(store, reqA, ext)
    assert report["unresolved"], report

    # L11 cost spreads to a downstream shard, its mixture and a checkpoint
    # consuming it: all answer may contain naming the unregistered model.
    from test_m2_checkpoints import simple_tokenizer
    from waterwhite.tokenization import (capture_tokenization_map,
                                         write_megatron_indexed)
    from waterwhite.requests import make_withdraw_request
    down_occ = store.get_occurrences(down)[0]
    binp, idxp = work / "gm_down.bin", work / "gm_down.idx"
    write_megatron_indexed(binp, idxp, [simple_tokenizer(_record_texts()["GU"])])
    shard_id = store.write_shard_artifact(
        path=str(binp), idx_path=str(idxp), input_ids=[down],
        occurrences=[{"ordinal": 0, "fingerprint": down_occ["fingerprint"]}],
        param_digest="gm-down", metadata={"tokenizer_version": "simple"},
    )
    capture_tokenization_map(
        store, shard_id=shard_id, chunk_artifact_id=down,
        tokenizer_fn=simple_tokenizer, derivation_mode="position",
    )
    mix_id = store.write_mixture(
        mixture_id="mixGM", directory=str(work / "mixGM"),
        shard_ids=[shard_id], settings={"seq": 4},
        snapshot_path=str(work / "mixGM.json"),
    )
    store.write_run_segment(
        segment_id="segGM", run_id="runGM", mixture_id="mixGM",
        megatron_version="gm-test", seed=1,
        settings={"sequence_length": 4}, batch_size=1,
        step_start=1, step_end=1,
    )
    store.write_step_trace(
        segment_id="segGM", run_id="runGM", step=1, batch_size=1,
        samples=[{"sample_index": 0, "shard_id": shard_id, "ordinal": 0,
                  "token_start": 0, "token_end": 10}],
        coverage_mark="whole",
    )
    store.mark_version_verified("gm-test")
    store.register_checkpoint(
        checkpoint_id="ckGM", run_id="runGM", segment_id="segGM",
        step=1, mixture_id="mixGM",
    )
    ans_shard = answer(store, shard_id, reqA, ext)
    assert ans_shard.kind == AnswerKind.MAY_CONTAIN, ans_shard.to_dict()
    assert "unregistered-hosted-model" in _blob(ans_shard), _blob(ans_shard)
    ans_mix = answer(store, mix_id, reqA, ext)
    assert ans_mix.kind == AnswerKind.MAY_CONTAIN, ans_mix.to_dict()
    assert "unregistered-hosted-model" in _blob(ans_mix), _blob(ans_mix)
    ans_ck = answer_checkpoint(store, "ckGM", reqA, ext)
    assert ans_ck.kind == AnswerKind.MAY_CONTAIN, ans_ck.to_dict()
    assert "unregistered-hosted-model" in _blob(ans_ck), _blob(ans_ck)


def test_off_state_R3_answers_unchanged():
    store, reqA, ids, gen, r3 = build_r3_store("gm_expected_r3_off")
    ext = ExtensionConfig()
    for key in ("G6", "G9", "GU", "GM"):
        ans = answer(store, gen[key], reqA, ext)
        assert ans.kind == AnswerKind.DOES_NOT_CONTAIN, (key, ans.to_dict())
        assert any("generating-model exposure not assessed" in n for n in ans.notes)
    ans_r3 = answer(store, r3, reqA, ext)
    assert ans_r3.kind == AnswerKind.DOES_NOT_CONTAIN
    assert any("generating-model exposure not assessed" in n for n in ans_r3.notes)
