"""Commit B regressions: handoff completeness, empty parents, selectors."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from conftest import ROOT, fresh_dir
from waterwhite.answers import AnswerKind
from waterwhite.coverage import answer
from waterwhite.errors import RecordNotInSourceError
from waterwhite.rebuild import build_report
from waterwhite.replica import FixtureReplica, write_jsonl
from waterwhite.requests import ExtensionConfig, make_withdraw_request
from waterwhite.store import Store, canonical_json, sha256_text
from waterwhite.wraps import ClosedInputHarness


def _simple_sources(name):
    work = fresh_dir(name)
    store = Store(work / "store.sqlite")
    a_path = work / "A.jsonl"
    b_path = work / "B.jsonl"
    write_jsonl(a_path, [{"id": "a1", "text": "identical"}])
    write_jsonl(b_path, [{"id": "b1", "text": "identical"}])
    A = store.write_source_revision(
        str(a_path), member_name="A@v1", source_name="A")
    B = store.write_source_revision(
        str(b_path), member_name="B@v1", source_name="B")
    store.register_alias("A@v1", A)
    store.register_alias("B@v1", B)
    a_occ = store.find_occurrence(A, "A.jsonl:1")
    b_occ = store.find_occurrence(B, "B.jsonl:1")
    return store, work, A, B, a_occ, b_occ


def _write_gen(store, work, A, B, a_occ, b_occ, *, parents, log_entries,
               name="G"):
    out = work / f"{name}.jsonl"
    write_jsonl(out, [{"id": "g", "text": "new words"}])
    pd = sha256_text(canonical_json({"edge": name}))
    aid = store.write_artifact(
        kind="generated", path=str(out), step_name="make",
        step_version="1", param_digest=pd, input_ids=[A, B],
        edge_specs=[{
            "child_locator": f"{out.name}:1",
            "transform_name": "make", "transform_version": "1",
            "param_digest": pd, "parent_mode": "all", "label": "observed",
            "generation": True, "parents": parents,
            "harness_log": log_entries,
        }],
    )
    store.register_alias(name, aid)
    return aid


def test_generation_omitted_handed_record_may_contain_and_report_unresolved():
    store, work, A, B, a_occ, b_occ = _simple_sources("commitB_gen_omit")
    keys = [a_occ["occurrence_key"], b_occ["occurrence_key"]]
    harness = ClosedInputHarness()
    res = harness.run_fixed_output_job(
        job_id="job", input_records=[{"key": keys[0], "text": "identical"},
                                     {"key": keys[1], "text": "identical"}],
        output_text="new words", used_keys=[keys[1]], model="none")
    entries = res.log_entries(keys)
    # Edge lists only the used parent B; handed A is omitted from parents.
    aid = _write_gen(
        store, work, A, B, a_occ, b_occ,
        parents=[{"artifact_id": B, "locator": "B.jsonl:1", "role": "used"}],
        log_entries=entries,
    )
    req = make_withdraw_request(store, "A")
    ans = answer(store, aid, req, ExtensionConfig())
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    blob = json.dumps(ans.to_dict())
    assert "job" in blob and keys[0] in blob and "unaccounted" in blob, blob
    assert ans.failing_link.get("condition") == "g"
    assert ans.failing_link.get("job") == "job"
    assert keys[0] in ans.failing_link.get("unaccounted_handed_records", [])
    report = build_report(store, req, ExtensionConfig())
    row = next(a for a in report["artifacts"] if a["artifact"] == aid)
    assert row["action"] == "unresolved", row
    assert any(u["artifact"] == aid and
               (u.get("failing_link") or {}).get("condition") == "g"
               for u in report["unresolved"])


def test_generation_log_used_and_reads_consistency_checked():
    store, work, A, B, a_occ, b_occ = _simple_sources("commitB_gen_used")
    keys = [a_occ["occurrence_key"], b_occ["occurrence_key"]]
    # Edge claims A used, but log used is empty (disagreement); request B so
    # parent A is clean and no contains chain wins.
    entries = {
        "job_id": "job2", "input_scope": [keys[0]], "reads": [keys[0]],
        "used": [], "refused": [], "model_present": True, "model": "none",
    }
    aid = _write_gen(
        store, work, A, B, a_occ, b_occ, name="G2",
        parents=[{"artifact_id": A, "locator": "A.jsonl:1", "role": "used"}],
        log_entries=entries,
    )
    req = make_withdraw_request(store, "B")
    ans = answer(store, aid, req, ExtensionConfig())
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert "disagree" in json.dumps(ans.to_dict())
    # Used record not listed as read is also a consistency failure.
    entries2 = dict(entries)
    entries2["reads"] = []
    entries2["used"] = [keys[1]]
    store2, work2, A2, B2, a2, b2 = _simple_sources("commitB_gen_reads")
    aid2 = _write_gen(
        store2, work2, A2, B2, a2, b2, name="G3",
        parents=[{"artifact_id": B2, "locator": "B.jsonl:1", "role": "used"}],
        log_entries={**entries2, "input_scope": [b2["occurrence_key"]]},
    )
    ans2 = answer(store2, aid2, make_withdraw_request(store2, "A"),
                  ExtensionConfig())
    assert ans2.kind == AnswerKind.MAY_CONTAIN, ans2.to_dict()
    assert "not recorded as read" in json.dumps(ans2.to_dict())


def test_generation_handed_in_scope_used_is_weak_decision25_preserved():
    store, work, A, B, a_occ, b_occ = _simple_sources("commitB_gen_both")
    keys = [a_occ["occurrence_key"], b_occ["occurrence_key"]]
    harness = ClosedInputHarness()
    res = harness.run_fixed_output_job(
        job_id="job", input_records=[{"key": keys[0], "text": "identical"},
                                     {"key": keys[1], "text": "identical"}],
        output_text="new words", used_keys=[keys[1]], model="none")
    aid = _write_gen(
        store, work, A, B, a_occ, b_occ, name="G4",
        parents=[
            {"artifact_id": A, "locator": "A.jsonl:1", "role": "in_scope_only"},
            {"artifact_id": B, "locator": "B.jsonl:1", "role": "used"},
        ],
        log_entries=res.log_entries(keys),
    )
    ans = answer(store, aid, make_withdraw_request(store, "A"),
                 ExtensionConfig())
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert "scope only" in json.dumps(ans.to_dict())


@pytest.mark.parametrize("label", ["observed", "mapped", "recovered", "candidates"])
def test_empty_active_parent_set_never_clean_and_report_unresolved(label):
    store, work, A, B, a_occ, b_occ = _simple_sources(f"commitB_empty_{label}")
    out = work / f"{label}.jsonl"
    write_jsonl(out, [{"id": "r", "text": "unlinked output"}])
    pd = sha256_text(canonical_json({"label": label}))
    aid = store.write_artifact(
        kind="release", path=str(out), step_name="make",
        step_version="1", param_digest=pd, input_ids=[A, B],
        edge_specs=[{
            "child_locator": f"{out.name}:1",
            "transform_name": "make", "transform_version": "1",
            "param_digest": pd, "parent_mode": "all", "label": label,
            "generation": False, "parents": [],
        }],
    )
    store.register_alias(f"empty_{label}", aid)
    req = make_withdraw_request(store, "B")
    ans = answer(store, aid, req, ExtensionConfig())
    assert ans.kind == AnswerKind.MAY_CONTAIN, ans.to_dict()
    assert ans.failing_link.get("condition") == "a", ans.failing_link
    assert "missing parent chain" in json.dumps(ans.to_dict())
    report = build_report(store, req, ExtensionConfig())
    row = next(a for a in report["artifacts"] if a["artifact"] == aid)
    assert row["action"] == "unresolved", row
    assert any(u["artifact"] == aid for u in report["unresolved"])


def test_empty_parents_file_level_metadata_semantics_preserved():
    store, work, A, B, a_occ, b_occ = _simple_sources("commitB_file_level")
    out = work / "legacy.jsonl"
    write_jsonl(out, [{"id": "l", "text": "legacy row"}])
    pd = sha256_text(canonical_json({"legacy": 1}))
    aid = store.write_artifact(
        kind="legacy_import", path=str(out), step_name="legacy",
        step_version="1", param_digest=pd, input_ids=[],
        edge_specs=[{
            "child_locator": f"{out.name}:1",
            "transform_name": "legacy", "transform_version": "1",
            "param_digest": pd, "parent_mode": "all", "label": "file-level",
            "generation": False, "parents": [],
            "metadata": {"file_family": "B.jsonl", "source": "B"},
        }],
    )
    ans_b = answer(store, aid, make_withdraw_request(store, "B"),
                   ExtensionConfig())
    assert ans_b.kind == AnswerKind.MAY_CONTAIN, ans_b.to_dict()
    assert ans_b.failing_link.get("scope_needing_review") == "B.jsonl"
    ans_a = answer(store, aid, make_withdraw_request(store, "A"),
                   ExtensionConfig())
    assert ans_a.kind == AnswerKind.DOES_NOT_CONTAIN, ans_a.to_dict()


def _fixture_store(name):
    work = fresh_dir(name)
    store = Store(work / "store.sqlite")
    rep = FixtureReplica(store, work, ROOT / "fixture" / "sources")
    ids = rep.build_fixture()
    return store, rep, ids, work


def test_selectors_validate_registered_records_and_refuse_nonexistent():
    store, rep, ids, work = _fixture_store("commitB_selectors")
    # Nonexistent list record is refused with a named error, not does-not-contain.
    with pytest.raises(RecordNotInSourceError) as e:
        make_withdraw_request(store, "A", 'list:["A.jsonl:99"]')
    assert e.value.code == "record_not_in_source"
    assert "record not in source" in str(e.value)
    assert "A.jsonl:99" in str(e.value)
    # Nonexistent file/folder selector is refused too.
    with pytest.raises(RecordNotInSourceError):
        make_withdraw_request(store, "A", "file:A.jsonl:99")
    with pytest.raises(RecordNotInSourceError):
        make_withdraw_request(store, "A", "folder:nope/")
    # Valid list selector selects only the named record and still answers.
    req_list = make_withdraw_request(store, "A", 'list:["A.jsonl:1"]')
    r1 = answer(store, ids["R1"], req_list, ExtensionConfig())
    assert r1.kind == AnswerKind.CONTAINS
    r2 = answer(store, ids["R2"], req_list, ExtensionConfig())
    assert r2.kind == AnswerKind.DOES_NOT_CONTAIN
    # Valid file selector works and rebuild report works with it.
    req_file = make_withdraw_request(store, "A", "file:A.jsonl")
    assert answer(store, ids["R1"], req_file, ExtensionConfig()).kind == AnswerKind.CONTAINS
    report = build_report(store, req_file, ExtensionConfig())
    assert report["request"]["selector"] == {"file": "A.jsonl"}
    # CLI refuses a bad selector with nonzero exit and named error.
    cmd = [sys.executable, "-m", "waterwhite.cli", "--store", str(store.path),
           "answer", "--withdraw", "A", "--selector", 'list:["A.jsonl:99"]',
           "--artifact", "R1"]
    p = subprocess.run(cmd, cwd=str(ROOT),
                       env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                       capture_output=True, text=True)
    assert p.returncode != 0 and p.stdout.strip() == ""
    assert "record_not_in_source" in p.stderr and "A.jsonl:99" in p.stderr
