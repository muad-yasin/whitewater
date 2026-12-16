"""M0 exit: Check 7 answers for R1 and R2 under 'withdraw A' match the
hand-written table; swapped-winner identity; off-state refusals."""
from __future__ import annotations

import json

import pytest

from conftest import ROOT, fresh_dir, hand_table
from waterwhite.answers import AnswerKind
from waterwhite.coverage import answer
from waterwhite.errors import (ExtensionOffError, SourceNotRegisteredError,
                               UnsupportedSelectorError)
from waterwhite.replica import FixtureReplica
from waterwhite.requests import (ExtensionConfig, make_withdraw_request,
                                  parse_selector, refuse_ban, refuse_flagged)
from waterwhite.store import Store


@pytest.fixture()
def built():
    work = fresh_dir("m0_fixture")
    store = Store(work / "store.sqlite")
    rep = FixtureReplica(store, work, ROOT / "fixture" / "sources")
    ids = rep.build_fixture()
    req = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    yield store, rep, ids, req, ext
    store.close()


def test_check7_answers_match_hand_table(built):
    store, rep, ids, req, ext = built
    table = hand_table()["check7_withdraw_A"]
    expected = table["R1"]
    ans = answer(store, ids["R1"], req, ext)
    assert ans.kind == AnswerKind.CONTAINS
    assert ans.kind.value == expected["answer"]
    # Contains chain includes records from A's copy and its derivations.
    chain_text = json.dumps(ans.chain)
    assert "A.jsonl:1" in chain_text or "a-x" in chain_text
    assert any("process evidence" in n for n in ans.notes)

    ans2 = answer(store, ids["R2"], req, ext)
    assert ans2.kind == AnswerKind.DOES_NOT_CONTAIN
    assert ans2.kind.value == table["R2"]["answer"]
    assert ans2.proof is not None
    assert ans2.scope.get("source") == "A"
    assert "A@v1" in ans2.scope.get("members", [])

    for src in ("A", "B", "C", "Z"):
        a = answer(store, ids[src], req, ext)
        assert a.kind.value == table[f"{src}@v1"]["answer"]


def test_swapped_winner_bytes_identical_and_distinct_keys(built):
    store, rep, ids, req, ext = built
    table = hand_table()["check7_withdraw_A"]
    r1 = store.get_artifact(ids["R1"])
    r1s = store.get_artifact(ids["R1_swapped"])
    assert r1["content_digest"] == r1s["content_digest"]
    assert r1["artifact_id"] != r1s["artifact_id"]
    o1 = store.find_occurrence(ids["R1"], "R1.jsonl:1")
    o2 = store.find_occurrence(ids["R1_swapped"], "R1_swapped.jsonl:1")
    assert o1["occurrence_key"] != o2["occurrence_key"]

    ans = answer(store, ids["R1_swapped"], req, ext)
    assert ans.kind.value == table["R1_swapped"]["answer"]
    # X attributed to B in the swapped release: stepping from R1_swapped's X
    # row through its copy edge reaches dedup:B's chosen parent b-x.
    from waterwhite.coverage import Analyzer
    x_occ = store.find_occurrence(ids["R1_swapped"], "R1_swapped.jsonl:1")
    res = Analyzer(store, req, ext).eval_occurrence(x_occ["occurrence_key"])
    # Under withdraw A the swapped X is attributed to B and stays: clean of A.
    assert res.kind == "clean"
    dedup_b = store.resolve("dedup:B")
    dedup_occ = store.find_occurrence(dedup_b, "dedup_B.jsonl:1")
    edge = store.get_edges_for_child(dedup_occ["occurrence_key"])[0]
    assert store.get_occurrence(edge["chosen_parent_key"])["artifact_id"] == ids["B"]
    assert edge["chosen_parent_key"].endswith("B.jsonl:1")


def test_off_state_requests_refused_and_unregistered_not_covered(built):
    store, rep, ids, req, ext = built
    with pytest.raises(ExtensionOffError) as e1:
        refuse_ban(ext)
    assert e1.value.code == "extension_off"
    with pytest.raises(ExtensionOffError) as e2:
        refuse_flagged(ext)
    assert e2.value.code == "extension_off"
    with pytest.raises(UnsupportedSelectorError):
        parse_selector("url:https://example.invalid")
    with pytest.raises(SourceNotRegisteredError):
        make_withdraw_request(store, "NOT_A_SOURCE")
    a = answer(store, "never-registered-artifact", req, ext)
    assert a.kind == AnswerKind.NOT_COVERED
    assert a.reason == "not registered"


def test_fingerprint_and_normalisation_normalisation_rejects_collision_check():
    # Recovery direct comparison support exists (3.1): same normalised text
    # fingerprints equal; raw difference collapses under sanitizer whitespace.
    from waterwhite.normalize import fingerprint, normalise_text
    assert normalise_text("  a\tb\n") == "a b"
    assert fingerprint("a  b") == fingerprint("a b")
    assert fingerprint("a b") != fingerprint("a c")
