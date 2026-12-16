"""Follow-up for Commit B notes: member locator subsets/prefixes, empty list
selector refusal, and strict 'half' coverage-mark cut validation."""
from __future__ import annotations

import json

import pytest

from conftest import fresh_dir
from waterwhite.answers import AnswerKind
from waterwhite.checkpoints import answer_checkpoint
from waterwhite.errors import RecordNotInSourceError, UnsupportedSelectorError
from waterwhite.replica import write_jsonl
from waterwhite.requests import (ExtensionConfig, make_withdraw_request,
                                  parse_selector)
from waterwhite.store import Store


def _two_row_artifact(store, work, filename, source, member, *,
                      locators=None, locator_prefix=""):
    path = work / filename
    write_jsonl(path, [{"id": "r1", "text": "first row"},
                       {"id": "r2", "text": "second row"}])
    aid = store.write_source_revision(str(path), member_name="raw@v1")
    store.register_member(source, member, aid, locator_prefix=locator_prefix,
                          locators=locators)
    return aid, store.find_occurrence(aid, f"{filename}:1"), store.find_occurrence(aid, f"{filename}:2")


def test_member_declared_locator_subset_is_respected_not_unioned():
    work = fresh_dir("followup_member_subset")
    store = Store(work / "store.sqlite")
    aid, occ1, occ2 = _two_row_artifact(
        store, work, "subset.jsonl", "Subset", "Subset@v1",
        locators=["subset.jsonl:1"])
    # Only the declared record may be selected.
    req_ok = make_withdraw_request(store, "Subset", 'list:["subset.jsonl:1"]')
    assert req_ok.member_names == ["Subset@v1"]
    assert req_ok.members[0]["locators"] == ["subset.jsonl:1"]
    assert req_ok.source_contains(occ1) == "Subset@v1"
    assert req_ok.source_contains(occ2) is None
    with pytest.raises(RecordNotInSourceError) as e:
        make_withdraw_request(store, "Subset", 'list:["subset.jsonl:2"]')
    assert e.value.code == "record_not_in_source"
    # A file selector narrows to the declared subset, not all artifact rows.
    req_file = make_withdraw_request(store, "Subset", "file:subset.jsonl")
    assert req_file.member_names == ["Subset@v1"]
    assert req_file.members[0]["locators"] == ["subset.jsonl:1"]
    assert req_file.source_contains(occ1) == "Subset@v1"
    assert req_file.source_contains(occ2) is None
    store.close()


def test_member_declared_locator_prefix_is_respected_for_selectors():
    work = fresh_dir("followup_member_prefix")
    store = Store(work / "store.sqlite")
    aid, occ1, occ2 = _two_row_artifact(
        store, work, "pref.jsonl", "Pref", "Pref@v1",
        locator_prefix="pref.jsonl:1")
    req_ok = make_withdraw_request(store, "Pref", 'list:["pref.jsonl:1"]')
    assert req_ok.source_contains(occ1) == "Pref@v1"
    with pytest.raises(RecordNotInSourceError):
        make_withdraw_request(store, "Pref", 'list:["pref.jsonl:2"]')
    # Narrowing to file must not override the member's declared prefix.
    req_file = make_withdraw_request(store, "Pref", "file:pref.jsonl")
    assert req_file.source_contains(occ1) == "Pref@v1"
    assert req_file.source_contains(occ2) is None
    # Empty declared subset means no locators, not a union with all records.
    work2 = fresh_dir("followup_member_empty_subset")
    store2 = Store(work2 / "store.sqlite")
    aid2, occ21, occ22 = _two_row_artifact(
        store2, work2, "empty.jsonl", "Empty", "Empty@v1", locators=[])
    with pytest.raises(RecordNotInSourceError):
        make_withdraw_request(store2, "Empty", 'list:["empty.jsonl:1"]')
    req_all = make_withdraw_request(store2, "Empty")
    assert req_all.source_contains(occ21) is None
    assert req_all.source_contains(occ22) is None
    store.close()
    store2.close()


@pytest.mark.parametrize("selector", ["list:", "list:[]", "list:  "])
def test_empty_list_selector_is_refused_not_does_not_contain(selector):
    work = fresh_dir("followup_empty_list")
    store = Store(work / "store.sqlite")
    _aid, _occ1, _occ2 = _two_row_artifact(
        store, work, "A.jsonl", "A", "A@v1")
    with pytest.raises(UnsupportedSelectorError) as e:
        make_withdraw_request(store, "A", selector)
    assert e.value.code == "unsupported_selector"
    assert "list selector" in str(e.value)
    with pytest.raises(UnsupportedSelectorError):
        parse_selector(selector)
    store.close()


def test_half_coverage_mark_requires_cut_equal_floor_half():
    from test_m2_checkpoints import build_synthetic_run
    store, rep, reqA, ids = build_synthetic_run("followup_half_strict")
    try:
        # Step 4 is in ck6 history; mark it half with total 10 but cut 4
        # (floor(total/2) is 5): invalid partial coverage, not a valid half.
        with store.conn:
            store.conn.execute(
                "UPDATE step_traces SET coverage_mark='half', uncovered_range_json=? "
                "WHERE run_id='runE' AND step=4",
                (json.dumps({"sample_index": 3, "sample_token_start": 4,
                             "sample_token_end": 10, "cut_position": 4}),),
            )
        ck6 = answer_checkpoint(store, "ck6", reqA, ExtensionConfig())
        assert ck6.kind == AnswerKind.MAY_CONTAIN, ck6.to_dict()
        blob = json.dumps(ck6.to_dict())
        assert "inconsistent partial coverage in step 4" in blob, blob
        # The strict half mark (cut == floor(10/2) == 5) is accepted as a
        # partial coverage, yielding the normal uncovered-range answer.
        with store.conn:
            store.conn.execute(
                "UPDATE step_traces SET coverage_mark='half', uncovered_range_json=? "
                "WHERE run_id='runE' AND step=4",
                (json.dumps({"sample_index": 3, "sample_token_start": 5,
                             "sample_token_end": 10, "cut_position": 5}),),
            )
        ck6h = answer_checkpoint(store, "ck6", reqA, ExtensionConfig())
        assert ck6h.kind == AnswerKind.MAY_CONTAIN, ck6h.to_dict()
        assert "uncovered range in step 4" in json.dumps(ck6h.to_dict())
    finally:
        store.close()
