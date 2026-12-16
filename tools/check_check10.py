#!/usr/bin/env python3
"""Check 10 harness: reading rules, reference points and existing-tool runs.

Run with: PYTHONPATH=src python3 tools/check_check10.py
The project-built reference points are recorded now; the two existing tools
and their combinations are recorded only from actual runs (a failed attempt
is recorded as no answer, never as wrong)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from waterwhite.baseline import (CORE_QUESTIONS, Check10Recorder,
                                 FileLevelManifestSubject,
                                 PositionsOnlyTraceSubject, SubjectOutcome)
from waterwhite.requests import make_withdraw_request
from waterwhite.store import Store

RUN_E = ROOT / ".work" / "testing" / "run_e" / "fixture_store" / "runE_store.sqlite"
WORK = ROOT / ".work" / "testing" / "check10"
HAND = json.loads((ROOT / "fixture" / "hand_table.json").read_text())


def load_json_p(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def reference_points(rec: Check10Recorder):
    store = Store(RUN_E)
    try:
        manifest = FileLevelManifestSubject(store)
        trace = PositionsOnlyTraceSubject(store)
        reqA = make_withdraw_request(store, "A")
        # file_level_manifest per question (rules fixed before any run).
        manifest_missing = {
            "check1_exposure_join": "step-to-sample data-order trace",
            "check2_cache_states": "step-to-sample data-order trace and cache replay",
            "check3_tokenization_links": "ordinal-to-record token map",
            "check4_store_integrity": "mutable per-record/store records for fault injection",
            "check6_missing_evidence": "record-level edges and candidate sets",
            "check8_checkpoints": "step-to-sample data-order trace",
            "check9_repair": "record-level actions and restart comparison",
        }
        for q, _ in CORE_QUESTIONS:
            if q == "check5_coverage_gate":
                ev = {}
                for alias, expected in (("R1", "contains"), ("R2", "does not contain")):
                    aid = store.resolve(alias)
                    got = manifest.answer_contains(aid, reqA)
                    ev[alias] = {"manifest_answer": got, "expected": expected,
                                 "right": got == expected}
                rec.add(SubjectOutcome(
                    "file_level_manifest", q, "cannot_answer",
                    missing_field="record-level edges and mutable store records for fault injection",
                    evidence={"unmutated_source_questions": ev,
                              "own_record": "file-level manifest"},
                ))
            elif q == "check7_requests":
                ev = {}
                for alias in ("R1", "R1_swapped", "R2"):
                    aid = store.resolve(alias)
                    expected = HAND["check7_withdraw_A"][alias]["answer"]
                    got = manifest.answer_contains(aid, reqA)
                    ev[alias] = {"manifest_answer": got, "expected": expected,
                                 "right": got == expected}
                rec.add(SubjectOutcome(
                    "file_level_manifest", q, "cannot_answer",
                    missing_field="record-level edges and occurrence locators",
                    evidence={"contains_source_questions": ev,
                              "own_record": "file-level manifest"},
                ))
            else:
                rec.add(SubjectOutcome(
                    "file_level_manifest", q, "cannot_answer",
                    missing_field=manifest_missing.get(q, "record-level records"),
                    evidence={"own_record": "file-level manifest"},
                ))
        # positions_only_trace per question.
        c1 = load_json_p(ROOT / ".work/testing/run_e/fixture_store/check_results.json")
        c1rr = load_json_p(ROOT / ".work/testing/run_e/round_robin/fixture_store/check_result.json")
        own_mark = ("tool's own output; not an independent baseline; "
                    "excluded from tally")
        for q, _ in CORE_QUESTIONS:
            if q == "check1_exposure_join":
                ok = bool(c1 and c1.get("all_passed") and c1rr and c1rr.get("all_passed"))
                rec.add(SubjectOutcome(
                    "positions_only_trace", q, "right" if ok else "wrong",
                    own_output_mark=own_mark,
                    evidence={"stored_trace_rows": trace.rows(),
                              "oracle_diff_source_partitioned": c1.get("check1_and_8", {})
                              if c1 else None,
                              "oracle_diff_round_robin": c1rr},
                ))
            elif q == "check2_cache_states":
                ok = bool(c1 and c1.get("check2"))
                rec.add(SubjectOutcome(
                    "positions_only_trace", q, "right" if ok else "wrong",
                    own_output_mark=own_mark,
                    evidence={"cache_states": c1.get("check2") if c1 else None},
                ))
            else:
                missing = {
                    "check3_tokenization_links": "record occurrences and source ids",
                    "check4_store_integrity": "mutable store records and loud checks",
                    "check5_coverage_gate": "record-level edges and coverage proof",
                    "check6_missing_evidence": "source ids and derived-from edges",
                    "check7_requests": "source ids and derived-from edges",
                    "check8_checkpoints": "source ids",
                    "check9_repair": "source ids, derived-from edges and rebuild action policy",
                }[q]
                rec.add(SubjectOutcome(
                    "positions_only_trace", q, "cannot_answer",
                    missing_field=missing,
                    evidence={"own_record": "stored step traces (positions only)"},
                ))
    finally:
        store.close()


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    rec = Check10Recorder()
    reference_points(rec)
    report = rec.report()
    report["pending_existing_tools"] = [
        "dolma_toolkit", "originblame",
        "dolma_plus_positions_trace", "originblame_plus_positions_trace",
    ]
    report["pending_reason"] = (
        "Dolma toolkit and OriginBlame are not installed locally; owner "
        "approval for downloads/installation (or a named substitute) requested "
        "before any run. Questions not attempted leave Check 10 open."
    )
    (WORK / "reference_points_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "reference_point_records": len(report["records"]),
        "check10_complete": report["check10_complete"],
        "check10_open": report["check10_open"],
        "pending_existing_tools": report["pending_existing_tools"],
    }, indent=2))


if __name__ == "__main__":
    main()
