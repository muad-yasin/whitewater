"""Astra audit Commit E: Check 10 fresh-checkout fallback and clarifications."""
from __future__ import annotations
import json
from conftest import ROOT


def test_check10_fallback_evidence_present_and_report_notes():
    fb = ROOT / "fixture" / "check10"
    for name in ("dolma_evidence.json", "originblame_evidence.json",
                 "reference_evidence.json", "README.md"):
        assert (fb / name).exists(), name
    ref = json.loads((fb / "reference_evidence.json").read_text())
    assert ref["file_level_manifest_sub_answers"]["check5_coverage_gate"]["R1"]["right"]
    assert ref["file_level_manifest_sub_answers"]["check7_requests"]["R1_swapped"]["right"]
    report = json.loads((ROOT / "check10_report.json").read_text())
    assert len(report["records"]) == 54
    assert len(report["extension_rows"]) == 12
    assert report["check10_complete"] is True and report["check10_open"] is False
    assert report["no_pass_bar"] is True and report["no_superiority_claim"] is True
    recs = {(r["subject"], r["question"]): r for r in report["records"]}
    for q in ("check5_coverage_gate", "check7_requests"):
        r = recs[("file_level_manifest", q)]
        assert r["outcome"] == "cannot_answer"
        assert r["evidence"]["partial_sub_answers_are_right"] is True
        assert r["evidence"]["combined_outcome"] == "cannot_answer"
        assert "clarification" in r["evidence"]
    notes = "\n".join(report["tool_run_notes"])
    assert "helpers_cpp" in notes and "Python.h" in notes
    assert "helpers_shim.py" in notes
    interp = "\n".join(report["interpretation_notes"])
    assert "file_level_manifest" in interp
    assert "combined Check 5 outcome is cannot_answer" in interp
    assert "combined Check 7 outcome is cannot_answer" in interp
