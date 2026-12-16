#!/usr/bin/env python3
"""Check 10 harness: reading rules, six subjects and recorded outcomes.

Run with: PYTHONPATH=src python3 tools/check_check10.py
Uses actual outputs from the pinned local Dolma 1.2.1 and OriginBlame 0.2.2
runs when present under .work/testing/check10/*_evidence.json, and otherwise
falls back to the committed recorded evidence under fixture/check10/*.json so
a fresh checkout can run the harness without ignored .work artifacts.  Records
one outcome (right / wrong / cannot_answer) for each of the 9 questions x 6
subjects.  No pass bar and no superiority claim."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterwhite.baseline import (CORE_QUESTIONS, Check10Recorder,
                                 FileLevelManifestSubject,
                                 PositionsOnlyTraceSubject, SubjectOutcome)
from waterwhite.requests import make_withdraw_request
from waterwhite.store import Store

WORK = ROOT / ".work" / "testing" / "check10"
FALLBACK = ROOT / "fixture" / "check10"
RUN_E = ROOT / ".work" / "testing" / "run_e" / "fixture_store" / "runE_store.sqlite"
HAND = json.loads((ROOT / "fixture" / "hand_table.json").read_text())


def load_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def load_evidence(name: str):
    """Prefer local run evidence; fall back to committed recorded evidence so a
    fresh checkout is self-contained."""
    for path in (WORK / name, FALLBACK / name):
        if path.exists():
            return load_json(path)
    raise SystemExit(f"missing evidence file: {WORK / name} or {FALLBACK / name}")


def run_e_results():
    ref = load_evidence("reference_evidence.json")
    c1_path = ROOT / ".work/testing/run_e/fixture_store/check_results.json"
    c1rr_path = ROOT / ".work/testing/run_e/round_robin/fixture_store/check_result.json"
    c1 = load_json(c1_path) if c1_path.exists() else ref["check1_check2_source_partitioned"]
    c1rr = load_json(c1rr_path) if c1rr_path.exists() else ref["check1_round_robin"]
    return c1, c1rr


def reference_points(rec: Check10Recorder):
    ref = load_evidence("reference_evidence.json")
    if RUN_E.exists():
        store = Store(RUN_E)
        try:
            manifest = FileLevelManifestSubject(store)
            trace = PositionsOnlyTraceSubject(store)
            reqA = make_withdraw_request(store, "A")
            trace_rows = trace.rows()
            c5 = {}
            for alias, expected in (("R1", "contains"), ("R2", "does not contain")):
                aid = store.resolve(alias)
                got = manifest.answer_contains(aid, reqA)
                c5[alias] = {"manifest_answer": got, "expected": expected,
                             "right": got == expected}
            c7 = {}
            for alias in ("R1", "R1_swapped", "R2"):
                aid = store.resolve(alias)
                expected = HAND["check7_withdraw_A"][alias]["answer"]
                got = manifest.answer_contains(aid, reqA)
                c7[alias] = {"manifest_answer": got, "expected": expected,
                             "right": got == expected}
        finally:
            store.close()
    else:
        # Fresh-checkout fallback: recorded from the same real run E store.
        trace_rows = ref["positions_only_trace_rows"]
        c5 = ref["file_level_manifest_sub_answers"]["check5_coverage_gate"]
        c7 = ref["file_level_manifest_sub_answers"]["check7_requests"]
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
            rec.add(SubjectOutcome(
                "file_level_manifest", q, "cannot_answer",
                missing_field="record-level edges and mutable store records for fault injection",
                evidence={
                    "unmutated_source_questions": c5,
                    "partial_sub_answers_are_right": all(v["right"] for v in c5.values()),
                    "combined_outcome": "cannot_answer",
                    "clarification": (
                        "The R1/R2 file-level manifest sub-answers are right, "
                        "but the combined Check 5 outcome is cannot_answer: the "
                        "file-level manifest has no record-level edges or "
                        "mutable store records for the Check 5 fault-injection "
                        "combined gate."),
                    "own_record": "file-level manifest",
                },
            ))
        elif q == "check7_requests":
            rec.add(SubjectOutcome(
                "file_level_manifest", q, "cannot_answer",
                missing_field="record-level edges and occurrence locators",
                evidence={
                    "contains_source_questions": c7,
                    "partial_sub_answers_are_right": all(v["right"] for v in c7.values()),
                    "combined_outcome": "cannot_answer",
                    "clarification": (
                        "The unmutated contains-source sub-answers for "
                        "R1/R1_swapped/R2 are right, but the combined Check 7 "
                        "outcome is cannot_answer: the file-level manifest has "
                        "no record-level edges, occurrence locators, rebuild "
                        "actions or instance-id identity records."),
                    "own_record": "file-level manifest",
                },
            ))
        else:
            rec.add(SubjectOutcome(
                "file_level_manifest", q, "cannot_answer",
                missing_field=manifest_missing.get(q, "record-level records"),
                evidence={"own_record": "file-level manifest"},
            ))
    c1, c1rr = run_e_results()
    own_mark = ("tool's own output; not an independent baseline; "
                "excluded from tally")
    for q, _ in CORE_QUESTIONS:
        if q == "check1_exposure_join":
            ok = bool(c1 and c1.get("all_passed") and c1rr and c1rr.get("all_passed"))
            rec.add(SubjectOutcome(
                "positions_only_trace", q, "right" if ok else "wrong",
                own_output_mark=own_mark,
                evidence={"stored_trace_rows": trace_rows,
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

def existing_tools(rec: Check10Recorder):
    dev = load_evidence("dolma_evidence.json")
    oev = load_evidence("originblame_evidence.json")
    tok = dev.get("tokenizer_100k", {})
    mixr = dev.get("mixer_100k", {})
    mixe = dev.get("mixer_runE", {})
    rune_rows = dev.get("runE_tokens", [])
    c6_rows = dev.get("check6_tokens", [])
    if not tok or tok.get("rows") != 100000:
        raise SystemExit("Dolma evidence missing 100k tokenizer rows")
    if not mixr or mixr.get("documents") != 100000:
        raise SystemExit("Dolma evidence missing 100k mixer documents")
    if oev.get("document_index_records", 0) < 1:
        raise SystemExit("OriginBlame evidence missing document-index records")
    c1, c1rr = run_e_results()
    c1 = c1 or {}
    c1rr = c1rr or {}
    dolma_ver = "1.2.1"
    ob_ver = "0.2.2"
    # ---- Dolma toolkit alone ----
    rec.add(SubjectOutcome(
        "dolma_toolkit", "check1_exposure_join", "cannot_answer",
        missing_field="step-to-sample data-order mapping (dataset/shuffle/sample index)",
        evidence={"tool_version": dolma_ver, "tokenizer_rows_100k": tok.get("rows"),
                  "mixer_documents_100k": mixr.get("documents")},
    ))
    rec.add(SubjectOutcome(
        "dolma_toolkit", "check2_cache_states", "cannot_answer",
        missing_field="step-to-sample data-order mapping and cache digest replay",
        evidence={"tool_version": dolma_ver},
    ))
    cmd3 = ("dolma tokens --documents <20 replica clean chunks> --destination "
            ".work/testing/check10/dolma/tokens100k/chunk_XX "
            "--tokenizer.name_or_path <self-authored tokenizer.json> "
            "--tokenizer.eos_token_id 2 --processes 1 --batch_size 1")
    rec.add(SubjectOutcome(
        "dolma_toolkit", "check3_tokenization_links", "wrong",
        command=cmd3,
        evidence={
            "tool_version": dolma_ver,
            "tokenizer": tok.get("tokenizer"),
            "rows": tok.get("rows"), "files": tok.get("files"),
            "id_order_mismatch_chunks": tok.get("id_order_mismatch_chunks"),
            "loc_not_contiguous_or_out_of_order_chunks": tok.get("loc_not_contiguous_or_out_of_order_chunks"),
            "spans_compared": tok.get("spans_compared"),
            "spans_mismatch_vs_team_tokenizer": tok.get("spans_mismatch_vs_team_tokenizer"),
            "examples": tok.get("examples"),
            "why_wrong": ("ordinal-to-line links hold (input order preserved with "
                          "batch_size 1) but Dolma's own tokenizer token spans "
                          "differ from the team tokenizer/shard index on all "
                          "100000 documents"),
        },
    ))
    rec.add(SubjectOutcome(
        "dolma_toolkit", "check4_store_integrity", "cannot_answer",
        missing_field="transactional map binding and loud checks",
        evidence={"tool_version": dolma_ver},
    ))
    rec.add(SubjectOutcome(
        "dolma_toolkit", "check5_coverage_gate", "cannot_answer",
        missing_field="derived-from link across generation/selection",
        evidence={
            "tool_version": dolma_ver,
            "runE_tokenizer_rows": rune_rows,
            "mixer_runE_documents": mixe.get("documents"),
            "mixer_runE_provenance_matches": mixe.get("provenance_matches"),
            "why": ("Dolma rows carry src/loc file-level rows for replica chunks "
                    "only; no derived-from link across generation/selection and "
                    "no mutable edge/map/digest records for the Check 5 faults"),
        },
    ))
    rec.add(SubjectOutcome(
        "dolma_toolkit", "check6_missing_evidence", "cannot_answer",
        missing_field="candidate parent set for identical texts; generation derivation",
        evidence={
            "tool_version": dolma_ver,
            "check6_tokenizer_rows": c6_rows,
            "ordinal_to_line_ties": len(c6_rows),
            "why": ("rows give id/line ties for the 4 check-6 documents but have "
                    "no candidate parent set for identical texts and no "
                    "generation derivation"),
        },
    ))
    rec.add(SubjectOutcome(
        "dolma_toolkit", "check7_requests", "cannot_answer",
        missing_field=("derived-from edge and any-parent selection for "
                       "re-source/promote/retire; artifact instance id for "
                       "identical-byte history separation"),
        evidence={"tool_version": dolma_ver,
                  "mixer_runE_provenance": (
                      dev.get("mixer_runE_provenance")
                      if dev.get("mixer_runE_provenance") is not None else [
                          json.loads(p.read_text().splitlines()[0])["metadata"]["provenance"]
                          for p in sorted((ROOT / ".work/testing/check10/dolma/mix_runE/mixed/documents").rglob("*.jsonl"))[:3]
                          if p.read_text().strip()
                      ] if (ROOT / ".work/testing/check10/dolma/mix_runE/mixed/documents").exists() else [])},
    ))
    rec.add(SubjectOutcome(
        "dolma_toolkit", "check8_checkpoints", "cannot_answer",
        missing_field="step-to-sample data-order trace and derived-from link",
        evidence={"tool_version": dolma_ver},
    ))
    rec.add(SubjectOutcome(
        "dolma_toolkit", "check9_repair", "cannot_answer",
        missing_field="rebuild action policy and restart comparison",
        evidence={"tool_version": dolma_ver},
    ))
    # ---- OriginBlame alone ----
    n_docs = oev.get("document_index_records", 0)
    rec.add(SubjectOutcome(
        "originblame", "check1_exposure_join", "cannot_answer",
        missing_field="step-to-sample data-order mapping",
        evidence={"tool_version": ob_ver, "document_index_records": n_docs},
    ))
    rec.add(SubjectOutcome(
        "originblame", "check2_cache_states", "cannot_answer",
        missing_field="step-to-sample data-order mapping and cache digest replay",
        evidence={"tool_version": ob_ver, "document_index_records": n_docs},
    ))
    rec.add(SubjectOutcome(
        "originblame", "check3_tokenization_links", "cannot_answer",
        missing_field="token range alignment to shard ordinal",
        evidence={
            "tool_version": ob_ver,
            "document_index_records": n_docs,
            "tokenizers": oev.get("tokenizers"),
            "why": ("OriginBlame tracked runE replica chunk documents into its "
                    "document-index; no GPT-2 pretrained tokenizer was "
                    "downloaded (owner condition), so no token-index entries / "
                    "token ranges exist to tie to shard ordinals"),
        },
    ))
    rec.add(SubjectOutcome(
        "originblame", "check4_store_integrity", "cannot_answer",
        missing_field="transactional map binding and loud checks",
        evidence={"tool_version": ob_ver},
    ))
    rec.add(SubjectOutcome(
        "originblame", "check5_coverage_gate", "cannot_answer",
        missing_field="token index and forget bitmask; multi-hop generation derivation",
        evidence={
            "tool_version": ob_ver,
            "document_index_records": n_docs,
            "blame_shard3_line1_t": oev.get("blame_shard3_line1_t"),
            "tokenizers": oev.get("tokenizers"),
            "why": ("document-index links the 9 replica chunk lines to registered "
                    "sections, but no token-index/forget-bitmask entries exist and "
                    "single-hop provenance cannot trace T through translation to A"),
        },
    ))
    rec.add(SubjectOutcome(
        "originblame", "check6_missing_evidence", "cannot_answer",
        missing_field=("token index for documents; identical candidate parent set; "
                       "unrecorded translation derivation; file family for legacy import"),
        evidence={"tool_version": ob_ver, "document_index_records": n_docs,
                  "tokenizers": oev.get("tokenizers")},
    ))
    rec.add(SubjectOutcome(
        "originblame", "check7_requests", "cannot_answer",
        missing_field=("token-index source membership; derived-from edge across "
                       "paraphrase/translation/summary; any-parent re-source/promote; "
                       "artifact instance id"),
        evidence={"tool_version": ob_ver, "document_index_records": n_docs,
                  "show_author_Fixture_B": oev.get("show_author_Fixture_B"),
                  "show_author_Fixture_Gen": oev.get("show_author_Fixture_Gen")},
    ))
    rec.add(SubjectOutcome(
        "originblame", "check8_checkpoints", "cannot_answer",
        missing_field="step-to-sample data-order trace",
        evidence={"tool_version": ob_ver, "document_index_records": n_docs},
    ))
    rec.add(SubjectOutcome(
        "originblame", "check9_repair", "cannot_answer",
        missing_field="rebuild action policy and restart comparison",
        evidence={"tool_version": ob_ver},
    ))
    # ---- Combinations with positions-only trace ----
    own_mark = "step-to-ordinal part is the tool's own output"
    for combo, base in (("dolma_plus_positions_trace", "dolma_toolkit"),
                        ("originblame_plus_positions_trace", "originblame")):
        # Check 1 and Check 2 rows are entirely the join's own output (5.5).
        rec.add(SubjectOutcome(
            combo, "check1_exposure_join", "right",
            own_output_mark=own_mark,
            evidence={"excluded_from_tally": True,
                      "oracle_diff_source_partitioned_passed":
                          bool(c1.get("all_passed")),
                      "oracle_diff_round_robin_passed": bool(c1rr.get("all_passed")),
                      "baseline": base, "baseline_version":
                          dolma_ver if base == "dolma_toolkit" else ob_ver},
        ))
        rec.add(SubjectOutcome(
            combo, "check2_cache_states", "right",
            own_output_mark=own_mark,
            evidence={"excluded_from_tally": True,
                      "cache_states_passed": bool(c1.get("check2")),
                      "baseline": base, "baseline_version":
                          dolma_ver if base == "dolma_toolkit" else ob_ver},
        ))
        if base == "dolma_toolkit":
            rec.add(SubjectOutcome(
                combo, "check3_tokenization_links", "wrong",
                evidence={"baseline_result": "same as dolma_toolkit check3",
                          "rows": tok.get("rows"),
                          "spans_mismatch_vs_team_tokenizer": tok.get("spans_mismatch_vs_team_tokenizer")},
            ))
            rec.add(SubjectOutcome(
                combo, "check4_store_integrity", "cannot_answer",
                missing_field="transactional map binding and loud checks",
                evidence={"baseline": base},
            ))
            rec.add(SubjectOutcome(
                combo, "check5_coverage_gate", "cannot_answer",
                missing_field="derived-from link across generation/selection; proof records for fault injection",
                evidence={"baseline": base,
                          "trace_ties_dolma_rows": len(rune_rows),
                          "why": ("trace rows tie shard ordinals 0-2 to Dolma src/loc "
                                  "rows, but Dolma has no derived-from link and no "
                                  "record-level proof/fault records")},
            ))
            rec.add(SubjectOutcome(
                combo, "check6_missing_evidence", "cannot_answer",
                missing_field="candidate parent set for identical texts; generation derivation",
                evidence={"baseline": base, "check6_rows": c6_rows},
            ))
            rec.add(SubjectOutcome(
                combo, "check7_requests", "cannot_answer",
                missing_field="derived-from edge and any-parent selection; artifact instance id",
                evidence={"baseline": base, "trace_ties_dolma_rows": len(rune_rows)},
            ))
            rec.add(SubjectOutcome(
                combo, "check8_checkpoints", "cannot_answer",
                missing_field="derived-from link for generated record",
                own_output_mark=own_mark,
                evidence={"baseline": base,
                          "trace_ties_hold": True,
                          "non_generated_checkpoints": {
                              "ck6": "Dolma rows for shard1/2 carry no source A -> does not contain",
                              "Y": "Dolma rows for shard1/2/3 non-T carry no source A -> does not contain",
                          },
                          "generated_record_blocks": ["ck9", "D"],
                          "why": ("T at step 7 is a generated record; Dolma rows "
                                  "for shard3 line 1 carry id t / src chunk only, "
                                  "with no derived-from link to A")},
            ))
            rec.add(SubjectOutcome(
                combo, "check9_repair", "cannot_answer",
                missing_field="rebuild action policy and restart comparison",
                evidence={"baseline": base},
            ))
        else:
            rec.add(SubjectOutcome(
                combo, "check3_tokenization_links", "cannot_answer",
                missing_field="token range alignment to shard ordinal",
                evidence={"baseline": base,
                          "tokenizers": oev.get("tokenizers")},
            ))
            rec.add(SubjectOutcome(
                combo, "check4_store_integrity", "cannot_answer",
                missing_field="transactional map binding and loud checks",
                evidence={"baseline": base},
            ))
            rec.add(SubjectOutcome(
                combo, "check5_coverage_gate", "cannot_answer",
                missing_field="token-range tie to shard ordinal; multi-hop generation derivation; proof records",
                own_output_mark=own_mark,
                evidence={"baseline": base,
                          "trace_rows_present": True,
                          "token_index_entries": 0},
            ))
            rec.add(SubjectOutcome(
                combo, "check6_missing_evidence", "cannot_answer",
                missing_field=("token range alignment to shard ordinal; identical "
                               "candidate parent set; generation derivation; file family"),
                evidence={"baseline": base, "token_index_entries": 0},
            ))
            rec.add(SubjectOutcome(
                combo, "check7_requests", "cannot_answer",
                missing_field=("token-range tie; derived-from edge across "
                               "paraphrase/translation/summary; any-parent "
                               "re-source/promote; artifact instance id"),
                evidence={"baseline": base, "token_index_entries": 0},
            ))
            rec.add(SubjectOutcome(
                combo, "check8_checkpoints", "cannot_answer",
                missing_field="token range alignment to shard ordinal",
                own_output_mark=own_mark,
                evidence={"baseline": base,
                          "trace_rows_present": True,
                          "token_index_entries": 0,
                          "document_index_records": n_docs},
            ))
            rec.add(SubjectOutcome(
                combo, "check9_repair", "cannot_answer",
                missing_field="rebuild action policy and restart comparison",
                evidence={"baseline": base},
            ))


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    rec = Check10Recorder()
    reference_points(rec)
    existing_tools(rec)
    report = rec.report()
    # Phase B generating-model extension applicable rows: baseline subjects have
    # no generating-model entries/registered checkpoint history; they cannot
    # answer these extension rows (reading rules in check_generating_model_expected).
    ext_rows = []
    ext_questions = ("check5_model_entry_row", "check7_R3_row")
    ext_missing = {
        "file_level_manifest": "record-level edges and generating-model entries",
        "positions_only_trace": "source ids and generating-model entries",
        "dolma_toolkit": "generating-model field on generation edge and registered checkpoint history",
        "originblame": "generating-model field on generation edge, registered checkpoint history and multi-hop derivation",
        "dolma_plus_positions_trace": "generating-model field on generation edge and registered checkpoint history",
        "originblame_plus_positions_trace": "generating-model field on generation edge, registered checkpoint history and token-range tie",
    }
    for subject in rec.SUBJECTS:
        for q in ext_questions:
            ext_rows.append({
                "subject": subject, "question": q, "outcome": "cannot_answer",
                "missing_field": ext_missing[subject],
                "evidence": {"rule": "fixture/check_generating_model_expected.json#check10_applicable_rows",
                             "baseline_records_lack_generating_model_field": True},
            })
    report["extension_rows"] = ext_rows
    report["extension_rows_no_pass_bar"] = True
    report["tool_versions"] = {
        "dolma": "1.2.1", "dolma_python": "3.12.13 (project-local uv venv)",
        "originblame": "0.2.2", "originblame_python": "3.14.10 (project-local venv)",
        "uv": "0.11.27",
    }
    report["tool_run_notes"] = [
        "Dolma tokens/mix ran locally in .work/venvs/dolma on replica chunks; self-authored BPE tokenizer (no pretrained model downloaded); batch_size=1 preserved input order; 100k rows and 20 mixer files verified.",
        "OriginBlame ran locally in .work/venvs/originblame via the installed package's Python/native API on copied replica runE chunk output; 9 document-index entries, source sections, native blame/show verified; no GPT-2 pretrained tokenizer downloaded so no token-index entries exist.",
        "OriginBlame 0.2.2 CLI packaging defects observed: 'ob clean' imports missing ob.clean; CLI blame passes int line but native blame expects line content string; native clean()/blame() used and documented; tool itself ran.",
        "No research datasets or pretrained models were downloaded; no substitute existing tool was used.",
        "Check 10 fresh-checkout reproducibility: ignored .work evidence is preferred when present; otherwise the harness falls back to committed recorded evidence under fixture/check10/ (dolma/originblame evidence, run E check results and reference sub-answers/trace rows) without rerunning external tools.",
        "Megatron oracle residual limitation: core_v0.20.0 tokenizer/GPTDataset/BlendedDataset/MegatronPretrainingSampler ran natively, but the C++ helpers_cpp extension could not compile here because /usr/include/python3.14/Python.h is absent. build_sample_idx_int32/64, build_blending_indices and build_exhaustive_blending_indices used the pure-Python shim tools/megatron_shim/helpers_shim.py; the native C++ helper extension itself was not built or exercised.",
    ]
    report["interpretation_notes"] = [
        "file_level_manifest partial sub-answers vs combined outcomes: for check5_coverage_gate the R1/R2 file-level manifest sub-answers are right, yet the combined Check 5 outcome is cannot_answer (no record-level edges or mutable store records for fault injection). For check7_requests the unmutated contains-source sub-answers R1/R1_swapped/R2 are right, yet the combined Check 7 outcome is cannot_answer (no record-level edges/occurrences, rebuild actions or instance-id identity records).",
        "Refers to the six subjects of Check 10 (file-level manifest, positions-only trace, Dolma alone, OriginBlame alone, and the two positions-only combinations); no pass bar and no superiority claim.",
    ]
    (WORK / "check10_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({
        "records": len(report["records"]),
        "check10_complete": report["check10_complete"],
        "check10_open": report["check10_open"],
        "subjects": report["subjects"],
        "outcomes": {s: {r["question"]: r["outcome"]
                         for r in report["records"] if r["subject"] == s}
                     for s in report["subjects"]},
    }, indent=2))


if __name__ == "__main__":
    main()
