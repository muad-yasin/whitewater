#!/usr/bin/env python3
"""External Check 6: missing evidence / run made without capture.

Run with .venv Python + PYTHONPATH=src:tools:tools/megatron_shim:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/check_missing_evidence.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "megatron_shim"))

from megatron_oracle import build_fixture_tokenizer  # noqa: E402
from waterwhite.answers import AnswerKind  # noqa: E402
from waterwhite.coverage import answer  # noqa: E402
from waterwhite.recovery import (import_legacy_text, recover_copy_records,  # noqa: E402
                                 recover_sanitize_step)
from waterwhite.replica import FIXTURE_TEXTS, FixtureReplica, write_jsonl  # noqa: E402
from waterwhite.requests import ExtensionConfig, make_withdraw_request  # noqa: E402
from waterwhite.store import Store, canonical_json, sha256_text  # noqa: E402
from waterwhite.tokenization import (read_megatron_indexed,  # noqa: E402
                                     recover_tokenization_map)

WORK = ROOT / ".work" / "testing" / "check6"


def blob(o):
    return json.dumps(o, ensure_ascii=False)


def main():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    tok = build_fixture_tokenizer()
    tok_fn = lambda text: list(tok.tokenize(text)) + [int(tok.eod)]
    store = Store(WORK / "store.sqlite")
    rep = FixtureReplica(store, WORK / "fixture", ROOT / "fixture" / "sources")
    rep.ingest_sources()
    rep.build_generations()
    A, B, Z, gen_p = rep.ids["A"], rep.ids["B"], rep.ids["Z"], rep.ids["gen:P"]
    X, T, U, V = (FIXTURE_TEXTS[k] for k in ("X", "T", "U", "V"))
    reqA = make_withdraw_request(store, "A")
    ext = ExtensionConfig()

    # Raw chunk (before sanitize) with a skipped empty line and two identical
    # X copies from A/B (unobserved copy step => candidates), T translation
    # with no matching parent (unrecorded translation => unknown), U from Z.
    # Unseeded/permuted order: T first, then an X copy, the skipped empty
    # line, U, and the second X copy (literal unobserved shuffle ordering).
    raw_rows = [
        {"id": "t", "text": T},
        {"id": "x2", "text": X},
        {"id": "skip-me", "text": ""},
        {"id": "u", "text": U},
        {"id": "x1", "text": X},
    ]
    raw_path = WORK / "raw_chunk.jsonl"
    raw_id = recover_copy_records(
        store, input_artifact_ids=[A, B, gen_p, Z],
        output_path=raw_path, records=raw_rows, step_name="unobserved_shuffle",
    )
    # Sanitize: drop line 3 (empty text), keep surviving lines in order.
    san_path = WORK / "clean_chunk.jsonl"
    write_jsonl(san_path, [r for r in raw_rows if r["id"] != "skip-me"])
    san_log = WORK / "sanitizer.log"
    write_jsonl(san_log, [{"line": 3, "reason": "empty", "record_id": "skip-me"}])
    san_id = recover_sanitize_step(
        store, input_artifact_id=raw_id, output_path=san_path,
        sanitizer_log_path=san_log, step_name="sanitize_recovered",
    )
    # Tokenize sanitized chunk via Megatron's unchanged preprocess script
    # (run made without capture; no wrapper-written map).
    prefix = WORK / "shard"
    cmd = [
        sys.executable, str(ROOT / "tools" / "run_megatron_preprocess.py"),
        "--input", str(san_path), "--output-prefix", str(prefix),
        "--tokenizer-type", "TikTokenizer",
        "--tokenizer-model", str(ROOT / "fixture" / "tokenizer" / "vocab.json"),
        "--vocab-size", "1256", "--tiktoken-pattern", "v2",
        "--json-keys", "text", "--append-eod", "--workers", "1",
        "--log-interval", "1000",
    ]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "tools" / "megatron_shim"),
           "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1000:]
    binp = WORK / "shard_text_document.bin"
    idxp = WORK / "shard_text_document.idx"
    san_occs = store.get_occurrences(san_id)
    shard_id = store.write_shard_artifact(
        path=str(binp), idx_path=str(idxp), input_ids=[san_id],
        occurrences=[{"ordinal": i, "fingerprint": o["fingerprint"]}
                     for i, o in enumerate(san_occs)],
        param_digest=sha256_text(canonical_json({"recovery": "position", "v": 1})),
        metadata={"tokenizer_version": "megatron-core_v0.20.0"},
    )
    # Recovery map in position mode (F1 holds; token-matching fallback not needed).
    rec_map_id = recover_tokenization_map(
        store, shard_id=shard_id, chunk_artifact_id=san_id,
        tokenizer_fn=tok_fn, derivation_mode="position",
        tokenizer_version="megatron-core_v0.20.0",
    )
    maps = store.get_maps(shard_id)
    m = next(x for x in maps if x["map_id"] == rec_map_id)
    rows = store.get_map_rows(rec_map_id)
    docs = read_megatron_indexed(binp, idxp)
    assert m["verification"] == "passed", m
    assert len(rows) == 4 == len(docs.tokens) == len(san_occs)
    # Skipped line accounted as a drop on the raw artifact, no ordinal shift.
    drops = store.get_drops(raw_id)
    assert len(drops) == 1 and drops[0]["reason"] == "empty", drops
    assert [r["ordinal"] for r in rows] == [0, 1, 2, 3]
    assert all(r["label"] in ("recovered", "candidates") for r in rows)
    # Ordinals 1 and 3 are identical X copies from two origins: map labels are
    # candidates with exactly the two input occurrences as the candidate set.
    assert rows[1]["label"] == "candidates" and rows[3]["label"] == "candidates"
    cands = set(json.loads(rows[1]["candidate_keys"]))
    assert cands == {san_occs[1]["occurrence_key"], san_occs[3]["occurrence_key"]}
    assert [r["token_end"] - r["token_start"] for r in rows] == [
        len(docs.tokens[i]) for i in range(4)
    ]
    assert sum(r["token_end"] - r["token_start"] for r in rows) == docs.total_tokens
    # T (ordinal 0) is recovered to the sanitized occurrence whose edge is
    # unknown (unrecorded translation): shard must be may contain, never does not.
    assert rows[0]["label"] == "recovered" and rows[2]["label"] == "recovered"
    ans_shard = answer(store, shard_id, reqA, ext)
    assert ans_shard.kind == AnswerKind.MAY_CONTAIN, ans_shard.to_dict()
    assert ans_shard.kind != AnswerKind.DOES_NOT_CONTAIN
    # Candidate copy step propagation: X-only copy from A and B reports
    # candidates with sources named; answer may contain.
    cand_path = WORK / "x_candidate.jsonl"
    cand_id = recover_copy_records(
        store, input_artifact_ids=[A, B], output_path=cand_path,
        records=[{"id": "x", "text": X}], step_name="unobserved_copy",
    )
    cand_occ = store.get_occurrences(cand_id)[0]
    cand_edge = store.get_edges_for_child(cand_occ["occurrence_key"])[0]
    assert cand_edge["label"] == "candidates"
    ans_cand = answer(store, cand_id, reqA, ext)
    assert ans_cand.kind == AnswerKind.MAY_CONTAIN, ans_cand.to_dict()
    # Sources named: candidate set includes the A and B source occurrences/members.
    cand_blob = blob(ans_cand.to_dict())
    assert "candidates" in cand_blob and ("A@v1" in cand_blob or "A.jsonl:1" in cand_blob), cand_blob
    assert "B@v1" in cand_blob or "B.jsonl:1" in cand_blob, cand_blob
    # Unrecorded translation artifact itself: may contain, never does_not_contain.
    trans_parent = store.find_occurrence(gen_p, "gen_P.jsonl:1")
    trans_path = WORK / "unrecorded_translation.jsonl"
    trans_id = recover_copy_records(
        store, input_artifact_ids=[gen_p], output_path=trans_path,
        records=[{"id": "t", "text": T}], step_name="unrecorded_translate",
    )
    ans_t = answer(store, trans_id, reqA, ext)
    assert ans_t.kind == AnswerKind.MAY_CONTAIN, ans_t.to_dict()
    # Text-only legacy import of T: file family reported, individual parent
    # unresolved, scope needing review named.
    legacy_path = WORK / "legacy_T.jsonl"
    write_jsonl(legacy_path, [{"id": "t-legacy", "text": T}])
    family = "qa-base-de-translation-folders"
    legacy_id = import_legacy_text(
        store, path=legacy_path, member_name="legacy_T@v1",
        source_name="A", file_family=family,
    )
    ans_legacy = answer(store, legacy_id, reqA, ext)
    assert ans_legacy.kind == AnswerKind.MAY_CONTAIN, ans_legacy.to_dict()
    fl = ans_legacy.failing_link or {}
    assert fl.get("file_family") == family, fl
    assert fl.get("scope_needing_review") == family, fl
    legacy_occ = store.get_occurrences(legacy_id)[0]
    legacy_edges = store.get_edges_for_child(legacy_occ["occurrence_key"])
    assert legacy_edges and all(
        not store.get_edge_parents(e["edge_id"]) for e in legacy_edges
    ), legacy_edges

    result = {
        "run_without_capture": {
            "mode": "position (F1 holds; no token-matching fallback)",
            "documents": 4, "skipped_lines": 1, "drop_reason": "empty",
            "map_rows": [{"ordinal": r["ordinal"], "label": r["label"],
                          "occurrence_key": r["occurrence_key"],
                          "candidate_count": len(json.loads(r["candidate_keys"]))
                          if r.get("candidate_keys") else 0}
                         for r in rows],
            "all_documents_mapped": True,
            "skipped_line_accounted_no_shift": True,
            "shard_under_withdraw_A": ans_shard.kind.value,
        },
        "l3_candidates_sources_named": {
            "edge_label": cand_edge["label"],
            "answer": ans_cand.kind.value,
            "failing_link": ans_cand.failing_link,
        },
        "unrecorded_translation": {
            "answer": ans_t.kind.value,
            "kind": ans_t.failing_link.get("condition") if ans_t.failing_link else None,
        },
        "legacy_import_T": {
            "answer": ans_legacy.kind.value,
            "file_family": fl.get("file_family"),
            "scope_needing_review": fl.get("scope_needing_review"),
            "individual_parent_unresolved": True,
        },
        "all_passed": True,
    }
    (WORK / "check_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    store.close()


if __name__ == "__main__":
    main()
