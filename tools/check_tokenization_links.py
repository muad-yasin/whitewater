#!/usr/bin/env python3
"""External Check 3: tokenization links on the 100k generated set.

Run with .venv Python + PYTHONPATH=src:tools:tools/megatron_shim:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/check_tokenization_links.py

Builds the 100k generated set in the round-robin layout (20 chunks) from the
committed plant list, sanitizes with logged skips, tokenizes 20 chunks with
Megatron's unchanged preprocess_data.py, writes wrapper-position plus
recovered-position and recovered-token-matching maps, and checks every
question of Check 3 against the plant list, chunk-file ids and shard indexes.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "megatron_shim"))

from megatron_oracle import build_fixture_tokenizer  # noqa: E402
from waterwhite.join import read_idx_metadata  # noqa: E402
from waterwhite.normalize import SANITIZER_VERSION, sanitize_jsonl_line  # noqa: E402
from waterwhite.store import Store, canonical_json, sha256_text  # noqa: E402
from waterwhite.tokenization import (  # noqa: E402
    _input_lines_with_occurrences, build_position_map_rows,
    build_token_matching_rows, capture_tokenization_map,
    read_megatron_indexed, write_megatron_indexed, write_tokenization_map,
)

GEN = ROOT / ".work" / "testing" / "generated" / "100k"
WORK = ROOT / ".work" / "testing" / "check3"
SEED = 4242
N_CHUNKS = 20


def tok_fn_factory(tok):
    return lambda text: list(tok.tokenize(text)) + [int(tok.eod)]


def candset(v):
    if not v:
        return None
    if isinstance(v, str):
        v = json.loads(v)
    return set(v)


def build_chunks_and_sanitize(plant):
    raw_dir = WORK / "chunks" / "raw"
    clean_dir = WORK / "chunks" / "clean"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for src in ("A", "B", "C", "Z"):
        for line in (GEN / "sources" / f"{src}.jsonl").read_text(encoding="utf-8").splitlines():
            rows.append(json.loads(line))
    rng = random.Random(SEED)
    rng.shuffle(rows)
    chunks = [[] for _ in range(N_CHUNKS)]
    for i, row in enumerate(rows):
        chunks[i % N_CHUNKS].append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
    # Inject skipped sanitizer lines (blank / empty text / unparseable) to
    # exercise the sanitizer-skips clause; none are plant records.
    inject = {
        0: [(1, ""), (4, '{"id":"empty-line","text":"   "}')],
        5: [(2, "not json at all")],
        7: [(1, '{"id":"empty2","text":""}')],
    }
    drop_log = []
    sanitized_lines = {}
    raw_line_counts = {}
    for ci in range(N_CHUNKS):
        name = f"chunk_{ci:02d}"
        raw_lines = list(chunks[ci])
        for pos, rawline in sorted(inject.get(ci, []), reverse=True):
            raw_lines.insert(pos, rawline)
        raw_path = raw_dir / f"{name}.jsonl"
        raw_path.write_text("\n".join(raw_lines) + "\n", encoding="utf-8")
        raw_line_counts[name] = len(raw_lines)
        surviving = []
        for line_no, line in enumerate(raw_lines, start=1):
            res = sanitize_jsonl_line(line, version=SANITIZER_VERSION)
            if not res.ok:
                drop_log.append({
                    "chunk": f"{name}.jsonl", "line": line_no,
                    "reason": res.reason, "record_id": res.record_id,
                })
            else:
                obj = json.loads(line)
                surviving.append({"id": obj["id"], "text": res.text})
        clean_path = clean_dir / f"{name}.jsonl"
        with open(clean_path, "w", encoding="utf-8", newline="\n") as f:
            for obj in surviving:
                f.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n")
        sanitized_lines[name] = surviving
    (WORK / "sanitizer.log").write_text(
        "\n".join(json.dumps(e) for e in drop_log) + ("\n" if drop_log else ""),
        encoding="utf-8",
    )
    return chunks, sanitized_lines, drop_log, raw_line_counts


def preprocess_chunk(ci):
    name = f"chunk_{ci:02d}"
    inp = WORK / "chunks" / "clean" / f"{name}.jsonl"
    outdir = WORK / "shards"
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = outdir / name
    cmd = [
        sys.executable, str(ROOT / "tools" / "run_megatron_preprocess.py"),
        "--input", str(inp), "--output-prefix", str(prefix),
        "--tokenizer-type", "TikTokenizer",
        "--tokenizer-model", str(ROOT / "fixture" / "tokenizer" / "vocab.json"),
        "--vocab-size", "1256", "--tiktoken-pattern", "v2",
        "--json-keys", "text", "--append-eod", "--workers", "1",
        "--log-interval", "100000",
    ]
    env = {**os.environ, "PYTHONPATH": str(ROOT / "tools" / "megatron_shim"),
           "CUDA_VISIBLE_DEVICES": ""}
    r = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    log = WORK / "preprocess_logs"
    log.mkdir(exist_ok=True)
    (log / f"{name}.log").write_text(r.stdout + "\n" + r.stderr, encoding="utf-8")
    if r.returncode != 0:
        raise RuntimeError(f"preprocess failed for {name}: {r.stderr[-1000:]}")
    return name


def main():
    t0 = time.time()
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    plant = json.loads((GEN / "plant_list.json").read_text())
    by_id = {r["id"]: r for r in plant["records"]}
    text_by_id = {}
    for src in ("A", "B", "C", "Z"):
        for line in (GEN / "sources" / f"{src}.jsonl").read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            text_by_id[obj["id"]] = obj["text"]
    pair_members = {}
    for r in plant["records"]:
        if r.get("pair_id"):
            pair_members.setdefault(r["pair_id"], []).append(r["id"])

    chunks, sanitized_lines, drop_log, raw_counts = build_chunks_and_sanitize(plant)
    print(f"chunks/sanitize done in {time.time()-t0:.1f}s; drops={len(drop_log)}",
          flush=True)
    # Pair placement from chunk-file ids.
    id_chunk = {}
    for name, lines in sanitized_lines.items():
        for obj in lines:
            id_chunk[obj["id"]] = name
    same_pairs, split_pairs, missing_pairs = [], [], []
    for pid, members in sorted(pair_members.items()):
        locs = [id_chunk.get(m) for m in members]
        if any(x is None for x in locs):
            missing_pairs.append(pid)
        elif len(set(locs)) == 1:
            same_pairs.append(pid)
        else:
            split_pairs.append(pid)
    assert same_pairs and split_pairs and not missing_pairs, (
        len(same_pairs), len(split_pairs), len(missing_pairs))
    print(f"pairs same={len(same_pairs)} split={len(split_pairs)}", flush=True)

    # Tokenize all 20 chunks via external Megatron preprocessing.
    t1 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        names = list(ex.map(preprocess_chunk, range(N_CHUNKS)))
    print(f"preprocess 20 chunks done in {time.time()-t1:.1f}s", flush=True)

    tok = build_fixture_tokenizer()
    tok_fn = tok_fn_factory(tok)
    store = Store(WORK / "store.sqlite")

    # Register sanitized chunk source revisions and collect occurrence maps.
    occ_by_loc = {}
    chunk_aids = {}
    for ci in range(N_CHUNKS):
        name = f"chunk_{ci:02d}"
        path = WORK / "chunks" / "clean" / f"{name}.jsonl"
        cid = store.write_source_revision(
            str(path), member_name=f"{name}@v1", source_name="CHUNK"
        )
        chunk_aids[name] = cid
        occ_by_loc[name] = {
            o["locator"]: o for o in store.get_occurrences(cid)
        }
    # Map id -> (chunk name, line no, occurrence key, text).
    id_info = {}
    for name, lines in sanitized_lines.items():
        for lineno, obj in enumerate(lines, start=1):
            loc = f"{name}.jsonl:{lineno}"
            occ = occ_by_loc[name][loc]
            id_info[obj["id"]] = {
                "chunk": name, "line": lineno, "occ": occ["occurrence_key"],
                "text": obj["text"],
            }
    # Check sanitizer drops: each drop logged, surviving ordinals unshifted.
    assert len(drop_log) == 4, drop_log
    for name in [f"chunk_{i:02d}" for i in range(N_CHUNKS)]:
        assert len(sanitized_lines[name]) == raw_counts[name] - sum(
            1 for d in drop_log if d["chunk"] == f"{name}.jsonl"), name

    stats = {
        "documents": 0, "shards": 0, "maps_checked": 0,
        "same_shard_pairs": len(same_pairs), "split_pairs": len(split_pairs),
        "sanitizer_drops": len(drop_log),
        "swapped_same_shard_pairs_checked": 0,
    }
    # Check each shard and its maps.
    for ci in range(N_CHUNKS):
        name = f"chunk_{ci:02d}"
        binp = WORK / "shards" / f"{name}_text_document.bin"
        idxp = WORK / "shards" / f"{name}_text_document.idx"
        clean_lines = sanitized_lines[name]
        docs = read_megatron_indexed(binp, idxp)
        assert len(docs.tokens) == len(clean_lines), (name, len(docs.tokens), len(clean_lines))
        meta = read_idx_metadata(idxp)
        seq_lengths = meta["sequence_lengths"]
        doc_indices = meta["document_indices"]
        total_tokens = int(seq_lengths.sum())
        assert docs.token_starts[0] == 0
        for d in range(len(clean_lines)):
            size_idx = int(seq_lengths[doc_indices[d]:doc_indices[d + 1]].sum())
            span = docs.token_ends[d] - docs.token_starts[d]
            assert span == size_idx, (name, d, span, size_idx)
            assert len(docs.tokens[d]) == span
        assert docs.token_ends[-1] == total_tokens
        stats["documents"] += len(clean_lines)
        # Chunk occurrences aligned with sanitized lines.
        occs = store.get_occurrences(chunk_aids[name])
        assert len(occs) == len(clean_lines)
        # Build shard artifact + wrapper map + recovered maps.
        shard_id = store.write_shard_artifact(
            path=str(binp), idx_path=str(idxp), input_ids=[chunk_aids[name]],
            occurrences=[{"ordinal": i, "fingerprint": o["fingerprint"]}
                         for i, o in enumerate(occs)],
            param_digest=sha256_text(canonical_json({"chunk": name, "v": 1})),
            metadata={"tokenizer_version": "megatron-core_v0.20.0"},
        )
        store.register_alias(f"shard_{ci:02d}", shard_id)
        wrapper_id = capture_tokenization_map(
            store, shard_id=shard_id, chunk_artifact_id=chunk_aids[name],
            tokenizer_fn=tok_fn, derivation_mode="position",
            tokenizer_version="megatron-core_v0.20.0",
        )
        art = store.get_artifact(shard_id)
        lines_dicts = [
            {"occurrence_key": k, "locator": l, "fingerprint": fp, "text": t}
            for k, l, fp, t in _input_lines_with_occurrences(store, chunk_aids[name])
        ]
        pos_rows, pos_ver, _ = build_position_map_rows(
            store, shard_id, lines_dicts, docs, tok_fn
        )
        assert pos_ver == "passed", (name, pos_ver)
        pos_map_id = write_tokenization_map(
            store, shard_id=shard_id, map_namespace="recovery_position",
            derivation_mode="position", rows=pos_rows, verification=pos_ver,
            artifact_digest=art["content_digest"],
            tokenizer_version="megatron-core_v0.20.0",
        )
        tm_rows, tm_ver, _ = build_token_matching_rows(lines_dicts, docs, tok_fn)
        assert tm_ver == "passed", (name, tm_ver)
        tm_map_id = write_tokenization_map(
            store, shard_id=shard_id, map_namespace="recovery_token_matching",
            derivation_mode="token_matching", rows=tm_rows, verification=tm_ver,
            artifact_digest=art["content_digest"],
            tokenizer_version="megatron-core_v0.20.0",
        )
        maps = {m["map_namespace"]: m for m in store.get_maps(shard_id)}
        for ns in ("wrapper", "recovery_position", "recovery_token_matching"):
            m = maps[ns]
            assert m["verification"] == "passed"
            assert m["derivation_mode"] in ("position", "token_matching")
            assert m["label"] in ("recovered", "candidates")
            assert m["declared_count"] == len(clean_lines)
            rows = store.get_map_rows(m["map_id"])
            assert len(rows) == len(clean_lines)
            assert all(r["label"] in ("recovered", "candidates") for r in rows)
            stats["maps_checked"] += 1
        stats["shards"] += 1

        # Precompute same-shard pair member lines for expected candidate sets.
        pair_lines = {}
        for obj in clean_lines:
            pid = by_id[obj["id"]].get("pair_id")
            if pid:
                pair_lines.setdefault(pid, []).append(obj["id"])
        same_here = {pid: mem for pid, mem in pair_lines.items() if len(mem) == 2}

        map_rows = {
            ns: store.get_map_rows(maps[ns]["map_id"])
            for ns in ("wrapper", "recovery_position", "recovery_token_matching")
        }
        # Expected per-ordinal record and labels/candidate sets.
        for ordinal, obj in enumerate(clean_lines):
            rid = obj["id"]
            rec = by_id[rid]
            assert text_by_id[rid] == obj["text"], (name, ordinal, rid)
            occ_key = occ_by_loc[name][f"{name}.jsonl:{ordinal+1}"]["occurrence_key"]
            pid = rec.get("pair_id")
            is_same = pid is not None and len(pair_lines.get(pid, [])) == 2
            if is_same:
                expected_cands = {
                    id_info[m]["occ"] for m in pair_lines[pid]
                }
                expected_label = "candidates"
                expected_occ = None
            else:
                expected_cands = None
                expected_label = "recovered"
                expected_occ = occ_key
            for ns, rows in map_rows.items():
                row = rows[ordinal]
                assert row["ordinal"] == ordinal
                assert row["token_start"] == docs.token_starts[ordinal]
                assert row["token_end"] == docs.token_ends[ordinal]
                assert row["label"] == expected_label, (name, ordinal, ns, row, expected_label)
                if expected_label == "candidates":
                    cands = candset(row.get("candidate_keys")) or set()
                    assert set(cands) == expected_cands, (
                        name, ordinal, ns, set(cands), expected_cands)
                    assert row["occurrence_key"] is None
                else:
                    assert row["occurrence_key"] == expected_occ, (
                        name, ordinal, ns, row["occurrence_key"], expected_occ)
                    assert not row.get("candidate_keys")
        # Token-matching map assigns the same records as position recovery.
        assert [
            (r["ordinal"], r["label"], r["occurrence_key"],
             candset(r.get("candidate_keys")))
            for r in map_rows["recovery_token_matching"]
        ] == [
            (r["ordinal"], r["label"], r["occurrence_key"],
             candset(r.get("candidate_keys")))
            for r in map_rows["recovery_position"]
        ], name
        # Swapping identical twin lines leaves position-recovery labels and
        # candidate sets unchanged.
        for pid in sorted(same_here):
            i0 = next(i for i, o in enumerate(clean_lines) if o["id"] == same_here[pid][0])
            i1 = next(i for i, o in enumerate(clean_lines) if o["id"] == same_here[pid][1])
            swapped = list(lines_dicts)
            swapped[i0], swapped[i1] = swapped[i1], swapped[i0]
            sw_rows, sw_ver, _ = build_position_map_rows(
                store, shard_id, swapped, docs, tok_fn
            )
            assert sw_ver == "passed"
            assert len(sw_rows) == len(pos_rows)
            for a, b in zip(sw_rows, pos_rows):
                assert a["label"] == b["label"]
                ca = candset(a.get("candidate_keys"))
                cb = candset(b.get("candidate_keys"))
                assert ca == cb
                if a["label"] == "recovered":
                    assert a["occurrence_key"] == b["occurrence_key"]
            stats["swapped_same_shard_pairs_checked"] += 1
        if ci % 5 == 0:
            print(f"verified {ci+1}/20 shards ({stats['documents']} docs) "
                  f"t={time.time()-t0:.1f}s", flush=True)

    # Verification-failure shard is labelled unknown (both derivation modes).
    small_clean = WORK / "verify_fail_chunk.jsonl"
    small_clean.write_text(
        json.dumps({"id": "vf1", "text": "first verification line"}) + "\n" +
        json.dumps({"id": "vf2", "text": "second verification line"}) + "\n",
        encoding="utf-8",
    )
    vf_cid = store.write_source_revision(
        str(small_clean), member_name="verify_fail@v1", source_name="CHUNK"
    )
    vf_bin = WORK / "verify_fail.bin"
    vf_idx = WORK / "verify_fail.idx"
    write_megatron_indexed(
        vf_bin, vf_idx,
        [tok_fn("first verification line"), tok_fn("different document tokens")],
    )
    vf_occs = store.get_occurrences(vf_cid)
    vf_sid = store.write_shard_artifact(
        path=str(vf_bin), idx_path=str(vf_idx), input_ids=[vf_cid],
        occurrences=[{"ordinal": i, "fingerprint": o["fingerprint"]}
                     for i, o in enumerate(vf_occs)],
        param_digest="vf",
    )
    vf_docs = read_megatron_indexed(vf_bin, vf_idx)
    vf_lines = [
        {"occurrence_key": k, "locator": l, "fingerprint": fp, "text": t}
        for k, l, fp, t in _input_lines_with_occurrences(store, vf_cid)
    ]
    vf_rows, vf_ver, vf_label = build_position_map_rows(
        store, vf_sid, vf_lines, vf_docs, tok_fn
    )
    assert vf_ver == "failed" and vf_label == "unknown"
    assert all(r["label"] == "unknown" for r in vf_rows)
    vf_tm_rows, vf_tm_ver, vf_tm_label = build_token_matching_rows(
        vf_lines, vf_docs, tok_fn
    )
    assert vf_tm_ver == "failed" and vf_tm_label == "unknown"
    assert all(r["label"] == "unknown" for r in vf_tm_rows)
    stats["verification_failed_shard_labeled_unknown"] = True

    store.close()
    stats["elapsed_seconds"] = round(time.time() - t0, 1)
    stats["all_passed"] = True
    result = {
        **stats,
        "pair_classification": {
            "same_shard": len(same_pairs), "split": len(split_pairs),
            "missing": len(missing_pairs),
        },
        "sanitizer_log_entries": drop_log,
    }
    (WORK / "check_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
