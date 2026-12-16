#!/usr/bin/env python3
"""Check 1 second part: run E rebuilt in the round-robin layout (3 chunks).

Run with the .venv Python + PYTHONPATH=src:tools:tools/megatron_shim:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/check_run_e_round_robin.py

Same records (the 9 record occurrences dealt round-robin in order: chunk1
[X, X, T], chunk2 [U, U, U], chunk3 [V, V, V]), settings and seed 27 as the
source-partitioned run; Megatron core_v0.20.0 oracle logs every step and the
join must equal it with every step fully traced (no half-read operator note).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "megatron_shim"))

from megatron_oracle import build_fixture_tokenizer, run_oracle  # noqa: E402
from waterwhite.join import register_segment_traces  # noqa: E402
from waterwhite.recovery import recover_copy_records  # noqa: E402
from waterwhite.replica import FIXTURE_TEXTS, FixtureReplica  # noqa: E402
from waterwhite.store import Store, canonical_json, sha256_text  # noqa: E402
from waterwhite.tokenization import capture_tokenization_map  # noqa: E402

WORK = ROOT / ".work" / "testing" / "run_e" / "round_robin"
OUT = WORK / "fixture_store"


def convert_roles(roles, aid_by_label):
    out = {}
    for role, val in roles.items():
        parts = role.split("/")
        if parts[0] == "datasets" and len(parts) >= 3:
            role = "/".join(["datasets", aid_by_label[parts[1]]] + parts[2:])
        out[role] = val
    return out


def row_key(r):
    return (int(r["sample_index"]), r["shard_id"], int(r["ordinal"]),
            int(r["token_start"]), int(r["token_end"]))


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / "chunks").mkdir()
    (OUT / "shards").mkdir()
    (OUT / "mixtures").mkdir()
    tok = build_fixture_tokenizer()

    def tok_fn(text):
        return list(tok.tokenize(text)) + [int(tok.eod)]

    X, U, V, T = (FIXTURE_TEXTS[k] for k in ("X", "U", "V", "T"))
    store = Store(OUT / "round_robin_store.sqlite")
    rep = FixtureReplica(store, OUT / "fixture", ROOT / "fixture" / "sources")
    rep.ingest_sources()
    rep.build_generations()
    B, Z, gen_t = rep.ids["B"], rep.ids["Z"], rep.ids["gen:T"]

    chunk_rows = {
        "chunk1": [{"id": "x1", "text": X}, {"id": "x2", "text": X}, {"id": "t", "text": T}],
        "chunk2": [{"id": "u1", "text": U}, {"id": "u2", "text": U}, {"id": "u3", "text": U}],
        "chunk3": [{"id": "v1", "text": V}, {"id": "v2", "text": V}, {"id": "v3", "text": V}],
    }
    # T comes from gen:T so its provenance is T; X/U/V recover to B/Z sources.
    parent_rows = {
        "chunk1": [{"id": "x1", "text": X}, {"id": "x2", "text": X}, {"id": "t", "text": T}],
        "chunk2": [{"id": "u1", "text": U}, {"id": "u2", "text": U}, {"id": "u3", "text": U}],
        "chunk3": [{"id": "v1", "text": V}, {"id": "v2", "text": V}, {"id": "v3", "text": V}],
    }
    aid_by_label = {}
    idx_by_label = {}
    for label in ("chunk1", "chunk2", "chunk3"):
        chunk_path = OUT / "chunks" / f"{label}.jsonl"
        parents = [B, Z, gen_t] if label == "chunk1" else [Z]
        if label == "chunk2":
            parents = [Z]
        if label == "chunk3":
            parents = [Z]
        cid = recover_copy_records(
            store, input_artifact_ids=parents, output_path=chunk_path,
            records=chunk_rows[label], step_name=f"rr_{label}",
            param_digest=sha256_text(canonical_json({"rr_chunk": label})),
        )
        # Tokenize through Megatron's unchanged preprocess script.
        prefix_base = OUT / "shards" / label
        cmd = [
            sys.executable, str(ROOT / "tools" / "run_megatron_preprocess.py"),
            "--input", str(chunk_path), "--output-prefix", str(prefix_base),
            "--tokenizer-type", "TikTokenizer",
            "--tokenizer-model", str(ROOT / "fixture" / "tokenizer" / "vocab.json"),
            "--vocab-size", "1256", "--tiktoken-pattern", "v2",
            "--json-keys", "text", "--append-eod", "--workers", "1",
            "--log-interval", "1000",
        ]
        env = {**__import__("os").environ,
               "PYTHONPATH": str(ROOT / "tools" / "megatron_shim"),
               "CUDA_VISIBLE_DEVICES": ""}
        r = subprocess.run(cmd, cwd=str(ROOT), env=env,
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"preprocess failed for {label}: {r.stderr[-1000:]}")
        binp = Path(str(prefix_base) + "_text_document.bin")
        idxp = Path(str(prefix_base) + "_text_document.idx")
        occs = store.get_occurrences(cid)
        shard_id = store.write_shard_artifact(
            path=str(binp), idx_path=str(idxp), input_ids=[cid],
            occurrences=[{"ordinal": i, "fingerprint": o["fingerprint"]}
                         for i, o in enumerate(occs)],
            param_digest=sha256_text(canonical_json({"rr_shard": label})),
            metadata={"tokenizer_version": "megatron-core_v0.20.0"},
        )
        store.register_alias(f"rr_{label}", shard_id)
        aid_by_label[label] = shard_id
        idx_by_label[label] = str(idxp.resolve())
        capture_tokenization_map(
            store, shard_id=shard_id, chunk_artifact_id=cid,
            tokenizer_fn=tok_fn, derivation_mode="position",
            tokenizer_version="megatron-core_v0.20.0",
        )

    # Oracle settings: same sequence/batch/seed/weights/sizes as run E.
    def settings(labels, weights, size, seed, step_start, step_end):
        return {
            "sequence_length": 32, "add_extra_token_to_sequence": 1,
            "random_seed": seed,
            "shards": [
                {"shard_id": l, "label": l,
                 "prefix": str(OUT / "shards" / f"{l}_text_document"),
                 "num_samples": size}
                for l in labels
            ],
            "blend": {"weights": weights, "size": size},
            "batch_size": 4, "step_start": step_start, "step_end": step_end,
            "sample_offset": 0,
        }

    seg1_oracle = settings(["chunk1", "chunk2"], [0.5, 0.5], 24, 27, 1, 6)
    seg2_oracle = settings(["chunk1", "chunk2", "chunk3"], [0.4, 0.3, 0.3], 24, 27, 7, 12)
    cache_root = OUT / "oracle_cache"
    log1 = run_oracle(seg1_oracle, cache_root / "seg1", tok)
    log2 = run_oracle(seg2_oracle, cache_root / "seg2", tok)
    (OUT / "oracle_seg1.json").write_text(json.dumps(log1, indent=2))
    (OUT / "oracle_seg2.json").write_text(json.dumps(log2, indent=2))

    # Build mixtures and segments in the store, register traces via join.
    mixes = {
        "mix1": (["chunk1", "chunk2"], [0.5, 0.5], 24, 24),
        "mix2": (["chunk1", "chunk2", "chunk3"], [0.4, 0.3, 0.3], 24, 24),
    }
    mix_ids = {}
    for mid, (labels, weights, size, ns) in mixes.items():
        mdir = OUT / "mixtures" / mid
        mdir.mkdir(exist_ok=True)
        snap = OUT / "mixtures" / f"{mid}.json"
        mix_ids[mid] = store.write_mixture(
            mixture_id=mid, directory=str(mdir),
            shard_ids=[aid_by_label[l] for l in labels],
            settings={"sequence_length": 32, "blend": {"weights": weights, "size": size},
                      "shards": [{"label": l, "num_samples": ns} for l in labels]},
            snapshot_path=str(snap),
        )

    def store_settings(oracle_settings):
        s = json.loads(json.dumps(oracle_settings))
        for sh in s["shards"]:
            label = sh["shard_id"]
            sh["label"] = label
            sh["shard_id"] = aid_by_label[label]
            sh["idx_path"] = idx_by_label[label]
        return s

    jobs = [
        ("seg1", "mix1", "seg1", seg1_oracle, 1, 6),
        ("seg2", "mix2", "seg2", seg2_oracle, 7, 12),
    ]
    for seg_id, mid, job, oracle_settings, start, end in jobs:
        log = log1 if job == "seg1" else log2
        roles = convert_roles(log["cache_roles"], aid_by_label)
        digests = convert_roles(log["cache_digests"], aid_by_label)
        store.write_run_segment(
            segment_id=seg_id, run_id="runRR", mixture_id=mid,
            megatron_version="core_v0.20.0", seed=27,
            settings=store_settings(oracle_settings),
            cache_dir=str((cache_root / job).resolve()),
            cache_files=roles, cache_digests=digests,
            batch_size=4, step_start=start, step_end=end, sample_offset=0,
            metadata={"layout": "round_robin"},
        )
        res = register_segment_traces(store, seg_id)
        assert res.get("traces_written") == end - start + 1 and not res.get("missing"), res

    # Compare traces to oracle logs; all steps whole.
    steps_checked = 0
    rows_checked = 0
    for job, log in (("seg1", log1), ("seg2", log2)):
        for st in log["steps"]:
            tr = store.get_trace("runRR", st["step"])
            assert tr is not None
            assert tr["coverage_mark"] == "whole", (job, st["step"], tr["coverage_mark"])
            assert not tr.get("uncovered_range")
            want = []
            for smp in st["samples"]:
                for r in smp["rows"]:
                    want.append({
                        "sample_index": int(smp["sample_index"]),
                        "shard_id": aid_by_label[r["shard_id"]],
                        "ordinal": int(r["ordinal"]),
                        "token_start": int(r["token_start"]),
                        "token_end": int(r["token_end"]),
                    })
            got = sorted(tr["rows"], key=row_key)
            want_sorted = sorted(want, key=row_key)
            assert [row_key(r) for r in got] == [row_key(r) for r in want_sorted], (
                job, st["step"], len(got), len(want_sorted))
            steps_checked += 1
            rows_checked += len(want_sorted)
    result = {
        "layout": "round_robin", "chunks": 3, "seed": 27,
        "segments": [{"segment": "seg1", "run": "runRR", "steps": 6},
                     {"segment": "seg2", "run": "runRR", "steps": 6}],
        "steps_checked": steps_checked, "rows_equal_oracle": rows_checked,
        "all_steps_fully_traced": True, "all_passed": True,
    }
    (OUT / "check_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    store.close()


if __name__ == "__main__":
    main()
