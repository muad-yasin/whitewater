#!/usr/bin/env python3
"""Build the external run-E fixture store from the chosen oracle seeds/caches.

Run with the .venv Python (needs Megatron-core tokenizer) and
PYTHONPATH=src:tools:tools/megatron_shim.  This is test infrastructure; the
shipped tool never imports Megatron.

Inputs:
  .work/testing/run_e/seeds.json          chosen seeds/settings/proofs (oracle)
  .work/testing/run_e/oracle_logs/*.json  Megatron oracle logs + cache roles/digests
  .work/testing/run_e/oracle_cache/*      Megatron cache files
  .work/testing/run_e/shards/shard*_text_document.{bin,idx}
Outputs under .work/testing/run_e/fixture_store/:
  runE_store.sqlite, chunks/**, shards/**, mixtures/**, kept_cache/**
"""
from __future__ import annotations

import json
import shutil
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "megatron_shim"))

from megatron_oracle import build_fixture_tokenizer  # noqa: E402
from waterwhite.join import (digest_arrays, replay_segment_settings,  # noqa: E402
                             register_segment_traces)
from waterwhite.recovery import (recover_copy_records,  # noqa: E402
                                 recover_sanitize_step)
from waterwhite.replica import (FIXTURE_TEXTS, FixtureReplica,  # noqa: E402
                                write_jsonl)
from waterwhite.store import (Store, canonical_json, sha256_text)  # noqa: E402
from waterwhite.tokenization import capture_tokenization_map  # noqa: E402

WORK = ROOT / ".work" / "testing" / "run_e"
OUT = WORK / "fixture_store"


def _convert_roles(roles: dict, aid_by_label: dict) -> dict:
    out = {}
    for role, val in roles.items():
        parts = role.split("/")
        if parts[0] == "datasets" and len(parts) >= 3:
            label = parts[1]
            role = "/".join(["datasets", aid_by_label[label]] + parts[2:])
        out[role] = val
    return out


def _convert_settings(settings: dict, aid_by_label: dict,
                      idx_by_label: dict) -> dict:
    s = deepcopy(settings)
    for sh in s["shards"]:
        label = sh["shard_id"]
        sh["label"] = label
        sh["shard_id"] = aid_by_label[label]
        sh["idx_path"] = idx_by_label[label]
    return s


def build():
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    (OUT / "chunks").mkdir()
    (OUT / "shards").mkdir()
    (OUT / "mixtures").mkdir()
    (OUT / "kept_cache").mkdir()

    seeds = json.loads((WORK / "seeds.json").read_text())
    tok = build_fixture_tokenizer()

    def tok_fn(text: str) -> list[int]:
        return list(tok.tokenize(text)) + [int(tok.eod)]

    store = Store(OUT / "runE_store.sqlite")
    rep = FixtureReplica(store, OUT / "fixture", ROOT / "fixture" / "sources")
    rep.build_fixture()
    A, B, C, Z = rep.ids["A"], rep.ids["B"], rep.ids["C"], rep.ids["Z"]
    gen_t = rep.ids["gen:T"]
    X, U, V, T = (FIXTURE_TEXTS["X"], FIXTURE_TEXTS["U"],
                  FIXTURE_TEXTS["V"], FIXTURE_TEXTS["T"])

    # Chunk artifacts and tokenized shards.
    aid_by_label = {}
    idx_by_label = {}
    chunk_info = {}
    for name in ("shard1", "shard2"):
        records = [{"id": "b-x", "text": X},
                   {"id": "z-u", "text": U},
                   {"id": "z-v", "text": V}]
        chunk_id = recover_copy_records(
            store, input_artifact_ids=[B, Z],
            output_path=OUT / "chunks" / f"{name}.jsonl",
            records=records, step_name=f"chunk_{name}",
            param_digest=sha256_text(canonical_json({"chunk": name, "v": 1})),
        )
        chunk_info[name] = (chunk_id, chunk_id)

    # shard3: raw chunk has one skipped sanitizer line (empty text, line 2).
    raw_rows = [
        {"id": "t", "text": T},
        {"id": "skip-me", "text": ""},
        {"id": "z-u", "text": U},
        {"id": "z-v", "text": V},
    ]
    raw_id = recover_copy_records(
        store, input_artifact_ids=[gen_t, Z],
        output_path=OUT / "chunks" / "shard3_raw.jsonl",
        records=raw_rows, step_name="chunk_shard3_raw",
        param_digest=sha256_text(canonical_json({"chunk": "shard3_raw", "v": 1})),
    )
    sanitized_path = OUT / "chunks" / "shard3.jsonl"
    write_jsonl(sanitized_path, [{"id": "t", "text": T},
                                 {"id": "z-u", "text": U},
                                 {"id": "z-v", "text": V}])
    san_log = OUT / "chunks" / "shard3_sanitizer.log"
    write_jsonl(san_log, [{"line": 2, "reason": "empty", "record_id": "skip-me"}])
    sanitized_id = recover_sanitize_step(
        store, input_artifact_id=raw_id, output_path=sanitized_path,
        sanitizer_log_path=san_log, step_name="sanitize_shard3",
    )
    chunk_info["shard3"] = (raw_id, sanitized_id)

    bin_paths = {}
    for name in ("shard1", "shard2", "shard3"):
        src_bin = WORK / "shards" / f"{name}_text_document.bin"
        src_idx = WORK / "shards" / f"{name}_text_document.idx"
        dst_bin = OUT / "shards" / src_bin.name
        dst_idx = OUT / "shards" / src_idx.name
        shutil.copy2(src_bin, dst_bin)
        shutil.copy2(src_idx, dst_idx)
        bin_paths[name] = (dst_bin, dst_idx)
        _raw_id, input_chunk_id = chunk_info[name]
        chunk_occs = store.get_occurrences(input_chunk_id)
        occurrences = [{"ordinal": i, "fingerprint": o["fingerprint"]}
                       for i, o in enumerate(chunk_occs)]
        shard_id = store.write_shard_artifact(
            path=str(dst_bin), idx_path=str(dst_idx), step_name="tokenization",
            step_version="1",
            param_digest=sha256_text(canonical_json({
                "shard": name, "tokenizer": "Megatron-TikTokenizer-core_v0.20.0",
                "vocab": "fixture/tokenizer/vocab.json", "v": 1,
            })),
            input_ids=[input_chunk_id], occurrences=occurrences,
            metadata={"tokenizer_version": "megatron-core_v0.20.0",
                      "shard_label": name},
        )
        store.register_alias(name, shard_id)
        aid_by_label[name] = shard_id
        idx_by_label[name] = str(dst_idx.resolve())
        map_id = capture_tokenization_map(
            store, shard_id=shard_id, chunk_artifact_id=input_chunk_id,
            tokenizer_fn=tok_fn, derivation_mode="position",
            tokenizer_version="megatron-core_v0.20.0",
        )
        maps = [m for m in store.get_maps(shard_id) if m["map_id"] == map_id]
        if not maps or maps[0]["verification"] != "passed":
            raise SystemExit(f"tokenization map verification failed for {name}")
        print(f"{name}: shard={shard_id} map={map_id} "
              f"label={maps[0]['label']} rows={len(store.get_map_rows(map_id))}")

    # Mixtures.
    mix_specs = {
        "mix1": (["shard1", "shard2"], [0.5, 0.5], 24, 24),
        "mix2": (["shard1", "shard2", "shard3"], [0.4, 0.3, 0.3], 24, 24),
        "mixD": (["shard1", "shard2"], [0.5, 0.5], 12, 12),
        "mixY": (["shard1", "shard2", "shard3"], [0.4, 0.3, 0.3], 24, 24),
    }
    mix_ids = {}
    for mid, (labels, weights, size, num_samples) in mix_specs.items():
        shard_ids = [aid_by_label[l] for l in labels]
        mdir = OUT / "mixtures" / mid
        mdir.mkdir(exist_ok=True)
        snap = OUT / "mixtures" / f"{mid}.json"
        settings = {
            "sequence_length": 32,
            "add_extra_token_to_sequence": 1,
            "shards": [{"label": l, "num_samples": num_samples} for l in labels],
            "blend": {"weights": weights, "size": size},
        }
        aid = store.write_mixture(
            mixture_id=mid, directory=str(mdir), shard_ids=shard_ids,
            settings=settings, snapshot_path=str(snap),
        )
        store.register_alias(mid, aid)
        mix_ids[mid] = aid

    # Run segments, with oracle cache files copied to kept_cache.
    jobs = [
        ("seg1", "runE", "mix1", "runE_seg1", seeds["runE_seg1_settings"],
         seeds["runE_seed"], 1, 6, None, None),
        ("seg2", "runE", "mix2", "runE_seg2", seeds["runE_seg2_settings"],
         seeds["runE_seed"], 7, 12, None, {
             "8": {
                 "last_sample_read_tokens": seeds["proofs"]["e"]["step8_cut_position"],
                 "note": ("operator-supplied step-8 record: only the first half of "
                          "the last packed sample was read (cut position 16, "
                          "fixture_spec.md)"),
             }
         }),
        ("segD", "runD", "mixD", "runD", seeds["runD_settings"],
         seeds["D_seed"], 10, 12, "ck9", None),
        ("segY", "runY", "mixY", "runY", seeds["runY_settings"],
         seeds["Y_seed"], 7, 12, "ck6", None),
    ]
    replay_checks = []
    for seg_id, run_id, mid, job, oracle_settings, seed, step_start, step_end, parent_ck, notes in jobs:
        log = json.loads((WORK / "oracle_logs" / f"{job}.json").read_text())
        roles = _convert_roles(log["cache_roles"], aid_by_label)
        digests = _convert_roles(log["cache_digests"], aid_by_label)
        # Copy kept cache files into fixture_store and point roles at copies.
        kept_dir = OUT / "kept_cache" / job
        kept_dir.mkdir(parents=True)
        new_roles = {}
        for role, path in roles.items():
            p = Path(path)
            dst = kept_dir / role
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, dst)
            new_roles[role] = str(dst.resolve())
        settings = _convert_settings(oracle_settings, aid_by_label, idx_by_label)
        # Check our replay matches the oracle cache digests before writing.
        cond_idx = {s["shard_id"]: s["idx_path"] for s in settings["shards"]}
        replay_arrays = replay_segment_settings(settings, cond_idx)
        replay_digests = digest_arrays(replay_arrays)
        mismatches = [r for r in digests if replay_digests.get(r) != digests[r]]
        if mismatches:
            raise SystemExit(f"replay digest mismatch for {seg_id}: {mismatches}")
        replay_checks.append({"segment": seg_id, "roles": len(digests),
                              "replay_all_match": True})
        store.write_run_segment(
            segment_id=seg_id, run_id=run_id, mixture_id=mid,
            megatron_version="core_v0.20.0", seed=int(seed),
            settings=settings, cache_dir=str(kept_dir.resolve()),
            cache_digests=digests, cache_files=new_roles,
            batch_size=4, step_start=step_start, step_end=step_end,
            sample_offset=0, parent_checkpoint_id=parent_ck,
            metadata={"layout": "source_partitioned",
                      "fixture_spec": "fixture/fixture_spec.md",
                      "mixture_digest_at_training": store.get_mixture(mid)["snapshot_digest"],
                      **({"operator_step_notes": notes} if notes else {})},
        )
        res = register_segment_traces(store, seg_id)
        if res.get("missing") or res.get("traces_written") != (step_end - step_start + 1):
            raise SystemExit(f"trace registration failed for {seg_id}: {res}")

    store.register_checkpoint(checkpoint_id="ck6", run_id="runE",
                              segment_id="seg1", step=6,
                              parent_checkpoint_id=None, mixture_id="mix1")
    store.register_checkpoint(checkpoint_id="ck9", run_id="runE",
                              segment_id="seg2", step=9,
                              parent_checkpoint_id="ck6", mixture_id="mix2")
    store.register_checkpoint(checkpoint_id="D", run_id="runD",
                              segment_id="segD", step=12,
                              parent_checkpoint_id="ck9", mixture_id="mixD")
    store.register_checkpoint(checkpoint_id="Y", run_id="runY",
                              segment_id="segY", step=12,
                              parent_checkpoint_id="ck6", mixture_id="mixY")
    store.mark_version_verified(
        "core_v0.20.0", f9_verified=True, f6_verified=True,
        note="Check 1 oracle diff run E; F6 version pinned core_v0.20.0",
    )
    # Record key ids for tests/logs.
    meta = {
        "store": str((OUT / "runE_store.sqlite").resolve()),
        "aliases": {
            "A@v1": A, "B@v1": B, "C@v1": C, "Z@v1": Z,
            "gen:T": gen_t, "shard1": aid_by_label["shard1"],
            "shard2": aid_by_label["shard2"], "shard3": aid_by_label["shard3"],
            "mix1": mix_ids["mix1"], "mix2": mix_ids["mix2"],
            "mixD": mix_ids["mixD"], "mixY": mix_ids["mixY"],
            "R1": rep.ids["R1"], "R2": rep.ids["R2"],
            "R1_swapped": rep.ids["R1_swapped"],
            "gen:P": rep.ids["gen:P"], "gen:S": rep.ids["gen:S"],
        },
        "replay_checks": replay_checks,
        "seeds": {"runE": seeds["runE_seed"], "D": seeds["D_seed"],
                  "Y": seeds["Y_seed"],
                  "step8_cut_position": seeds["proofs"]["e"]["step8_cut_position"]},
    }
    (OUT / "ids.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({"built": meta["store"], "replay_checks": replay_checks}))
    store.close()


if __name__ == "__main__":
    build()
