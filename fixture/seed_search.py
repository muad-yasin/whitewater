#!/usr/bin/env python3
"""Seed search against Megatron's oracle log (5.1; testing phase).

Runs the Megatron core_v0.20.0 dataset/sampler oracle on the replica's
tokenized run-E shards and searches seeds for the positions required by
fixture_spec.md.  The script uses only the oracle (Megatron's own tokenizer,
GPTDataset, BlendedDataset and sampler via tools/megatron_oracle.py) and the
replica's shard inputs; it never imports or reads Waterwhite tool code.

It settles RUN_E_SEED, D_SEED, Y_SEED and STEP8_CUT_POSITION and writes the
oracle logs/cache directories used by the fixture builder, plus a JSON record
of the chosen seeds and the oracle log lines proving positions (a)-(h).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from megatron_oracle import build_fixture_tokenizer, run_oracle  # noqa: E402

SEQ_LEN = 32
ADD_EXTRA = 1
BATCH = 4
WEIGHTS_2 = [0.5, 0.5]
WEIGHTS_3 = [0.4, 0.3, 0.3]


def _shard_defs(shards_dir: Path):
    return [
        {"id": f"shard{s}", "label": f"shard{s}", "prefix": str(shards_dir / f"shard{s}_text_document")}
        for s in (1, 2, 3)
    ]


def _settings(shard_defs, ids, weights, size, num_samples, seed, step_start, step_end):
    shards = []
    for sid in ids:
        d = next(x for x in shard_defs if x["id"] == sid)
        shards.append({
            "shard_id": sid,
            "label": d["label"],
            "prefix": d["prefix"],
            "num_samples": num_samples,
        })
    return {
        "sequence_length": SEQ_LEN,
        "add_extra_token_to_sequence": ADD_EXTRA,
        "random_seed": seed,
        "shards": shards,
        "blend": {"weights": weights, "size": size},
        "batch_size": BATCH,
        "step_start": step_start,
        "step_end": step_end,
        "sample_offset": 0,
    }


def _rows(log, only_steps=None):
    out = []
    for st in log["steps"]:
        if only_steps is not None and st["step"] not in only_steps:
            continue
        for smp in st["samples"]:
            for r in smp["rows"]:
                out.append({
                    "step": st["step"],
                    "sample_index": smp["sample_index"],
                    "dataset_id": smp["dataset_id"],
                    "dataset_sample_id": smp["dataset_sample_id"],
                    "shard_id": r["shard_id"],
                    "ordinal": r["ordinal"],
                    "token_start": r["token_start"],
                    "token_end": r["token_end"],
                })
    return out


def _sample_rows(step_obj, sample_index):
    for smp in step_obj["samples"]:
        if smp["sample_index"] == sample_index:
            return [
                {k: r[k] for k in ("shard_id", "ordinal", "token_start", "token_end")}
                for r in smp["rows"]
            ]
    return []


def check_run_e(seed, shard_defs, tokenizer, temp_root: Path):
    seg1_settings = _settings(shard_defs, ["shard1", "shard2"], WEIGHTS_2, 24, 24, seed, 1, 6)
    seg2_settings = _settings(
        shard_defs, ["shard1", "shard2", "shard3"], WEIGHTS_3, 24, 24, seed, 7, 12
    )
    log1 = run_oracle(seg1_settings, temp_root / "seg1", tokenizer)
    log2 = run_oracle(seg2_settings, temp_root / "seg2", tokenizer)
    rows1 = _rows(log1)
    rows2 = _rows(log2)
    all_rows = rows1 + rows2
    docs = {**log1["shard_documents"], **log2["shard_documents"]}
    proofs = {}

    # (a) step 7 has T (shard3 ordinal 0) as the second document of a packed sample
    step7 = next(st for st in log2["steps"] if st["step"] == 7)
    hit_a = None
    for smp in step7["samples"]:
        rs = _sample_rows(step7, smp["sample_index"])
        if len(rs) >= 2 and rs[1]["shard_id"] == "shard3" and rs[1]["ordinal"] == 0:
            hit_a = {"step": 7, "sample_index": smp["sample_index"], "rows": rs}
            break
    if hit_a is None:
        return None, {"a": None}
    earlier_t = [
        r for r in rows1
        if r["shard_id"] == "shard3" and r["ordinal"] == 0
    ]
    if earlier_t:
        return None, {"a": None}
    proofs["a"] = hit_a

    # (b) one shard is drawn more than once (more than one epoch)
    consumed_by_shard = {}
    for r in all_rows:
        consumed_by_shard[r["shard_id"]] = consumed_by_shard.get(r["shard_id"], 0) + (
            r["token_end"] - r["token_start"]
        )
    epoch_shards = {}
    for sid, consumed in consumed_by_shard.items():
        total_tokens = sum(d["length"] for d in docs[sid])
        if consumed > total_tokens:
            epoch_shards[sid] = {
                "consumed_tokens": consumed,
                "shard_tokens": total_tokens,
                "epochs_lower_bound": consumed / total_tokens,
            }
    if not epoch_shards:
        return None, {"b": None}
    proofs["b"] = epoch_shards

    # (c) same ordinal appears in two shards among rows consumed in run E
    by_ordinal = {}
    for r in all_rows:
        by_ordinal.setdefault(r["ordinal"], {})
        by_ordinal[r["ordinal"]].setdefault(r["shard_id"], []).append(r)
    hit_c = None
    for ordinal, per_shard in sorted(by_ordinal.items()):
        if len(per_shard) >= 2:
            shards = sorted(per_shard)
            example = {s: per_shard[s][0] for s in shards[:2]}
            hit_c = {"ordinal": ordinal, "shards": shards, "example_rows": example}
            break
    if hit_c is None:
        return None, {"c": None}
    proofs["c"] = hit_c

    # (d) one document is split across two packed samples
    by_doc = {}
    for r in all_rows:
        by_doc.setdefault((r["shard_id"], r["ordinal"]), []).append(r)
    hit_d = None
    for (sid, ordinal), rs in sorted(by_doc.items()):
        doc_len = next(d["length"] for d in docs[sid] if d["ordinal"] == ordinal)
        partial = [
            r for r in rs
            if (r["token_start"] > 0 or r["token_end"] < doc_len)
        ]
        if partial:
            distinct = []
            seen = set()
            for r in partial:
                key = (r["step"], r["sample_index"])
                if key not in seen:
                    seen.add(key)
                    distinct.append(r)
            if len(distinct) >= 2:
                hit_d = {
                    "shard_id": sid,
                    "ordinal": ordinal,
                    "document_length": doc_len,
                    "samples": distinct[:2],
                }
                break
    if hit_d is None:
        return None, {"d": None}
    proofs["d"] = hit_d

    # (e) step 8 last packed sample and the half cut position
    step8 = next(st for st in log2["steps"] if st["step"] == 8)
    last_smp = step8["samples"][-1]
    last_rows = _sample_rows(step8, last_smp["sample_index"])
    total_tokens = sum(r["token_end"] - r["token_start"] for r in last_rows)
    cut = total_tokens // 2
    if total_tokens <= 0 or cut <= 0:
        return None, {"e": None}
    proofs["e"] = {
        "step": 8,
        "sample_index": last_smp["sample_index"],
        "rows": last_rows,
        "sample_total_tokens": total_tokens,
        "step8_cut_position": cut,
    }

    # (h) segment 1 reads at least one shard1 record
    shard1_rows = [r for r in rows1 if r["shard_id"] == "shard1"]
    if not shard1_rows:
        return None, {"h": None}
    proofs["h"] = {"segment1_shard1_rows": shard1_rows[:3], "count": len(shard1_rows)}

    return {
        "runE_seed": seed,
        "runE_seg1_settings": seg1_settings,
        "runE_seg2_settings": seg2_settings,
        "proofs": proofs,
        "oracle_logs": {},
        "_temp_logs": (log1, log2),
    }, proofs


def check_d(seed, shard_defs, tokenizer, temp_root: Path):
    settings = _settings(shard_defs, ["shard1", "shard2"], WEIGHTS_2, 12, 12, seed, 10, 12)
    log = run_oracle(settings, temp_root / "runD", tokenizer)
    rows = _rows(log)
    if len(log["steps"]) != 3:
        return None
    if not any(r["shard_id"] == "shard1" for r in rows):
        return None
    if not any(r["shard_id"] == "shard2" for r in rows):
        return None
    return {
        "D_seed": seed,
        "runD_settings": settings,
        "proof": {
            "steps": [st["step"] for st in log["steps"]],
            "sample_count": sum(len(st["samples"]) for st in log["steps"]),
            "shards_read": sorted({r["shard_id"] for r in rows}),
            "first_rows": rows[:4],
        },
        "_temp_log": log,
    }


def check_y(seed, shard_defs, tokenizer, temp_root: Path):
    settings = _settings(
        shard_defs, ["shard1", "shard2", "shard3"], WEIGHTS_3, 24, 24, seed, 7, 12
    )
    log = run_oracle(settings, temp_root / "runY", tokenizer)
    rows = _rows(log)
    if len(log["steps"]) != 6:
        return None
    # (f) never reads T (shard3 ordinal 0)
    if any(r["shard_id"] == "shard3" and r["ordinal"] == 0 for r in rows):
        return None
    shard1_rows = [r for r in rows if r["shard_id"] == "shard1"]
    shard3_nont = [
        r for r in rows if r["shard_id"] == "shard3" and r["ordinal"] != 0
    ]
    # (h) Y reads at least one shard1 record and one non-T shard3 record
    if not shard1_rows or not shard3_nont:
        return None
    return {
        "Y_seed": seed,
        "runY_settings": settings,
        "proof": {
            "steps": [st["step"] for st in log["steps"]],
            "sample_count": sum(len(st["samples"]) for st in log["steps"]),
            "t_read": False,
            "shard1_rows": shard1_rows[:3],
            "shard3_non_t_rows": shard3_nont[:3],
        },
        "_temp_log": log,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=str(ROOT / ".work" / "testing" / "run_e"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--start-seed", type=int, default=1)
    ap.add_argument("--end-seed", type=int, default=2000)
    args = ap.parse_args()
    work = Path(args.work_dir)
    shards_dir = work / "shards"
    shard_defs = _shard_defs(shards_dir)
    tokenizer = build_fixture_tokenizer()
    temp_root = work / "search_tmp"
    if temp_root.exists():
        shutil.rmtree(temp_root)
    temp_root.mkdir(parents=True)
    result = {"shards": shard_defs, "constraints": {
        "sequence_length": SEQ_LEN, "add_extra_token_to_sequence": ADD_EXTRA,
        "batch_size": BATCH, "weights_2": WEIGHTS_2, "weights_3": WEIGHTS_3,
    }}

    run_e = None
    for seed in range(args.start_seed, args.end_seed + 1):
        if seed % 25 == 0:
            print(f"runE searching seed {seed}", flush=True)
        cand, proofs = check_run_e(seed, shard_defs, tokenizer, temp_root)
        if cand is not None:
            run_e = cand
            print(f"runE chosen seed {seed}", flush=True)
            break
    if run_e is None:
        raise SystemExit("no runE seed found in range")
    result.update({k: v for k, v in run_e.items() if not k.startswith("_")})

    d = None
    for seed in range(args.start_seed, args.end_seed + 1):
        d = check_d(seed, shard_defs, tokenizer, temp_root)
        if d is not None:
            print(f"D chosen seed {seed}", flush=True)
            break
    if d is None:
        raise SystemExit("no D seed found")
    result.update({k: v for k, v in d.items() if not k.startswith("_")})

    y = None
    for seed in range(args.start_seed, args.end_seed + 1):
        if seed % 25 == 0:
            print(f"Y searching seed {seed}", flush=True)
        y = check_y(seed, shard_defs, tokenizer, temp_root)
        if y is not None:
            print(f"Y chosen seed {seed}", flush=True)
            break
    if y is None:
        raise SystemExit("no Y seed found")
    result.update({k: v for k, v in y.items() if not k.startswith("_")})

    # Write final oracle logs and kept cache dirs for the chosen seeds.
    cache_root = work / "oracle_cache"
    log_root = work / "oracle_logs"
    if cache_root.exists():
        shutil.rmtree(cache_root)
    if log_root.exists():
        shutil.rmtree(log_root)
    cache_root.mkdir(parents=True)
    log_root.mkdir(parents=True)
    final_jobs = [
        ("runE_seg1", run_e["runE_seg1_settings"]),
        ("runE_seg2", run_e["runE_seg2_settings"]),
        ("runD", d["runD_settings"]),
        ("runY", y["runY_settings"]),
    ]
    final_logs = {}
    for name, settings in final_jobs:
        log = run_oracle(settings, cache_root / name, tokenizer)
        final_logs[name] = log
        (log_root / f"{name}.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    result["oracle_log_dir"] = str(log_root.relative_to(ROOT))
    result["oracle_cache_dir"] = str(cache_root.relative_to(ROOT))
    result["oracle_log_files"] = {name: f"{log_root.name}/{name}.json" for name, _ in final_jobs}
    # Keep proof lines attached to their exact final log names/steps.
    out_path = Path(args.out) if args.out else work / "seeds.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "runE_seed": result["runE_seed"],
        "D_seed": result["D_seed"],
        "Y_seed": result["Y_seed"],
        "step8_cut_position": result["proofs"]["e"]["step8_cut_position"],
        "out": str(out_path),
    }, indent=2))


if __name__ == "__main__":
    main()
