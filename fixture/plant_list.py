#!/usr/bin/env python3
"""Standalone plant-list generator and expected-answer counter (5.1, W5).

This script is written before the Waterwhite tool exists and shares no code with
it. It creates self-authored generated sets (10k / 100k records) that repeat the
fixture's structure (X in A and B, P, T, S, U from Z, R1 and R2), writes a
plant list, and counts expected counts and kept-shard lists from the plant list
and the ids in replica chunk files after chunking.

Usage:
  plant_list.py generate --n 10000 --out DIR [--seed 1234]
  plant_list.py counts --plant-list PLANT.json
  plant_list.py kept-shards --plant-list PLANT.json --chunk-dir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

WORDS = (
    "river stone heron bend moss fog ferry bell mill wheel baker loaf sill "
    "lantern shed rope boot kettle stove frost meadow cedar harbor sail "
    "window garden bridge candle orchard harbor"
).split()


def _text_for(tag: str, idx: int) -> str:
    rng = random.Random(int(hashlib.sha256(f"{tag}:{idx}".encode()).hexdigest()[:16], 16))
    n = 8 + (idx % 9)
    words = [WORDS[rng.randrange(len(WORDS))] for _ in range(n)]
    return f"{tag} record {idx}: " + " ".join(words) + "."


X_TEXT = "The river lowered its voice between the stones while the heron waited at the bend."
A_S_TEXT = "Moss kept the north bank cool and the morning fog held the ferry bell."
C_S_TEXT = "The mill wheel turned slowly and the baker counted loaves on the sill."
P_TEXT = "Between the stones the river softened its sound, and the heron stood waiting by the bend."
T_TEXT = "Zwischen den Steinen senkte der Fluss seine Stimme, und der Reiher wartete an der Biegung."
S_TEXT = "Moss cooled the north bank, fog held the ferry bell, and the mill wheel turned while loaves cooled on the sill."
U_TEXT = "A brass lantern hung in the shed beside the coiled rope and the dry boots."
V_TEXT = "The kettle sang on the stove before the first frost arrived."


def generate(n: int, out_dir: Path, seed: int = 1234) -> dict:
    """Generate a set of about n source records and write its plant list."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sources_dir = out_dir / "sources"
    sources_dir.mkdir(exist_ok=True)

    # Structured records: A has X and A_S, B has X, C has C_S, Z has U and V.
    # Fixed identical pairs across sources: one placed in A and Z, some fixed
    # pair count; the replica's layout decides same-shard vs split (Check 3).
    n_pairs = max(1, n // 500)
    # Distribute the remaining source records so the total is near n.
    remaining = max(0, n - (2 + 1 + 1 + 2))
    per = [remaining // 4, remaining // 4, remaining // 4, remaining - 3 * (remaining // 4)]
    # A gets pairs, Z gets pair copies; pairs count included in their budgets.
    records = {"A": [], "B": [], "C": [], "Z": []}
    plant = []

    def add(src, rid, text, role, derived_from=None, pair_id=None):
        row = {"id": rid, "text": text}
        records[src].append(row)
        plant.append({
            "id": rid, "source": src, "role": role,
            "derived_from": derived_from, "pair_id": pair_id,
        })

    add("A", "a-x", X_TEXT, "fixture_X_A")
    add("A", "a-s", A_S_TEXT, "fixture_summary_A")
    add("B", "b-x", X_TEXT, "fixture_X_B")
    add("C", "c-s", C_S_TEXT, "fixture_summary_C")
    add("Z", "z-u", U_TEXT, "fixture_unrelated_U")
    add("Z", "z-v", V_TEXT, "fixture_unrelated_V")

    # Derived records P, T, S (fixed outputs from A).
    plant.append({"id": "p", "source": "gen", "role": "derived",
                  "derived_from": "a-x", "derivation": "paraphrase", "pair_id": None})
    plant.append({"id": "t", "source": "gen", "role": "derived",
                  "derived_from": "p", "derivation": "translate", "pair_id": None})
    plant.append({"id": "s", "source": "gen", "role": "derived",
                  "derived_from": ["a-s", "c-s"], "derivation": "summary", "pair_id": None})

    # Identical pairs across A and Z (same text, different origins).
    for i in range(n_pairs):
        text = _text_for(f"pair-{i}", i)
        add("A", f"a-pair-{i}", text, "pair_copy", pair_id=f"pair-{i}")
        add("Z", f"z-pair-{i}", text, "pair_copy", pair_id=f"pair-{i}")

    for src in ("A", "B", "C", "Z"):
        used = len(records[src])
        target = per[{"A": 0, "B": 1, "C": 2, "Z": 3}[src]]
        extra = max(0, target - used)
        for i in range(extra):
            rid = f"{src.lower()}-r{i:06d}"
            add(src, rid, _text_for(src, i), "ordinary")

    for src in ("A", "B", "C", "Z"):
        with open(sources_dir / f"{src}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for row in records[src]:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Release R1 holds selected X, P, T, S, U; R2 holds B's X, U, V.
    with open(out_dir / "R1.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for rid, text in (("x", X_TEXT), ("p", P_TEXT), ("t", T_TEXT),
                          ("s", S_TEXT), ("u", U_TEXT)):
            f.write(json.dumps({"id": rid, "text": text}, ensure_ascii=False,
                               separators=(",", ":")) + "\n")
    with open(out_dir / "R2.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for rid, text in (("x", X_TEXT), ("u", U_TEXT), ("v", V_TEXT)):
            f.write(json.dumps({"id": rid, "text": text}, ensure_ascii=False,
                               separators=(",", ":")) + "\n")

    plant_doc = {
        "seed": seed,
        "target_n": n,
        "n_pairs": n_pairs,
        "sources": {s: len(records[s]) for s in records},
        "total_source_records": sum(len(records[s]) for s in records),
        "records": plant,
        "A_owned_ids": [r["id"] for r in plant
                        if r["source"] == "A" or r["derived_from"] is not None],
        "derived_ids": [r["id"] for r in plant if r["derived_from"] is not None],
        "pair_ids": [r["id"] for r in plant if r["pair_id"] is not None],
    }
    with open(out_dir / "plant_list.json", "w", encoding="utf-8") as f:
        json.dump(plant_doc, f, ensure_ascii=False, indent=2, sort_keys=True)
    return plant_doc


def counts(plant_doc: dict) -> dict:
    """Count expected withdrawal-A outcomes from the plant list alone."""
    recs = plant_doc["records"]
    by_id = {r["id"]: r for r in recs}
    affected = set()
    for r in recs:
        if r["source"] == "A":
            affected.add(r["id"])
        df = r.get("derived_from")
        if df is not None:
            if isinstance(df, list):
                if any(d in affected or by_id.get(d, {}).get("source") == "A" for d in df):
                    affected.add(r["id"])
            elif df in affected or by_id.get(df, {}).get("source") == "A":
                affected.add(r["id"])
    # Fixture release rows (5.1, Check 7/9): R1 holds X from A's copy
    # (re-source), P/T/S derived from A (retire), U unrelated (keep); B's copy
    # of X is promoted; R2 holds X from B, U and V (keep three).
    roles = {r["role"] for r in recs}
    derived_count = len([r for r in recs if r.get("derived_from") is not None])
    actions = {
        "re-source": 1,   # R1 x -> B's copy
        "promote": 1,     # B's copy of X
        "retire": derived_count,  # P, T, S (3)
        "keep": 4,        # R1 u + R2 x,u,v
    }
    return {
        "source_records": plant_doc["total_source_records"],
        "A_affected_source_records": len([i for i in affected if by_id.get(i, {}).get("source") == "A"]),
        "A_derived_records": len([i for i in affected if by_id.get(i, {}).get("derived_from") is not None]),
        "fixture_release_action_counts": actions,
        "pair_count": len(plant_doc["pair_ids"]),
        "expected_answers": {
            "withdraw_A_R1_actions": {
                "x": "re-source", "p": "retire", "t": "retire",
                "s": "retire", "u": "keep",
            },
            "withdraw_A_R2_actions": {"x": "keep", "u": "keep", "v": "keep"},
            "promote": "b-x",
            "round_robin_20_all_chunks_rewrite": True,
        },
    }


def expected_for_generated(plant_doc: dict, chunk_dir: Path | None = None) -> dict:
    """Expected answers for the generated set from the plant list (and, for
    kept shards, from the ids the replica's chunk files carry after chunking)."""
    base = counts(plant_doc)
    if chunk_dir is not None:
        chunks = _chunk_ids(chunk_dir)
        base["chunk_count"] = len(chunks)
        base["kept_shards"] = derive_kept_shards(plant_doc, chunk_dir)
        base["all_chunks_touched_by_A_derived"] = (
            len(derive_kept_shards(plant_doc, chunk_dir)) == 0
        )
    return base


def _chunk_ids(chunk_dir: Path) -> dict:
    chunks = {}
    for p in sorted(chunk_dir.glob("*.jsonl")):
        ids = []
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                ids.append(row.get("id"))
        chunks[p.name] = ids
    return chunks


def derive_kept_shards(plant_doc: dict, chunk_dir: Path) -> list:
    """A shard is keep when no chunk line carries an A-owned/derived id and the
    shard receives no record promoted or re-sourced by the report (plant list
    names those records)."""
    recs = {r["id"]: r for r in plant_doc["records"]}
    touched = set(plant_doc["A_owned_ids"]) | set(plant_doc["derived_ids"])
    # X from B is promoted/re-sourced into R1; any shard receiving b-x is touched.
    touched.add("b-x")
    kept = []
    for name, ids in _chunk_ids(chunk_dir).items():
        if not any(i in touched for i in ids):
            kept.append(name)
    return kept


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--seed", type=int, default=1234)
    c = sub.add_parser("counts")
    c.add_argument("--plant-list", required=True)
    k = sub.add_parser("kept-shards")
    k.add_argument("--plant-list", required=True)
    k.add_argument("--chunk-dir", required=True)
    e = sub.add_parser("answers")
    e.add_argument("--plant-list", required=True)
    e.add_argument("--chunk-dir", default=None)
    a = ap.parse_args()
    if a.cmd == "generate":
        doc = generate(a.n, Path(a.out), a.seed)
        print(json.dumps({"total": doc["total_source_records"], "n_pairs": doc["n_pairs"]}))
    elif a.cmd == "counts":
        print(json.dumps(counts(json.loads(Path(a.plant_list).read_text())), indent=2, sort_keys=True))
    elif a.cmd == "kept-shards":
        print(json.dumps(derive_kept_shards(json.loads(Path(a.plant_list).read_text()), Path(a.chunk_dir)), indent=2))
    elif a.cmd == "answers":
        doc = json.loads(Path(a.plant_list).read_text())
        cd = Path(a.chunk_dir) if a.chunk_dir else None
        print(json.dumps(expected_for_generated(doc, cd), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
