#!/usr/bin/env python3
"""Standalone plant-list generator and expected-answer counter (5.1, W5).

This script shares no code with the Waterwhite tool. It creates self-authored
generated sets (10k / 100k source records, total exactly n), writes a plant list
(with the release rows and pair memberships), and derives expected counts,
answers, kept shards and pair placement from the plant list and the ids the
replica's chunk files carry after chunking (Check 3/Check 9).

Usage:
  plant_list.py generate --n 10000 --out DIR [--seed 1234]
  plant_list.py counts --plant-list PLANT.json
  plant_list.py answers --plant-list PLANT.json [--chunk-dir DIR]
  plant_list.py kept-shards --plant-list PLANT.json --chunk-dir DIR
  plant_list.py pairs --plant-list PLANT.json --chunk-dir DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

WORDS = (
    "river stone heron bend moss fog ferry bell mill wheel baker loaf sill "
    "lantern shed rope boot kettle stove frost meadow cedar harbor sail "
    "window garden bridge candle orchard harbor"
).split()

X_TEXT = "The river lowered its voice between the stones while the heron waited at the bend."
A_S_TEXT = "Moss kept the north bank cool and the morning fog held the ferry bell."
C_S_TEXT = "The mill wheel turned slowly and the baker counted loaves on the sill."
P_TEXT = "Between the stones the river softened its sound, and the heron stood waiting by the bend."
T_TEXT = "Zwischen den Steinen senkte der Fluss seine Stimme, und der Reiher wartete an der Biegung."
S_TEXT = "Moss cooled the north bank, fog held the ferry bell, and the mill wheel turned while loaves cooled on the sill."
U_TEXT = "A brass lantern hung in the shed beside the coiled rope and the dry boots."
V_TEXT = "The kettle sang on the stove before the first frost arrived."


def _text_for(tag: str, idx: int) -> str:
    rng = random.Random(int(hashlib.sha256(f"{tag}:{idx}".encode()).hexdigest()[:16], 16))
    n = 8 + (idx % 9)
    words = [WORDS[rng.randrange(len(WORDS))] for _ in range(n)]
    return f"{tag} record {idx}: " + " ".join(words) + "."


def generate(n: int, out_dir: Path, seed: int = 1234) -> dict:
    """Generate a set of exactly n source records and write its plant list."""
    if n < 8:
        raise ValueError("n must be at least 8")
    out_dir.mkdir(parents=True, exist_ok=True)
    sources_dir = out_dir / "sources"
    sources_dir.mkdir(exist_ok=True)

    n_pairs = max(1, min(n // 500, (n - 6) // 2))
    records = {"A": [], "B": [], "C": [], "Z": []}
    plant = []

    def add(src, rid, text, role, derived_from=None, pair_id=None):
        row = {"id": rid, "text": text}
        records[src].append(row)
        plant.append({
            "id": rid, "source": src, "role": role,
            "derived_from": derived_from, "pair_id": pair_id,
        })

    # Fixture core records.
    add("A", "a-x", X_TEXT, "fixture_X_A")
    add("A", "a-s", A_S_TEXT, "fixture_summary_A")
    add("B", "b-x", X_TEXT, "fixture_X_B")
    add("C", "c-s", C_S_TEXT, "fixture_summary_C")
    add("Z", "z-u", U_TEXT, "fixture_unrelated_U")
    add("Z", "z-v", V_TEXT, "fixture_unrelated_V")

    # Fixed identical pairs across A and Z (same text, different origins).
    for i in range(n_pairs):
        text = _text_for(f"pair-{i}", i)
        add("A", f"a-pair-{i}", text, "pair_copy", pair_id=f"pair-{i}")
        add("Z", f"z-pair-{i}", text, "pair_copy", pair_id=f"pair-{i}")

    # Fill exactly to n source records, distributing the remainder across A/B/C/Z.
    remaining = n - sum(len(records[s]) for s in records)
    assert remaining >= 0, (n, remaining)
    src_cycle = ["A", "B", "C", "Z"]
    ordinary_counters = {"A": 0, "B": 0, "C": 0, "Z": 0}
    for k in range(remaining):
        src = src_cycle[k % 4]
        i = ordinary_counters[src]
        ordinary_counters[src] += 1
        rid = f"{src.lower()}-r{i:06d}"
        add(src, rid, _text_for(src, k), "ordinary")

    total = sum(len(records[s]) for s in records)
    assert total == n, (total, n)

    for src in ("A", "B", "C", "Z"):
        with open(sources_dir / f"{src}.jsonl", "w", encoding="utf-8", newline="\n") as f:
            for row in records[src]:
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    # Derived records P, T, S (fixed outputs from A).
    plant.append({"id": "p", "source": "gen", "role": "derived",
                  "derived_from": "a-x", "derivation": "paraphrase", "pair_id": None})
    plant.append({"id": "t", "source": "gen", "role": "derived",
                  "derived_from": "p", "derivation": "translate", "pair_id": None})
    plant.append({"id": "s", "source": "gen", "role": "derived",
                  "derived_from": ["a-s", "c-s"], "derivation": "summary", "pair_id": None})

    # Releases repeat the fixture structure: R1 holds X from A's copy (with B's
    # copy as its equivalent alternative), P, T, S, U; R2 holds B's X, U, V.
    releases = {
        "R1": [
            {"row": "x", "text": X_TEXT, "origin_id": "a-x",
             "alternatives": ["b-x"], "step": "release_row"},
            {"row": "p", "text": P_TEXT, "origin_id": "p", "step": "derived"},
            {"row": "t", "text": T_TEXT, "origin_id": "t", "step": "derived"},
            {"row": "s", "text": S_TEXT, "origin_id": "s", "step": "derived"},
            {"row": "u", "text": U_TEXT, "origin_id": "z-u", "step": "unrelated"},
        ],
        "R2": [
            {"row": "x", "text": X_TEXT, "origin_id": "b-x", "step": "unrelated"},
            {"row": "u", "text": U_TEXT, "origin_id": "z-u", "step": "unrelated"},
            {"row": "v", "text": V_TEXT, "origin_id": "z-v", "step": "unrelated"},
        ],
    }
    with open(out_dir / "R1.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row in releases["R1"]:
            f.write(json.dumps({"id": row["row"], "text": row["text"]},
                               ensure_ascii=False, separators=(",", ":")) + "\n")
    with open(out_dir / "R2.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for row in releases["R2"]:
            f.write(json.dumps({"id": row["row"], "text": row["text"]},
                               ensure_ascii=False, separators=(",", ":")) + "\n")

    plant_doc = {
        "seed": seed,
        "target_n": n,
        "n_pairs": n_pairs,
        "sources": {s: len(records[s]) for s in records},
        "total_source_records": total,
        "records": plant,
        "releases": releases,
    }
    with open(out_dir / "plant_list.json", "w", encoding="utf-8") as f:
        json.dump(plant_doc, f, ensure_ascii=False, indent=2, sort_keys=True)
    return plant_doc


def _by_id(plant_doc: dict) -> dict:
    return {r["id"]: r for r in plant_doc["records"]}


def _affected_ids(plant_doc: dict) -> set[str]:
    """Ids of source-A records and everything derived from them."""
    by_id = _by_id(plant_doc)
    affected = {r["id"] for r in plant_doc["records"] if r["source"] == "A"}
    changed = True
    while changed:
        changed = False
        for r in plant_doc["records"]:
            if r["id"] in affected:
                continue
            df = r.get("derived_from")
            if df is None:
                continue
            deps = df if isinstance(df, list) else [df]
            if any(d in affected for d in deps):
                affected.add(r["id"])
                changed = True
    return affected


def counts(plant_doc: dict) -> dict:
    """Derive expected action/record counts from plant_list.json alone."""
    recs = plant_doc["records"]
    by_id = _by_id(plant_doc)
    affected = _affected_ids(plant_doc)
    source_a_records = [r for r in recs if r["source"] == "A"]
    derived_records = [r for r in recs if r.get("derived_from") is not None]
    derived_retire = [r["id"] for r in derived_records if r["id"] in affected]
    promote_ids = [r["id"] for r in recs if r["role"] == "fixture_X_B"]
    releases = plant_doc.get("releases", {})
    release_action_counts = {"keep": 0, "re-source": 0, "promote": 0,
                             "retire": 0, "rewrite": 0}
    per_release = {}
    for rel_name, rows in releases.items():
        rel_actions = []
        for row in rows:
            origin = by_id.get(row["origin_id"])
            if rel_name == "R1" and row.get("alternatives"):
                action = "re-source"
            elif row["origin_id"] in affected or (origin and origin["source"] == "A"):
                action = "retire"
            else:
                action = "keep"
            rel_actions.append({"row": row["row"], "action": action,
                                "origin_id": row["origin_id"]})
            release_action_counts[action] += 1
        per_release[rel_name] = rel_actions
    release_action_counts["promote"] = len(promote_ids)
    return {
        "target_n": plant_doc.get("target_n"),
        "source_records": plant_doc["total_source_records"],
        "sources": plant_doc["sources"],
        "source_A_records": len(source_a_records),
        "source_A_records_retired": len(source_a_records),
        "derived_records_retired": len(derived_retire),
        "derived_retire_ids": sorted(derived_retire),
        "affected_record_count": len(affected),
        "all_affected_retire_count": len(source_a_records) + len(derived_retire),
        "release_action_counts": release_action_counts,
        "release_actions": per_release,
        "promote_ids": promote_ids,
        "pair_count": len([r for r in recs if r.get("pair_id")]),
        "expected_answers": {
            "withdraw_A_R1_actions": {
                r["row"]: r["action"] for r in per_release.get("R1", [])
            },
            "withdraw_A_R2_actions": {
                r["row"]: r["action"] for r in per_release.get("R2", [])
            },
            "promote_ids": promote_ids,
            "R1_x_re-source_to": "b-x",
            "P_T_S_retire": sorted(derived_retire),
            "round_robin_20_all_chunks_rewrite": True,
        },
    }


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
    """A shard is "keep" when none of its chunk-file lines carries an id that
    is A's or derived from A, and the shard receives no record the report
    promotes or re-sources (the plant list names each such record)."""
    touched = set(_affected_ids(plant_doc))
    touched.update(r["id"] for r in plant_doc["records"] if r["role"] == "fixture_X_B")
    # re-source targets are the R1 alternatives whose copy is promoted
    for row in plant_doc.get("releases", {}).get("R1", []):
        for alt in row.get("alternatives", []):
            touched.add(alt)
    kept = []
    for name, ids in _chunk_ids(chunk_dir).items():
        if not any(i in touched for i in ids):
            kept.append(name)
    return kept


def classify_pairs(plant_doc: dict, chunk_dir: Path) -> dict:
    """Check 3 requires at least one identical pair placed in one shard and at
    least one split across two shards, classified from chunk-file ids after
    chunking (dedup off so both members reach a shard)."""
    chunks = _chunk_ids(chunk_dir)
    where = {}
    for cname, ids in chunks.items():
        for rid in ids:
            where.setdefault(rid, set()).add(cname)
    pair_members = {}
    for r in plant_doc["records"]:
        if r.get("pair_id"):
            pair_members.setdefault(r["pair_id"], []).append(r["id"])
    same, split, missing = [], [], []
    for pid, members in sorted(pair_members.items()):
        locs = [where.get(m, set()) for m in members]
        if any(not x for x in locs):
            missing.append(pid)
            continue
        all_chunks = set().union(*locs)
        if len(all_chunks) == 1:
            same.append(pid)
        else:
            split.append(pid)
    return {
        "same_shard_pairs": same,
        "split_pairs": split,
        "missing_pairs": missing,
        "same_shard_count": len(same),
        "split_count": len(split),
        "at_least_one_each": bool(same and split and not missing),
    }


def expected_for_generated(plant_doc: dict, chunk_dir: Path | None = None) -> dict:
    base = counts(plant_doc)
    if chunk_dir is not None:
        chunks = _chunk_ids(chunk_dir)
        base["chunk_count"] = len(chunks)
        base["kept_shards"] = derive_kept_shards(plant_doc, chunk_dir)
        base["all_chunks_touched_by_A_derived"] = len(base["kept_shards"]) == 0
        base["pair_classification"] = classify_pairs(plant_doc, chunk_dir)
    return base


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
    p = sub.add_parser("pairs")
    p.add_argument("--plant-list", required=True)
    p.add_argument("--chunk-dir", required=True)
    a = ap.parse_args()
    if a.cmd == "generate":
        doc = generate(a.n, Path(a.out), a.seed)
        print(json.dumps({"total": doc["total_source_records"],
                          "n_pairs": doc["n_pairs"]}))
    elif a.cmd == "counts":
        print(json.dumps(counts(json.loads(Path(a.plant_list).read_text())),
                         indent=2, sort_keys=True))
    elif a.cmd == "kept-shards":
        print(json.dumps(derive_kept_shards(
            json.loads(Path(a.plant_list).read_text()), Path(a.chunk_dir)),
            indent=2))
    elif a.cmd == "answers":
        doc = json.loads(Path(a.plant_list).read_text())
        print(json.dumps(expected_for_generated(
            doc, Path(a.chunk_dir) if a.chunk_dir else None), indent=2, sort_keys=True))
    elif a.cmd == "pairs":
        doc = json.loads(Path(a.plant_list).read_text())
        print(json.dumps(classify_pairs(doc, Path(a.chunk_dir)),
                         indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
