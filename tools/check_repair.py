#!/usr/bin/env python3
"""External Check 9: 10k repair in both layouts + run E restart/stale cache.

Run with .venv Python + PYTHONPATH=src:tools:tools/megatron_shim:
  CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/check_repair.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tools" / "megatron_shim"))

from megatron_oracle import build_fixture_tokenizer, run_oracle  # noqa: E402
from waterwhite.answers import AnswerKind  # noqa: E402
from waterwhite.checkpoints import answer_checkpoint  # noqa: E402
from waterwhite.coverage import answer  # noqa: E402
from waterwhite.join import (cache_is_stale, digest_arrays,  # noqa: E402
                             rebuild_stale_cache, replay_segment_settings)
from waterwhite.normalize import fingerprint  # noqa: E402
from waterwhite.rebuild import (apply_report_to_records, build_report,  # noqa: E402
                                restart_points)
from waterwhite.recovery import recover_copy_records  # noqa: E402
from waterwhite.replica import FIXTURE_TEXTS, write_jsonl  # noqa: E402
from waterwhite.requests import ExtensionConfig, make_withdraw_request  # noqa: E402
from waterwhite.store import (Store, canonical_json, sha256_file,  # noqa: E402
                              sha256_text)
from waterwhite.tokenization import (capture_tokenization_map,  # noqa: E402
                                     write_megatron_indexed)
from waterwhite.verification import (compare_multisets,  # noqa: E402
                                     verify_historical_still_contains,
                                     verify_successor_answers)
from waterwhite.wraps import ClosedInputHarness  # noqa: E402

GEN = ROOT / ".work" / "testing" / "generated" / "10k"
WORK = ROOT / ".work" / "testing" / "check9"
RUN_E = ROOT / ".work" / "testing" / "run_e"


def plant_expected(chunk_dir: Path) -> dict:
    r = subprocess.run(
        [sys.executable, str(ROOT / "fixture" / "plant_list.py"), "answers",
         "--plant-list", str(GEN / "plant_list.json"), "--chunk-dir", str(chunk_dir)],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def make_gen_artifact(store, workdir, *, key, job_id, input_records, output_id,
                      output_text, parent_artifact_ids, transform):
    harness = ClosedInputHarness()
    res = harness.run_fixed_output_job(
        job_id=job_id, input_records=input_records, output_text=output_text,
        used_keys=[r["key"] for r in input_records], model="none",
    )
    out = workdir / f"gen_{key}.jsonl"
    write_jsonl(out, [{"id": output_id, "text": output_text}])
    parents = [{"artifact_id": r["artifact_id"], "locator": r["locator"],
                "role": "used"} for r in input_records]
    param_digest = sha256_text(canonical_json({"fixed_output": key, "v": 1}))
    aid = store.write_artifact(
        kind="generated", path=str(out), step_name=transform,
        step_version="1", param_digest=param_digest,
        input_ids=parent_artifact_ids,
        edge_specs=[{
            "child_locator": f"{out.name}:1", "transform_name": transform,
            "transform_version": "1", "param_digest": param_digest,
            "parent_mode": "all", "label": "observed", "generation": True,
            "parents": parents,
            "harness_log": res.log_entries([r["key"] for r in input_records]),
        }],
        metadata={"job_id": job_id, "output_id": output_id},
    )
    store.register_alias(key, aid)
    return aid


def build_layout(layout: str, plant: dict, tok_fn):
    work = WORK / layout
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    store = Store(work / "store.sqlite")
    by_id = {r["id"]: r for r in plant["records"]}
    texts = {}
    src_records = {}
    for src in ("A", "B", "C", "Z"):
        rows = []
        path = GEN / "sources" / f"{src}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            obj = json.loads(line)
            rows.append(obj)
            texts[obj["id"]] = obj["text"]
        src_records[src] = rows
    # Ingest source revisions.
    source_aid = {}
    occ_by_id = {}
    for src in ("A", "B", "C", "Z"):
        path = GEN / "sources" / f"{src}.jsonl"
        aid = store.write_source_revision(
            str(path), member_name=f"{src}@v1", source_name=src)
        store.register_alias(f"{src}@v1", aid)
        source_aid[src] = aid
        for line, obj in enumerate(src_records[src], start=1):
            occ = store.find_occurrence(aid, f"{src}.jsonl:{line}")
            occ_by_id[obj["id"]] = {"src": src, "occ": occ, "line": line}
    A_id, B_id, C_id, Z_id = (source_aid[s] for s in ("A", "B", "C", "Z"))
    a_x = occ_by_id["a-x"]["occ"]
    a_s = occ_by_id["a-s"]["occ"]
    c_s = occ_by_id["c-s"]["occ"]
    b_x = occ_by_id["b-x"]["occ"]
    z_u = occ_by_id["z-u"]["occ"]
    z_v = occ_by_id["z-v"]["occ"]
    # Derived P/T/S generation artifacts.
    p_id = make_gen_artifact(
        store, work, key="gen:P", job_id="job-P",
        input_records=[{"key": a_x["occurrence_key"], "artifact_id": A_id,
                        "locator": "A.jsonl:1"}],
        output_id="p", output_text=FIXTURE_TEXTS["P"],
        parent_artifact_ids=[A_id], transform="paraphrase",
    )
    p_occ = store.get_occurrences(p_id)[0]
    t_id = make_gen_artifact(
        store, work, key="gen:T", job_id="job-T",
        input_records=[{"key": p_occ["occurrence_key"], "artifact_id": p_id,
                        "locator": "gen_gen:P.jsonl:1"}],
        output_id="t", output_text=FIXTURE_TEXTS["T"],
        parent_artifact_ids=[p_id], transform="translate",
    )
    s_id = make_gen_artifact(
        store, work, key="gen:S", job_id="job-S",
        input_records=[
            {"key": a_s["occurrence_key"], "artifact_id": A_id, "locator": "A.jsonl:2"},
            {"key": c_s["occurrence_key"], "artifact_id": C_id, "locator": "C.jsonl:1"},
        ],
        output_id="s", output_text=FIXTURE_TEXTS["S"],
        parent_artifact_ids=[A_id, C_id], transform="summary",
    )
    # Dedup selection A (x from a-x chosen, b-x alternative).
    dedup_out = work / "dedup_A.jsonl"
    write_jsonl(dedup_out, [{"id": "x", "text": FIXTURE_TEXTS["X"]}])
    dedup_param = sha256_text(canonical_json({"keeps": "A", "v": 1}))
    dedup_id = store.write_artifact(
        kind="selection", path=str(dedup_out),
        step_name="exact_dedup_selection", step_version="1",
        param_digest=dedup_param, input_ids=[A_id, B_id],
        edge_specs=[{
            "child_locator": "dedup_A.jsonl:1",
            "transform_name": "exact_dedup_selection", "transform_version": "1",
            "param_digest": dedup_param, "parent_mode": "any", "label": "observed",
            "generation": False,
            "parents": [
                {"artifact_id": A_id, "locator": a_x["locator"], "role": "chosen"},
                {"artifact_id": B_id, "locator": b_x["locator"], "role": "alternative"},
            ],
        }],
        metadata={"keeps": "A", "winner": "a-x", "loser": "b-x"},
    )
    store.register_alias("dedup:A", dedup_id)
    store.write_drop(artifact_id=B_id, occurrence_key=b_x["occurrence_key"],
                     reason="dedup_loser", winner_key=a_x["occurrence_key"],
                     locator=b_x["locator"], metadata={"step": "dedup:A"})
    dedup_occ = store.get_occurrences(dedup_id)[0]
    p_gen_occ = store.get_occurrences(p_id)[0]
    t_gen_occ = store.get_occurrences(t_id)[0]
    s_gen_occ = store.get_occurrences(s_id)[0]

    def build_release(name, rows, sources):
        out = work / f"{name}.jsonl"
        write_jsonl(out, rows)
        pd = sha256_text(canonical_json({"release": name, "v": 1}))
        edges = []
        for idx, row in enumerate(rows, start=1):
            aid, loc = sources[row["id"]]
            edges.append({
                "child_locator": f"{out.name}:{idx}",
                "transform_name": "release_merge", "transform_version": "1",
                "param_digest": pd, "parent_mode": "all", "label": "observed",
                "generation": False,
                "parents": [{"artifact_id": aid, "locator": loc, "role": "used"}],
            })
        aid = store.write_artifact(
            kind="release", path=str(out), step_name="release_build",
            step_version="1", param_digest=pd,
            input_ids=list({a for a, _ in sources.values()}),
            edge_specs=edges, metadata={"release_name": name},
        )
        store.register_alias(name, aid)
        return aid

    r1_id = build_release(
        "R1",
        [{"id": "x", "text": FIXTURE_TEXTS["X"]},
         {"id": "p", "text": FIXTURE_TEXTS["P"]},
         {"id": "t", "text": FIXTURE_TEXTS["T"]},
         {"id": "s", "text": FIXTURE_TEXTS["S"]},
         {"id": "u", "text": FIXTURE_TEXTS["U"]}],
        {"x": (dedup_id, dedup_occ["locator"]),
         "p": (p_id, p_gen_occ["locator"]),
         "t": (t_id, t_gen_occ["locator"]),
         "s": (s_id, s_gen_occ["locator"]),
         "u": (Z_id, z_u["locator"])},
    )
    r2_id = build_release(
        "R2",
        [{"id": "x", "text": FIXTURE_TEXTS["X"]},
         {"id": "u", "text": FIXTURE_TEXTS["U"]},
         {"id": "v", "text": FIXTURE_TEXTS["V"]}],
        {"x": (B_id, b_x["locator"]),
         "u": (Z_id, z_u["locator"]),
         "v": (Z_id, z_v["locator"])},
    )

    # Chunking: partitioned = one chunk per source file; round-robin = each
    # file split over 20 chunks with per-source start offsets (seeded/
    # deterministic), then merged per chunk.
    offsets = {"A": 0, "B": 3, "C": 6, "Z": 9}
    chunk_dir = work / "chunks"
    chunk_dir.mkdir()
    chunks = {}  # stem -> list of records with id/text/src
    def add_line(stem, obj, src):
        chunks.setdefault(stem, []).append(
            {"id": obj["id"], "text": obj["text"], "src": src})
    if layout == "partitioned":
        for src in ("A", "B", "C", "Z"):
            stem = f"shard_{src}"
            for obj in src_records[src]:
                add_line(stem, obj, src)
    else:
        for src in ("A", "B", "C", "Z"):
            off = offsets[src]
            for i, obj in enumerate(src_records[src]):
                c = (i + off) % 20
                add_line(f"chunk_{c:02d}", obj, src)
    # Write chunk files and artifacts (copy steps observed by record id).
    chunk_aids = {}
    for stem in sorted(chunks):
        recs = chunks[stem]
        path = chunk_dir / f"{stem}.jsonl"
        write_jsonl(path, [{"id": r["id"], "text": r["text"]} for r in recs])
        edges = []
        pd = sha256_text(canonical_json({"chunk": stem, "layout": layout}))
        input_ids = []
        for line_no, rec in enumerate(recs, start=1):
            info = occ_by_id[rec["id"]]
            aid = source_aid[info["src"]]
            if aid not in input_ids:
                input_ids.append(aid)
            edges.append({
                "child_locator": f"{path.name}:{line_no}",
                "transform_name": "observed_copy", "transform_version": "1",
                "param_digest": pd, "parent_mode": "all", "label": "observed",
                "generation": False,
                "parents": [{"artifact_id": aid,
                             "locator": info["occ"]["locator"], "role": "used"}],
                "metadata": {"record_id": rec["id"]},
            })
        cid = store.write_artifact(
            kind="chunk", path=str(path), step_name="observed_copy",
            step_version="1", param_digest=pd, input_ids=input_ids,
            edge_specs=edges, metadata={"layout": layout, "chunk_file": path.name},
        )
        chunk_aids[stem] = cid
    # Historical shards.
    shard_info = {}
    for stem in sorted(chunks):
        recs = chunks[stem]
        cid = chunk_aids[stem]
        binp = work / "shards" / f"{stem}.bin"
        idxp = work / "shards" / f"{stem}.idx"
        binp.parent.mkdir(exist_ok=True)
        tokens = [tok_fn(r["text"]) for r in recs]
        write_megatron_indexed(binp, idxp, tokens)
        occs = store.get_occurrences(cid)
        sid = store.write_shard_artifact(
            path=str(binp), idx_path=str(idxp), input_ids=[cid],
            occurrences=[{"ordinal": i, "fingerprint": o["fingerprint"]}
                         for i, o in enumerate(occs)],
            param_digest=sha256_text(canonical_json({"shard": stem, "layout": layout})),
            metadata={"layout": layout, "chunk_file": f"{stem}.jsonl"},
        )
        store.register_alias(stem, sid)
        capture_tokenization_map(
            store, shard_id=sid, chunk_artifact_id=cid,
            tokenizer_fn=tok_fn, derivation_mode="position",
            tokenizer_version="megatron-core_v0.20.0",
        )
        m = store.get_maps(sid)[0]
        assert m["verification"] == "passed", (stem, m)
        shard_info[stem] = {
            "shard_id": sid, "chunk_id": cid,
            "bin": binp, "idx": idxp,
            "bin_digest": sha256_file(binp), "idx_digest": sha256_file(idxp),
            "records": recs,
        }
    # Expected answers from the committed plant-list script.
    expected = plant_expected(chunk_dir)
    reqA = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    report = build_report(store, reqA, ext)
    rows = report["record_actions"]
    # Action counts vs plant list.
    src_a_retire = sum(1 for r in rows
                       if r["kind"] == "source_revision" and r["action"] == "retire")
    derived_retire = [r for r in rows
                      if r["kind"] == "generated" and r["action"] == "retire"]
    release_rows = [r for r in rows if r["kind"] == "release"]
    rel_counts = Counter(r["action"] for r in release_rows)
    promote_rows = [r for r in rows if r["action"] == "promote"]
    assert src_a_retire == expected["source_A_records_retired"], (
        src_a_retire, expected["source_A_records_retired"])
    assert len(derived_retire) == expected["derived_records_retired"], derived_retire
    assert src_a_retire + len(derived_retire) == expected["all_affected_retire_count"]
    ra_exp = expected["release_action_counts"]
    assert rel_counts["re-source"] == ra_exp["re-source"], rel_counts
    assert rel_counts["retire"] == ra_exp["retire"], rel_counts
    assert rel_counts["keep"] == ra_exp["keep"], rel_counts
    assert len(promote_rows) == ra_exp["promote"], promote_rows
    # Release detail actions.
    def release_actions(alias):
        aid = store.resolve(alias)
        out = {}
        art_path = Path(store.get_artifact(aid)["path"])
        lines = art_path.read_text().splitlines()
        for r in rows:
            if r["artifact"] == aid:
                line_no = int(r["locator"].split(":")[-1])
                row_id = json.loads(lines[line_no - 1])["id"]
                out[row_id] = r["action"]
        return out
    assert release_actions("R1") == {
        k: v for k, v in expected["expected_answers"]["withdraw_A_R1_actions"].items()
    }, release_actions("R1")
    assert release_actions("R2") == {
        k: v for k, v in expected["expected_answers"]["withdraw_A_R2_actions"].items()
    }, release_actions("R2")
    assert report["unresolved"] == [], report["unresolved"][:3]
    # Shard actions vs kept-shard list.
    kept_stems = {Path(x).stem for x in expected["kept_shards"]}
    report_shards = {a["alias"]: a["action"] for a in report["artifacts"]
                     if a["kind"] == "shard"}
    for stem in sorted(kept_stems):
        assert report_shards.get(stem) == "keep", (stem, report_shards.get(stem))
    for stem, act in report_shards.items():
        if stem not in kept_stems:
            assert act == "rewrite", (stem, act, kept_stems)
    if layout == "round_robin":
        assert len(report_shards) == 20 and set(report_shards.values()) == {"rewrite"}
    # Repaired successor shards/chunks filtered by report actions.
    occ_action = {r["occurrence"]: r["action"] for r in rows}
    repaired_dir = work / "repaired_chunks"
    repaired_dir.mkdir()
    succ = {}
    for stem in sorted(chunks):
        cid = chunk_aids[stem]
        occ_by_loc = {o["locator"]: o for o in store.get_occurrences(cid)}
        kept_recs = []
        for line_no, rec in enumerate(chunks[stem], start=1):
            occ = occ_by_loc[f"{stem}.jsonl:{line_no}"]
            act = occ_action.get(occ["occurrence_key"], "keep")
            if act in ("retire", "re-source"):
                continue
            kept_recs.append(rec)
        if not kept_recs:
            continue
        path = repaired_dir / f"{stem}.jsonl"
        write_jsonl(path, [{"id": r["id"], "text": r["text"]} for r in kept_recs])
        edges = []
        pd = sha256_text(canonical_json({"repaired": stem, "layout": layout}))
        input_ids = []
        for line_no, rec in enumerate(kept_recs, start=1):
            info = occ_by_id[rec["id"]]
            aid = source_aid[info["src"]]
            if aid not in input_ids:
                input_ids.append(aid)
            edges.append({
                "child_locator": f"{path.name}:{line_no}",
                "transform_name": "repaired_copy", "transform_version": "1",
                "param_digest": pd, "parent_mode": "all", "label": "observed",
                "generation": False,
                "parents": [{"artifact_id": aid,
                             "locator": info["occ"]["locator"], "role": "used"}],
            })
        succ_cid = store.write_artifact(
            kind="chunk_repaired", path=str(path), step_name="repaired_copy",
            step_version="1", param_digest=pd, input_ids=input_ids,
            edge_specs=edges, metadata={"layout": layout},
        )
        binp = work / "repaired_shards" / f"{stem}.bin"
        idxp = work / "repaired_shards" / f"{stem}.idx"
        binp.parent.mkdir(exist_ok=True)
        write_megatron_indexed(binp, idxp,
                               [tok_fn(r["text"]) for r in kept_recs])
        occs = store.get_occurrences(succ_cid)
        sid = store.write_shard_artifact(
            path=str(binp), idx_path=str(idxp), input_ids=[succ_cid],
            occurrences=[{"ordinal": i, "fingerprint": o["fingerprint"]}
                         for i, o in enumerate(occs)],
            param_digest=sha256_text(canonical_json({"succ": stem, "layout": layout})),
            metadata={"layout": layout},
        )
        store.register_alias(f"succ_{stem}", sid)
        capture_tokenization_map(
            store, shard_id=sid, chunk_artifact_id=succ_cid,
            tokenizer_fn=tok_fn, derivation_mode="position",
            tokenizer_version="megatron-core_v0.20.0",
        )
        succ[stem] = {
            "shard_id": sid, "bin": binp, "idx": idxp,
            "bin_digest": sha256_file(binp), "idx_digest": sha256_file(idxp),
        }
    # Reference side: chunks/tokenized shards from clean sources (A file empty).
    ref_clean_chunks = {}
    if layout == "partitioned":
        for src in ("B", "C", "Z"):
            ref_clean_chunks[f"shard_{src}"] = [
                {"id": o["id"], "text": o["text"], "src": src} for o in src_records[src]]
        ref_clean_chunks["shard_A"] = []
    else:
        for src in ("B", "C", "Z"):
            off = offsets[src]
            for i, obj in enumerate(src_records[src]):
                c = (i + off) % 20
                ref_clean_chunks.setdefault(f"chunk_{c:02d}", []).append(
                    {"id": obj["id"], "text": obj["text"], "src": src})
    ref_dir = work / "reference_shards"
    ref_dir.mkdir()
    digest_diffs = []
    compared = 0
    for stem in sorted(ref_clean_chunks):
        recs = ref_clean_chunks[stem]
        if not recs:
            assert stem not in succ, (layout, stem, "repaired shard should be empty")
            continue
        binp = ref_dir / f"{stem}.bin"
        idxp = ref_dir / f"{stem}.idx"
        write_megatron_indexed(binp, idxp, [tok_fn(r["text"]) for r in recs])
        ref_bin = sha256_file(binp)
        ref_idx = sha256_file(idxp)
        assert stem in succ, (layout, stem, "missing repaired shard")
        assert succ[stem]["bin_digest"] == ref_bin, (layout, stem, "bin differs")
        assert succ[stem]["idx_digest"] == ref_idx, (layout, stem, "idx differs")
        if stem in kept_stems:
            assert shard_info[stem]["bin_digest"] == ref_bin
            assert shard_info[stem]["idx_digest"] == ref_idx
        compared += 1
    # Repaired vs reference release multisets; wrong report differs.
    records_by_occ = {}
    for rel in (r1_id, r2_id):
        art = store.get_artifact(rel)
        lines = Path(art["path"]).read_text().splitlines()
        occs = {o["locator"]: o for o in store.get_occurrences(rel)}
        for line_no, line in enumerate(lines, start=1):
            obj = json.loads(line)
            occ = occs[f"{art['path'].split('/')[-1]}:{line_no}"]
            records_by_occ[occ["occurrence_key"]] = {"id": obj["id"], "text": obj["text"]}
    records_by_occ[b_x["occurrence_key"]] = {"id": "b-x", "text": FIXTURE_TEXTS["X"]}
    repaired_r1 = apply_report_to_records(report, records_by_occ, artifact_id=r1_id)
    reference_r1 = [{"id": "x", "text": FIXTURE_TEXTS["X"]},
                    {"id": "u", "text": FIXTURE_TEXTS["U"]}]
    cmp_r1 = compare_multisets(repaired_r1, reference_r1)
    assert cmp_r1["equal"], cmp_r1
    repaired_r2 = apply_report_to_records(report, records_by_occ, artifact_id=r2_id)
    reference_r2 = [{"id": "x", "text": FIXTURE_TEXTS["X"]},
                    {"id": "u", "text": FIXTURE_TEXTS["U"]},
                    {"id": "v", "text": FIXTURE_TEXTS["V"]}]
    cmp_r2 = compare_multisets(repaired_r2, reference_r2)
    assert cmp_r2["equal"], cmp_r2
    wrong = {"record_actions": []}
    for r in rows:
        if r["artifact"] == r1_id and r["locator"].endswith(":2"):
            wrong["record_actions"].append({**r, "action": "keep"})
        else:
            wrong["record_actions"].append(r)
    wrong_r1 = apply_report_to_records(wrong, records_by_occ, artifact_id=r1_id)
    wrong_cmp = compare_multisets(wrong_r1, reference_r1)
    assert wrong_cmp["equal"] is False, wrong_cmp
    # Successor shards answer does not contain; historical R1 still contains.
    succ_ids = [v["shard_id"] for v in succ.values()]
    succ_answers = verify_successor_answers(store, succ_ids, reqA, ext)
    assert all(v["answer"] == "does not contain" for v in succ_answers.values()), succ_answers
    assert verify_historical_still_contains(store, r1_id, reqA, ext)
    hist_r2 = answer(store, r2_id, reqA, ext)
    assert hist_r2.kind == AnswerKind.DOES_NOT_CONTAIN
    store.close()
    return {
        "layout": layout,
        "source_A_records_retired": src_a_retire,
        "derived_records_retired": len(derived_retire),
        "all_affected_retire_count": src_a_retire + len(derived_retire),
        "release_action_counts": {k: (rel_counts[k] if k != "promote"
                                      else len(promote_rows))
                                  for k in ("keep", "re-source", "retire", "promote")},
        "unresolved": 0,
        "shard_actions": report_shards,
        "kept_shards": sorted(kept_stems),
        "shards_byte_identical_to_reference": compared,
        "release_multisets_equal": {"R1": cmp_r1["equal"], "R2": cmp_r2["equal"]},
        "wrong_report_differs": not wrong_cmp["equal"],
        "successor_shards_answer_does_not_contain": len(succ_answers),
        "historical_R1_still_contains": True,
    }


def check_run_e_restart_stale(tok_fn):
    work = WORK / "runE_corrected"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    db = RUN_E / "fixture_store" / "runE_store.sqlite"
    assert db.exists()
    # Build corrected shard 3 (U, V only; T removed) via Megatron preprocess.
    chunk = work / "shard3_corrected.jsonl"
    write_jsonl(chunk, [{"id": "z-u", "text": FIXTURE_TEXTS["U"]},
                        {"id": "z-v", "text": FIXTURE_TEXTS["V"]}])
    prefix = work / "shard3"
    cmd = [
        sys.executable, str(ROOT / "tools" / "run_megatron_preprocess.py"),
        "--input", str(chunk), "--output-prefix", str(prefix),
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
    corrected_idx = WORK / "runE_corrected" / "shard3_text_document.idx"
    # Corrected oracle run of segment 2 (same settings/seed; shard3 without T).
    seeds = json.loads((RUN_E / "seeds.json").read_text())
    settings = json.loads(json.dumps(seeds["runE_seg2_settings"]))
    for sh in settings["shards"]:
        if sh["shard_id"] == "shard3":
            sh["prefix"] = str(prefix) + "_text_document"
    tok = build_fixture_tokenizer()
    log_corr = run_oracle(settings, work / "oracle_cache", tok)
    (work / "oracle_seg2_corrected.json").write_text(json.dumps(log_corr, indent=2))
    log_hist = json.loads((RUN_E / "oracle_logs" / "runE_seg2.json").read_text())

    def step_rows(log, step):
        out = []
        for st in log["steps"]:
            if st["step"] != step:
                continue
            for smp in st["samples"]:
                for row in smp["rows"]:
                    out.append((int(smp["sample_index"]), row["shard_id"],
                                int(row["ordinal"]), int(row["token_start"]),
                                int(row["token_end"])))
        return sorted(out)

    first_diff_oracle = None
    for step in range(7, 13):
        if step_rows(log_hist, step) != step_rows(log_corr, step):
            first_diff_oracle = step
            break
    assert first_diff_oracle is not None, "corrected order did not differ"
    store = Store(db)
    reqA = make_withdraw_request(store, "A")
    ext = ExtensionConfig()
    shard_by_label = {l: store.resolve(l) for l in ("shard1", "shard2", "shard3")}
    corrected_traces = {}
    for st in log_corr["steps"]:
        rows = []
        for smp in st["samples"]:
            for row in smp["rows"]:
                rows.append({
                    "sample_index": int(smp["sample_index"]),
                    "shard_id": shard_by_label[row["shard_id"]],
                    "ordinal": int(row["ordinal"]),
                    "token_start": int(row["token_start"]),
                    "token_end": int(row["token_end"]),
                })
        corrected_traces[st["step"]] = rows
    rp = restart_points(store, reqA, ext, run_id="runE",
                        checkpoint_ids=["ck6", "ck9"],
                        corrected_traces=corrected_traces,
                        segment_id_for_exact="seg2")
    assert rp["exposure_free_restart"]["checkpoint"] == "ck6", rp
    assert rp["exact_rerun_restart"]["kind"] == "exact-rerun", rp
    assert rp["exact_rerun_restart"]["step"] == first_diff_oracle, (
        rp["exact_rerun_restart"], first_diff_oracle)
    # Stale cache detection and rebuild for corrected mixture.
    seg2 = store.get_segment("seg2")
    hist_mix_digest = json.loads(seg2["metadata"])["mixture_digest_at_training"]
    corrected_mix_digest = sha256_text(canonical_json({
        "mixture": "mix2_corrected", "shards": ["shard1", "shard2", "shard3_without_T"],
        "settings": settings.get("blend"),
    }))
    assert cache_is_stale(seg2, hist_mix_digest) is False
    assert cache_is_stale(seg2, corrected_mix_digest) is True
    corrected_settings = json.loads(seg2["settings_json"])
    idx_paths = {}
    for sh in corrected_settings["shards"]:
        if sh["shard_id"] == shard_by_label["shard3"]:
            sh["idx_path"] = str(corrected_idx)
        idx_paths[sh["shard_id"]] = sh["idx_path"]
    rebuilt_dir = work / "rebuilt_cache"
    rebuilt = rebuild_stale_cache(store, "seg2", corrected_settings, idx_paths,
                                  rebuilt_dir)
    assert rebuilt["rebuilt"] is True
    # Compare rebuilt cache digests to historical (must differ for shard3) and
    # to corrected oracle cache files (must match).
    hist_digests = json.loads(seg2["cache_digests_json"])
    changed_roles = [r for r, dg in rebuilt["digests"].items()
                     if hist_digests.get(r) != dg]
    assert changed_roles, rebuilt["digests"]
    assert all(Path(p).exists() for p in rebuilt["files"].values())
    # Oracle corrected cache roles are labels; map artifact ids back to labels.
    label_by_aid = {shard_by_label[l]: l for l in shard_by_label}
    def label_role(role):
        parts = role.split("/")
        if parts[0] == "datasets" and len(parts) >= 3:
            return "/".join(["datasets", label_by_aid.get(parts[1], parts[1])] + parts[2:])
        return role
    rebuilt_by_label = {label_role(r): dg for r, dg in rebuilt["digests"].items()}
    for role, dg in log_corr["cache_digests"].items():
        assert rebuilt_by_label.get(role) == dg, (role, rebuilt_by_label.get(role), dg)
    store.close()
    return {
        "exposure_free_restart": rp["exposure_free_restart"],
        "exact_rerun_restart": rp["exact_rerun_restart"],
        "oracle_first_diff_step": first_diff_oracle,
        "stale_detected_for_corrected_mixture": True,
        "not_stale_for_historical_mixture": True,
        "rebuilt_cache_roles_changed": len(changed_roles),
        "rebuilt_matches_corrected_oracle_cache": True,
    }


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    plant = json.loads((GEN / "plant_list.json").read_text())
    tok = build_fixture_tokenizer()
    tok_fn = lambda text: list(tok.tokenize(text)) + [int(tok.eod)]
    cache_path = WORK / "layout_results.json"
    layouts_done = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    out = {"layouts": layouts_done, "runE_restart_and_stale": {}, "all_passed": True}
    for layout in ("partitioned", "round_robin"):
        if layout in layouts_done:
            print(f"layout {layout} cached", flush=True)
            continue
        import time
        t0 = time.time()
        out["layouts"][layout] = build_layout(layout, plant, tok_fn)
        print(f"layout {layout} done in {time.time()-t0:.1f}s", flush=True)
        cache_path.write_text(json.dumps(out["layouts"], indent=2))
    out["runE_restart_and_stale"] = check_run_e_restart_stale(tok_fn)
    (WORK / "check_result.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
