"""Recovery without capture (Sections 3.3, 5.4; L1, L3, L5, L8).

Copy steps (shuffle, chunk, merge) are recovered by fingerprint with a direct
comparison of normalised texts (rejects a hash collision).  Identical texts
from different origins at an unobserved copy step become a "candidates" set
(L3).  The sanitizer is recovered by re-running the same versioned function
before matching, with skipped/empty lines read as drops from the step's own
log; when the function or version is unavailable the link degrades to unknown
(F8).  A text-only legacy import carries file-level evidence for its known file
family and leaves the individual parent unresolved (L1, Check 6).
"""
from __future__ import annotations

import json
from pathlib import Path

from .normalize import (SANITIZER_VERSION, fingerprint, normalise_text,
                        sanitize_jsonl_line)
from .store import Store, canonical_json, sha256_text


def _read_artifact_records(store: Store, artifact_id: str) -> list[dict]:
    art = store.get_artifact(artifact_id)
    if not art:
        raise ValueError(f"artifact not registered: {artifact_id}")
    path = Path(art["path"])
    occs = store.get_occurrences(artifact_id)
    by_loc = {o["locator"]: o for o in occs}
    rows = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        loc = f"{path.name}:{i}"
        occ = by_loc.get(loc) or (occs[i - 1] if i - 1 < len(occs) else None)
        rows.append({
            "locator": loc,
            "occurrence_key": occ["occurrence_key"] if occ else None,
            "fingerprint": occ["fingerprint"] if occ else fingerprint(str(obj["text"])),
            "text": str(obj["text"]),
            "id": obj.get("id"),
        })
    return rows


def recover_copy_step(store: Store, *, input_artifact_ids: list[str],
                      output_path: str | Path, step_name: str = "copy_recovered",
                      step_version: str = "1",
                      param_digest: str | None = None) -> str:
    """Recover an unobserved copy step by fingerprint + direct comparison."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if param_digest is None:
        param_digest = sha256_text(canonical_json({"step": step_name, "inputs": input_artifact_ids}))
    candidates_by_fp: dict[str, list[dict]] = {}
    for aid in input_artifact_ids:
        for r in _read_artifact_records(store, aid):
            candidates_by_fp.setdefault(r["fingerprint"], []).append(r)
    out_rows = []
    edges = []
    lines_out = []
    for line in out_path.read_text(encoding="utf-8").splitlines() if out_path.exists() else []:
        pass
    # Caller may not have written the output file yet; accept output_records
    # through the dedicated helper below.  This function expects output_path
    # to exist with JSONL rows.
    for i, line in enumerate(out_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        text = str(obj["text"])
        fp = fingerprint(text)
        norm = normalise_text(text)
        matches = []
        for cand in candidates_by_fp.get(fp, []):
            # Direct comparison rejects a hash collision (3.1).
            if normalise_text(cand["text"]) == norm:
                matches.append(cand)
        child_loc = f"{out_path.name}:{i}"
        if len(matches) == 1:
            edges.append({
                "child_locator": child_loc,
                "transform_name": step_name, "transform_version": step_version,
                "param_digest": param_digest, "parent_mode": "all",
                "label": "recovered", "generation": False,
                "parents": [{"artifact_id": matches[0]["occurrence_key"].split(":")[0],
                             "locator": matches[0]["locator"], "role": "used"}],
            })
        elif len(matches) > 1:
            edges.append({
                "child_locator": child_loc,
                "transform_name": step_name, "transform_version": step_version,
                "param_digest": param_digest, "parent_mode": "all",
                "label": "candidates", "generation": False,
                "parents": [
                    {"artifact_id": m["occurrence_key"].split(":")[0],
                     "locator": m["locator"], "role": "used"}
                    for m in matches
                ],
            })
        else:
            edges.append({
                "child_locator": child_loc,
                "transform_name": step_name, "transform_version": step_version,
                "param_digest": param_digest, "parent_mode": "all",
                "label": "unknown", "generation": False, "parents": [],
            })
    return store.write_artifact(
        kind="copy_recovered", path=str(out_path), step_name=step_name,
        step_version=step_version, param_digest=param_digest,
        input_ids=list(input_artifact_ids), edge_specs=edges,
    )


def recover_copy_records(store: Store, *, input_artifact_ids: list[str],
                         output_path: str | Path, records: list[dict],
                         step_name: str = "copy_recovered",
                         step_version: str = "1",
                         param_digest: str | None = None) -> str:
    """Write output JSONL from records and recover its edges from inputs."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
    return recover_copy_step(
        store, input_artifact_ids=input_artifact_ids, output_path=out_path,
        step_name=step_name, step_version=step_version, param_digest=param_digest,
    )


def recover_sanitize_step(store: Store, *, input_artifact_id: str,
                          output_path: str | Path, sanitizer_log_path: str | Path,
                          sanitizer_version: str = SANITIZER_VERSION,
                          step_name: str = "sanitize_recovered",
                          step_version: str = "1") -> str:
    """Recover a deterministic rewrite (sanitize) by re-running the same
    versioned function; skipped/empty lines are read from the step's own log
    as drops.  Unknown function/version degrades to unknown (F8)."""
    out_path = Path(output_path)
    in_art = store.get_artifact(input_artifact_id)
    in_path = Path(in_art["path"])
    in_occs = store.get_occurrences(input_artifact_id)
    by_loc = {o["locator"]: o for o in in_occs}
    param_digest = sha256_text(canonical_json({
        "sanitizer": sanitizer_version, "v": 1
    }))
    known_version = sanitizer_version == SANITIZER_VERSION
    # Read the sanitizer's own log: lines skipped with reasons.
    log_entries = []
    if Path(sanitizer_log_path).exists():
        for line in Path(sanitizer_log_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                log_entries.append(json.loads(line))
    skipped_by_line = {}
    for e in log_entries:
        if "line" in e:
            skipped_by_line[int(e["line"])] = e
    surviving: list[dict] = []
    skipped: list[dict] = []
    in_lines = in_path.read_text(encoding="utf-8").splitlines()
    for i, line in enumerate(in_lines, start=1):
        loc = f"{in_path.name}:{i}"
        occ = by_loc.get(loc)
        if not known_version:
            continue
        res = sanitize_jsonl_line(line, version=sanitizer_version)
        if not res.ok:
            if occ:
                skipped.append({"occ": occ, "line": i,
                                "reason": res.reason or skipped_by_line.get(i, {}).get("reason", "drop")})
        else:
            if occ:
                surviving.append({"occ": occ, "text": res.text})
    out_lines = out_path.read_text(encoding="utf-8").splitlines() if out_path.exists() else []
    edges = []
    out_records = []
    by_norm: dict[str, list[dict]] = {}
    for s in surviving:
        by_norm.setdefault(s["text"], []).append(s)
    for i, line in enumerate(out_lines, start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        norm = normalise_text(str(obj["text"]))
        child_loc = f"{out_path.name}:{i}"
        if known_version:
            matches = by_norm.get(norm, [])
            if len(matches) == 1:
                parent_art = store.get_occurrence(matches[0]["occ"]["occurrence_key"])["artifact_id"]
                edges.append({
                    "child_locator": child_loc,
                    "transform_name": step_name, "transform_version": step_version,
                    "param_digest": param_digest, "parent_mode": "all",
                    "label": "recovered", "generation": False,
                    "parents": [{"artifact_id": parent_art,
                                 "locator": matches[0]["occ"]["locator"], "role": "used"}],
                })
            elif len(matches) > 1:
                edges.append({
                    "child_locator": child_loc,
                    "transform_name": step_name, "transform_version": step_version,
                    "param_digest": param_digest, "parent_mode": "all",
                    "label": "candidates", "generation": False,
                    "parents": [
                        {"artifact_id": store.get_occurrence(m["occ"]["occurrence_key"])["artifact_id"],
                         "locator": m["occ"]["locator"], "role": "used"}
                        for m in matches
                    ],
                })
            else:
                edges.append({
                    "child_locator": child_loc,
                    "transform_name": step_name, "transform_version": step_version,
                    "param_digest": param_digest, "parent_mode": "all",
                    "label": "unknown", "generation": False, "parents": [],
                })
        else:
            edges.append({
                "child_locator": child_loc,
                "transform_name": step_name, "transform_version": step_version,
                "param_digest": param_digest, "parent_mode": "all",
                "label": "unknown", "generation": False, "parents": [],
            })
    aid = store.write_artifact(
        kind="sanitized", path=str(out_path), step_name=step_name,
        step_version=step_version, param_digest=param_digest,
        input_ids=[input_artifact_id], edge_specs=edges,
        metadata={"sanitizer_version": sanitizer_version,
                  "known_version": known_version},
    )
    for s in skipped:
        store.write_drop(
            artifact_id=input_artifact_id,
            occurrence_key=s["occ"]["occurrence_key"],
            reason=s["reason"], locator=s["occ"]["locator"],
            metadata={"sanitizer_version": sanitizer_version, "line": s["line"]},
        )
    return aid


def import_legacy_text(store: Store, *, path: str | Path, member_name: str,
                       source_name: str, file_family: str,
                       step_name: str = "text_only_legacy_import") -> str:
    """Import a text-only legacy file with a known file family (L1, Check 6).

    The records carry file-level evidence to the family; the individual parent
    stays unresolved and the scope needing review is named in the answer.
    """
    from .store import sha256_file, line_count
    p = Path(path)
    rows, count, digest = store._parse_jsonl(str(p))
    param_digest = sha256_text(canonical_json({"file_family": file_family}))
    edges = []
    for i, (loc, fp, _rid) in enumerate(rows, start=1):
        edges.append({
            "child_locator": loc,
            "transform_name": step_name, "transform_version": "1",
            "param_digest": param_digest, "parent_mode": "all",
            "label": "file-level", "generation": False, "parents": [],
            "metadata": {"file_family": file_family, "source": source_name,
                         "member": member_name},
        })
    aid = store.write_artifact(
        kind="legacy_import", path=str(p), step_name=step_name,
        step_version="1", param_digest=param_digest, input_ids=[],
        edge_specs=edges,
        metadata={"file_family": file_family, "source": source_name,
                  "member": member_name, "scope_needing_review": file_family},
    )
    store.register_alias(member_name, aid)
    return aid
