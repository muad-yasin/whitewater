"""Listings (Section 2.1, Decision 26, L10).

A listing states the runs, mixtures, shards and checkpoints it covers, and
lists as "not covered" every artifact that another record names (a mixture's
snapshot names its shards, a checkpoint names its run segment and its parent
checkpoint) but that has no record of its own.  An artifact never registered and
never named cannot appear (L10).
"""
from __future__ import annotations

import json

from .answers import AnswerKind
from .checkpoints import answer_checkpoint
from .coverage import answer
from .requests import ExtensionConfig, WithdrawRequest
from .store import Store


def build_listing(store: Store, request: WithdrawRequest | None = None,
                  extensions: ExtensionConfig | None = None) -> dict:
    ext = extensions or ExtensionConfig()
    aliases_by_id: dict[str, list[str]] = {}
    for row in store.conn.execute("SELECT alias, artifact_id FROM artifacts_names ORDER BY alias"):
        aliases_by_id.setdefault(row["artifact_id"], []).append(row["alias"])

    runs = [r["run_id"] for r in store.conn.execute("SELECT run_id FROM runs ORDER BY run_id")]
    mixtures = []
    not_covered = []
    for row in store.conn.execute("SELECT * FROM mixtures ORDER BY mixture_id"):
        mix = dict(row)
        mid = mix["mixture_id"]
        aid = mix.get("artifact_id")
        if not aid or not store.get_artifact(aid):
            not_covered.append({"kind": "mixture", "id": mid,
                                "reason": "record missing"})
            continue
        mixtures.append(mid)
        for sid in json.loads(mix["shard_ids_json"]):
            if not store.get_artifact(sid):
                not_covered.append({"kind": "shard", "id": sid,
                                    "reason": "record missing",
                                    "named_by": f"mixture {mid}"})
    shards = []
    for art in store.all_artifacts():
        if art["kind"] != "shard":
            continue
        aid = art["artifact_id"]
        if not store.get_maps(aid):
            not_covered.append({
                "kind": "shard", "id": aid,
                "aliases": aliases_by_id.get(aid, []),
                "reason": "record missing",
            })
            continue
        shards.append(aid)
    checkpoints = []
    for row in store.conn.execute("SELECT * FROM checkpoints ORDER BY checkpoint_id"):
        ck = dict(row)
        cid = ck["checkpoint_id"]
        seg = store.get_segment(ck["segment_id"])
        mix = store.get_mixture(ck.get("mixture_id")) if ck.get("mixture_id") else None
        if not seg:
            not_covered.append({"kind": "checkpoint", "id": cid,
                                "reason": "record missing (run segment missing)"})
            continue
        if ck.get("mixture_id") and (not mix or not store.get_artifact(mix["artifact_id"])):
            not_covered.append({"kind": "checkpoint", "id": cid,
                                "reason": "record missing (mixture snapshot missing)",
                                "named_by": f"run segment {seg['segment_id']}"})
            continue
        if ck.get("parent_checkpoint_id") and not store.get_checkpoint(ck["parent_checkpoint_id"]):
            not_covered.append({"kind": "checkpoint", "id": cid,
                                "reason": "record missing (parent checkpoint missing)",
                                "named_by": f"checkpoint {cid}"})
            continue
        checkpoints.append(cid)

    # De-duplicate not_covered entries by (kind,id,reason).
    seen = set()
    uniq = []
    for nc in not_covered:
        key = (nc["kind"], nc["id"], nc.get("reason"))
        if key not in seen:
            seen.add(key)
            uniq.append(nc)

    answers_out = {}
    if request is not None:
        for aid in shards + checkpoints:
            if aid in checkpoints:
                ans = answer_checkpoint(store, aid, request, ext)
            else:
                ans = answer(store, aid, request, ext)
            answers_out[aid] = ans.kind.value
        for mid in mixtures:
            mix = store.get_mixture(mid)
            ans = answer(store, mix["artifact_id"], request, ext)
            answers_out[mid] = ans.kind.value

    return {
        "covers": {
            "statement": "runs, mixtures, shards and checkpoints covered by this listing",
            "runs": runs,
            "mixtures": mixtures,
            "shards": shards,
            "checkpoints": checkpoints,
        },
        "not_covered": uniq,
        "answers": answers_out,
        "notes": [
            "artifacts never registered and never named by any record cannot appear (L10)",
        ],
    }
