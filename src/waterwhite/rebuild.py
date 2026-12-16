"""Rebuild report, actions, restart points and repair verification (Section 4).

Actions (4.1): keep, rewrite, re-source, promote, retire.  A record whose answer
for the withdrawn source is "may contain" has no action and is listed as
unresolved with its missing link.  Re-source and promote are the two rows of
one event: an "any"-parent record whose chosen parent is withdrawn takes an
equivalent parent that remains, and the dedup loser returns to the release.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .answers import AnswerKind
from .checkpoints import answer_checkpoint, checkpoint_history, checkpoint_summary
from .coverage import Analyzer, PROCESS_EVIDENCE_NOTE
from .requests import ExtensionConfig, WithdrawRequest
from .store import Store, canonical_json


class Planner:
    def __init__(self, store: Store, request: WithdrawRequest,
                 extensions: ExtensionConfig | None = None):
        self.store = store
        self.request = request
        self.ext = extensions or ExtensionConfig()
        self.analyzer = Analyzer(store, request, self.ext)
        self._memo: dict[str, dict] = {}
        self.promotions: dict[str, dict] = {}

    def action(self, occ_key: str) -> dict:
        if occ_key in self._memo:
            return self._memo[occ_key]
        occ = self.store.get_occurrence(occ_key)
        if not occ:
            res = {"action": "unresolved", "reason": "occurrence absent",
                   "failing_link": {"condition": "c", "occurrence": occ_key}}
            self._memo[occ_key] = res
            return res
        member = self.request.source_contains(occ)
        if member is not None:
            res = {
                "action": "retire",
                "reason": f"own record of withdrawn source member {member}",
                "source_member": member,
                "own_source_record": True,
            }
            self._memo[occ_key] = res
            return res
        art = self.store.get_artifact(occ["artifact_id"])
        edges = self.store.get_edges_for_child(occ_key)
        if not edges:
            r = self.analyzer.eval_occurrence(occ_key)
            if r.kind == "contains":
                res = {"action": "retire", "reason": "affected ancestor chain",
                       "chain": r.chain}
            elif r.kind == "clean":
                res = {"action": "keep", "reason": "no ancestor in scope"}
            else:
                res = {"action": "unresolved",
                       "reason": (r.failing_link or {}).get("reason", "coverage proof failed"),
                       "failing_link": r.failing_link}
            self._memo[occ_key] = res
            return res

        edge_actions = []
        for edge in edges:
            edge_actions.append(self._edge_action(occ_key, edge))
        # Re-source propagates; any retire with no re-source retires; unresolved
        # blocks an action; otherwise keep.
        for ea in edge_actions:
            if ea["action"] == "re-source":
                self._memo[occ_key] = ea
                return ea
        for ea in edge_actions:
            if ea["action"] == "retire":
                self._memo[occ_key] = ea
                return ea
        for ea in edge_actions:
            if ea["action"] == "unresolved":
                self._memo[occ_key] = ea
                return ea
        res = {"action": "keep", "reason": "no ancestor in scope"}
        self._memo[occ_key] = res
        return res

    def _edge_action(self, child_key: str, edge: dict) -> dict:
        label = edge.get("label")
        parents = self.store.get_edge_parents(edge["edge_id"])
        active = [p for p in parents if p["role"] in ("used", "chosen")]
        if edge.get("parent_mode") == "any":
            chosen = [p for p in parents if p["role"] == "chosen"]
            if chosen:
                active = chosen
            alternatives = [p for p in parents if p["role"] == "alternative"]
        else:
            alternatives = []
        in_scope = [p for p in parents if p["role"] == "in_scope_only"]

        if label in ("unknown",):
            return {"action": "unresolved",
                    "reason": "evidence level unknown (3.2)",
                    "failing_link": {"condition": "b", "edge": edge["edge_id"]}}
        if label == "file-level":
            r = self.analyzer.eval_edge(child_key, edge)
            if r.kind == "weak":
                return {"action": "unresolved",
                        "reason": (r.failing_link or {}).get("reason", "file-level link"),
                        "failing_link": r.failing_link}
            if r.kind == "failure":
                return {"action": "unresolved",
                        "reason": (r.failing_link or {}).get("reason", "missing origin"),
                        "failing_link": r.failing_link}
            return {"action": "keep", "reason": "file-level link outside requested source"}

        if not active and label != "file-level":
            return {"action": "unresolved",
                    "reason": "edge has no active parent chain (condition 2.2(a)); missing parent chain",
                    "failing_link": {
                        "condition": "a", "edge": edge["edge_id"],
                        "child": child_key, "label": label,
                        "reason": "edge has no active parent chain (condition 2.2(a)); missing parent chain",
                    }}

        if edge.get("generation"):
            scope_actions = [self.action(p["parent_key"]) for p in in_scope]
            for sa in scope_actions:
                if sa["action"] in ("retire", "re-source"):
                    return {"action": "unresolved",
                            "reason": "handed input in scope only: may contain (Decision 25)",
                            "failing_link": {"condition": "g",
                                             "edge": edge["edge_id"],
                                             "reason": "in scope only"}}
            pa = [self.action(p["parent_key"]) for p in active]
            if any(a["action"] == "unresolved" for a in pa):
                return next(a for a in pa if a["action"] == "unresolved")
            if any(a["action"] in ("retire", "re-source") for a in pa):
                return {
                    "action": "retire",
                    "reason": "descendant of withdrawn source through generation edge",
                    "edge": edge["edge_id"],
                    "transform": edge["transform_name"],
                    "param_digest": edge["param_digest"],
                    "parent_actions": pa,
                }
            ok_b, msg_b, link_b = self.analyzer._check_generation_bound(
                edge,
                [p["parent_key"] for p in active],
                [p["parent_key"] for p in in_scope],
                [p["parent_key"] for p in parents],
            )
            if not ok_b:
                return {"action": "unresolved",
                        "reason": (link_b or {}).get("reason", msg_b or "bound not established"),
                        "failing_link": link_b}
            if self.ext.generating_model_rule:
                ok_h, link_h = self.analyzer.check_generation_h(edge)
                if not ok_h:
                    return {"action": "unresolved",
                            "reason": (link_h or {}).get("reason", "generating-model exposure unresolved"),
                            "failing_link": link_h}
            return {"action": "keep", "reason": "no ancestor in scope"}

        if label == "candidates":
            r = self.analyzer.eval_edge(child_key, edge)
            if r.kind == "contains":
                return {"action": "retire", "reason": "identical twins all in source"}
            return {"action": "unresolved",
                    "reason": (r.failing_link or {}).get("reason", "candidate parents"),
                    "failing_link": r.failing_link}

        # observed / mapped / recovered deterministic or selection edge.
        if edge.get("parent_mode") == "any":
            chosen_a = self.action(active[0]["parent_key"]) if active else {
                "action": "unresolved", "reason": "any edge has no chosen parent"}
            if chosen_a["action"] == "keep":
                return {"action": "keep", "reason": "chosen parent remains"}
            if chosen_a["action"] == "unresolved":
                return chosen_a
            # Chosen parent is withdrawn: re-source to a remaining equivalent.
            remaining = []
            for alt in alternatives:
                aa = self.action(alt["parent_key"])
                if aa["action"] == "keep":
                    remaining.append(alt)
            if remaining:
                target = remaining[0]
                for alt in remaining:
                    self.promotions[alt["parent_key"]] = {
                        "occurrence": alt["parent_key"],
                        "action": "promote",
                        "reason": "dedup loser returns to the release (4.1, Decision 15)",
                        "for_child": child_key,
                    }
                return {
                    "action": "re-source",
                    "reason": "chosen parent withdrawn; equivalent parent remains",
                    "target_occurrence": target["parent_key"],
                    "targets": [r["parent_key"] for r in remaining],
                    "promote": [r["parent_key"] for r in remaining],
                    "edge": edge["edge_id"],
                }
            return {"action": "retire",
                    "reason": "every any-parent is in scope", "edge": edge["edge_id"]}

        # parent mode all (including single-parent copy/merge/rewrite)
        pa = [self.action(p["parent_key"]) for p in active]
        if any(a["action"] == "unresolved" for a in pa):
            return next(a for a in pa if a["action"] == "unresolved")
        affected = [a for a in pa if a["action"] in ("retire", "re-source")]
        if affected:
            # A copy/merge of a re-sourced row propagates re-source.
            if pa and all(a["action"] == "re-source" for a in pa):
                targets = []
                promote = []
                for a in pa:
                    for t in a.get("targets", []):
                        if t not in targets:
                            targets.append(t)
                    for p in a.get("promote", []):
                        if p not in promote:
                            promote.append(p)
                return {
                    "action": "re-source",
                    "reason": "copy of a re-sourced row",
                    "targets": targets,
                    "promote": promote,
                    "target_occurrence": targets[0] if targets else None,
                    "edge": edge["edge_id"],
                }
            return {
                "action": "retire",
                "reason": "any parent of an all edge is in scope",
                "edge": edge["edge_id"],
                "transform": edge["transform_name"],
                "param_digest": edge["param_digest"],
            }
        return {"action": "keep", "reason": "no ancestor in scope"}


def _referenced_by_promotion(store: Store, planner: Planner, occ_key: str) -> bool:
    """True when this occurrence or a recorded ancestor is a promoted record
    (4.1: a shard receiving a promoted/re-sourced record is not "keep")."""
    if not planner.promotions:
        return False
    cache = getattr(planner, "_promo_ref_cache", None)
    if cache is None:
        cache = {}
        planner._promo_ref_cache = cache

    def visit(key: str, depth: int = 0) -> bool:
        if key in cache:
            return cache[key]
        if key in planner.promotions:
            cache[key] = True
            return True
        cache[key] = False  # cycle guard
        if depth > 64:
            return False
        for edge in store.get_edges_for_child(key):
            for par in store.get_edge_parents(edge["edge_id"]):
                if visit(par["parent_key"], depth + 1):
                    cache[key] = True
                    return True
        return False

    return visit(occ_key)


def _shard_action(store: Store, planner: Planner, shard_id: str) -> dict:
    """One action for a shard artifact (4.1): keep when no record it holds is
    affected and it receives no promoted/re-sourced record; rewrite when it
    must be rebuilt without affected occurrences.  A missing map is unresolved
    (record missing)."""
    maps = store.get_maps(shard_id)
    if not maps:
        return {
            "action": "unresolved", "reason": "record missing (map missing)",
            "failing_link": {"condition": "record_missing", "artifact": shard_id,
                             "reason": "shard occurrence map missing"},
        }
    m = ([x for x in maps if x["map_namespace"] == "wrapper"] or maps)[0]
    rows = store.get_map_rows(m["map_id"])
    affected = False
    unresolved = False
    unresolved_reason = None
    unresolved_link = None
    for r in rows:
        if m["verification"] != "passed" or r["label"] == "unknown":
            unresolved = True
            if unresolved_link is None:
                unresolved_reason = "unresolved record in shard"
                unresolved_link = {
                    "condition": "b", "artifact": shard_id,
                    "map_id": m["map_id"], "ordinal": r["ordinal"],
                    "reason": "tokenization link is unknown/not verified (3.3, 3.2)",
                }
            continue
        if r["label"] == "recovered" and r["occurrence_key"]:
            if (r["occurrence_key"] in planner.promotions
                    or _referenced_by_promotion(store, planner, r["occurrence_key"])):
                affected = True
            act = planner.action(r["occurrence_key"])
            if act["action"] in ("retire", "re-source"):
                affected = True
            elif act["action"] == "unresolved":
                unresolved = True
                if unresolved_link is None:
                    unresolved_reason = act.get("reason") or "unresolved record in shard"
                    unresolved_link = act.get("failing_link")
        elif r["label"] == "candidates":
            cands = json.loads(r["candidate_keys"]) if r.get("candidate_keys") else []
            if not cands:
                unresolved = True
                if unresolved_link is None:
                    unresolved_reason = "candidate row has no candidate set"
                    unresolved_link = {
                        "condition": "b", "artifact": shard_id,
                        "map_id": m["map_id"], "ordinal": r["ordinal"],
                        "reason": "candidates map row has no candidate set",
                    }
                continue
            cand_affected = False
            cand_keep = False
            cand_unresolved = False
            for c in cands:
                if (c in planner.promotions
                        or _referenced_by_promotion(store, planner, c)):
                    cand_affected = True
                act = planner.action(c)
                if act["action"] in ("retire", "re-source"):
                    cand_affected = True
                elif act["action"] == "unresolved":
                    cand_unresolved = True
                else:
                    cand_keep = True
            # A candidate row is one record's evidence with several possible
            # parents.  Only when every candidate is affected (or clean) does
            # the row have a single action; a mixed set answers "may contain"
            # and has no action (4.1): list it unresolved with the missing link.
            if cand_unresolved or (cand_affected and cand_keep):
                unresolved = True
                if unresolved_link is None:
                    unresolved_reason = (
                        "candidate parents include another source: may contain "
                        "for the requested source"
                    )
                    unresolved_link = {
                        "condition": "b", "artifact": shard_id,
                        "map_id": m["map_id"], "ordinal": r["ordinal"],
                        "label": "candidates",
                        "reason": unresolved_reason,
                    }
            elif cand_affected:
                affected = True
    if affected:
        return {"action": "rewrite", "reason": "affected or promoted record in shard"}
    if unresolved:
        return {"action": "unresolved",
                "reason": unresolved_reason or "unresolved record in shard",
                "failing_link": unresolved_link,
                "map_id": m["map_id"],
                "ordinal": (unresolved_link or {}).get("ordinal")}
    return {"action": "keep", "reason": "no affected record in shard"}


def _artifact_aliases(store: Store) -> dict[str, str]:
    out = {}
    for row in store.conn.execute("SELECT alias, artifact_id FROM artifacts_names"):
        out.setdefault(row["artifact_id"], row["alias"])
    return out


def build_report(store: Store, request: WithdrawRequest,
                 extensions: ExtensionConfig | None = None,
                 *, run_checkpoints: list[str] | None = None) -> dict:
    """Build the rebuild report (4.1)."""
    ext = extensions or ExtensionConfig()
    planner = Planner(store, request, ext)
    aliases = _artifact_aliases(store)
    artifacts_out = []
    record_rows = []
    unresolved = []
    counts = Counter()
    bytes_removed = 0
    # An occurrence a step removed (sanitizer skip, filter, dedup loser) is
    # recorded as a drop, not a surviving record awaiting an action (3.1, 4.1).
    drop_occ_keys = {
        d["occurrence_key"] for d in store.get_drops()
        if d.get("occurrence_key")
    }
    for art in store.all_artifacts():
        aid = art["artifact_id"]
        kind = art["kind"]
        if kind == "legacy_import":
            pass
        occs = [o for o in store.get_occurrences(aid)
                if o["occurrence_key"] not in drop_occ_keys]
        if kind == "mixture":
            md = json.loads(art.get("metadata") or "{}")
            shard_ids = md.get("shard_ids", [])
            shard_actions = []
            for sid in shard_ids:
                if not store.get_artifact(sid):
                    s_act = "unresolved"
                else:
                    s_act = _shard_action(store, planner, sid)["action"]
                shard_actions.append({"shard": sid, "alias": aliases.get(sid), "action": s_act})
            overall = "keep" if all(s["action"] == "keep" for s in shard_actions) else "rewrite"
            artifacts_out.append({
                "artifact": aid, "alias": aliases.get(aid), "kind": kind,
                "action": overall, "shards": shard_actions,
            })
            continue
        if kind == "checkpoint":
            continue
        if kind == "shard":
            sa = _shard_action(store, planner, aid)
            artifacts_out.append({
                "artifact": aid, "alias": aliases.get(aid), "kind": kind,
                "action": sa["action"], "reason": sa.get("reason"),
                "layout": json.loads(art.get("metadata") or "{}").get("layout"),
            })
            if sa["action"] == "unresolved":
                unresolved.append({
                    "artifact": aid, "alias": aliases.get(aid), "kind": kind,
                    "locator": (f"ordinal:{sa['ordinal']}"
                                if sa.get("ordinal") is not None else None),
                    "occurrence": None, "action": "unresolved",
                    "reason": sa.get("reason"),
                    "failing_link": sa.get("failing_link"),
                })
            continue
        if not occs:
            continue
        # JSONL artifact kinds: generated, selection, release, copy_recovered,
        # sanitized, legacy_import, shard-like.
        act_list = []
        artifact_bytes = 0
        line_bytes = []
        if art.get("path") and Path(art["path"]).exists():
            for line in Path(art["path"]).read_bytes().splitlines(keepends=True):
                line_bytes.append(len(line))
        for occ in occs:
            occ_key = occ["occurrence_key"]
            if occ_key in planner.promotions:
                prom = planner.promotions[occ_key]
                act = {"action": "promote", "reason": prom.get("reason"),
                       "for_child": prom.get("for_child")}
            else:
                act = planner.action(occ_key)
            try:
                line_no = int(str(occ["locator"]).split(":")[-1])
                nbytes = line_bytes[line_no - 1] if 0 < line_no <= len(line_bytes) else 0
            except Exception:
                nbytes = 0
            row = {
                "artifact": aid, "alias": aliases.get(aid), "kind": kind,
                "locator": occ["locator"], "occurrence": occ["occurrence_key"],
                "action": act["action"], "reason": act.get("reason"),
                "bytes": nbytes,
            }
            if act.get("target_occurrence"):
                row["target_occurrence"] = act["target_occurrence"]
                row["target_artifact"] = (store.get_occurrence(act["target_occurrence"]) or {}).get("artifact_id")
            if act["action"] == "unresolved":
                row["failing_link"] = act.get("failing_link")
                unresolved.append(row)
            if act["action"] != "keep":
                artifact_bytes += 1
            record_rows.append(row)
            act_list.append(act)
        if any(a["action"] == "unresolved" for a in act_list):
            a_action = "unresolved"
        elif all(a["action"] in ("retire",) for a in act_list):
            a_action = "retire"
        elif act_list and all(a["action"] == "re-source" for a in act_list):
            a_action = "re-source"
        elif any(a["action"] == "re-source" for a in act_list):
            a_action = "rewrite"
        elif any(a["action"] in ("retire", "re-source") for a in act_list):
            a_action = "rewrite"
        else:
            a_action = "keep"
        artifacts_out.append({
            "artifact": aid, "alias": aliases.get(aid), "kind": kind,
            "action": a_action,
        })
    # Add promotion rows (record actions) not already emitted with their
    # source-revision artifact row.
    emitted_occ = {r["occurrence"] for r in record_rows}
    for occ_key, prom in planner.promotions.items():
        if occ_key in emitted_occ:
            continue
        occ = store.get_occurrence(occ_key)
        if not occ:
            continue
        row = {
            "artifact": occ["artifact_id"], "alias": aliases.get(occ["artifact_id"]),
            "kind": (store.get_artifact(occ["artifact_id"]) or {}).get("kind"),
            "locator": occ["locator"], "occurrence": occ_key,
            "action": "promote", "reason": prom["reason"],
            "for_child": prom.get("for_child"),
        }
        record_rows.append(row)
    # Counts over release/generated/selection record rows and shard artifacts
    # (promotion included once).  Source-revision and shard internals are not
    # double counted.
    counts = Counter()
    for row in record_rows:
        if row.get("kind") == "shard":
            continue
        if row.get("action") == "promote":
            counts["promote"] += 1
        elif row.get("kind") in ("release", "generated", "selection",
                                "copy_recovered", "sanitized", "legacy_import"):
            counts[row["action"]] += 1
    shards_rewritten_by_layout = Counter()
    for art in artifacts_out:
        if art["kind"] == "shard":
            counts[art["action"]] += 1
            if art["action"] == "rewrite":
                shards_rewritten_by_layout[art.get("layout") or "unspecified"] += 1
    bytes_rewrite = sum(
        r.get("bytes", 0) for r in record_rows
        if r.get("action") in ("retire", "re-source")
        and r.get("kind") in ("release", "generated", "selection",
                              "copy_recovered", "sanitized", "legacy_import")
    )
    # Checkpoints summary (steps and first exposure, no counts while off).
    ckpt_summaries = []
    if run_checkpoints:
        for cid in run_checkpoints:
            ckpt_summaries.append(checkpoint_summary(store, cid, request, ext))
    else:
        for row in store.conn.execute("SELECT checkpoint_id FROM checkpoints ORDER BY checkpoint_id"):
            ckpt_summaries.append(checkpoint_summary(store, row["checkpoint_id"], request, ext))

    return {
        "request": request.to_dict(),
        "members_expanded": list(request.member_names),
        "artifacts": artifacts_out,
        "record_actions": record_rows,
        "unresolved": unresolved,
        "checkpoints": ckpt_summaries,
        "counts": dict(counts),
        "records_removed": sum(
            1 for r in record_rows
            if r["action"] == "retire"
            and r.get("kind") in ("release", "generated", "selection",
                                  "copy_recovered", "sanitized", "legacy_import")
        ),
        "bytes_to_rewrite": bytes_rewrite,
        "shards_rewritten_by_layout": dict(shards_rewritten_by_layout),
        "published_models": [],  # published-model extension off (1.4)
        "notes": [
            "published-model extension is off: no published models are listed (4.3, 1.4)",
            "exposure-count extension is off: each checkpoint gives steps and first exposure and no count (2.4)",
        ],
    }


def apply_report_to_records(report: dict, records_by_occurrence: dict[str, dict],
                            *, artifact_id: str | None = None) -> list[dict]:
    """Stand-in for the team's builder: produce the successor record list from
    the source records according to the report's actions (4.4)."""
    out = []
    # Keep/re-source/promote rows in release order; retire rows are removed.
    for row in report["record_actions"]:
        if artifact_id is not None and row["artifact"] != artifact_id:
            continue
        act = row["action"]
        if act in ("keep",):
            rec = records_by_occurrence.get(row["occurrence"])
            if rec is not None:
                out.append(rec)
        elif act == "re-source":
            target = row.get("target_occurrence")
            rec = records_by_occurrence.get(target) if target else None
            if rec is not None:
                out.append(rec)
        elif act == "promote":
            # promote is a source record; it is used through re-source above,
            # not appended as a release row unless named by the release order.
            continue
        elif act == "retire":
            continue
        elif act == "unresolved":
            rec = records_by_occurrence.get(row["occurrence"])
            if rec is not None:
                out.append(rec)
    return out


def restart_points(store: Store, request: WithdrawRequest,
                   extensions: ExtensionConfig | None = None,
                   *, run_id: str | None = None,
                   checkpoint_ids: list[str] | None = None,
                   corrected_traces: dict[int, list[dict]] | None = None,
                   segment_id_for_exact: str | None = None) -> dict:
    """The exposure-free and exact-rerun restart points (4.3, Decision 23)."""
    ext = extensions or ExtensionConfig()
    if checkpoint_ids is None:
        if run_id:
            checkpoint_ids = [
                r["checkpoint_id"] for r in store.conn.execute(
                    "SELECT checkpoint_id FROM checkpoints WHERE run_id=? ORDER BY step",
                    (run_id,),
                )
            ]
        else:
            checkpoint_ids = [
                r["checkpoint_id"] for r in store.conn.execute(
                    "SELECT checkpoint_id FROM checkpoints ORDER BY step"
                )
            ]
    # Exposure-free: last checkpoint whose history is completely traced and
    # whose proof holds (does not contain), i.e. no exposure.
    clean_candidates = []
    lineage_steps = []
    for cid in checkpoint_ids:
        hist, gaps = checkpoint_history(store, cid, with_gaps=True)
        if hist:
            lineage_steps.append((min(h["step"] for h in hist), cid))
        ans = answer_checkpoint(store, cid, request, ext)
        if ans.kind == AnswerKind.DOES_NOT_CONTAIN and not gaps:
            clean_candidates.append((len(hist), hist[-1]["step"] if hist else 0, cid))
    if clean_candidates:
        clean_candidates.sort()
        exposure_free = {"kind": "checkpoint", "checkpoint": clean_candidates[-1][2],
                         "proven": True}
    else:
        first_step = min(lineage_steps)[0] if lineage_steps else 1
        exposure_free = {
            "kind": "from_scratch", "proven": False,
            "first_step_of_lineage": first_step,
            "note": "no exposure-free restart is proven; restart from scratch on the corrected mixture (4.3)",
        }
    # Exact-rerun: only for seeded runs; otherwise phase start as assumption.
    exact = {"kind": "phase_start", "assumed": True,
             "note": "no step comparison is possible for an unseeded run (4.3)"}
    if segment_id_for_exact:
        seg = store.get_segment(segment_id_for_exact)
        if seg:
            try:
                settings = json.loads(seg["settings_json"]) if seg.get("settings_json") else None
            except Exception:
                settings = None
            seed = seg.get("seed")
            if settings is None:
                settings = {}
            seeded = seed is not None or ("random_seed" in settings)
            if not seeded:
                exact = {"kind": "phase_start", "assumed": True,
                         "note": "no step comparison is possible for an unseeded run (4.3)"}
            elif corrected_traces is not None:
                first_diff = None
                first_step = int(seg["step_start"])
                last_step = int(seg["step_end"])
                for step in range(first_step, last_step + 1):
                    hist = store.get_trace(seg["run_id"], step)
                    hist_rows = (hist or {}).get("rows", [])
                    corr = corrected_traces.get(step, [])
                    norm_hist = sorted(
                        (r["sample_index"], r["shard_id"], r["ordinal"],
                         r["token_start"], r["token_end"]) for r in hist_rows
                    )
                    norm_corr = sorted(
                        (r["sample_index"], r["shard_id"], r["ordinal"],
                         r["token_start"], r["token_end"]) for r in corr
                    )
                    if norm_hist != norm_corr:
                        first_diff = step
                        break
                if first_diff is None:
                    exact = {"kind": "phase_start", "assumed": True,
                             "note": "no step differed in the compared range; phase start as assumption"}
                else:
                    exact = {"kind": "exact-rerun", "step": first_diff,
                             "seeded": True}
            else:
                exact = {"kind": "phase_start", "assumed": True,
                         "note": "corrected order not supplied; phase start reported as assumption (4.3)"}
    # Published checkpoints carrying exposure (4.3).
    affected_checkpoints = []
    for cid in checkpoint_ids:
        ans = answer_checkpoint(store, cid, request, ext)
        if ans.kind in (AnswerKind.CONTAINS, AnswerKind.MAY_CONTAIN):
            affected_checkpoints.append({"checkpoint": cid, "answer": ans.kind.value})
    return {
        "exposure_free_restart": exposure_free,
        "exact_rerun_restart": exact,
        "published_models": [],  # published-model extension off
        "affected_checkpoints": affected_checkpoints,
    }
