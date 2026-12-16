"""The coverage proof (Section 2.2, SONNET55-1).

`coverage.prove(artifact, request)` walks the artifact's ancestor closure on
demand from the evidence store and returns a proof object or the first failing
link.  "The answer type has no way to build 'does not contain' except from a
proof."

Conditions (a) to (g), and (h) only when the generating-model extension is on
(off in the proposed first build; while off a negative past a generation edge
carries "generating-model exposure not assessed").
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .answers import Answer, AnswerKind, CoverageProof, _seal_proof
from .errors import LoudCheckError
from .requests import ExtensionConfig, WithdrawRequest
from .store import Store


PROCESS_EVIDENCE_NOTE = (
    "parent list is process evidence (what the harness handed the job and what "
    "the output states it used), not proof that the output depends on the source"
)
GEN_NOT_ASSESSED_NOTE = "generating-model exposure not assessed"


@dataclass
class _Result:
    # kind: contains | clean | weak | failure
    kind: str
    chain: list = field(default_factory=list)
    failing_link: dict | None = None
    generation_edges: list = field(default_factory=list)
    harness_log_entries: list = field(default_factory=list)
    origins: list = field(default_factory=list)

    def merge_meta(self, other: "_Result"):
        for g in other.generation_edges:
            if g not in self.generation_edges:
                self.generation_edges.append(g)
        for e in other.harness_log_entries:
            if e not in self.harness_log_entries:
                self.harness_log_entries.append(e)


class Analyzer:
    def __init__(self, store: Store, request: WithdrawRequest,
                 extensions: ExtensionConfig | None = None):
        self.store = store
        self.request = request
        self.extensions = extensions or ExtensionConfig()
        self._memo: dict[str, _Result] = {}
        self._map_notes: list[dict] = []

    # ------------------------------------------------------------------
    def is_source_origin(self, occ: dict) -> str | None:
        return self.request.source_contains(occ)

    def _log_info(self, log: dict) -> dict:
        entries = log.get("entries_parsed") or {}
        info = {
            "log_id": log.get("log_id"),
            "job_id": entries.get("job_id", log.get("job_id")),
            "log_digest": log.get("log_digest"),
            "reads": entries.get("reads", []),
            "input_scope": entries.get("input_scope", []),
            "used": entries.get("used", []),
        }
        if "model" in entries:
            info["model"] = entries.get("model")
        if "model_present" in entries:
            info["model_present"] = entries.get("model_present")
        return info

    def check_generation_h(self, edge: dict,
                           used_parent_keys=None, in_scope_parent_keys=None,
                           all_parent_keys=None) -> tuple[bool, dict | None]:
        """Condition 2.2(h), applied only while generating_model_rule is on.

        The generating model comes from the stored harness log, never from the
        job's own statement.  Allowed: model 'none', or a registered checkpoint
        whose own answer for the requested source is does not contain.
        Otherwise may contain naming the model, or (entry missing) the job and
        the missing model entry.
        """
        if not self.extensions.generating_model_rule:
            return True, None
        log = self.store.get_harness_log(edge.get("harness_log_id"))
        entries = (log or {}).get("entries_parsed") or {}
        job_id = entries.get("job_id", (log or {}).get("job_id"))
        has_model = (
            log is not None
            and "model" in entries
            and entries.get("model_present", True) is not False
            and entries.get("model") is not None
        )
        if not has_model:
            reason = (
                f"harness log for job {job_id} has no model entry: may contain "
                f"naming {job_id} and missing model entry (2.2(h), L11)"
            )
            return False, {
                "condition": "h", "edge": edge["edge_id"], "job": job_id,
                "model": None, "model_kind": "missing", "reason": reason,
            }
        model = entries.get("model")
        if model == "none":
            return True, None
        ck = self.store.get_checkpoint(str(model))
        if ck is None:
            reason = (
                f"generating model {model!r} has no registered checkpoint "
                f"history: may contain (2.2(h), L11)"
            )
            return False, {
                "condition": "h", "edge": edge["edge_id"], "job": job_id,
                "model": str(model), "model_kind": "unregistered",
                "reason": reason,
            }
        from .checkpoints import answer_checkpoint
        ans = answer_checkpoint(self.store, str(model), self.request,
                                self.extensions)
        if ans.kind == AnswerKind.DOES_NOT_CONTAIN:
            return True, None
        model_s = str(model)
        if model_s.startswith("ck") and model_s[2:].isdigit():
            disp = f"checkpoint {model_s[2:]} ({model_s})"
        else:
            disp = f"checkpoint {model_s}"
        reason = (
            f"generating model {disp} answers {ans.kind.value} for source "
            f"{self.request.source_name}: may contain (2.2(h), L11)"
        )
        return False, {
            "condition": "h", "edge": edge["edge_id"], "job": job_id,
            "model": model_s, "model_kind": "registered_checkpoint",
            "model_answer": ans.kind.value, "reason": reason,
        }

    def _candidate_info(self, parent_keys: list[str]) -> list[dict]:
        out = []
        for pk in parent_keys:
            occ = self.store.get_occurrence(pk)
            if not occ:
                out.append({"occurrence": pk, "missing": True})
                continue
            entry = {
                "occurrence": pk,
                "artifact": occ["artifact_id"],
                "locator": occ["locator"],
            }
            member = self.is_source_origin(occ)
            if member:
                entry["member"] = member
            row = self.store.conn.execute(
                "SELECT s.name AS source, m.name AS member FROM sources s "
                "JOIN source_members m ON m.source_id = s.source_id "
                "WHERE m.artifact_id = ? LIMIT 1",
                (occ["artifact_id"],),
            ).fetchone()
            if row:
                entry["source"] = row["source"]
                entry.setdefault("member", row["member"])
            out.append(entry)
        return out

    def _check_generation_bound(self, edge: dict, used_parent_keys: list[str],
                                in_scope_parent_keys: list[str],
                                all_parent_keys: list[str]) -> tuple[bool, str, dict | None]:
        """Condition (g): bound established from stored harness log, which
        lists no record outside the edge's input scope (3.3, Decision 13)."""
        log = self.store.get_harness_log(edge.get("harness_log_id"))
        job_id = None
        if log is not None:
            entries = log.get("entries_parsed") or {}
            job_id = entries.get("job_id", log.get("job_id"))
        if not edge.get("bound_established"):
            return False, "generation edge upper bound marked not established", {
                "condition": "g", "edge": edge["edge_id"], "job": job_id,
                "reason": "upper bound not established (2.2(g), L8)",
            }
        if log is None or not (log.get("entries_parsed")):
            return False, "generation edge harness log missing", {
                "condition": "g", "edge": edge["edge_id"], "job": job_id,
                "reason": "harness log missing (2.2(g), L8)",
            }
        entries = log["entries_parsed"]
        scope = set(entries.get("input_scope", []))
        reads = list(entries.get("reads", []))
        used_log = list(entries.get("used", []))
        job_id = entries.get("job_id", job_id)
        if not scope:
            return False, "harness log has empty input scope", {
                "condition": "g", "edge": edge["edge_id"], "job": job_id,
                "reason": "harness log input scope empty",
            }
        if any(r not in scope for r in reads):
            outside = [r for r in reads if r not in scope]
            return False, "harness log lists a read outside hand-off", {
                "condition": "g", "edge": edge["edge_id"], "job": job_id,
                "reads_outside_scope": outside,
                "reason": "harness log lists a read outside the job's hand-off (2.2(g), L8)",
            }
        # Every named parent must lie inside the job's input scope (3.3).
        for pk in used_parent_keys + in_scope_parent_keys:
            if pk not in scope:
                return False, "named parent outside harness input scope", {
                    "condition": "g", "edge": edge["edge_id"], "job": job_id,
                    "parent": pk,
                    "reason": "named parent lies outside the job's input scope (3.3)",
                }
        # Every handed input in the stored log's input_scope must be accounted
        # for in the edge's parent list (used/chosen or in_scope_only).  A job
        # handed a record that the edge omits cannot prove absence of it.
        accounted = set(used_parent_keys) | set(in_scope_parent_keys)
        unaccounted = sorted(scope - accounted)
        if unaccounted:
            return False, "harness log hands records not accounted for by edge parents", {
                "condition": "g", "edge": edge["edge_id"], "job": job_id,
                "unaccounted_handed_records": unaccounted,
                "reason": (f"harness log for job {job_id} lists handed input "
                           f"{unaccounted} as unaccounted handed record not in "
                           f"edge parents (2.2(g), L8)"),
            }
        # Log used/reads consistency: the log's used records must equal the
        # edge's used/chosen parents and must have been recorded as read.
        used_set = set(used_log)
        parent_used = set(used_parent_keys)
        if used_set != parent_used:
            return False, "harness log used records disagree with edge used parents", {
                "condition": "g", "edge": edge["edge_id"], "job": job_id,
                "log_used": sorted(used_set),
                "edge_used": sorted(parent_used),
                "reason": (f"harness log for job {job_id} lists used records "
                           f"{sorted(used_set)} that disagree with edge used "
                           f"parents {sorted(parent_used)} (2.2(g), L8)"),
            }
        used_not_read = sorted(used_set - set(reads))
        if used_not_read:
            return False, "harness log used records not listed as read", {
                "condition": "g", "edge": edge["edge_id"], "job": job_id,
                "used_not_read": used_not_read,
                "reason": (f"harness log for job {job_id} lists used record "
                           f"{used_not_read} not recorded as read (2.2(g), L8)"),
            }
        return True, "", None

    # ------------------------------------------------------------------
    def eval_occurrence(self, occurrence_key: str) -> _Result:
        if occurrence_key in self._memo:
            return self._memo[occurrence_key]
        occ = self.store.get_occurrence(occurrence_key)
        if not occ:
            res = _Result("failure", failing_link={
                "condition": "c", "occurrence": occurrence_key,
                "reason": "occurrence absent",
            })
            self._memo[occurrence_key] = res
            return res
        member = self.is_source_origin(occ)
        if member is not None:
            res = _Result(
                "contains",
                chain=[{
                    "occurrence": occurrence_key,
                    "artifact": occ["artifact_id"],
                    "locator": occ["locator"],
                    "origin": "source_revision",
                    "source_member": member,
                }],
                origins=[member],
            )
            self._memo[occurrence_key] = res
            return res
        art = self.store.get_artifact(occ["artifact_id"])
        edges = self.store.get_edges_for_child(occurrence_key)
        if not edges:
            if art and art["kind"] == "source_revision":
                res = _Result("clean", origins=[occ["artifact_id"]])
            else:
                res = _Result("failure", failing_link={
                    "condition": "a",
                    "occurrence": occurrence_key,
                    "artifact": occ["artifact_id"],
                    "locator": occ["locator"],
                    "reason": "occurrence has no recorded chain back to an ingested source revision",
                })
            self._memo[occurrence_key] = res
            return res

        results = []
        for edge in edges:
            results.append(self.eval_edge(occurrence_key, edge))
        # A recorded chain showing contains wins over a failed condition
        # elsewhere (Decision 20, 2.2 closing paragraph).
        for r in results:
            if r.kind == "contains":
                self._memo[occurrence_key] = r
                return r
        # Otherwise first failure, then weak, then clean.
        for r in results:
            if r.kind == "failure":
                self._memo[occurrence_key] = r
                return r
        for r in results:
            if r.kind == "weak":
                self._memo[occurrence_key] = r
                return r
        combined = _Result("clean", origins=[])
        for r in results:
            combined.merge_meta(r)
            for o in r.origins:
                if o not in combined.origins:
                    combined.origins.append(o)
        self._memo[occurrence_key] = combined
        return combined

    def eval_edge(self, child_key: str, edge: dict) -> _Result:
        label = edge.get("label")
        parents = self.store.get_edge_parents(edge["edge_id"])
        parent_by_key = {p["parent_key"]: p for p in parents}
        meta = _Result("clean")
        meta.harness_log_entries = []
        meta.generation_edges = []
        if edge.get("generation"):
            log = self.store.get_harness_log(edge.get("harness_log_id"))
            if log is not None:
                meta.harness_log_entries.append(self._log_info(log))
            job = None
            if log is not None:
                job = (log.get("entries_parsed") or {}).get("job_id", log.get("job_id"))
            meta.generation_edges.append({
                "edge": edge["edge_id"], "job": job, "transform": edge["transform_name"],
            })

        if label == "unknown":
            return _Result("weak", failing_link={
                "condition": "b", "edge": edge["edge_id"],
                "reason": "evidence level 'unknown' decides nothing (3.2)",
            }, generation_edges=meta.generation_edges,
                harness_log_entries=meta.harness_log_entries)
        if label not in ("observed", "mapped", "recovered", "candidates", "file-level"):
            return _Result("weak", failing_link={
                "condition": "b", "edge": edge["edge_id"],
                "reason": f"unknown evidence label {label!r}",
            })

        mode = edge.get("parent_mode", "all")
        if mode == "any":
            active = [p for p in parents if p["role"] == "chosen"]
            if not active:
                active = [p for p in parents if p["role"] == "used"]
        else:
            active = [p for p in parents if p["role"] in ("used", "chosen")]
        in_scope = [p for p in parents if p["role"] == "in_scope_only"]
        alternatives = [p for p in parents if p["role"] == "alternative"]

        # File-level: cannot decide a record-level request (table 3.2).  If the
        # source is touched through a parent it is a weak link to that source;
        # if all parents belong elsewhere it is clean of the requested source.
        if label == "file-level":
            touched = False
            clean_other = True
            clean_prs = []
            for p in active + in_scope:
                pr = self.eval_occurrence(p["parent_key"])
                if pr.kind in ("contains", "weak"):
                    touched = True
                    clean_other = False
                elif pr.kind == "failure":
                    return pr
                else:
                    clean_prs.append(pr)
            emeta = {}
            try:
                emeta = json.loads(edge.get("metadata") or "{}")
            except Exception:
                emeta = {}
            file_family = emeta.get("file_family")
            edge_source = emeta.get("source")
            if not touched and file_family:
                if edge_source == self.request.source_name:
                    touched = True
                    clean_other = False
            if touched:
                reason = "file-level link cannot decide a record-level request (3.2)"
                if file_family:
                    reason = (f"file-level link to source {edge_source or self.request.source_name} "
                              f"via file family {file_family}; individual parent unresolved; "
                              f"scope needing review: {file_family}")
                return _Result("weak", failing_link={
                    "condition": "b", "edge": edge["edge_id"],
                    "child": child_key, "label": "file-level",
                    "file_family": file_family,
                    "scope_needing_review": file_family,
                    "reason": reason,
                }, generation_edges=meta.generation_edges,
                    harness_log_entries=meta.harness_log_entries)
            res = _Result("clean", origins=[],
                          generation_edges=list(meta.generation_edges),
                          harness_log_entries=list(meta.harness_log_entries))
            for pr in clean_prs:
                res.merge_meta(pr)
            return res

        # A non-file-level edge with no active parents has no recorded parent
        # chain back to an ingested source revision (condition 2.2(a)); it
        # cannot prove absence.  File-level metadata semantics are preserved
        # above.
        if not active and label != "file-level":
            return _Result("weak", failing_link={
                "condition": "a", "edge": edge["edge_id"],
                "child": child_key, "label": label,
                "reason": "edge has no active parent chain (condition 2.2(a)); missing parent chain",
            }, generation_edges=meta.generation_edges,
                harness_log_entries=meta.harness_log_entries)

        if label == "candidates":
            # Candidates: may contain for each candidate's source; for
            # identical twins all in the requested source it decides contains.
            contains = []
            clean = []
            for p in active:
                pr = self.eval_occurrence(p["parent_key"])
                if pr.kind == "contains":
                    contains.append((p, pr))
                elif pr.kind == "weak":
                    res = _merge_meta(_Result("weak", failing_link=pr.failing_link), meta)
                    res.merge_meta(pr)
                    return res
                elif pr.kind == "failure":
                    return _merge_meta(pr, meta)
                else:
                    clean.append((p, pr))
            if contains and not clean:
                chain = []
                res = _merge_meta(_Result("contains", chain=[]), meta)
                for p, pr in contains:
                    chain.extend(pr.chain)
                    res.merge_meta(pr)
                res.chain = chain
                return res
            if contains and clean:
                parent_keys = [p["parent_key"] for p in active]
                entries = self._candidate_info(parent_keys)
                return _Result("weak", failing_link={
                    "condition": "b", "edge": edge["edge_id"], "label": "candidates",
                    "candidate_keys": parent_keys,
                    "candidates": entries,
                    "sources": sorted({e["source"] for e in entries if e.get("source")}),
                    "reason": "candidate parents include another source: may contain for the requested source",
                }, generation_edges=meta.generation_edges,
                    harness_log_entries=meta.harness_log_entries)
            res = _merge_meta(_Result("clean"), meta)
            for p, pr in clean:
                res.merge_meta(pr)
            return res

        # observed / mapped / recovered
        parent_results: list[tuple[dict, _Result]] = []
        for p in active:
            pr = self.eval_occurrence(p["parent_key"])
            parent_results.append((p, pr))

        # In-scope-only handed records: a source named only in scope gives
        # "may contain" for that source, never contains (Decision 25).
        scope_touching = []
        for p in in_scope:
            pr = self.eval_occurrence(p["parent_key"])
            if pr.kind in ("contains", "weak"):
                scope_touching.append((p, pr))
            elif pr.kind == "failure":
                return _merge_meta(pr, meta)

        # Contains through a used/chosen parent.
        for p, pr in parent_results:
            if pr.kind == "contains":
                chain = list(pr.chain)
                chain.append({
                    "edge": edge["edge_id"],
                    "transform": edge["transform_name"],
                    "version": edge["transform_version"],
                    "label": label,
                    "parent_mode": mode,
                    "generation": bool(edge.get("generation")),
                    "child": child_key,
                })
                res = _merge_meta(_Result("contains", chain=chain), meta)
                res.merge_meta(pr)
                return res

        # Failures or weak links propagate.
        for p, pr in parent_results:
            if pr.kind == "failure":
                return _merge_meta(pr, meta)
        for p, pr in parent_results:
            if pr.kind == "weak":
                res = _merge_meta(_Result("weak", failing_link=pr.failing_link), meta)
                res.merge_meta(pr)
                return res

        if scope_touching:
            log = self.store.get_harness_log(edge.get("harness_log_id"))
            job = None
            if log is not None:
                job = (log.get("entries_parsed") or {}).get("job_id", log.get("job_id"))
            return _Result("weak", failing_link={
                "condition": "g", "edge": edge["edge_id"], "job": job,
                "child": child_key,
                "reason": "record was handed in scope only, not used: may contain for its source (Decision 25)",
            }, generation_edges=meta.generation_edges,
                harness_log_entries=meta.harness_log_entries)

        # Generation bound condition (g) for a source the edge does not name.
        if edge.get("generation"):
            used_keys = [p["parent_key"] for p in active]
            scope_keys = [p["parent_key"] for p in in_scope]
            ok, _msg, link = self._check_generation_bound(
                edge, used_keys, scope_keys, [p["parent_key"] for p in parents]
            )
            if not ok:
                return _Result("weak", failing_link=link,
                               generation_edges=meta.generation_edges,
                               harness_log_entries=meta.harness_log_entries)
            if self.extensions.generating_model_rule:
                ok_h, link_h = self.check_generation_h(
                    edge,
                    [p["parent_key"] for p in active],
                    [p["parent_key"] for p in in_scope],
                    [p["parent_key"] for p in parents],
                )
                if not ok_h:
                    res = _Result(
                        "weak", failing_link=link_h,
                        generation_edges=list(meta.generation_edges),
                        harness_log_entries=list(meta.harness_log_entries),
                    )
                    for _p, pr in parent_results:
                        res.merge_meta(pr)
                    return res
            res = _Result("clean", origins=[],
                          generation_edges=list(meta.generation_edges),
                          harness_log_entries=list(meta.harness_log_entries))
            for _p, pr in parent_results:
                res.merge_meta(pr)
            return res

        # Mapped edge: a publisher's pointer never establishes a bound for a
        # source it does not name (Decision 13, Section 12 change 9).
        if label == "mapped":
            return _Result("weak", failing_link={
                "condition": "g", "edge": edge["edge_id"],
                "reason": "mapped edge has no established upper bound for a source it does not name",
            }, generation_edges=meta.generation_edges,
                harness_log_entries=meta.harness_log_entries)

        # Non-generation deterministic/copy/selection edge: clean of the
        # requested source if all used parents are clean.
        res = _Result("clean", origins=[])
        for p, pr in parent_results:
            res.merge_meta(pr)
        return _merge_meta(res, meta)

    # ------------------------------------------------------------------
    def check_artifact_maps(self, artifact_id: str, artifact: dict) -> list[dict]:
        """Condition (f) and the shard "own record" rule for shard artifacts.

        Returns a list of failing links (empty when maps agree)."""
        if artifact["kind"] != "shard":
            return []
        maps = self.store.get_maps(artifact_id)
        if not maps:
            return [{"condition": "record_missing", "artifact": artifact_id,
                     "reason": "shard occurrence map missing"}]
        fails = []
        for m in maps:
            rows = self.store.get_map_rows(m["map_id"])
            if m["derivation_mode"] in ("position", "token_matching"):
                allowed = {"recovered", "candidates", "unknown"}
                if m["label"] not in allowed:
                    fails.append({
                        "condition": "f", "artifact": artifact_id,
                        "map_id": m["map_id"], "map_namespace": m["map_namespace"],
                        "reason": (
                            f"map label {m['label']!r} is stronger than derivation "
                            f"mode {m['derivation_mode']!r} allows (2.2(f))"
                        ),
                    })
                    continue
                if m["verification"] != "passed":
                    # failed or not run gives unknown only
                    bad = [r for r in rows if r["label"] != "unknown"]
                    if bad or m["label"] != "unknown":
                        fails.append({
                            "condition": "f", "artifact": artifact_id,
                            "map_id": m["map_id"],
                            "reason": "unverified map carries a link stronger than unknown (2.2(f))",
                        })
                        continue
                for r in rows:
                    if r["label"] not in allowed:
                        fails.append({
                            "condition": "f", "artifact": artifact_id,
                            "map_id": m["map_id"], "ordinal": r["ordinal"],
                            "reason": (
                                f"map row label {r['label']!r} is stronger than "
                                f"derivation mode {m['derivation_mode']!r} allows"
                            ),
                        })
                        break
                if m["verification"] == "passed" and any(r["label"] == "unknown" for r in rows):
                    # A passed verification labels every document; unknown rows
                    # on a passed map are a malformed label.
                    pass
        return fails

    # ------------------------------------------------------------------
    def _active_map(self, artifact_id: str):
        maps = self.store.get_maps(artifact_id)
        if not maps:
            return None, None
        wrapper = [m for m in maps if m["map_namespace"] == "wrapper"]
        m = wrapper[0] if wrapper else maps[0]
        rows = {r["ordinal"]: r for r in self.store.get_map_rows(m["map_id"])}
        return m, rows

    def eval_shard_occurrence(self, occ: dict, m: dict, rows: dict,
                              map_fails: list[dict]) -> _Result:
        ordinal = occ.get("ordinal")
        if ordinal is None:
            # locator ordinal:N
            try:
                ordinal = int(str(occ["locator"]).split(":")[-1])
            except Exception:
                ordinal = None
        if map_fails:
            first = map_fails[0]
            if first.get("condition") == "record_missing":
                return _Result("failure", failing_link=first)
            return _Result("weak", failing_link=first)
        if m is None or ordinal not in rows:
            return _Result("failure", failing_link={
                "condition": "f", "artifact": occ["artifact_id"],
                "reason": "shard occurrence map missing ordinal (2.2(f))",
            })
        row = rows[ordinal]
        label = row["label"]
        if m["verification"] != "passed" or label == "unknown":
            return _Result("weak", failing_link={
                "condition": "b", "artifact": occ["artifact_id"],
                "map_id": m["map_id"], "ordinal": ordinal,
                "reason": "tokenization link is unknown/not verified (3.3, 3.2)",
            })
        if label == "recovered":
            pk = row["occurrence_key"]
            pr = self.eval_occurrence(pk) if pk else _Result("failure", failing_link={
                "condition": "a", "artifact": occ["artifact_id"],
                "reason": "recovered map row has no occurrence",
            })
            if pr.kind == "contains":
                chain = list(pr.chain)
                chain.append({
                    "shard": occ["artifact_id"], "ordinal": ordinal,
                    "token_start": row["token_start"], "token_end": row["token_end"],
                    "label": label, "edge": "tokenization",
                    "occurrence": pk,
                })
                res = _Result("contains", chain=chain)
                res.merge_meta(pr)
                return res
            if pr.kind == "clean":
                res = _Result("clean")
                res.merge_meta(pr)
                return res
            return pr
        if label == "candidates":
            cands = json.loads(row["candidate_keys"]) if row.get("candidate_keys") else []
            if not cands:
                return _Result("weak", failing_link={
                    "condition": "b", "artifact": occ["artifact_id"],
                    "map_id": m["map_id"], "ordinal": ordinal,
                    "reason": "candidates map row has no candidate set",
                })
            contains = []
            clean = []
            for ck in cands:
                pr = self.eval_occurrence(ck)
                if pr.kind == "contains":
                    contains.append((ck, pr))
                elif pr.kind == "weak":
                    return pr
                elif pr.kind == "failure":
                    return pr
                else:
                    clean.append(ck)
            if contains and not clean:
                chain = []
                for ck, pr in contains:
                    chain.extend(pr.chain)
                chain.append({
                    "shard": occ["artifact_id"], "ordinal": ordinal,
                    "token_start": row["token_start"], "token_end": row["token_end"],
                    "label": label, "candidate_keys": cands,
                    "edge": "tokenization",
                })
                res = _Result("contains", chain=chain)
                for ck, pr in contains:
                    res.merge_meta(pr)
                return res
            if contains and clean:
                return _Result("weak", failing_link={
                    "condition": "b", "artifact": occ["artifact_id"],
                    "map_id": m["map_id"], "ordinal": ordinal,
                    "candidate_keys": cands,
                    "candidates": self._candidate_info(cands),
                    "reason": "candidate parents include another source: may contain (3.2)",
                })
            res = _Result("clean")
            for ck in clean:
                res.merge_meta(self.eval_occurrence(ck))
            return res
        return _Result("weak", failing_link={
            "condition": "b", "artifact": occ["artifact_id"],
            "map_id": m["map_id"], "ordinal": ordinal,
            "reason": f"unknown map label {label!r}",
        })

    def _analyse_single(self, artifact_id: str, artifact: dict):
        self.store.loud_check_closure(artifact_id)
        map_fails = self.check_artifact_maps(artifact_id, artifact)
        if map_fails and map_fails[0]["condition"] == "record_missing":
            return "not_covered", None, map_fails, {"reason": "record missing"}

        occurrences = self.store.get_occurrences(artifact_id)
        if artifact["kind"] == "shard":
            m, rows = self._active_map(artifact_id)
            if m is None:
                return "not_covered", None, map_fails, {"reason": "record missing"}
            results = [self.eval_shard_occurrence(o, m, rows, map_fails)
                       for o in occurrences if o.get("ordinal") is not None
                       or str(o.get("locator", "")).startswith("ordinal:")]
        else:
            results = [self.eval_occurrence(o["occurrence_key"]) for o in occurrences]

        contains_results = [r for r in results if r.kind == "contains"]
        if contains_results:
            primary = contains_results[0]
            for other in contains_results[1:]:
                primary.merge_meta(other)
                for entry in other.chain:
                    if entry not in primary.chain:
                        primary.chain.append(entry)
            return "contains", primary, map_fails, {}

        failing: list[dict] = list(map_fails)
        for r in results:
            if r.kind in ("failure", "weak"):
                failing.append(r.failing_link)
        if failing:
            return "may_contain", None, map_fails, {"failing_link": failing[0]}

        gen_edges, log_entries, notes = [], [], []
        for r in results:
            for g in r.generation_edges:
                if g not in gen_edges:
                    gen_edges.append(g)
            for e in r.harness_log_entries:
                if e not in log_entries:
                    log_entries.append(e)
        return "clean", None, [], {
            "generation_edges": gen_edges,
            "harness_log_entries": log_entries,
            "notes": notes,
        }

    def analyse(self, artifact_id: str) -> tuple[str, _Result | None, list[dict], dict]:
        artifact = self.store.get_artifact(artifact_id)
        if not artifact:
            return "not_covered", None, [], {"reason": "not registered"}
        if artifact["kind"] == "mixture":
            # A mixture's answers follow its shard artifacts: contains if any
            # shard contains; else any not covered/failing/weak gives may
            # contain (a missing map downstream is may contain, Decision 21);
            # all clean gives does not contain.
            self.store.loud_check_closure(artifact_id)
            meta_meta = json.loads(artifact.get("metadata") or "{}")
            shard_ids = meta_meta.get("shard_ids", [])
            outcomes = []
            contains_res = []
            failing = []
            gen_edges, log_entries = [], []
            proof_scope = {"shards": list(shard_ids)}
            for sid in shard_ids:
                outcome, res, map_fails, meta = self.analyse(sid)
                outcomes.append((sid, outcome, res, map_fails, meta))
                if outcome == "contains" and res:
                    contains_res.append((sid, res))
                elif outcome in ("may_contain", "not_covered"):
                    link = (meta or {}).get("failing_link")
                    if link is None and map_fails:
                        link = map_fails[0]
                    if link is None:
                        link = {"condition": "a", "artifact": sid,
                                "reason": f"missing record: {meta.get('reason', 'record missing')}"}
                    failing.append(link)
                elif outcome == "clean":
                    proof = _make_proof(self.store, self, sid, self.request, meta)
                    gen_edges.extend(g for g in meta.get("generation_edges", []) if g not in gen_edges)
                    for e in meta.get("harness_log_entries", []):
                        if e not in log_entries:
                            log_entries.append(e)
            if contains_res:
                sid, res = contains_res[0]
                all_res = _Result("contains", chain=list(res.chain))
                for sid2, r2 in contains_res:
                    all_res.merge_meta(r2)
                    for entry in r2.chain:
                        if entry not in all_res.chain:
                            all_res.chain.append(entry)
                return "contains", all_res, [], {"shards": list(shard_ids)}
            if failing:
                return "may_contain", None, [], {"failing_link": failing[0],
                                                 "shards": list(shard_ids)}
            return "clean", None, [], {
                "generation_edges": gen_edges,
                "harness_log_entries": log_entries,
                "notes": [],
                "phase_scope": proof_scope,
            }
        return self._analyse_single(artifact_id, artifact)

def _merge_meta(res: _Result, meta: _Result) -> _Result:
    res.merge_meta(meta)
    return res


def _scope(request: WithdrawRequest, artifact_id: str) -> dict:
    return {
        "source": request.source_name,
        "members": list(request.member_names),
        "artifact": artifact_id,
    }


def _make_proof(store: Store, analyzer: Analyzer, artifact_id: str,
                request: WithdrawRequest, proof_meta: dict) -> CoverageProof:
    conds = ["a", "b", "c", "d", "f", "g"]
    if analyzer.extensions.generating_model_rule:
        conds.append("h")
    # Condition (h) is applied only when the generating-model extension is on;
    # while off, negatives past generation edges carry the not-assessed note.
    gen_edges = proof_meta.get("generation_edges", [])
    notes = []
    if gen_edges and not analyzer.extensions.generating_model_rule:
        notes.append(GEN_NOT_ASSESSED_NOTE)
    return _seal_proof(
        artifact_id=artifact_id,
        request=request.to_dict(),
        scope=_scope(request, artifact_id),
        conditions_checked=conds,
        harness_log_entries=proof_meta.get("harness_log_entries", []),
        generation_edges=gen_edges,
        notes=notes,
    )


def prove(store: Store, artifact_id: str, request: WithdrawRequest,
          extensions: ExtensionConfig | None = None) -> CoverageProof | dict:
    """Walk the ancestor closure; return a CoverageProof or the first failing
    link (2.2)."""
    analyzer = Analyzer(store, request, extensions)
    artifact = store.get_artifact(artifact_id)
    if not artifact:
        return {"condition": "not_covered", "reason": "not registered",
                "artifact": artifact_id}
    outcome, res, map_fails, meta = analyzer.analyse(artifact_id)
    if outcome == "not_covered":
        if map_fails:
            return map_fails[0]
        return {"condition": "not_covered", "reason": meta.get("reason", "record missing"),
                "artifact": artifact_id}
    if outcome == "contains":
        return {"condition": "contains", "artifact": artifact_id,
                "reason": "a recorded chain shows contains; absence is not claimed"}
    if outcome == "may_contain":
        link = meta.get("failing_link") or (map_fails[0] if map_fails else None)
        return link or {"condition": "a", "artifact": artifact_id,
                        "reason": "coverage proof failed"}
    return _make_proof(store, analyzer, artifact_id, request, meta)


def answer(store: Store, artifact_id: str, request: WithdrawRequest,
           extensions: ExtensionConfig | None = None) -> Answer:
    """Answer one artifact under a withdrawal request with one of the four
    answers of 2.1."""
    analyzer = Analyzer(store, request, extensions)
    artifact = store.get_artifact(artifact_id)
    if not artifact:
        return Answer.not_covered(artifact_id, reason="not registered")
    outcome, res, map_fails, meta = analyzer.analyse(artifact_id)
    scope = _scope(request, artifact_id)
    if outcome == "not_covered":
        return Answer.not_covered(artifact_id, reason=meta.get("reason", "record missing"))
    if outcome == "contains":
        chain = res.chain if res else []
        notes = []
        if any(c.get("generation") for c in chain) or res.generation_edges:
            notes.append(PROCESS_EVIDENCE_NOTE)
        return Answer.contains(artifact_id, chain=chain, notes=notes, scope=scope)
    if outcome == "may_contain":
        link = meta.get("failing_link") or (map_fails[0] if map_fails else None)
        reason = link.get("reason") if link else "coverage proof failed"
        return Answer.may_contain(artifact_id, failing_link=link, reason=reason,
                                  scope=scope)
    # clean -> does not contain only from proof
    proof = _make_proof(store, analyzer, artifact_id, request, meta)
    return Answer.does_not_contain(proof)
