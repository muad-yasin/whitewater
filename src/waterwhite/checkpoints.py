"""Checkpoint answers (Section 2.4, Decisions 12, 20, 22).

Three levels of evidence: eligible, consumed (read by a completed step, with
the first such step), inherited.  A checkpoint's "contains" states its basis
"whole-sample read assumed (F9, L9)" (where an operator note covers the sample,
the note is the basis).  "does not contain" needs every history step completely
traced on a verified Megatron version and the proof to hold over the records
its steps consumed.  "may contain" names the missing trace or failing condition.
"not covered" when the checkpoint's own record or run segment is missing or the
checkpoint was never registered.
"""
from __future__ import annotations

import json

from .answers import Answer, AnswerKind, _seal_proof
from .coverage import Analyzer, GEN_NOT_ASSESSED_NOTE, PROCESS_EVIDENCE_NOTE
from .requests import ExtensionConfig, WithdrawRequest
from .store import Store

BASIS = "whole-sample read assumed (F9, L9)"


def _active_map_rows(store: Store, shard_id: str):
    maps = store.get_maps(shard_id)
    if not maps:
        return None, {}
    wrapper = [m for m in maps if m["map_namespace"] == "wrapper"]
    m = wrapper[0] if wrapper else maps[0]
    return m, {r["ordinal"]: r for r in store.get_map_rows(m["map_id"])}


def checkpoint_history(store: Store, checkpoint_id: str, *,
                       with_gaps: bool = False):
    """Walk the checkpoint's own segment steps and its ancestors' steps.

    Returns the available steps, or (steps, gaps) with with_gaps=True.  A gap
    names a missing parent checkpoint, a cycle in the parent chain, or a
    missing ancestor segment; callers must not treat an incomplete history as
    a complete proof for absence (2.2(e), 2.4)."""
    out: list[dict] = []
    gaps: list[dict] = []
    seen = set()
    ck_id = checkpoint_id
    chain = []
    while ck_id:
        if ck_id in seen:
            gaps.append({
                "type": "cycle", "checkpoint": ck_id,
                "path": [c["checkpoint_id"] for c in chain] + [ck_id],
                "reason": f"cycle in checkpoint lineage at {ck_id}",
            })
            break
        seen.add(ck_id)
        ck = store.get_checkpoint(ck_id)
        if not ck:
            gaps.append({
                "type": "missing_parent_checkpoint", "checkpoint": ck_id,
                "from_checkpoint": chain[-1]["checkpoint_id"] if chain else None,
                "reason": f"missing parent checkpoint {ck_id}",
            })
            break
        chain.append(ck)
        ck_id = ck.get("parent_checkpoint_id")
    for ck in reversed(chain):
        seg = store.get_segment(ck["segment_id"])
        if not seg:
            gaps.append({
                "type": "missing_ancestor_segment",
                "checkpoint": ck["checkpoint_id"],
                "segment_id": ck["segment_id"],
                "reason": (f"missing segment {ck['segment_id']} for checkpoint "
                           f"{ck['checkpoint_id']}"),
            })
            continue
        start = int(seg["step_start"])
        end = int(ck["step"])
        for step in range(start, end + 1):
            out.append({
                "checkpoint": ck["checkpoint_id"],
                "segment_id": seg["segment_id"],
                "run_id": seg["run_id"],
                "step": step,
                "mixture_id": seg.get("mixture_id"),
                "megatron_version": seg.get("megatron_version"),
                "seg": seg,
            })
    if with_gaps:
        return out, gaps
    return out


def checkpoint_summary(store: Store, checkpoint_id: str,
                       request: WithdrawRequest | None = None,
                       extensions: ExtensionConfig | None = None) -> dict:
    """The report's per-checkpoint information: steps and first exposure, and
    NO count while the exposure-count extension is off (2.4, 1.4)."""
    ans = answer_checkpoint(store, checkpoint_id, request, extensions)
    hist, gaps = checkpoint_history(store, checkpoint_id, with_gaps=True)
    out = {
        "checkpoint": checkpoint_id,
        "steps": [h["step"] for h in hist],
        "answer": ans.kind.value,
        "first_exposure": getattr(ans, "_first_exposure", None),
        "notes": ans.notes,
    }
    if gaps:
        out["lineage_gaps"] = gaps
    return out


def _history_answer(store: Store, checkpoint_id: str, request: WithdrawRequest,
                    extensions: ExtensionConfig, analyzer: Analyzer) -> Answer:
    ck = store.get_checkpoint(checkpoint_id)
    if not ck:
        return Answer.not_covered(checkpoint_id, reason="not registered")
    seg = store.get_segment(ck["segment_id"])
    if not seg:
        return Answer.not_covered(checkpoint_id, reason="record missing")
    hist, history_gaps = checkpoint_history(store, checkpoint_id, with_gaps=True)
    if not hist and history_gaps:
        return Answer.may_contain(
            checkpoint_id,
            failing_link={
                "condition": "a", "checkpoint": checkpoint_id,
                "lineage_gap": history_gaps[0],
                "reason": history_gaps[0]["reason"],
            },
            reason=history_gaps[0]["reason"],
            scope={"source": request.source_name,
                   "members": list(request.member_names),
                   "checkpoint": checkpoint_id},
        )
    if not hist:
        return Answer.not_covered(checkpoint_id, reason="record missing")

    # Loud check on every run in this checkpoint's history (3.4).
    for run_id in sorted({h["run_id"] for h in hist}):
        store.loud_check_traces(run_id)

    scope = {
        "source": request.source_name,
        "members": list(request.member_names),
        "checkpoint": checkpoint_id,
        "steps": [{"run": h["run_id"], "step": h["step"]} for h in hist],
    }

    # Mixture snapshots: a missing snapshot gives checkpoints "may contain"
    # naming the missing snapshot (L6).
    for h in hist:
        mid = h.get("mixture_id")
        if not mid:
            return Answer.may_contain(
                checkpoint_id,
                failing_link={"condition": "l6", "checkpoint": checkpoint_id,
                              "run": h["run_id"], "step": h["step"],
                              "reason": "mixture snapshot missing"},
                reason="mixture snapshot missing (L6)", scope=scope,
            )
        mix = store.get_mixture(mid)
        if not mix or not mix.get("artifact_id") or not store.get_artifact(mix["artifact_id"]):
            return Answer.may_contain(
                checkpoint_id,
                failing_link={"condition": "l6", "checkpoint": checkpoint_id,
                              "mixture": mid,
                              "reason": "mixture snapshot missing"},
                reason="mixture snapshot missing (L6)", scope=scope,
            )

    # Version verification (F6, Check 1 per version).
    for h in hist:
        ver = h.get("megatron_version")
        v = store.get_verified_version(ver)
        if not v or not v.get("f9_verified") or not v.get("f6_verified"):
            return Answer.may_contain(
                checkpoint_id,
                failing_link={
                    "condition": "f6", "megatron_version": ver,
                    "reason": "data-order trace unverified for this version",
                },
                reason="data-order trace unverified for this version",
                scope=scope,
            )

    # Walk all history steps; evaluate consumed records.
    untraced = []
    consumed_failures = []
    contains_chain = None
    first_exposure = None
    gen_edges = []
    log_entries = []
    proof_notes = []
    consuming_basis = None
    for h in hist:
        seg_row = h["seg"]
        seg_md = json.loads(seg_row.get("metadata") or "{}") if seg_row.get("metadata") else {}
        if seg_md.get("trace_missing"):
            untraced.append({
                "run": h["run_id"], "step": h["step"],
                "reason": seg_md["trace_missing"],
                "condition": "e",
            })
            continue
        trace = store.get_trace(h["run_id"], h["step"])
        if trace is None:
            untraced.append({
                "run": h["run_id"], "step": h["step"],
                "reason": f"missing trace of step {h['step']}",
                "condition": "e",
            })
            continue
        batch_size = int(trace.get("batch_size") or 0)
        rows_all = list(trace.get("rows") or [])
        issues: list[dict] = []
        # Validate row spans/sample indices and group rows per sample in the
        # packed sample order recorded by rowid (row_order).
        by_sample: dict[int, list[tuple[int, dict]]] = {}
        invalid_row = False
        for idx, row in enumerate(rows_all):
            try:
                si = int(row["sample_index"])
                ts = int(row["token_start"])
                te = int(row["token_end"])
                order = int(row.get("row_order", idx))
            except Exception:
                invalid_row = True
                continue
            if si < 0 or (batch_size and si >= batch_size):
                invalid_row = True
                continue
            if ts < 0 or te <= ts:
                invalid_row = True
                continue
            by_sample.setdefault(si, []).append((order, row))
        for si in by_sample:
            by_sample[si].sort(key=lambda pair: pair[0])
        if invalid_row:
            issues.append({
                "reason": f"invalid token rows in step {h['step']}",
                "condition": "e",
            })

        # Coverage mark and uncovered_range consistency.
        mark = trace.get("coverage_mark")
        ur = trace.get("uncovered_range")
        partial_sample = None
        cut = None
        total = None
        partial_skip_all = False
        if mark != "whole" or ur:
            if not isinstance(ur, dict):
                issues.append({
                    "reason": f"inconsistent partial coverage in step {h['step']} (missing uncovered_range)",
                    "condition": "e",
                })
                partial_skip_all = True
            else:
                try:
                    ps = int(ur["sample_index"])
                    cut_v = int(ur["cut_position"])
                    start_v = int(ur["sample_token_start"])
                    end_v = int(ur["sample_token_end"])
                    if (ps < 0 or (batch_size and ps >= batch_size)
                            or not (0 < cut_v < end_v) or start_v != cut_v):
                        raise ValueError
                    if mark == "half":
                        if cut_v != end_v // 2:
                            raise ValueError
                    elif isinstance(mark, str) and mark.startswith("partial:"):
                        a, b = mark.split(":", 1)[1].split("/")
                        if int(a) != cut_v or int(b) != end_v:
                            raise ValueError
                    else:
                        raise ValueError
                    partial_sample = ps
                    cut = cut_v
                    total = end_v
                    detail = (f" (sample {ps}, tokens {start_v}-{end_v}, "
                              f"cut {cut_v})")
                    issues.append({
                        "reason": f"uncovered range in step {h['step']}{detail}",
                        "uncovered_range": ur, "condition": "e",
                    })
                except Exception:
                    issues.append({
                        "reason": f"inconsistent partial coverage in step {h['step']}",
                        "condition": "e",
                    })
                    partial_skip_all = True

        # Detail rows must cover every batch sample with positive tokens.
        missing_samples = [s for s in range(batch_size)
                           if s not in by_sample] if batch_size else []
        if not rows_all:
            issues.append({
                "reason": (f"missing token rows in step {h['step']} "
                           f"(batch_size {batch_size})"),
                "condition": "e",
            })
        elif missing_samples:
            issues.append({
                "reason": (f"missing token rows in step {h['step']} for "
                           f"samples {missing_samples}"),
                "missing_samples": missing_samples,
                "condition": "e",
            })

        # Build the rows that may count as positive evidence.  For a partial
        # sample, only tokens in the sample's first cut_position tokens
        # (packed row order) are covered; rows/tokens past the cut are dropped.
        eval_rows: list[dict] = []
        if not partial_skip_all:
            for si, rowlist in by_sample.items():
                if si != partial_sample:
                    for _order, row in rowlist:
                        eval_rows.append(row)
                    continue
                lengths = [int(r["token_end"]) - int(r["token_start"])
                           for _o, r in rowlist]
                if sum(lengths) < cut:
                    issues.append({
                        "reason": (f"incomplete covered-prefix token rows in "
                                   f"step {h['step']}"),
                        "condition": "e",
                    })
                    continue
                pos = 0
                for (order, row), length in zip(rowlist, lengths):
                    row_end = pos + length
                    if row_end > total:
                        issues.append({
                            "reason": (f"rows exceed uncovered range in step "
                                       f"{h['step']}"),
                            "condition": "e",
                        })
                        pos = row_end
                        continue
                    take = max(0, min(length, cut - pos))
                    if take > 0:
                        clipped = dict(row)
                        clipped["token_end"] = int(row["token_start"]) + take
                        eval_rows.append(clipped)
                    pos = row_end
        if issues:
            combined_reason = "; ".join(i["reason"] for i in issues)
            first_issue = dict(issues[0])
            first_issue["reason"] = combined_reason
            untraced.append({
                "run": h["run_id"], "step": h["step"],
                **first_issue,
            })

        # Evaluate the covered rows for positive contains evidence.
        for row in eval_rows:
            if row["token_end"] <= row["token_start"]:
                continue
            shard_id = row["shard_id"]
            occ = store.find_occurrence(shard_id, f"ordinal:{row['ordinal']}")
            if not occ:
                consumed_failures.append({
                    "condition": "a", "step": h["step"], "shard": shard_id,
                    "ordinal": row["ordinal"],
                    "reason": "shard occurrence absent for consumed ordinal",
                })
                continue
            # Loud checks for shard artifact/map/digests.
            store.loud_check_closure(shard_id)
            shard_art = store.get_artifact(shard_id)
            map_fails = analyzer.check_artifact_maps(shard_id, shard_art) if shard_art else []
            if map_fails and map_fails[0].get("condition") == "record_missing":
                consumed_failures.append({
                    "condition": "f", "step": h["step"], "shard": shard_id,
                    "ordinal": row["ordinal"],
                    "reason": "shard occurrence map missing for consumed record",
                })
                continue
            if map_fails:
                consumed_failures.append({
                    **map_fails[0], "step": h["step"], "shard": shard_id,
                    "ordinal": row["ordinal"],
                })
                continue
            m, map_rows = _active_map_rows(store, shard_id)
            if m is None or row["ordinal"] not in map_rows:
                consumed_failures.append({
                    "condition": "f", "step": h["step"], "shard": shard_id,
                    "ordinal": row["ordinal"],
                    "reason": "tokenization map missing for consumed ordinal",
                })
                continue
            mr = map_rows[row["ordinal"]]
            label = mr["label"]
            if m["verification"] != "passed" or label == "unknown":
                consumed_failures.append({
                    "condition": "b", "step": h["step"], "shard": shard_id,
                    "ordinal": row["ordinal"], "map_id": m["map_id"],
                    "reason": "consumed record's tokenization link is unknown/unverified",
                })
                continue
            if label == "recovered":
                pr = analyzer.eval_occurrence(mr["occurrence_key"]) if mr["occurrence_key"] else None
                if pr is None:
                    consumed_failures.append({
                        "condition": "a", "step": h["step"], "shard": shard_id,
                        "ordinal": row["ordinal"],
                        "reason": "recovered row has no parent occurrence",
                    })
                    continue
                if pr.kind == "contains":
                    if contains_chain is None:
                        ch = list(pr.chain)
                        ch.append({
                            "checkpoint": checkpoint_id, "run": h["run_id"],
                            "step": h["step"], "shard": shard_id,
                            "ordinal": row["ordinal"],
                            "token_start": row["token_start"],
                            "token_end": row["token_end"],
                        })
                        contains_chain = ch
                        first_exposure = h["step"]
                        if trace.get("operator_note"):
                            consuming_basis = trace["operator_note"]
                        else:
                            consuming_basis = BASIS
                    if pr.generation_edges:
                        for g in pr.generation_edges:
                            if g not in gen_edges:
                                gen_edges.append(g)
                elif pr.kind == "clean":
                    for g in pr.generation_edges:
                        if g not in gen_edges:
                            gen_edges.append(g)
                    for e in pr.harness_log_entries:
                        if e not in log_entries:
                            log_entries.append(e)
                else:
                    consumed_failures.append({
                        **(pr.failing_link or {"condition": "a"}),
                        "step": h["step"], "shard": shard_id,
                        "ordinal": row["ordinal"],
                        "record": mr["occurrence_key"],
                    })
            elif label == "candidates":
                cands = json.loads(mr["candidate_keys"]) if mr.get("candidate_keys") else []
                if not cands:
                    consumed_failures.append({
                        "condition": "b", "step": h["step"], "shard": shard_id,
                        "ordinal": row["ordinal"],
                        "reason": "candidates row has no candidate set",
                    })
                    continue
                pres = [analyzer.eval_occurrence(ck) for ck in cands]
                if all(p.kind == "contains" for p in pres):
                    if contains_chain is None:
                        ch = []
                        for p in pres:
                            ch.extend(p.chain)
                        ch.append({
                            "checkpoint": checkpoint_id, "run": h["run_id"],
                            "step": h["step"], "shard": shard_id,
                            "ordinal": row["ordinal"],
                            "token_start": row["token_start"],
                            "token_end": row["token_end"],
                            "label": "candidates",
                        })
                        contains_chain = ch
                        first_exposure = h["step"]
                        consuming_basis = trace.get("operator_note") or BASIS
                elif any(p.kind in ("contains", "weak", "failure") for p in pres):
                    bad = next((p for p in pres if p.kind in ("weak", "failure")), None)
                    consumed_failures.append({
                        **(bad.failing_link if bad and bad.failing_link else {
                            "condition": "b",
                            "reason": "candidate parents include another source",
                        }),
                        "step": h["step"], "shard": shard_id,
                        "ordinal": row["ordinal"],
                        "candidate_keys": cands,
                    })
                else:
                    for p in pres:
                        for g in p.generation_edges:
                            if g not in gen_edges:
                                gen_edges.append(g)
                        for e in p.harness_log_entries:
                            if e not in log_entries:
                                log_entries.append(e)
            else:
                consumed_failures.append({
                    "condition": "b", "step": h["step"], "shard": shard_id,
                    "ordinal": row["ordinal"],
                    "reason": f"unknown map label {label!r}",
                })

    if contains_chain is not None:
        notes = [consuming_basis or BASIS]
        if untraced:
            notes.append(
                "untraced steps beside chain: "
                + ", ".join(f"{u['run']}:{u['step']} ({u['reason']})" for u in untraced)
            )
        if history_gaps:
            notes.append(
                "incomplete checkpoint lineage beside chain: "
                + ", ".join(g["reason"] for g in history_gaps)
            )
        if any(c.get("generation") for c in contains_chain):
            notes.append(PROCESS_EVIDENCE_NOTE)
        ans = Answer.contains(checkpoint_id, chain=contains_chain, notes=notes, scope=scope)
        ans._first_exposure = first_exposure
        return ans

    # No recorded chain shows contains.  A failure on a consumed record (the
    # faulted link, e.g. 2.2(b)/(f)/(g)) is reported before an untraced step,
    # so the answer names the fault that touched the consumed evidence.
    if consumed_failures:
        first = consumed_failures[0]
        ans = Answer.may_contain(
            checkpoint_id, failing_link=first,
            reason=first.get("reason", "consumed record fails a proof condition"),
            scope=scope,
        )
        ans._first_exposure = None
        return ans
    if untraced:
        first = untraced[0]
        link = {"condition": "e", "step": first["step"], "run": first["run"],
                "reason": first["reason"]}
        if first.get("uncovered_range"):
            link["uncovered_range"] = first["uncovered_range"]
        if first.get("missing_samples"):
            link["missing_samples"] = first["missing_samples"]
        ans = Answer.may_contain(
            checkpoint_id, failing_link=link,
            reason=first["reason"], scope=scope,
        )
        ans._first_exposure = None
        return ans
    if history_gaps:
        gap = history_gaps[0]
        ans = Answer.may_contain(
            checkpoint_id,
            failing_link={"condition": "a", "checkpoint": checkpoint_id,
                          "lineage_gap": gap, "reason": gap["reason"]},
            reason=gap["reason"], scope=scope,
        )
        ans._first_exposure = None
        return ans

    # All steps traced, version verified, all consumed records clean: proof.
    notes = []
    if gen_edges and not extensions.generating_model_rule:
        notes.append(GEN_NOT_ASSESSED_NOTE)
    conditions = ["a", "b", "c", "d", "e", "f", "g"]
    if extensions.generating_model_rule:
        conditions.append("h")
    proof = _seal_proof(
        artifact_id=checkpoint_id,
        request=request.to_dict(),
        scope=scope,
        conditions_checked=conditions,
        harness_log_entries=log_entries,
        generation_edges=gen_edges,
        notes=notes,
    )
    ans = Answer.does_not_contain(proof)
    ans._first_exposure = None
    return ans


def answer_checkpoint(store: Store, checkpoint_id: str,
                      request: WithdrawRequest | None = None,
                      extensions: ExtensionConfig | None = None) -> Answer:
    """Answer one checkpoint under a withdrawal request with one of the four
    answers of 2.1, following 2.4."""
    if request is None:
        raise ValueError("a withdrawal request is required")
    ext = extensions or ExtensionConfig()
    analyzer = Analyzer(store, request, ext)
    return _history_answer(store, checkpoint_id, request, ext, analyzer)
