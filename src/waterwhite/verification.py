"""Repair verification helpers (Section 4.4, Check 9).

The repaired side and the reference side are produced separately; this module
only compares them (fingerprint multiset, multiplicities, per-shard byte
digests) and checks successor answers.  It makes no claim beyond the compared
workload (W7).
"""
from __future__ import annotations

from collections import Counter

from .answers import AnswerKind
from .checkpoints import answer_checkpoint
from .coverage import answer
from .normalize import fingerprint
from .requests import ExtensionConfig, WithdrawRequest
from .store import Store


def record_multiset(records: list[dict]) -> Counter:
    """(fingerprint, multiplicity) multiset from records with text or
    precomputed fingerprints."""
    c = Counter()
    for r in records:
        if "fingerprint" in r:
            fp = r["fingerprint"]
        else:
            fp = fingerprint(str(r["text"]))
        c[fp] += 1
    return c


def compare_multisets(repaired: list[dict], reference: list[dict]) -> dict:
    a = record_multiset(repaired)
    b = record_multiset(reference)
    return {
        "equal": a == b,
        "only_repaired": dict(a - b),
        "only_reference": dict(b - a),
        "repaired_count": sum(a.values()),
        "reference_count": sum(b.values()),
    }


def compare_shard_digests(repaired: dict[str, str], reference: dict[str, str]) -> dict:
    names = sorted(set(repaired) | set(reference))
    diffs = {n: {"repaired": repaired.get(n), "reference": reference.get(n)}
             for n in names if repaired.get(n) != reference.get(n)}
    return {"equal": not diffs, "differences": diffs}


def verify_successor_answers(store: Store, artifact_ids: list[str],
                             request: WithdrawRequest,
                             extensions: ExtensionConfig | None = None) -> dict:
    """Re-query successor artifacts: a successor shard with the proof and no
    unresolved record answers "does not contain"; one with a missing map
    "not covered"; one with an unresolved record "may contain" (4.4)."""
    ext = extensions or ExtensionConfig()
    rows = {}
    for aid in artifact_ids:
        ans = answer(store, aid, request, ext)
        rows[aid] = {"answer": ans.kind.value, "reason": ans.reason,
                     "notes": ans.notes}
    return rows


def verify_historical_still_contains(store: Store, historical_artifact_id: str,
                                     request: WithdrawRequest,
                                     extensions: ExtensionConfig | None = None) -> bool:
    ans = answer(store, historical_artifact_id, request,
                 extensions or ExtensionConfig())
    return ans.kind == AnswerKind.CONTAINS
