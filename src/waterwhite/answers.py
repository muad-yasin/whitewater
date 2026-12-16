"""The four answers (Section 2.1) and the proof type (Section 2.2).

"The answer type has no way to build 'does not contain' except from a proof."
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class AnswerKind(str, Enum):
    CONTAINS = "contains"
    MAY_CONTAIN = "may contain"
    DOES_NOT_CONTAIN = "does not contain"
    NOT_COVERED = "not covered"


@dataclass
class CoverageProof:
    """A successful coverage proof returned only by coverage.prove()."""
    artifact_id: str
    request: dict
    scope: dict
    conditions_checked: list[str]
    harness_log_entries: list[dict] = field(default_factory=list)
    generation_edges: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    _sealed: bool = True

    def __post_init__(self):
        if type(self) is not CoverageProof:
            raise TypeError("CoverageProof cannot be subclassed")
        # _make below is the only intended constructor path; a direct
        # constructor is prevented by requiring the private token.
        if not getattr(self, "_token", None):
            raise TypeError("CoverageProof must be built by coverage.prove()")

    @classmethod
    def _make(cls, *, artifact_id: str, request: dict, scope: dict,
              conditions_checked: list[str], harness_log_entries: list[dict] | None = None,
              generation_edges: list[str] | None = None, notes: list[str] | None = None) -> "CoverageProof":
        obj = object.__new__(cls)
        obj.artifact_id = artifact_id
        obj.request = request
        obj.scope = scope
        obj.conditions_checked = conditions_checked
        obj.harness_log_entries = harness_log_entries or []
        obj.generation_edges = generation_edges or []
        obj.notes = notes or []
        obj._token = object()
        obj._sealed = True
        return obj


@dataclass
class Answer:
    kind: AnswerKind
    artifact_id: str
    chain: list[dict] = field(default_factory=list)
    failing_link: dict | None = None
    reason: str | None = None
    notes: list[str] = field(default_factory=list)
    scope: dict = field(default_factory=dict)
    proof: CoverageProof | None = None
    message: str | None = None
    rows: list[dict] | None = None

    @classmethod
    def contains(cls, artifact_id: str, chain: list[dict] | None = None,
                 notes: list[str] | None = None, scope: dict | None = None) -> "Answer":
        return cls(AnswerKind.CONTAINS, artifact_id, chain=chain or [],
                   notes=notes or [], scope=scope or {})

    @classmethod
    def may_contain(cls, artifact_id: str, failing_link: dict | None = None,
                    reason: str | None = None, notes: list[str] | None = None,
                    scope: dict | None = None) -> "Answer":
        return cls(AnswerKind.MAY_CONTAIN, artifact_id, failing_link=failing_link,
                   reason=reason, notes=notes or [], scope=scope or {})

    @classmethod
    def not_covered(cls, artifact_id: str, reason: str = "not registered",
                    message: str | None = None) -> "Answer":
        return cls(AnswerKind.NOT_COVERED, artifact_id, reason=reason, message=message)

    @classmethod
    def does_not_contain(cls, proof: CoverageProof,
                         notes: list[str] | None = None) -> "Answer":
        if not isinstance(proof, CoverageProof) or not getattr(proof, "_token", None):
            raise TypeError(
                "does not contain can be built only from a coverage proof (2.2)"
            )
        all_notes = list(proof.notes)
        for n in notes or []:
            if n not in all_notes:
                all_notes.append(n)
        return cls(AnswerKind.DOES_NOT_CONTAIN, proof.artifact_id,
                   notes=all_notes, scope=proof.scope, proof=proof)

    def to_dict(self) -> dict:
        d: dict[str, Any] = {
            "artifact": self.artifact_id,
            "answer": self.kind.value,
        }
        if self.chain:
            d["chain"] = self.chain
        if self.failing_link:
            d["failing_link"] = self.failing_link
        if self.reason:
            d["reason"] = self.reason
        if self.message:
            d["message"] = self.message
        if self.notes:
            d["notes"] = self.notes
        if self.scope:
            d["scope"] = self.scope
        if self.proof is not None:
            d["proof"] = {
                "conditions": self.proof.conditions_checked,
                "harness_log_entries": self.proof.harness_log_entries,
                "generation_edges": self.proof.generation_edges,
            }
        return d

    def text(self) -> str:
        s = f"{self.artifact_id}: {self.kind.value}"
        if self.reason:
            s += f" ({self.reason})"
        if self.notes:
            s += " [" + "; ".join(self.notes) + "]"
        return s
