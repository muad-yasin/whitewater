"""Check 10 baselines: reading rules, six subjects and recording outcomes.

Reading rules live in fixture/check10_reading_rules.json and are fixed before
any run.  Outcomes are right, wrong or cannot answer; a failed attempt to run
an existing tool is not an answer and leaves Check 10 open (5.5, Check 10).
There is no pass bar and no superiority claim (1.2, W7).
"""
from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .answers import AnswerKind
from .checkpoints import answer_checkpoint
from .coverage import answer
from .requests import ExtensionConfig, WithdrawRequest
from .store import Store

ROOT = Path(__file__).resolve().parents[2]
RULES_PATH = ROOT / "fixture" / "check10_reading_rules.json"


def load_reading_rules(path: str | Path | None = None) -> dict:
    return json.loads(Path(path or RULES_PATH).read_text(encoding="utf-8"))


CORE_QUESTIONS = [
    ("check1_exposure_join", "run E exposure join rows equal oracle on both layouts"),
    ("check2_cache_states", "run E cache states (i), (ii), (iii)"),
    ("check3_tokenization_links", "100k tokenization links, twins, splits, verification"),
    ("check4_store_integrity", "crash write_map refusal and four loud checks"),
    ("check5_coverage_gate", "withdraw A/C unmutated and each named fault"),
    ("check6_missing_evidence", "recovery without capture, L3 candidates, legacy import"),
    ("check7_requests", "withdraw A R1/R2/R1_swapped actions and identity"),
    ("check8_checkpoints", "run E checkpoints 6, 9, D, Y under withdraw A"),
    ("check9_repair", "10k repair both layouts, restart points, stale cache, wrong report"),
]


@dataclass
class SubjectOutcome:
    subject: str
    question: str
    outcome: str  # right | wrong | cannot_answer | no_answer_failed_run | not_run
    evidence: dict = field(default_factory=dict)
    missing_field: str | None = None
    command: str | None = None
    output: str | None = None
    own_output_mark: str | None = None

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


class FileLevelManifestSubject:
    """Project-built reference point: the files each artifact was built from."""
    name = "file_level_manifest"

    def __init__(self, store: Store):
        self.store = store

    def manifest(self, artifact_id: str) -> set[str]:
        out = set()
        for aid in self.store.ancestor_artifact_ids(artifact_id):
            art = self.store.get_artifact(aid)
            if art and art["kind"] == "source_revision":
                out.add(Path(art["path"]).name if art.get("path") else aid)
        return out

    def answer_contains(self, artifact_id: str, request: WithdrawRequest) -> str:
        files = self.manifest(artifact_id)
        # manifest is file-level: a source's member file in the set means contains
        for m in request.members:
            art = self.store.get_artifact(m["artifact_id"])
            if art and art.get("path") and Path(art["path"]).name in files:
                return "contains"
        return "does not contain"

    def record(self, question: str, expected: str | None,
               artifact_id: str | None = None,
               request: WithdrawRequest | None = None) -> SubjectOutcome:
        if question == "check7_requests" and artifact_id and request:
            got = self.answer_contains(artifact_id, request)
            if expected is None:
                return SubjectOutcome(self.name, question, "cannot_answer",
                                      missing_field="expected answer for this artifact")
            outcome = "right" if got == expected else "wrong"
            return SubjectOutcome(self.name, question, outcome,
                                  evidence={"own_record": "file-level manifest",
                                            "answer": got})
        missing = {
            "check1_exposure_join": "step-to-sample data-order trace",
            "check2_cache_states": "step-to-sample data-order trace and cache replay",
            "check3_tokenization_links": "ordinal-to-record token map",
            "check4_store_integrity": "transactional map binding and loud checks",
            "check5_coverage_gate": "record-level edges and coverage proof",
            "check6_missing_evidence": "record-level edges and candidate sets",
            "check8_checkpoints": "step-to-sample data-order trace",
            "check9_repair": "record-level actions and restart comparison",
        }.get(question, "record-level records")
        return SubjectOutcome(self.name, question, "cannot_answer",
                              missing_field=missing)


class PositionsOnlyTraceSubject:
    """Project-built reference point: the join's own position output with
    source ids removed.  Check 1 and Check 2 rows are the join's own output and
    excluded from any tally."""
    name = "positions_only_trace"

    def __init__(self, store: Store):
        self.store = store

    def rows(self, run_id: str | None = None) -> list[dict]:
        traces = []
        for row in self.store.conn.execute("SELECT * FROM step_traces"):
            if run_id and row["run_id"] != run_id:
                continue
            tr = self.store.get_trace(row["run_id"], row["step"])
            if tr:
                traces.append({
                    "run": row["run_id"], "step": row["step"],
                    "coverage_mark": row["coverage_mark"],
                    "rows": [{k: r[k] for k in
                              ("sample_index", "shard_id", "ordinal",
                               "token_start", "token_end")}
                             for r in tr["rows"]],
                })
        return traces

    def record(self, question: str) -> SubjectOutcome:
        if question in ("check1_exposure_join", "check2_cache_states"):
            return SubjectOutcome(
                self.name, question, "cannot_answer",
                missing_field="independent expected-answer source (rows are the join's own output)",
                own_output_mark="tool's own output; not an independent baseline; excluded from tally",
                evidence={"own_record": "stored step traces (positions only)",
                          "runs": sorted({r["run"] for r in self.rows()})},
            )
        if question == "check3_tokenization_links":
            missing = "record occurrences and source ids"
        elif question == "check8_checkpoints":
            missing = "source ids"
        else:
            missing = "source ids and derived-from edges"
        return SubjectOutcome(self.name, question, "cannot_answer",
                              missing_field=missing)


class BaselineCombinationSubject:
    """An existing tool's records combined with the positions-only trace.

    The trace's (step, shard, ordinal) rows are read, each ordinal is tied to
    the baseline's record for that document using the tool's own tie rule, and
    that record's sources are read.  A tie the baseline's records do not give
    is named as the missing field with answer cannot answer.
    """
    def __init__(self, name: str, trace_subject: PositionsOnlyTraceSubject,
                 baseline_name: str, store: Store | None = None):
        self.name = name
        self.trace = trace_subject
        self.baseline_name = baseline_name
        self.store = store if store is not None else getattr(trace_subject, "store", None)

    def answer_checkpoint_exposure(self, checkpoint_id: str,
                                   request: WithdrawRequest,
                                   baseline_lookup,
                                   expected: str | None = None) -> SubjectOutcome:
        """baseline_lookup(shard_id, ordinal, token_span) -> dict with
        'sources' or {'missing_field': ...} or None."""
        from .checkpoints import checkpoint_history
        mark = "trace (step-to-ordinal) part is the tool's own output"
        if self.store is None:
            return SubjectOutcome(
                self.name, "check8_checkpoints", "cannot_answer",
                missing_field="baseline tie not supplied",
                own_output_mark=mark,
            )
        hist = checkpoint_history(self.store, checkpoint_id)
        if not hist:
            return SubjectOutcome(
                self.name, "check8_checkpoints", "cannot_answer",
                missing_field="checkpoint history and step trace",
                own_output_mark=mark,
            )
        consumed = []
        for h in hist:
            tr = self.store.get_trace(h["run_id"], h["step"])
            if tr is None:
                return SubjectOutcome(
                    self.name, "check8_checkpoints", "cannot_answer",
                    missing_field="step-to-sample data-order trace",
                    own_output_mark=mark,
                )
            for r in tr.get("rows", []):
                if int(r["token_end"]) <= int(r["token_start"]):
                    continue
                span = (int(r["token_start"]), int(r["token_end"]))
                tie = baseline_lookup(r["shard_id"], int(r["ordinal"]), span)
                if tie is None:
                    return SubjectOutcome(
                        self.name, "check8_checkpoints", "cannot_answer",
                        missing_field="baseline tie to shard ordinal",
                        own_output_mark=mark,
                        evidence={"step": h["step"], "shard": r["shard_id"],
                                  "ordinal": r["ordinal"], "token_span": span},
                    )
                if tie.get("missing_field"):
                    return SubjectOutcome(
                        self.name, "check8_checkpoints", "cannot_answer",
                        missing_field=tie["missing_field"],
                        own_output_mark=mark,
                        evidence={"step": h["step"], "shard": r["shard_id"],
                                  "ordinal": r["ordinal"], "token_span": span},
                    )
                consumed.append((h["step"], r["shard_id"], r["ordinal"],
                                 tie.get("sources", [])))
        sources = {str(x) for _, _, _, ss in consumed for x in ss}
        got = "contains" if request.source_name in sources else "does not contain"
        if expected is None:
            return SubjectOutcome(
                self.name, "check8_checkpoints", "cannot_answer",
                missing_field="expected answer for this checkpoint",
                own_output_mark=mark, evidence={"answer": got},
            )
        outcome = "right" if got == expected else "wrong"
        return SubjectOutcome(
            self.name, "check8_checkpoints", outcome,
            own_output_mark=mark,
            evidence={"answer": got, "consumed_rows": len(consumed),
                      "sources": sorted(sources)},
        )


class Check10Recorder:
    """Record per-question outcomes for the six subjects.  A failed attempt is
    recorded with command and output and is not an answer."""
    SUBJECTS = [
        "file_level_manifest", "positions_only_trace",
        "dolma_toolkit", "originblame",
        "dolma_plus_positions_trace", "originblame_plus_positions_trace",
    ]

    def __init__(self, rules: dict | None = None):
        self.rules = rules or load_reading_rules()
        self.records: list[SubjectOutcome] = []
        self.attempts: list[dict] = []

    def add(self, outcome: SubjectOutcome):
        self.records.append(outcome)

    def failed_attempt(self, subject: str, command: list[str], output: str,
                       reason: str = "tool failed to run"):
        self.attempts.append({"subject": subject, "command": " ".join(command),
                              "output": output, "reason": reason,
                              "counts_as_answer": False})
        for q, _desc in CORE_QUESTIONS:
            self.add(SubjectOutcome(subject, q, "no_answer_failed_run",
                                    command=" ".join(command), output=output,
                                    evidence={"reason": reason}))

    def is_complete(self) -> bool:
        by = {(r.subject, r.question): r for r in self.records}
        for subject in self.SUBJECTS:
            for q, _ in CORE_QUESTIONS:
                rec = by.get((subject, q))
                if rec is None or rec.outcome not in ("right", "wrong", "cannot_answer"):
                    return False
        return True

    def report(self) -> dict:
        return {
            "reading_rules_file": "fixture/check10_reading_rules.json",
            "subjects": self.SUBJECTS,
            "records": [r.to_dict() for r in self.records],
            "failed_attempts": self.attempts,
            "check10_complete": self.is_complete(),
            "check10_open": not self.is_complete(),
            "no_pass_bar": True,
            "no_superiority_claim": True,
        }


def make_reference_point_records(store: Store, request: WithdrawRequest,
                                 artifact_id: str,
                                 expected: str | None) -> list[SubjectOutcome]:
    manifest = FileLevelManifestSubject(store)
    trace = PositionsOnlyTraceSubject(store)
    out = []
    for q, _ in CORE_QUESTIONS:
        if q == "check7_requests":
            out.append(manifest.record(q, expected, artifact_id, request))
        else:
            out.append(manifest.record(q, expected))
        out.append(trace.record(q))
    return out
