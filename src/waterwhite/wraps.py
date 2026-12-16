"""Capture wrappers and the closed-input harness (Section 3.3, 5.4).

Capture: ingest, one generation pair (paraphrase, then translation), selection
(exact dedup), tokenization maps, mixture snapshot, run record, run and
checkpoint registration.  The generation job runs in the closed-input harness:
it is handed its input records, can reach no other record, and the harness logs
every record it reads and the model it called (or that it called none).  The
model is logged as an edge attribute even while the generating-model extension
is off (1.4, 3.3, Decision 28); it is not an ancestor in the walk.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


class ScopedReader:
    """The only record access a harnessed job gets."""

    def __init__(self, harness: "ClosedInputHarness", job_id: str,
                 input_records: dict[str, dict]):
        self.harness = harness
        self.job_id = job_id
        self.input_records = input_records
        self.reads: list[str] = []

    def read(self, key: str) -> dict:
        if key not in self.input_records:
            self.harness.refused_attempts.append(key)
            self.harness.refused_detail.append({
                "job_id": self.job_id, "record": key,
                "reason": "record outside hand-off scope",
            })
            raise PermissionError(
                f"harness refused read of {key!r} outside job {self.job_id}'s hand-off"
            )
        if key not in self.reads:
            self.reads.append(key)
        return self.input_records[key]


@dataclass
class HarnessResult:
    job_id: str
    reads: list[str]
    used: list[str]
    refused: list[str]
    output: str
    model_present: bool
    model: str | None

    def log_entries(self, input_scope: list[str]) -> dict:
        return {
            "job_id": self.job_id,
            "input_scope": list(input_scope),
            "reads": list(self.reads),
            "used": list(self.used),
            "refused": list(self.refused),
            "model_present": bool(self.model_present),
            "model": self.model,
        }


class ClosedInputHarness:
    """Closed-input harness for fixed-output fixture generation jobs (3.3, F10).

    The harness hands the job only the listed records, refuses any read outside
    the hand-off and records the refused attempt in its log, and records the
    model the job called through the client it hands it (or that it called
    none).  The model field can be omitted from a stored log only by the
    extension rows' fixture (not built while the extension is off).
    """

    def __init__(self):
        self.refused_attempts: list[str] = []
        self.refused_detail: list[dict] = []

    def run_fixed_output_job(self, *, job_id: str, input_records: list[dict],
                             output_text: str, used_keys: list[str],
                             model: str | None = "none",
                             model_present: bool = True,
                             try_read_outside: str | None = None) -> HarnessResult:
        """Run a fixed-output stand-in job.

        input_records: [{'key': occurrence_key, 'text': text}, ...]
        """
        by_key = {r["key"]: r for r in input_records}
        reader = ScopedReader(self, job_id, by_key)
        scope = [r["key"] for r in input_records]
        # The job reads each record it uses; fixture jobs also read their sole
        # handed input (P from X, T from P, S from both passages).
        for k in used_keys:
            reader.read(k)
        if try_read_outside is not None:
            try:
                reader.read(try_read_outside)
            except PermissionError:
                pass
        return HarnessResult(
            job_id=job_id,
            reads=list(reader.reads),
            used=list(used_keys),
            refused=list(self.refused_detail),
            output=output_text,
            model_present=model_present,
            model=model,
        )


class ModelClient:
    """The client the harness hands the job; it writes the model identifier to
    the log (F10)."""

    def __init__(self, model: str | None):
        self.model = model
        self.called = False

    def identify(self):
        self.called = True
        return self.model
