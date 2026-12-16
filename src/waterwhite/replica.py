"""Pipeline replica: project test infrastructure (Section 5.2).

The project's own implementation of soofi's published steps: list, shuffle,
round-robin chunk, merge, sanitize with skips, Megatron tokenization (as an
external subprocess), directory-selected mixtures; seeded and unseeded modes;
round-robin chunks and shards partitioned by source.  This module is test
infrastructure, not the shipped lineage answer engine.
"""
from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

from .normalize import SANITIZER_VERSION, fingerprint, normalise_text, sanitize_jsonl_line
from .store import Store, canonical_json, occurrence_key, sha256_text
from .wraps import ClosedInputHarness

FIXTURE_TEXTS = {
    "X": "The river lowered its voice between the stones while the heron waited at the bend.",
    "A_S": "Moss kept the north bank cool and the morning fog held the ferry bell.",
    "C_S": "The mill wheel turned slowly and the baker counted loaves on the sill.",
    "P": "Between the stones the river softened its sound, and the heron stood waiting by the bend.",
    "T": "Zwischen den Steinen senkte der Fluss seine Stimme, und der Reiher wartete an der Biegung.",
    "S": "Moss cooled the north bank, fog held the ferry bell, and the mill wheel turned while loaves cooled on the sill.",
    "U": "A brass lantern hung in the shed beside the coiled rope and the dry boots.",
    "V": "The kettle sang on the stove before the first frost arrived.",
}


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return path


def _loc(path: Path, line: int = 1) -> str:
    return f"{path.name}:{line}"


class FixtureReplica:
    """Builds the self-authored fixture: sources, generations, selection, R1/R2."""

    def __init__(self, store: Store, workdir: Path, sources_dir: Path):
        self.store = store
        self.workdir = Path(workdir)
        self.sources_dir = Path(sources_dir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.ids: dict[str, str] = {}
        self.occ: dict[str, str] = {}

    def ingest_sources(self) -> dict:
        ids = {}
        for src in ("A", "B", "C", "Z"):
            path = self.sources_dir / f"{src}.jsonl"
            aid = self.store.write_source_revision(
                str(path), member_name=f"{src}@v1", source_name=src
            )
            ids[src] = aid
            self.store.register_alias(f"{src}@v1", aid)
            for line in (1, 2):
                occ = self.store.find_occurrence(aid, f"{path.name}:{line}")
                if occ:
                    self.occ[f"{src}:{path.name}:{line}"] = occ["occurrence_key"]
        self.ids.update(ids)
        return ids

    def _gen_artifact(self, *, key: str, job_id: str, input_records: list[dict],
                      output_path: Path, output_id: str, output_text: str,
                      parent_artifact_ids: list[str], transform: str,
                      param_digest: str, model: str | None = "none",
                      model_present: bool = True,
                      try_read_outside: str | None = None) -> str:
        harness = ClosedInputHarness()
        res = harness.run_fixed_output_job(
            job_id=job_id, input_records=input_records,
            output_text=output_text, used_keys=[r["key"] for r in input_records],
            model=model, model_present=model_present,
            try_read_outside=try_read_outside,
        )
        write_jsonl(output_path, [{"id": output_id, "text": output_text}])
        parents = [{"artifact_id": r["artifact_id"], "locator": r["locator"], "role": "used"}
                   for r in input_records]
        edge = {
            "child_locator": _loc(output_path, 1),
            "transform_name": transform,
            "transform_version": "1",
            "param_digest": param_digest,
            "parent_mode": "all",
            "label": "observed",
            "generation": True,
            "parents": parents,
            "harness_log": res.log_entries([r["key"] for r in input_records]),
        }
        aid = self.store.write_artifact(
            kind="generated", path=str(output_path),
            step_name=transform, step_version="1", param_digest=param_digest,
            input_ids=parent_artifact_ids, edge_specs=[edge],
            metadata={"job_id": job_id, "output_id": output_id},
        )
        self.ids[key] = aid
        self.store.register_alias(key, aid)
        return aid

    def build_generations(self) -> dict:
        A = self.ids["A"]
        a_x = self.store.find_occurrence(A, "A.jsonl:1")
        a_s = self.store.find_occurrence(A, "A.jsonl:2")
        C = self.ids["C"]
        c_s = self.store.find_occurrence(C, "C.jsonl:1")
        texts = FIXTURE_TEXTS

        p_path = self.workdir / "gen_P.jsonl"
        p_aid = self._gen_artifact(
            key="gen:P", job_id="job-P",
            input_records=[{"key": a_x["occurrence_key"], "artifact_id": A,
                            "locator": "A.jsonl:1"}],
            output_path=p_path, output_id="p", output_text=texts["P"],
            parent_artifact_ids=[A], transform="paraphrase",
            param_digest=sha256_text(canonical_json({"fixed_output": "P", "v": 1})),
        )
        p_occ = self.store.find_occurrence(p_aid, _loc(p_path, 1))
        t_path = self.workdir / "gen_T.jsonl"
        t_aid = self._gen_artifact(
            key="gen:T", job_id="job-T",
            input_records=[{"key": p_occ["occurrence_key"], "artifact_id": p_aid,
                            "locator": _loc(p_path, 1)}],
            output_path=t_path, output_id="t", output_text=texts["T"],
            parent_artifact_ids=[p_aid], transform="translate",
            param_digest=sha256_text(canonical_json({"fixed_output": "T", "v": 1})),
        )
        s_path = self.workdir / "gen_S.jsonl"
        s_aid = self._gen_artifact(
            key="gen:S", job_id="job-S",
            input_records=[
                {"key": a_s["occurrence_key"], "artifact_id": A, "locator": "A.jsonl:2"},
                {"key": c_s["occurrence_key"], "artifact_id": C, "locator": "C.jsonl:1"},
            ],
            output_path=s_path, output_id="s", output_text=texts["S"],
            parent_artifact_ids=[A, C], transform="summary",
            param_digest=sha256_text(canonical_json({"fixed_output": "S", "v": 1})),
        )
        return {"gen:P": p_aid, "gen:T": t_aid, "gen:S": s_aid}

    def build_dedup(self, keep: str = "A") -> tuple[str, dict]:
        """Observed exact-dedup selection. keep='A' keeps a-x (fixture main),
        keep='B' keeps b-x (swapped-winner variant)."""
        A, B = self.ids["A"], self.ids["B"]
        occ_key = "a-x" if keep == "A" else "b-x"
        winner_art = A if keep == "A" else B
        loser_art = B if keep == "A" else A
        winner = self.store.find_occurrence(winner_art, f"{keep}.jsonl:1")
        loser = self.store.find_occurrence(loser_art, f"{'B' if keep == 'A' else 'A'}.jsonl:1")
        out = self.workdir / f"dedup_{keep}.jsonl"
        write_jsonl(out, [{"id": "x", "text": FIXTURE_TEXTS["X"]}])
        edge = {
            "child_locator": _loc(out, 1),
            "transform_name": "exact_dedup_selection",
            "transform_version": "1",
            "param_digest": sha256_text(canonical_json({"keeps": keep, "v": 1})),
            "parent_mode": "any",
            "label": "observed",
            "generation": False,
            "parents": [
                {"artifact_id": winner_art, "locator": winner["locator"], "role": "chosen"},
                {"artifact_id": loser_art, "locator": loser["locator"], "role": "alternative"},
            ],
        }
        aid = self.store.write_artifact(
            kind="selection", path=str(out),
            step_name="exact_dedup_selection", step_version="1",
            param_digest=edge["param_digest"], input_ids=[A, B],
            edge_specs=[edge],
            metadata={"keeps": keep, "winner": occ_key, "loser": f"{'B' if keep == 'A' else 'A'}-x"},
        )
        self.ids[f"dedup:{keep}"] = aid
        self.store.register_alias(f"dedup:{keep}", aid)
        self.store.write_drop(
            artifact_id=loser_art, occurrence_key=loser["occurrence_key"],
            reason="dedup_loser", winner_key=winner["occurrence_key"],
            group_key=sha256_text(canonical_json(sorted([
                winner["occurrence_key"], loser["occurrence_key"]]))),
            locator=loser["locator"],
            metadata={"step": f"dedup:{keep}"},
        )
        return aid, {"winner": winner, "loser": loser, "artifact": aid}

    def build_release(self, name: str, *, rows: list[dict], edges: list[dict],
                      input_ids: list[str], output_path: Path, step_name: str,
                      param_digest: str) -> str:
        write_jsonl(output_path, rows)
        aid = self.store.write_artifact(
            kind="release", path=str(output_path),
            step_name=step_name, step_version="1", param_digest=param_digest,
            input_ids=input_ids, edge_specs=edges,
            metadata={"release_name": name},
        )
        self.ids[name] = aid
        self.store.register_alias(name, aid)
        return aid

    def build_releases(self) -> dict:
        A, B, C, Z = self.ids["A"], self.ids["B"], self.ids["C"], self.ids["Z"]
        texts = FIXTURE_TEXTS
        gen_p, gen_t, gen_s = self.ids["gen:P"], self.ids["gen:T"], self.ids["gen:S"]
        dedup_a, _dedup_info = self.build_dedup("A")
        self._build_release_from(
            "R1", dedup_id=dedup_a, output_name="R1.jsonl",
            rows=[{"id": "x", "text": texts["X"]}, {"id": "p", "text": texts["P"]},
                  {"id": "t", "text": texts["T"]}, {"id": "s", "text": texts["S"]},
                  {"id": "u", "text": texts["U"]}],
            sources={"x": (dedup_a, "dedup_A.jsonl:1", "copy"),
                     "p": (gen_p, "gen_P.jsonl:1", "copy"),
                     "t": (gen_t, "gen_T.jsonl:1", "copy"),
                     "s": (gen_s, "gen_S.jsonl:1", "copy"),
                     "u": (Z, "Z.jsonl:1", "copy")},
            input_ids=[dedup_a, gen_p, gen_t, gen_s, Z],
        )
        # R2 built from B and unrelated records only.
        self._build_release_from(
            "R2", dedup_id=None, output_name="R2.jsonl",
            rows=[{"id": "x", "text": texts["X"]}, {"id": "u", "text": texts["U"]},
                  {"id": "v", "text": texts["V"]}],
            sources={"x": (B, "B.jsonl:1", "copy"),
                     "u": (Z, "Z.jsonl:1", "copy"),
                     "v": (Z, "Z.jsonl:2", "copy")},
            input_ids=[B, Z],
        )
        # Swapped-winner variant: byte-identical R1 with dedup keeping B's copy.
        dedup_b, _ = self.build_dedup("B")
        self._build_release_from(
            "R1_swapped", dedup_id=dedup_b, output_name="R1_swapped.jsonl",
            rows=[{"id": "x", "text": texts["X"]}, {"id": "p", "text": texts["P"]},
                  {"id": "t", "text": texts["T"]}, {"id": "s", "text": texts["S"]},
                  {"id": "u", "text": texts["U"]}],
            sources={"x": (dedup_b, "dedup_B.jsonl:1", "copy"),
                     "p": (gen_p, "gen_P.jsonl:1", "copy"),
                     "t": (gen_t, "gen_T.jsonl:1", "copy"),
                     "s": (gen_s, "gen_S.jsonl:1", "copy"),
                     "u": (Z, "Z.jsonl:1", "copy")},
            input_ids=[dedup_b, gen_p, gen_t, gen_s, Z],
        )
        return {"R1": self.ids["R1"], "R2": self.ids["R2"],
                "R1_swapped": self.ids["R1_swapped"]}

    def _build_release_from(self, name: str, *, dedup_id, output_name: str,
                            rows: list[dict], sources: dict,
                            input_ids: list[str]):
        out = self.workdir / output_name
        edges = []
        for idx, row in enumerate(rows, start=1):
            art_id, loc, transform = sources[row["id"]]
            edges.append({
                "child_locator": _loc(out, idx),
                "transform_name": "release_merge",
                "transform_version": "1",
                "param_digest": sha256_text(canonical_json({"release": name, "v": 1})),
                "parent_mode": "all",
                "label": "observed",
                "generation": False,
                "parents": [{"artifact_id": art_id, "locator": loc, "role": "used"}],
                "metadata": {"source_step": transform},
            })
        self.build_release(
            name, rows=rows, edges=edges, input_ids=input_ids,
            output_path=out, step_name="release_build",
            param_digest=sha256_text(canonical_json({"release": name, "v": 1})),
        )

    def build_fixture(self) -> dict:
        self.ingest_sources()
        self.build_generations()
        self.build_releases()
        return dict(self.ids)
