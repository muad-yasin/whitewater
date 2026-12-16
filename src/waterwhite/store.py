"""The evidence store: one SQLite file, the only writer (Section 3.4).

WAL, full synchronous writes, versioned schema migrated stepwise.  It holds
sources, occurrences, fingerprints, edges (with generation harness logs),
drops, artifacts, runs, step traces, checkpoints and map bindings.  It never
stores record text (3.1).

Four loud checks stop the query with a named error and nonzero exit and print no
answer (3.4):
  1. a map whose count or digest does not match its artifact;
  2. an edge whose parent occurrence is absent;
  3. a present trace whose consumed-sample count differs from its step's batch
     size;
  4. an artifact whose digest no longer matches its file.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Iterable

from .errors import LoudCheckError, StoreWriteError
from .normalize import fingerprint

SCHEMA_VERSION = 3
DERIVED_LABELS = {"recovered", "candidates", "unknown"}
ALL_LABELS = {"observed", "mapped", "recovered", "candidates", "file-level", "unknown"}


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def line_count(path: str | os.PathLike) -> int:
    with open(path, "r", encoding="utf-8") as f:
        return sum(1 for _ in f)


def occurrence_key(artifact_id: str, locator: str) -> str:
    return f"{artifact_id}:{locator}"


def source_revision_instance_id(content_digest: str, member_name: str) -> str:
    """Decision 29: for an ingested source revision, content digest and member
    name it is registered under."""
    payload = {
        "kind": "source_revision",
        "content_digest": content_digest,
        "member_name": member_name,
    }
    return sha256_text(canonical_json(payload))


def artifact_instance_id(*, kind: str, content_digest: str, step_name: str,
                         step_version: str, param_digest: str,
                         input_ids: list[str], edge_digest: str) -> str:
    """Decision 29 / 3.1: content digest, then edge digest, then instance id.

    The edge digest is taken over each child's locator and its parents' instance
    ids and locators, never by occurrence key and never by this artifact's own
    instance id (no cycle).
    """
    payload = {
        "kind": kind,
        "content_digest": content_digest,
        "step_name": step_name,
        "step_version": step_version,
        "param_digest": param_digest,
        "input_ids": list(input_ids),
        "edge_digest": edge_digest,
    }
    return sha256_text(canonical_json(payload))


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sources (
    source_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS artifacts (
    artifact_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    path TEXT,
    content_digest TEXT,
    declared_count INTEGER,
    step_name TEXT,
    step_version TEXT,
    param_digest TEXT,
    input_ids TEXT,
    edge_digest TEXT,
    megatron_version TEXT,
    metadata TEXT,
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS source_members (
    member_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id INTEGER NOT NULL REFERENCES sources(source_id),
    name TEXT NOT NULL,
    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id),
    locator_prefix TEXT DEFAULT '',
    locators_json TEXT,
    UNIQUE(source_id, name)
);
CREATE TABLE IF NOT EXISTS occurrences (
    occurrence_key TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id),
    locator TEXT NOT NULL,
    ordinal INTEGER,
    fingerprint TEXT NOT NULL,
    UNIQUE(artifact_id, locator)
);
CREATE TABLE IF NOT EXISTS artifacts_names (
    alias TEXT PRIMARY KEY,
    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id)
);
CREATE TABLE IF NOT EXISTS edges (
    edge_id INTEGER PRIMARY KEY AUTOINCREMENT,
    child_key TEXT NOT NULL REFERENCES occurrences(occurrence_key),
    transform_name TEXT NOT NULL,
    transform_version TEXT NOT NULL,
    param_digest TEXT NOT NULL,
    parent_mode TEXT NOT NULL CHECK(parent_mode IN ('all','any','none')),
    label TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0,
    harness_log_id INTEGER,
    bound_established INTEGER NOT NULL DEFAULT 0,
    chosen_parent_key TEXT,
    metadata TEXT
);
CREATE TABLE IF NOT EXISTS edge_parents (
    edge_id INTEGER NOT NULL REFERENCES edges(edge_id),
    parent_key TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('used','chosen','alternative','in_scope_only')),
    ord INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY(edge_id, parent_key, role)
);
CREATE TABLE IF NOT EXISTS harness_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id TEXT NOT NULL,
    log_digest TEXT,
    entries TEXT NOT NULL,
    model_present INTEGER NOT NULL DEFAULT 1,
    model TEXT
);
CREATE TABLE IF NOT EXISTS drops (
    drop_id INTEGER PRIMARY KEY AUTOINCREMENT,
    artifact_id TEXT,
    occurrence_key TEXT,
    reason TEXT NOT NULL,
    winner_key TEXT,
    group_key TEXT,
    locator TEXT,
    metadata TEXT
);
CREATE TABLE IF NOT EXISTS shard_maps (
    map_id INTEGER PRIMARY KEY AUTOINCREMENT,
    artifact_id TEXT NOT NULL REFERENCES artifacts(artifact_id),
    map_namespace TEXT NOT NULL,
    derivation_mode TEXT NOT NULL CHECK(derivation_mode IN ('position','token_matching')),
    verification TEXT NOT NULL CHECK(verification IN ('passed','failed','not_run')),
    label TEXT NOT NULL,
    declared_count INTEGER NOT NULL,
    artifact_digest TEXT NOT NULL,
    map_digest TEXT NOT NULL,
    tokenizer_version TEXT,
    UNIQUE(artifact_id, map_namespace)
);
CREATE TABLE IF NOT EXISTS shard_map_rows (
    map_id INTEGER NOT NULL REFERENCES shard_maps(map_id),
    ordinal INTEGER NOT NULL,
    occurrence_key TEXT,
    fingerprint TEXT,
    token_start INTEGER NOT NULL,
    token_end INTEGER NOT NULL,
    label TEXT NOT NULL,
    candidate_keys TEXT,
    PRIMARY KEY(map_id, ordinal)
);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    description TEXT,
    metadata TEXT
);
CREATE TABLE IF NOT EXISTS run_segments (
    segment_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    mixture_id TEXT,
    megatron_version TEXT,
    seed INTEGER,
    settings_json TEXT,
    cache_dir TEXT,
    cache_digests_json TEXT,
    cache_files_json TEXT,
    batch_size INTEGER,
    step_start INTEGER,
    step_end INTEGER,
    sample_offset INTEGER DEFAULT 0,
    parent_checkpoint_id TEXT,
    metadata TEXT
);
CREATE TABLE IF NOT EXISTS mixtures (
    mixture_id TEXT PRIMARY KEY,
    directory TEXT,
    shard_ids_json TEXT NOT NULL,
    settings_json TEXT,
    snapshot_digest TEXT,
    artifact_id TEXT
);
CREATE TABLE IF NOT EXISTS step_traces (
    trace_id INTEGER PRIMARY KEY AUTOINCREMENT,
    segment_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    consumed_samples INTEGER NOT NULL,
    batch_size INTEGER NOT NULL,
    coverage_mark TEXT,
    uncovered_range_json TEXT,
    operator_note TEXT,
    trace_digest TEXT,
    UNIQUE(run_id, step)
);
CREATE TABLE IF NOT EXISTS step_trace_rows (
    trace_id INTEGER NOT NULL REFERENCES step_traces(trace_id),
    sample_index INTEGER NOT NULL,
    shard_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    token_start INTEGER NOT NULL,
    token_end INTEGER NOT NULL,
    PRIMARY KEY(trace_id, sample_index, shard_id, ordinal, token_start, token_end)
);
CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    segment_id TEXT NOT NULL,
    step INTEGER NOT NULL,
    parent_checkpoint_id TEXT,
    mixture_id TEXT,
    metadata TEXT
);
CREATE TABLE IF NOT EXISTS verified_versions (
    megatron_version TEXT PRIMARY KEY,
    f9_verified INTEGER NOT NULL,
    f6_verified INTEGER NOT NULL,
    note TEXT
);
CREATE INDEX IF NOT EXISTS idx_edges_child ON edges(child_key);
CREATE INDEX IF NOT EXISTS idx_edges_log ON edges(harness_log_id);
CREATE INDEX IF NOT EXISTS idx_edge_parents_edge ON edge_parents(edge_id);
CREATE INDEX IF NOT EXISTS idx_edge_parents_parent ON edge_parents(parent_key);
CREATE INDEX IF NOT EXISTS idx_occurrences_artifact ON occurrences(artifact_id);
CREATE INDEX IF NOT EXISTS idx_shard_map_rows_map ON shard_map_rows(map_id);
CREATE INDEX IF NOT EXISTS idx_drops_artifact ON drops(artifact_id);
CREATE INDEX IF NOT EXISTS idx_trace_rows_trace ON step_trace_rows(trace_id);
"""


class Store:
    def __init__(self, path: str | os.PathLike, *, create: bool = True):
        self.path = str(path)
        if not create and not os.path.exists(self.path):
            raise StoreWriteError(f"store does not exist: {self.path}")
        if create:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = FULL")
        if create:
            self._migrate()

    def _migrate(self):
        cur = self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='meta'"
        )
        version = 0
        if cur.fetchone():
            row = self.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
            if row:
                version = int(row["value"])
        if version < SCHEMA_VERSION:
            with self.conn:
                if 0 < version < 2:
                    for t in ("checkpoints", "step_trace_rows", "step_traces",
                              "mixtures", "run_segments", "runs"):
                        self.conn.execute(f"DROP TABLE IF EXISTS {t}")
                self.conn.executescript(SCHEMA_SQL)
                self.conn.execute(
                    "INSERT OR REPLACE INTO meta(key,value) VALUES('schema_version',?)",
                    (str(SCHEMA_VERSION),),
                )

    def close(self):
        self.conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------
    # Low-level read helpers
    # ------------------------------------------------------------------
    def execute(self, sql: str, params: Iterable = ()):
        return self.conn.execute(sql, tuple(params))

    def get_artifact(self, artifact_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM artifacts WHERE artifact_id=?", (artifact_id,)
        ).fetchone()
        return dict(row) if row else None

    def all_artifacts(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM artifacts")]

    def get_occurrences(self, artifact_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM occurrences WHERE artifact_id=? ORDER BY rowid", (artifact_id,)
        )]

    def get_occurrence(self, key: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM occurrences WHERE occurrence_key=?", (key,)
        ).fetchone()
        return dict(row) if row else None

    def find_occurrence(self, artifact_id: str, locator: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM occurrences WHERE artifact_id=? AND locator=?",
            (artifact_id, locator),
        ).fetchone()
        return dict(row) if row else None

    def get_edges_for_child(self, child_key: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM edges WHERE child_key=? ORDER BY edge_id", (child_key,)
        )]

    def get_edges_in_artifact(self, artifact_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT e.* FROM edges e JOIN occurrences o ON o.occurrence_key=e.child_key "
            "WHERE o.artifact_id=? ORDER BY e.edge_id", (artifact_id,)
        )]

    def get_edge_parents(self, edge_id: int) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM edge_parents WHERE edge_id=? ORDER BY ord, parent_key, role",
            (edge_id,),
        )]

    def get_harness_log(self, log_id: int | None) -> dict | None:
        if log_id is None:
            return None
        row = self.conn.execute(
            "SELECT * FROM harness_logs WHERE log_id=?", (log_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["entries_parsed"] = json.loads(d["entries"])
        except Exception:
            d["entries_parsed"] = None
        return d

    def get_drops(self, artifact_id: str | None = None) -> list[dict]:
        if artifact_id is None:
            rows = self.conn.execute("SELECT * FROM drops ORDER BY drop_id")
        else:
            rows = self.conn.execute(
                "SELECT * FROM drops WHERE artifact_id=? ORDER BY drop_id", (artifact_id,)
            )
        return [dict(r) for r in rows]

    def register_alias(self, alias: str, artifact_id: str):
        if not self.get_artifact(artifact_id):
            raise StoreWriteError(f"artifact not registered: {artifact_id}")
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO artifacts_names(alias, artifact_id) VALUES(?,?)",
                (alias, artifact_id),
            )

    def resolve(self, name_or_id: str) -> str | None:
        if self.get_artifact(name_or_id):
            return name_or_id
        row = self.conn.execute(
            "SELECT artifact_id FROM artifacts_names WHERE alias=?", (name_or_id,)
        ).fetchone()
        return row["artifact_id"] if row else None

    # ------------------------------------------------------------------
    # Writing artifacts
    # ------------------------------------------------------------------
    def _parse_jsonl(self, path: str, lenient: bool = False) -> tuple[list[tuple[str, str, str]], int, str]:
        """Return (locator, fingerprint, id?), count, content_digest.

        With lenient=True (raw source revisions before sanitization), blank or
        unparseable lines still get an occurrence keyed by locator and a
        fingerprint of the raw line, so the sanitizer step can account for them
        as drops without losing the declared count-and-digest rule."""
        p = Path(path)
        data = p.read_bytes()
        digest = sha256_bytes(data)
        rows: list[tuple[str, str, str]] = []
        text = data.decode("utf-8")
        lines = text.splitlines()
        for i, line in enumerate(lines, start=1):
            loc = f"{p.name}:{i}"
            if not line.strip():
                if lenient:
                    rows.append((loc, fingerprint(""), ""))
                    continue
                raise StoreWriteError(f"blank line in JSONL artifact {path} at line {i}")
            try:
                obj = json.loads(line)
            except Exception as e:
                if lenient:
                    rows.append((loc, fingerprint("raw:" + line), ""))
                    continue
                raise StoreWriteError(f"invalid JSON in {path} line {i}: {e}")
            if not isinstance(obj, dict) or "text" not in obj:
                if lenient:
                    rows.append((loc, fingerprint("raw:" + line), str(obj.get("id", "")) if isinstance(obj, dict) else ""))
                    continue
                raise StoreWriteError(f"JSONL record in {path} line {i} lacks text")
            rows.append((loc, fingerprint(str(obj["text"])), str(obj.get("id", ""))))
        return rows, len(lines), digest

    def register_source(self, name: str) -> int:
        with self.conn:
            self.conn.execute("INSERT OR IGNORE INTO sources(name) VALUES(?)", (name,))
        row = self.conn.execute("SELECT source_id FROM sources WHERE name=?", (name,)).fetchone()
        return int(row["source_id"])

    def register_member(self, source_name: str, member_name: str, artifact_id: str,
                        locator_prefix: str = "", locators: list[str] | None = None):
        if not self.get_artifact(artifact_id):
            raise StoreWriteError(f"artifact not registered: {artifact_id}")
        sid = self.register_source(source_name)
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO source_members(source_id,name,artifact_id,locator_prefix,locators_json) "
                "VALUES(?,?,?,?,?)",
                (sid, member_name, artifact_id, locator_prefix or "",
                 canonical_json(locators) if locators is not None else None),
            )

    def write_source_revision(self, path: str, member_name: str, *,
                              source_name: str | None = None,
                              locator_prefix: str = "",
                              declared_count: int | None = None,
                              declared_digest: str | None = None,
                              allow_raw_lines: bool = False) -> str:
        """Ingest a JSONL source revision in one transaction under the declared
        count and file digest rule (3.4).  Its instance id is content digest and
        the member name it is registered under (3.1, Decision 29)."""
        rows, count, digest = self._parse_jsonl(path, lenient=allow_raw_lines)
        if declared_count is not None and declared_count != count:
            raise StoreWriteError(
                f"declared count {declared_count} does not match file count {count} for {path}"
            )
        if declared_digest is not None and declared_digest != digest:
            raise StoreWriteError(
                f"declared digest {declared_digest} does not match file digest {digest} for {path}"
            )
        aid = source_revision_instance_id(digest, member_name)
        existing = self.get_artifact(aid)
        if existing:
            return aid
        with self.conn:
            self.conn.execute(
                "INSERT INTO artifacts(artifact_id,kind,path,content_digest,declared_count,metadata) "
                "VALUES(?,?,?,?,?,?)",
                (aid, "source_revision", str(Path(path).resolve()), digest, count,
                 canonical_json({"member_name": member_name})),
            )
            self.conn.executemany(
                "INSERT INTO occurrences(occurrence_key,artifact_id,locator,fingerprint) "
                "VALUES(?,?,?,?)",
                [(occurrence_key(aid, loc), aid, loc, fp) for loc, fp, _rid in rows],
            )
        if source_name is not None:
            self.register_member(source_name, member_name, aid, locator_prefix=locator_prefix)
        return aid

    def write_artifact(self, *, kind: str, path: str, step_name: str,
                       step_version: str, param_digest: str,
                       input_ids: list[str],
                       edge_specs: list[dict] | None = None,
                       declared_count: int | None = None,
                       declared_digest: str | None = None,
                       metadata: dict | None = None,
                       megatron_version: str | None = None,
                       parse_text: bool = True) -> str:
        """Write an artifact and its occurrences/edges in one transaction.

        edge_specs entries:
          {child_locator, transform_name, transform_version, param_digest,
           parent_mode, label, generation, parents: [{artifact_id, locator, role}],
           harness_log: {job_id, input_scope, reads, used, model_present, model,
                         log_digest?} (optional)}
        """
        rows: list[tuple[str, str, str]] = []
        if parse_text:
            rows, count, digest = self._parse_jsonl(path)
        else:
            p = Path(path)
            data = p.read_bytes()
            count = declared_count if declared_count is not None else 0
            digest = sha256_bytes(data)
        if declared_count is not None and declared_count != count:
            raise StoreWriteError(
                f"declared count {declared_count} does not match artifact count {count}"
            )
        if declared_digest is not None and declared_digest != digest:
            raise StoreWriteError(
                f"declared digest {declared_digest} does not match artifact digest {digest}"
            )
        edge_specs = edge_specs or []
        # Compute edge digest over edge records without occurrence keys / own id.
        canonical_edges = []
        log_by_spec: list[tuple[dict, dict | None]] = []
        for spec in sorted(edge_specs, key=lambda s: s.get("child_locator", "")):
            canon_parents = []
            for par in spec.get("parents", []):
                if par.get("artifact_id") == "__self__":
                    canon_parents.append({"locator": par["locator"], "role": par.get("role", "used")})
                else:
                    canon_parents.append({
                        "artifact_id": par["artifact_id"],
                        "locator": par["locator"],
                        "role": par.get("role", "used"),
                    })
            log = spec.get("harness_log")
            log_for_digest = None
            if log is not None:
                log_for_digest = {
                    k: log.get(k) for k in ("job_id", "input_scope", "reads", "used",
                                            "model_present", "model")
                }
            rec = {
                "child_locator": spec.get("child_locator"),
                "parents": canon_parents,
                "transform_name": spec.get("transform_name"),
                "transform_version": spec.get("transform_version"),
                "param_digest": spec.get("param_digest"),
                "parent_mode": spec.get("parent_mode", "all"),
                "label": spec.get("label", "observed"),
                "generation": bool(spec.get("generation", False)),
                "harness_log": log_for_digest,
            }
            canonical_edges.append(rec)
            log_by_spec.append((spec, log))
        edge_digest = sha256_text(canonical_json(canonical_edges))
        aid = artifact_instance_id(
            kind=kind, content_digest=digest, step_name=step_name,
            step_version=step_version, param_digest=param_digest,
            input_ids=input_ids, edge_digest=edge_digest,
        )
        if self.get_artifact(aid):
            return aid

        occ_key_by_loc = {loc: occurrence_key(aid, loc) for loc, _fp, _rid in rows}
        # Validate parent existence before writing (store API enforces it; a
        # direct DB mutation is what the loud check catches).  Non-self parent
        # keys are checked in batches to keep large artifacts linear.
        needed_parents: dict[str, dict] = {}
        for spec in edge_specs:
            for par in spec.get("parents", []):
                if par.get("artifact_id") == "__self__":
                    pk = occ_key_by_loc.get(par["locator"])
                    if pk is None:
                        raise StoreWriteError(f"parent occurrence not registered: {par}")
                else:
                    pk = occurrence_key(par["artifact_id"], par["locator"])
                    needed_parents.setdefault(pk, par)
        if needed_parents:
            found: set[str] = set()
            keys = list(needed_parents)
            for start in range(0, len(keys), 500):
                part = keys[start:start + 500]
                qs = ",".join("?" for _ in part)
                for row in self.conn.execute(
                        f"SELECT occurrence_key FROM occurrences WHERE occurrence_key IN ({qs})",
                        part):
                    found.add(row["occurrence_key"])
            for pk in keys:
                if pk not in found:
                    raise StoreWriteError(
                        f"parent occurrence not registered: {needed_parents[pk]}")

        with self.conn:
            self.conn.execute(
                "INSERT INTO artifacts(artifact_id,kind,path,content_digest,declared_count,"
                "step_name,step_version,param_digest,input_ids,edge_digest,megatron_version,metadata) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (aid, kind, str(Path(path).resolve()), digest, count,
                 step_name, step_version, param_digest,
                 canonical_json(list(input_ids)), edge_digest,
                 megatron_version, canonical_json(metadata or {})),
            )
            self.conn.executemany(
                "INSERT INTO occurrences(occurrence_key,artifact_id,locator,fingerprint) "
                "VALUES(?,?,?,?)",
                [(occ_key_by_loc[loc], aid, loc, fp) for loc, fp, _rid in rows],
            )
            for spec, log in log_by_spec:
                child_key = occ_key_by_loc[spec["child_locator"]]
                log_id = None
                gen = bool(spec.get("generation", False))
                bound = 0
                if log is not None:
                    entries = {
                        "job_id": log.get("job_id"),
                        "input_scope": list(log.get("input_scope", [])),
                        "reads": list(log.get("reads", [])),
                        "used": list(log.get("used", [])),
                        "refused": list(log.get("refused", [])),
                        "model_present": bool(log.get("model_present", True)),
                        "model": log.get("model"),
                    }
                    log_digest = sha256_text(canonical_json(entries))
                    self.conn.execute(
                        "INSERT INTO harness_logs(job_id,log_digest,entries,model_present,model) "
                        "VALUES(?,?,?,?,?)",
                        (entries["job_id"], log_digest, canonical_json(entries),
                         1 if entries["model_present"] else 0, entries["model"]),
                    )
                    log_id = self.conn.execute("SELECT last_insert_rowid() AS id").fetchone()["id"]
                    bound = 1 if self._log_bound_valid(entries) else 0
                chosen_key = None
                parents = spec.get("parents", [])
                for par in parents:
                    if par.get("artifact_id") == "__self__":
                        pk = occ_key_by_loc[par["locator"]]
                    else:
                        pk = occurrence_key(par["artifact_id"], par["locator"])
                    role = par.get("role", "used")
                    if role == "chosen":
                        chosen_key = pk
                cur = self.conn.execute(
                    "INSERT INTO edges(child_key,transform_name,transform_version,param_digest,"
                    "parent_mode,label,generation,harness_log_id,bound_established,chosen_parent_key,metadata) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (child_key, spec.get("transform_name", "copy"),
                     spec.get("transform_version", "1"),
                     spec.get("param_digest", sha256_text("")),
                     spec.get("parent_mode", "all"), spec.get("label", "observed"),
                     1 if gen else 0, log_id, bound, chosen_key,
                     canonical_json(spec.get("metadata") or {})),
                )
                edge_id = cur.lastrowid
                self.conn.executemany(
                    "INSERT INTO edge_parents(edge_id,parent_key,role,ord) VALUES(?,?,?,?)",
                    [(edge_id,
                      (occ_key_by_loc[par["locator"]] if par.get("artifact_id") == "__self__"
                       else occurrence_key(par["artifact_id"], par["locator"])),
                      par.get("role", "used"), i)
                     for i, par in enumerate(parents)],
                )
        return aid

    def _log_bound_valid(self, entries: dict) -> bool:
        """Established when the stored log lists every read and no record
        outside the edge's input scope (3.3, 2.2(g))."""
        scope = set(entries.get("input_scope", []))
        reads = list(entries.get("reads", []))
        if not scope:
            return False
        return all(r in scope for r in reads)

    def write_drop(self, *, artifact_id: str | None, occurrence_key: str | None,
                   reason: str, winner_key: str | None = None,
                   group_key: str | None = None, locator: str | None = None,
                   metadata: dict | None = None):
        with self.conn:
            self.conn.execute(
                "INSERT INTO drops(artifact_id,occurrence_key,reason,winner_key,group_key,locator,metadata) "
                "VALUES(?,?,?,?,?,?,?)",
                (artifact_id, occurrence_key, reason, winner_key, group_key, locator,
                 canonical_json(metadata or {})),
            )

    # ------------------------------------------------------------------
    # Maps
    # ------------------------------------------------------------------
    def write_map(self, *, artifact_id: str, map_namespace: str,
                  derivation_mode: str, verification: str,
                  label: str, rows: list[dict],
                  declared_count: int, artifact_digest: str,
                  tokenizer_version: str | None = None) -> int:
        """Write a companion map in one transaction (3.4).

        Refuses unless the declared record count and artifact digest match the
        artifact on disk; refuses a label stronger than the derivation allows.
        """
        art = self.get_artifact(artifact_id)
        if not art:
            raise StoreWriteError(f"artifact not registered: {artifact_id}")
        if derivation_mode not in ("position", "token_matching"):
            raise StoreWriteError(f"invalid derivation mode: {derivation_mode}")
        if verification not in ("passed", "failed", "not_run"):
            raise StoreWriteError(f"invalid verification result: {verification}")
        if len(rows) != declared_count:
            raise StoreWriteError(
                f"map count mismatch: declared {declared_count}, got {len(rows)} rows"
            )
        # A shard map must cover every record of the shard artifact (3.4,
        # Check 4): its declared count and ordinal set must equal the
        # artifact's own record count/occurrence ordinals.  Refuse before the
        # write transaction so a refused map leaves no map row behind.
        art_count = art.get("declared_count")
        if art_count is None:
            art_count = len(self.get_occurrences(artifact_id))
        if int(declared_count) != int(art_count):
            raise StoreWriteError(
                f"map count mismatch: declared {declared_count}, artifact has "
                f"{art_count} records for {artifact_id}"
            )
        art_occ_ordinals = {
            int(o["ordinal"]) for o in self.get_occurrences(artifact_id)
            if o.get("ordinal") is not None
        }
        if not art_occ_ordinals:
            art_occ_ordinals = set(range(int(art_count)))
        row_ordinals = [int(r["ordinal"]) for r in rows]
        if len(set(row_ordinals)) != len(row_ordinals) or set(row_ordinals) != art_occ_ordinals:
            raise StoreWriteError(
                f"map count/ordinal mismatch: rows for {artifact_id} must cover "
                f"each shard occurrence ordinal exactly once (expected "
                f"{sorted(art_occ_ordinals)}, got {sorted(row_ordinals)})"
            )
        # Check artifact on disk and stored artifact digest.
        p = art.get("path")
        if not p or not os.path.exists(p):
            raise StoreWriteError(f"artifact file missing for {artifact_id}")
        disk_digest = sha256_file(p)
        if disk_digest != artifact_digest:
            raise StoreWriteError(
                f"map digest mismatch: declared {artifact_digest}, file {disk_digest}"
            )
        if art.get("content_digest") and art["content_digest"] != disk_digest:
            raise StoreWriteError(
                f"artifact digest mismatch: stored {art['content_digest']}, file {disk_digest}"
            )
        # Label strength check.
        if label not in DERIVED_LABELS:
            raise StoreWriteError(
                f"label {label!r} is stronger than derivation mode {derivation_mode} allows"
            )
        if verification != "passed" and label != "unknown":
            raise StoreWriteError(
                f"label {label!r} needs passed verification (got {verification})"
            )
        for r in rows:
            rl = r.get("label", label)
            if rl not in DERIVED_LABELS:
                raise StoreWriteError(
                    f"row label {rl!r} is stronger than derivation mode {derivation_mode} allows"
                )
            if verification != "passed" and rl != "unknown":
                raise StoreWriteError(
                    f"row label {rl!r} needs passed verification (got {verification})"
                )
        map_digest = sha256_text(canonical_json(rows))
        with self.conn:
            existing = self.conn.execute(
                "SELECT map_id FROM shard_maps WHERE artifact_id=? AND map_namespace=?",
                (artifact_id, map_namespace),
            ).fetchone()
            if existing:
                raise StoreWriteError(
                    f"map already exists for {artifact_id} in namespace {map_namespace}"
                )
            cur = self.conn.execute(
                "INSERT INTO shard_maps(artifact_id,map_namespace,derivation_mode,verification,"
                "label,declared_count,artifact_digest,map_digest,tokenizer_version) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (artifact_id, map_namespace, derivation_mode, verification, label,
                 declared_count, artifact_digest, map_digest, tokenizer_version),
            )
            map_id = cur.lastrowid
            self.conn.executemany(
                "INSERT INTO shard_map_rows(map_id,ordinal,occurrence_key,fingerprint,"
                "token_start,token_end,label,candidate_keys) VALUES(?,?,?,?,?,?,?,?)",
                [(map_id, int(r["ordinal"]), r.get("occurrence_key"),
                  r.get("fingerprint"), int(r["token_start"]), int(r["token_end"]),
                  r.get("label", label),
                  canonical_json(r["candidate_keys"]) if r.get("candidate_keys") else None)
                 for r in rows],
            )
        return int(map_id)

    def get_maps(self, artifact_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM shard_maps WHERE artifact_id=? ORDER BY map_id", (artifact_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_map_rows(self, map_id: int) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM shard_map_rows WHERE map_id=? ORDER BY ordinal", (map_id,)
        )]

    # ------------------------------------------------------------------
    # Sources / withdrawal expansion
    # ------------------------------------------------------------------
    def get_source(self, name: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM sources WHERE name=?", (name,)).fetchone()
        return dict(row) if row else None

    def get_source_members(self, source_name: str) -> list[dict]:
        src = self.get_source(source_name)
        if not src:
            return []
        rows = self.conn.execute(
            "SELECT * FROM source_members WHERE source_id=? ORDER BY member_id",
            (src["source_id"],),
        ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["locators"] = json.loads(d["locators_json"]) if d.get("locators_json") else None
            out.append(d)
        return out

    # ------------------------------------------------------------------
    # Loud checks (3.4)
    # ------------------------------------------------------------------
    def loud_check_artifact_digest(self, artifact_id: str):
        art = self.get_artifact(artifact_id)
        if not art:
            return
        p = art.get("path")
        if p and os.path.exists(p):
            disk = sha256_file(p)
            if art.get("content_digest") and disk != art["content_digest"]:
                raise LoudCheckError(
                    f"artifact digest mismatch for {artifact_id}: recorded "
                    f"{art['content_digest']}, file has {disk}",
                    code="loud_artifact_digest",
                    details={"artifact": artifact_id, "recorded": art["content_digest"],
                             "file": disk},
                )
        # Map count/digest check for JSONL occurrence records.
        occ = self.conn.execute(
            "SELECT COUNT(*) AS n FROM occurrences WHERE artifact_id=?", (artifact_id,)
        ).fetchone()["n"]
        if (art["kind"] != "mixture" and art.get("declared_count") is not None
                and occ != art["declared_count"]):
            raise LoudCheckError(
                f"map count mismatch for {artifact_id}: declared {art['declared_count']}, "
                f"stored {occ}",
                code="loud_map_count",
                details={"artifact": artifact_id},
            )
        # Shard maps (tokenization maps).
        for m in self.get_maps(artifact_id):
            nrows = self.conn.execute(
                "SELECT COUNT(*) AS n FROM shard_map_rows WHERE map_id=?", (m["map_id"],)
            ).fetchone()["n"]
            if nrows != m["declared_count"]:
                raise LoudCheckError(
                    f"map count mismatch for {artifact_id}: declared {m['declared_count']}, "
                    f"stored {nrows}",
                    code="loud_map_count",
                    details={"artifact": artifact_id, "map_id": m["map_id"]},
                )
            if (art.get("declared_count") is not None
                    and int(m["declared_count"]) != int(art["declared_count"])):
                raise LoudCheckError(
                    f"map count mismatch for {artifact_id}: map declares "
                    f"{m['declared_count']}, artifact has {art['declared_count']}",
                    code="loud_map_count",
                    details={"artifact": artifact_id, "map_id": m["map_id"]},
                )
            if m["artifact_digest"] != (art.get("content_digest") or ""):
                raise LoudCheckError(
                    f"map digest mismatch for {artifact_id}: map has {m['artifact_digest']}, "
                    f"artifact has {art.get('content_digest')}",
                    code="loud_map_digest",
                    details={"artifact": artifact_id, "map_id": m["map_id"]},
                )

    def loud_check_edge_parents(self, child_keys: Iterable[str]):
        seen = set(child_keys)
        for key in seen:
            for e in self.get_edges_for_child(key):
                for par in self.get_edge_parents(e["edge_id"]):
                    if not self.get_occurrence(par["parent_key"]):
                        raise LoudCheckError(
                            f"edge parent occurrence absent: edge {e['edge_id']} names "
                            f"{par['parent_key']}",
                            code="loud_edge_parent_absent",
                            details={"edge_id": e["edge_id"], "parent": par["parent_key"]},
                        )

    def loud_check_traces(self, run_id: str | None = None):
        if run_id is not None:
            traces = self.conn.execute(
                "SELECT * FROM step_traces WHERE run_id=?", (run_id,)
            ).fetchall()
        else:
            traces = self.conn.execute("SELECT * FROM step_traces").fetchall()
        for t in traces:
            if int(t["consumed_samples"]) != int(t["batch_size"]):
                raise LoudCheckError(
                    f"step trace consumed-sample count mismatch: run {t['run_id']} step "
                    f"{t['step']} has {t['consumed_samples']}, batch size is {t['batch_size']}",
                    code="loud_trace_count",
                    details={"run_id": t["run_id"], "step": t["step"]},
                )

    def ancestor_artifact_ids(self, artifact_id: str) -> set[str]:
        """All artifact ids in the ancestor closure (walking edges)."""
        seen_art = set()
        stack = [artifact_id]
        seen_occ = set()
        while stack:
            aid = stack.pop()
            if aid in seen_art:
                continue
            seen_art.add(aid)
            for occ in self.get_occurrences(aid):
                stack_occ = [occ["occurrence_key"]]
                while stack_occ:
                    ck = stack_occ.pop()
                    if ck in seen_occ:
                        continue
                    seen_occ.add(ck)
                    for e in self.get_edges_for_child(ck):
                        for par in self.get_edge_parents(e["edge_id"]):
                            pocc = self.get_occurrence(par["parent_key"])
                            if pocc and pocc["artifact_id"] not in seen_art:
                                stack.append(pocc["artifact_id"])
                                stack_occ.append(par["parent_key"])
        return seen_art

    def loud_check_closure(self, artifact_id: str):
        arts = self.ancestor_artifact_ids(artifact_id)
        child_keys = []
        for aid in arts:
            self.loud_check_artifact_digest(aid)
            child_keys.extend(o["occurrence_key"] for o in self.get_occurrences(aid))
        self.loud_check_edge_parents(child_keys)
        # trace loud checks: run and checkpoint traces are checked on the
        # specific run when checkpoint answers are queried.

    # ------------------------------------------------------------------
    # Shards, mixtures, runs, traces and checkpoints
    # ------------------------------------------------------------------
    def write_shard_artifact(self, *, path: str, idx_path: str | None = None,
                             step_name: str = "tokenization", step_version: str = "1",
                             param_digest: str = "", input_ids: list[str],
                             occurrences: list[dict],
                             declared_count: int | None = None,
                             declared_digest: str | None = None,
                             metadata: dict | None = None) -> str:
        """Write a tokenized shard artifact (3.1, 3.3, 3.4).

        occurrences: [{'ordinal': int, 'fingerprint': hex}, ...]
        Locator in a tokenized shard is its ordinal (3.1).
        """
        p = Path(path)
        data = p.read_bytes()
        digest = sha256_bytes(data)
        count = len(occurrences)
        if declared_count is not None and declared_count != count:
            raise StoreWriteError(
                f"declared count {declared_count} does not match shard occurrences {count}"
            )
        if declared_digest is not None and declared_digest != digest:
            raise StoreWriteError(
                f"declared digest {declared_digest} does not match shard file digest {digest}"
            )
        edge_digest = sha256_text(canonical_json([]))
        aid = artifact_instance_id(
            kind="shard", content_digest=digest, step_name=step_name,
            step_version=step_version, param_digest=param_digest,
            input_ids=input_ids, edge_digest=edge_digest,
        )
        if self.get_artifact(aid):
            return aid
        meta = dict(metadata or {})
        if idx_path:
            meta["idx_path"] = str(Path(idx_path).resolve())
            meta["idx_digest"] = sha256_file(idx_path)
        with self.conn:
            self.conn.execute(
                "INSERT INTO artifacts(artifact_id,kind,path,content_digest,declared_count,"
                "step_name,step_version,param_digest,input_ids,edge_digest,metadata) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                (aid, "shard", str(p.resolve()), digest, count, step_name,
                 step_version, param_digest, canonical_json(list(input_ids)),
                 edge_digest, canonical_json(meta)),
            )
            for occ in occurrences:
                ordinal = int(occ["ordinal"])
                loc = f"ordinal:{ordinal}"
                self.conn.execute(
                    "INSERT INTO occurrences(occurrence_key,artifact_id,locator,ordinal,fingerprint) "
                    "VALUES(?,?,?,?,?)",
                    (occurrence_key(aid, loc), aid, loc, ordinal, occ["fingerprint"]),
                )
        return aid

    def write_mixture(self, *, mixture_id: str, directory: str,
                      shard_ids: list[str], settings: dict,
                      snapshot_path: str) -> str:
        """Write a mixture snapshot (3.1, Decision 27) and its artifact."""
        snapshot = {
            "mixture_id": mixture_id,
            "directory": directory,
            "shard_ids": list(shard_ids),
            "settings": settings,
        }
        p = Path(snapshot_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(canonical_json(snapshot), encoding="utf-8")
        digest = sha256_file(p)
        edge_digest = sha256_text(canonical_json([]))
        aid = artifact_instance_id(
            kind="mixture", content_digest=digest, step_name="mixture_snapshot",
            step_version="1", param_digest=sha256_text(canonical_json(settings)),
            input_ids=list(shard_ids), edge_digest=edge_digest,
        )
        if not self.get_artifact(aid):
            with self.conn:
                self.conn.execute(
                    "INSERT INTO artifacts(artifact_id,kind,path,content_digest,declared_count,"
                    "step_name,step_version,param_digest,input_ids,edge_digest,metadata) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (aid, "mixture", str(p.resolve()), digest, len(shard_ids),
                     "mixture_snapshot", "1", sha256_text(canonical_json(settings)),
                     canonical_json(list(shard_ids)), edge_digest,
                     canonical_json({"mixture_id": mixture_id, "shard_ids": list(shard_ids),
                                     "settings": settings})),
                )
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO mixtures(mixture_id,directory,shard_ids_json,"
                "settings_json,snapshot_digest,artifact_id) VALUES(?,?,?,?,?,?)",
                (mixture_id, directory, canonical_json(list(shard_ids)),
                 canonical_json(settings), digest, aid),
            )
        return aid

    def write_run_segment(self, *, segment_id: str, run_id: str,
                          mixture_id: str | None, megatron_version: str | None,
                          seed: int | None, settings: dict,
                          cache_dir: str | None = None,
                          cache_digests: dict | None = None,
                          cache_files: dict | None = None,
                          batch_size: int = 4, step_start: int = 1,
                          step_end: int | None = None, sample_offset: int = 0,
                          parent_checkpoint_id: str | None = None,
                          metadata: dict | None = None):
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO runs(run_id,description,metadata) VALUES(?,?,?)",
                (run_id, "", canonical_json(metadata or {})),
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO run_segments(segment_id,run_id,mixture_id,"
                "megatron_version,seed,settings_json,cache_dir,cache_digests_json,"
                "cache_files_json,batch_size,step_start,step_end,sample_offset,"
                "parent_checkpoint_id,metadata) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (segment_id, run_id, mixture_id, megatron_version, seed,
                 canonical_json(settings), cache_dir,
                 canonical_json(cache_digests or {}),
                 canonical_json(cache_files or {}),
                 batch_size, step_start, step_end, sample_offset,
                 parent_checkpoint_id, canonical_json(metadata or {})),
            )

    def write_step_trace(self, *, segment_id: str, run_id: str, step: int,
                         batch_size: int, samples: list[dict],
                         coverage_mark: str = "whole",
                         uncovered_range: dict | None = None,
                         operator_note: str | None = None,
                         consumed_samples: int | None = None,
                         trace_digest: str | None = None):
        """Store a completed step's trace once at registration (3.5, Decision 19).

        samples rows: {sample_index, shard_id, ordinal, token_start, token_end}.
        A lowered coverage mark makes the step untraced (2.2(e)); a present
        trace whose consumed-sample count disagrees with batch size is a loud
        fault (3.4).
        """
        if consumed_samples is None:
            consumed_samples = batch_size
        if trace_digest is None:
            trace_digest = sha256_text(canonical_json({
                "run_id": run_id, "step": step, "batch_size": batch_size,
                "samples": samples, "coverage_mark": coverage_mark,
                "uncovered_range": uncovered_range,
            }))
        with self.conn:
            cur = self.conn.execute(
                "INSERT OR REPLACE INTO step_traces(segment_id,run_id,step,consumed_samples,"
                "batch_size,coverage_mark,uncovered_range_json,operator_note,trace_digest) "
                "VALUES(?,?,?,?,?,?,?,?,?)",
                (segment_id, run_id, step, consumed_samples, batch_size,
                 coverage_mark, canonical_json(uncovered_range) if uncovered_range else None,
                 operator_note, trace_digest),
            )
            # If replaced, old rows may remain; clear rows for this trace.
            row = self.conn.execute(
                "SELECT trace_id FROM step_traces WHERE run_id=? AND step=?",
                (run_id, step),
            ).fetchone()
            tid = row["trace_id"]
            self.conn.execute("DELETE FROM step_trace_rows WHERE trace_id=?", (tid,))
            for r in samples:
                self.conn.execute(
                    "INSERT INTO step_trace_rows(trace_id,sample_index,shard_id,ordinal,"
                    "token_start,token_end) VALUES(?,?,?,?,?,?)",
                    (tid, int(r["sample_index"]), r["shard_id"], int(r["ordinal"]),
                     int(r["token_start"]), int(r["token_end"])),
                )
        return tid

    def register_checkpoint(self, *, checkpoint_id: str, run_id: str,
                            segment_id: str, step: int,
                            parent_checkpoint_id: str | None = None,
                            mixture_id: str | None = None,
                            metadata: dict | None = None):
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO checkpoints(checkpoint_id,run_id,segment_id,step,"
                "parent_checkpoint_id,mixture_id,metadata) VALUES(?,?,?,?,?,?,?)",
                (checkpoint_id, run_id, segment_id, step, parent_checkpoint_id,
                 mixture_id, canonical_json(metadata or {})),
            )

    def get_checkpoint(self, checkpoint_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_segment(self, segment_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM run_segments WHERE segment_id=?", (segment_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_run_segments(self, run_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM run_segments WHERE run_id=? ORDER BY step_start, segment_id",
            (run_id,),
        )]

    def get_mixture(self, mixture_id: str) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM mixtures WHERE mixture_id=?", (mixture_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["shard_ids"] = json.loads(d["shard_ids_json"])
        d["settings"] = json.loads(d["settings_json"]) if d.get("settings_json") else None
        return d

    def get_traces(self, run_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM step_traces WHERE run_id=? ORDER BY step", (run_id,)
        )]

    def get_trace(self, run_id: str, step: int) -> dict | None:
        row = self.conn.execute(
            "SELECT * FROM step_traces WHERE run_id=? AND step=?", (run_id, step)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        # rowid preserves the join's packed-sample row order (within a sample);
        # checkpoints use it to enforce covered-prefix cuts on partial traces.
        d["rows"] = [dict(x) for x in self.conn.execute(
            "SELECT rowid AS row_order, * FROM step_trace_rows WHERE trace_id=? "
            "ORDER BY rowid", (d["trace_id"],)
        )]
        if d.get("uncovered_range_json"):
            d["uncovered_range"] = json.loads(d["uncovered_range_json"])
        return d

    def mark_version_verified(self, megatron_version: str, *,
                              f9_verified: bool = True,
                              f6_verified: bool = True,
                              note: str | None = None):
        with self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO verified_versions(megatron_version,f9_verified,"
                "f6_verified,note) VALUES(?,?,?,?)",
                (megatron_version, 1 if f9_verified else 0,
                 1 if f6_verified else 0, note),
            )

    def get_verified_version(self, megatron_version: str | None) -> dict | None:
        if not megatron_version:
            return None
        row = self.conn.execute(
            "SELECT * FROM verified_versions WHERE megatron_version=?",
            (megatron_version,),
        ).fetchone()
        return dict(row) if row else None

    def listing_artifacts(self, kinds: tuple[str, ...] | None = None) -> list[dict]:
        if kinds:
            q = "SELECT * FROM artifacts WHERE kind IN (%s)" % ",".join("?" * len(kinds))
            rows = self.conn.execute(q, kinds)
        else:
            rows = self.conn.execute("SELECT * FROM artifacts")
        return [dict(r) for r in rows]
