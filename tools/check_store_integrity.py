#!/usr/bin/env python3
"""External Check 4: store integrity and the four loud checks (3.4).

Run with: PYTHONPATH=src python3 tools/check_store_integrity.py
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from waterwhite.answers import AnswerKind
from waterwhite.coverage import answer
from waterwhite.errors import StoreWriteError
from waterwhite.requests import ExtensionConfig, make_withdraw_request
from waterwhite.store import Store, sha256_file
from waterwhite.tokenization import write_megatron_indexed

WORK = ROOT / ".work" / "testing" / "check4"
RUN_E_DB = ROOT / ".work" / "testing" / "run_e" / "fixture_store" / "runE_store.sqlite"


def copy_db(src, dst):
    dst = Path(dst)
    if dst.exists():
        dst.unlink()
    s = sqlite3.connect(str(src))
    d = sqlite3.connect(str(dst))
    s.backup(d)
    d.close()
    s.close()


def cli(db, *args):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    return subprocess.run(
        [sys.executable, "-m", "waterwhite.cli", "--store", str(db), *args],
        cwd=str(ROOT), env=env, capture_output=True, text=True,
    )


def make_base():
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    # 500 rows chunk.
    chunk_path = WORK / "chunk500.jsonl"
    records = []
    with open(chunk_path, "w", encoding="utf-8", newline="\n") as f:
        for i in range(500):
            row = {"id": f"r{i}", "text": f"record {i} text"}
            records.append(row)
            f.write(json.dumps(row, separators=(",", ":")) + "\n")
    db = WORK / "base.sqlite"
    store = Store(db)
    cid = store.write_source_revision(
        str(chunk_path), member_name="chunk500@v1", source_name="Q"
    )
    occs = store.get_occurrences(cid)
    binp, idxp = WORK / "shard500.bin", WORK / "shard500.idx"
    tokens = [[(ord(c) % 251) + 1 for c in r["text"]] + [0] for r in records]
    write_megatron_indexed(binp, idxp, tokens)
    sid = store.write_shard_artifact(
        path=str(binp), idx_path=str(idxp), input_ids=[cid],
        occurrences=[{"ordinal": i, "fingerprint": o["fingerprint"]}
                     for i, o in enumerate(occs)],
    )
    store.register_alias("shard500", sid)
    rows = []
    pos = 0
    for i, o in enumerate(occs):
        ln = len(tokens[i])
        rows.append({
            "ordinal": i, "occurrence_key": o["occurrence_key"],
            "fingerprint": o["fingerprint"], "token_start": pos,
            "token_end": pos + ln, "label": "recovered",
        })
        pos += ln
    digest = sha256_file(binp)
    store.close()
    return db, cid, sid, rows, digest, binp


def kill_child(db, sid, rows_path, digest):
    rows = json.loads(Path(rows_path).read_text())
    store = Store(db)
    count = {"n": 0}

    def cb(sql):
        if "shard_map_rows" in sql.lower() and sql.lstrip().upper().startswith("INSERT"):
            count["n"] += 1
            if count["n"] >= 100:
                os._exit(77)

    store.conn.set_trace_callback(cb)
    try:
        store.write_map(
            artifact_id=sid, map_namespace="wrapper", derivation_mode="position",
            verification="passed", label="recovered", rows=rows,
            declared_count=len(rows), artifact_digest=digest,
        )
    except Exception:
        os._exit(78)
    os._exit(0)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--kill-child":
        kill_child(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
        return
    db, cid, sid, rows, digest, binp = make_base()
    results = {}

    # Refusal: declaring 499 rows for a 500-row shard leaves no map; query not covered.
    store = Store(db)
    try:
        refused = False
        refused_msg = ""
        try:
            store.write_map(
                artifact_id=sid, map_namespace="wrapper",
                derivation_mode="position", verification="passed",
                label="recovered", rows=rows[:499], declared_count=499,
                artifact_digest=digest,
            )
        except StoreWriteError as e:
            refused = True
            refused_msg = str(e)
        assert refused and "map count mismatch" in refused_msg, refused_msg
        assert store.get_maps(sid) == []
        req = make_withdraw_request(store, "Q")
        ans = answer(store, sid, req, ExtensionConfig())
        assert ans.kind == AnswerKind.NOT_COVERED and ans.reason == "record missing"
        results["declare_499_for_500"] = {
            "refused": True, "named_mismatch": refused_msg,
            "maps_after": 0, "query": ans.kind.value, "reason": ans.reason,
        }
    finally:
        store.close()

    # Kill writer after 100 map rows in a fresh copy; after reopening either
    # absent or complete at 500 rows.
    kill_db = WORK / "kill.sqlite"
    copy_db(db, kill_db)
    rows_path = WORK / "rows500.json"
    rows_path.write_text(json.dumps(rows))
    proc = subprocess.run(
        [sys.executable, __file__, "--kill-child", str(kill_db), sid,
         str(rows_path), digest],
        cwd=str(ROOT), capture_output=True, text=True,
    )
    st = Store(kill_db)
    try:
        maps = st.get_maps(sid)
        if maps:
            m = maps[0]
            n = len(st.get_map_rows(m["map_id"]))
            assert m["declared_count"] == 500 and n == 500, (m, n)
            state = "complete_500"
        else:
            state = "absent"
        results["kill_after_100_rows"] = {
            "child_returncode": proc.returncode, "state_after_reopen": state,
            "ok": state in ("absent", "complete_500"),
        }
    finally:
        st.close()

    # Complete 500-row map store for loud-check copies.
    complete_db = WORK / "complete.sqlite"
    copy_db(db, complete_db)
    st = Store(complete_db)
    st.write_map(
        artifact_id=sid, map_namespace="wrapper", derivation_mode="position",
        verification="passed", label="recovered", rows=rows,
        declared_count=500, artifact_digest=digest,
    )
    assert len(st.get_maps(sid)) == 1
    st.close()

    # Loud check: map count altered outside API to 499 -> nonzero, named, no stdout.
    f = WORK / "loud_map_count.sqlite"
    copy_db(complete_db, f)
    con = sqlite3.connect(str(f))
    con.execute("UPDATE shard_maps SET declared_count=499 WHERE artifact_id=?", (sid,))
    con.commit(); con.close()
    p = cli(f, "answer", "--withdraw", "Q", "--artifact", "shard500")
    assert p.returncode != 0 and p.stdout.strip() == "", (p.returncode, p.stdout)
    assert "loud_map_count" in p.stderr and "mismatch" in p.stderr, p.stderr
    results["loud_map_count"] = {
        "exit": p.returncode, "stdout_empty": True,
        "named": "loud_map_count" in p.stderr,
    }

    # Loud check: map digest mismatch.
    f = WORK / "loud_map_digest.sqlite"
    copy_db(complete_db, f)
    con = sqlite3.connect(str(f))
    con.execute("UPDATE shard_maps SET artifact_digest=? WHERE artifact_id=?",
                ("0" * 64, sid))
    con.commit(); con.close()
    p = cli(f, "answer", "--withdraw", "Q", "--artifact", "shard500")
    assert p.returncode != 0 and p.stdout.strip() == ""
    assert "loud_map_digest" in p.stderr and "mismatch" in p.stderr, p.stderr
    results["loud_map_digest"] = {
        "exit": p.returncode, "stdout_empty": True,
        "named": "loud_map_digest" in p.stderr,
    }

    # Loud check: artifact digest mismatch.
    f = WORK / "loud_artifact_digest.sqlite"
    copy_db(complete_db, f)
    con = sqlite3.connect(str(f))
    con.execute("UPDATE artifacts SET content_digest=? WHERE artifact_id=?",
                ("0" * 64, sid))
    con.commit(); con.close()
    p = cli(f, "answer", "--withdraw", "Q", "--artifact", "shard500")
    assert p.returncode != 0 and p.stdout.strip() == ""
    assert "loud_artifact_digest" in p.stderr and "mismatch" in p.stderr, p.stderr
    results["loud_artifact_digest"] = {
        "exit": p.returncode, "stdout_empty": True,
        "named": "loud_artifact_digest" in p.stderr,
    }

    # Loud check: edge whose parent occurrence is absent.
    f = WORK / "loud_edge.sqlite"
    copy_db(db, f)
    st = Store(f)
    out = WORK / "copy_one.jsonl"
    out.write_text(json.dumps({"id": "copy", "text": "record 0 text"}) + "\n")
    art = st.write_artifact(
        kind="release", path=str(out), step_name="copy_one",
        step_version="1", param_digest="p", input_ids=[cid],
        edge_specs=[{
            "child_locator": "copy_one.jsonl:1", "transform_name": "copy_one",
            "transform_version": "1", "param_digest": "p",
            "parent_mode": "all", "label": "recovered", "generation": False,
            "parents": [{"artifact_id": cid, "locator": "chunk500.jsonl:1",
                         "role": "used"}],
        }],
    )
    st.register_alias("copy_one", art)
    with st.conn:
        st.conn.execute(
            "UPDATE edge_parents SET parent_key='missing-parent-key' "
            "WHERE edge_id IN (SELECT edge_id FROM edges WHERE child_key LIKE ?)",
            (art + ":%",),
        )
    st.close()
    p = cli(f, "answer", "--withdraw", "Q", "--artifact", "copy_one")
    assert p.returncode != 0 and p.stdout.strip() == ""
    assert "loud_edge_parent_absent" in p.stderr, p.stderr
    results["loud_edge_parent_absent"] = {
        "exit": p.returncode, "stdout_empty": True,
        "named": "loud_edge_parent_absent" in p.stderr,
    }

    # Loud check: present trace with consumed_sample count one short of batch.
    assert RUN_E_DB.exists(), "run tools/build_run_e_store.py first"
    f = WORK / "loud_trace.sqlite"
    copy_db(RUN_E_DB, f)
    con = sqlite3.connect(str(f))
    con.execute("UPDATE step_traces SET consumed_samples=3 WHERE run_id='runE' AND step=2")
    con.commit(); con.close()
    p = cli(f, "answer", "--withdraw", "A", "--checkpoint", "ck9")
    assert p.returncode != 0 and p.stdout.strip() == ""
    assert "loud_trace_count" in p.stderr, p.stderr
    results["loud_trace_count"] = {
        "exit": p.returncode, "stdout_empty": True,
        "named": "loud_trace_count" in p.stderr,
    }
    results["all_passed"] = all(
        v is True if isinstance(v, bool) else True for v in results.values()
    )
    # explicit check all loud rows
    results["all_passed"] = all(
        results[k].get("stdout_empty") and results[k].get("named")
        for k in ("loud_map_count", "loud_map_digest", "loud_artifact_digest",
                  "loud_edge_parent_absent", "loud_trace_count")
    ) and results["kill_after_100_rows"]["ok"] and results["declare_499_for_500"]["refused"]
    (WORK / "check_result.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
