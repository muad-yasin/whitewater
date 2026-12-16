"""Tokenization companion maps and recovery (Section 3.3, DEEPSEEKV41FLASH-2).

Megatron's preprocessing keeps only the text field and the index file stores
document boundaries only, so the ordinal-to-occurrence link is derived, never
observed.  Two derivation modes, fixed order:

- position mode first (needs F1): count surviving input lines in order, give
  each the next ordinal, verify token spans, document count, and re-tokenized
  tokens; identical twins in one shard are labelled "candidates".
- token-matching mode for a run where position mode's verification fails or F1
  is disproved: match each document's tokens to a re-tokenization of input
  lines; identical documents give candidate sets.

Every map stores derivation mode, verification result and label; a failed or
not-run verification gives "unknown".  A recovery map is written to a separate
namespace so a wrapper-written map is never overwritten.
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy

from .normalize import fingerprint, normalise_text
from .store import Store, canonical_json, occurrence_key, sha256_file, sha256_text

_INDEX_HEADER = b"MMIDIDX\x00\x00"
_DTYPE_BY_CODE = {1: numpy.uint8, 2: numpy.int8, 3: numpy.int16, 4: numpy.int32,
                  5: numpy.int64, 6: numpy.float64, 7: numpy.float32, 8: numpy.uint16}
_CODE_BY_NAME = {"uint8": 1, "int8": 2, "int16": 3, "int32": 4, "int64": 5,
                 "float64": 6, "float32": 7, "uint16": 8}


@dataclass
class ShardDocs:
    tokens: list[list[int]]
    token_starts: list[int]
    token_ends: list[int]
    document_indices: list[int]
    sequence_lengths: list[int]
    dtype: str

    @property
    def total_tokens(self) -> int:
        return self.token_ends[-1] if self.token_ends else 0


def write_megatron_indexed(bin_path: str | Path, idx_path: str | Path,
                           docs_tokens: list[list[int]],
                           dtype: str = "int32") -> ShardDocs:
    """Write a Megatron-compatible .bin/.idx pair for fixture/test use.

    Format per Megatron's IndexedDatasetBuilder: one sequence per document
    (one sentence list of one entry per line, no sentence splitting), append-eod
    already included in doc tokens if the fixture convention says so.
    """
    bp, ip = Path(bin_path), Path(idx_path)
    bp.parent.mkdir(parents=True, exist_ok=True)
    np_dtype = getattr(numpy, dtype)
    code = _CODE_BY_NAME[dtype]
    sequence_lengths: list[int] = []
    document_indices: list[int] = [0]
    starts = []
    ends = []
    cursor = 0
    with open(bp, "wb") as bf:
        for doc in docs_tokens:
            arr = numpy.asarray(doc, dtype=np_dtype)
            bf.write(arr.tobytes(order="C"))
            starts.append(cursor)
            cursor += len(doc)
            ends.append(cursor)
            sequence_lengths.append(len(doc))
            document_indices.append(len(sequence_lengths))
    pointers = []
    ptr = 0
    for length in sequence_lengths:
        pointers.append(ptr)
        ptr += length * numpy.dtype(np_dtype).itemsize
    with open(ip, "wb") as f:
        f.write(_INDEX_HEADER)
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<B", code))
        f.write(struct.pack("<Q", len(sequence_lengths)))
        f.write(struct.pack("<Q", len(document_indices)))
        f.write(numpy.asarray(sequence_lengths, dtype=numpy.int32).tobytes(order="C"))
        f.write(numpy.asarray(pointers, dtype=numpy.int64).tobytes(order="C"))
        f.write(numpy.asarray(document_indices, dtype=numpy.int64).tobytes(order="C"))
    return ShardDocs(docs_tokens, starts, ends, document_indices,
                     sequence_lengths, dtype)


def read_megatron_indexed(bin_path: str | Path, idx_path: str | Path) -> ShardDocs:
    """Read a Megatron .bin/.idx pair without importing Megatron code."""
    with open(idx_path, "rb") as f:
        header = f.read(9)
        if header != _INDEX_HEADER:
            raise ValueError(f"bad Megatron index header in {idx_path}")
        version = struct.unpack("<Q", f.read(8))[0]
        if version != 1:
            raise ValueError(f"unsupported Megatron index version {version}")
        code = struct.unpack("<B", f.read(1))[0]
        np_dtype = _DTYPE_BY_CODE[code]
        seq_count = struct.unpack("<Q", f.read(8))[0]
        doc_count = struct.unpack("<Q", f.read(8))[0]
        offset = f.tell()
    raw = Path(idx_path).read_bytes()
    seq_lengths = numpy.frombuffer(raw, dtype=numpy.int32, count=seq_count, offset=offset).tolist()
    offset += seq_count * 4
    pointers = numpy.frombuffer(raw, dtype=numpy.int64, count=seq_count, offset=offset).tolist()
    offset += seq_count * 8
    doc_indices = numpy.frombuffer(raw, dtype=numpy.int64, count=doc_count, offset=offset).tolist()
    # Read tokens per document using document_indices (a document spans one
    # or more sequences; token spans are global token positions in the shard).
    bin_data = numpy.frombuffer(Path(bin_path).read_bytes(), dtype=np_dtype)
    docs_tokens: list[list[int]] = []
    starts: list[int] = []
    ends: list[int] = []
    for d in range(len(doc_indices) - 1):
        s0, s1 = doc_indices[d], doc_indices[d + 1]
        doc_tokens: list[int] = []
        for s in range(s0, s1):
            p = pointers[s] // numpy.dtype(np_dtype).itemsize
            l = seq_lengths[s]
            doc_tokens.extend(bin_data[p:p + l].astype(numpy.int64).tolist())
        starts.append(sum(seq_lengths[:s0]))
        ends.append(sum(seq_lengths[:s1]))
        docs_tokens.append(doc_tokens)
    return ShardDocs(docs_tokens, starts, ends, doc_indices, seq_lengths,
                     numpy.dtype(np_dtype).name)


def _input_lines_with_occurrences(store: Store, chunk_artifact_id: str):
    """Return [(occurrence_key, locator, fingerprint, text), ...] in input order."""
    art = store.get_artifact(chunk_artifact_id)
    if not art:
        raise ValueError(f"chunk artifact not registered: {chunk_artifact_id}")
    path = Path(art["path"])
    lines = path.read_text(encoding="utf-8").splitlines()
    occs = store.get_occurrences(chunk_artifact_id)
    by_loc = {o["locator"]: o for o in occs}
    out = []
    for i, line in enumerate(lines, start=1):
        obj = json.loads(line)
        loc = f"{path.name}:{i}"
        occ = by_loc.get(loc)
        if occ is None:
            # Occurrence may be ordinal-based; fall back to row order.
            occ = occs[i - 1] if i - 1 < len(occs) else None
        if occ is None:
            raise ValueError(f"no occurrence for input line {loc}")
        out.append((occ["occurrence_key"], loc, occ["fingerprint"], str(obj["text"])))
    return out


def _verify_position(docs: ShardDocs, lines: list, tokenizer_fn,
                     eod_convention: str) -> tuple[bool, list[tuple[int, ...]]]:
    """Position-mode verification: document count equals surviving input-line
    count; each span equals the shard's recorded size; each document's tokens
    match a re-tokenization of its line."""
    if len(docs.tokens) != len(lines):
        return False, []
    retok = []
    for i, (line, doc_tokens) in enumerate(zip(lines, docs.tokens)):
        text = line["text"] if isinstance(line, dict) else line[3]
        toks = list(tokenizer_fn(text))
        retok.append(tuple(toks))
        if len(toks) != len(doc_tokens) or list(toks) != list(doc_tokens):
            return False, retok
        if docs.token_ends[i] - docs.token_starts[i] != len(doc_tokens):
            return False, retok
    return True, retok


def build_position_map_rows(store: Store, shard_id: str, lines: list[dict],
                            docs: ShardDocs, tokenizer_fn,
                            eod_convention: str = "eod_inside_document_span") -> tuple[list[dict], str, str]:
    """Build position-mode rows.  Returns (rows, verification, overall_label)."""
    ver_ok, retok = _verify_position(docs, lines, tokenizer_fn, eod_convention)
    rows = []
    if not ver_ok:
        for i, (line, tokens) in enumerate(zip(lines, docs.tokens)):
            rows.append({
                "ordinal": i,
                "occurrence_key": line["occurrence_key"],
                "fingerprint": line["fingerprint"],
                "token_start": docs.token_starts[i],
                "token_end": docs.token_ends[i],
                "label": "unknown",
            })
        return rows, "failed", "unknown"
    # Identical twins in one shard: candidate set of their occurrences.
    groups: dict[tuple, list[int]] = {}
    for i, toks in enumerate(retok):
        groups.setdefault(toks, []).append(i)
    for i, line in enumerate(lines):
        group = groups[retok[i]]
        token_start = docs.token_starts[i]
        token_end = docs.token_ends[i]
        if len(group) > 1:
            cands = [lines[j]["occurrence_key"] for j in group]
            rows.append({
                "ordinal": i,
                "occurrence_key": None,
                "fingerprint": line["fingerprint"],
                "token_start": token_start,
                "token_end": token_end,
                "label": "candidates",
                "candidate_keys": cands,
            })
        else:
            rows.append({
                "ordinal": i,
                "occurrence_key": line["occurrence_key"],
                "fingerprint": line["fingerprint"],
                "token_start": token_start,
                "token_end": token_end,
                "label": "recovered",
            })
    return rows, "passed", "recovered"


def build_token_matching_rows(lines: list[dict], docs: ShardDocs,
                              tokenizer_fn) -> tuple[list[dict], str, str]:
    """Token-matching mode: match each document's tokens to a re-tokenization
    of input lines; identical documents give a candidate set."""
    by_tokens: dict[tuple, list[dict]] = {}
    for line in lines:
        toks = tuple(tokenizer_fn(line["text"]))
        by_tokens.setdefault(toks, []).append(line)
    rows = []
    ok = True
    for i, doc_tokens in enumerate(docs.tokens):
        t = tuple(doc_tokens)
        matches = by_tokens.get(t, [])
        if not matches:
            ok = False
        rows.append({
            "ordinal": i,
            "occurrence_key": matches[0]["occurrence_key"] if len(matches) == 1 else None,
            "fingerprint": matches[0]["fingerprint"] if matches else fingerprint(""),
            "token_start": docs.token_starts[i],
            "token_end": docs.token_ends[i],
            "label": "unknown",
            "candidate_keys": ([m["occurrence_key"] for m in matches] if len(matches) > 1 else None),
        })
    if not ok or len(docs.tokens) != len(lines):
        for r in rows:
            r["label"] = "unknown"
            r.pop("candidate_keys", None)
            r["occurrence_key"] = None
        return rows, "failed", "unknown"
    for r, doc_tokens in zip(rows, docs.tokens):
        matches = by_tokens[tuple(doc_tokens)]
        if len(matches) == 1:
            r["label"] = "recovered"
            r["occurrence_key"] = matches[0]["occurrence_key"]
            r["candidate_keys"] = None
        else:
            r["label"] = "candidates"
            r["occurrence_key"] = None
            r["candidate_keys"] = [m["occurrence_key"] for m in matches]
    overall = "recovered" if all(r["label"] == "recovered" for r in rows) else "candidates"
    if not rows:
        overall = "recovered"
    return rows, "passed", overall


def write_tokenization_map(store: Store, *, shard_id: str,
                           map_namespace: str, derivation_mode: str,
                           rows: list[dict], verification: str,
                           artifact_digest: str,
                           tokenizer_version: str | None = None) -> int:
    overall = "unknown"
    if verification == "passed":
        labels = {r["label"] for r in rows}
        if labels == {"recovered"} or not rows:
            overall = "recovered"
        elif "candidates" in labels:
            overall = "candidates"
        else:
            overall = "unknown"
    return store.write_map(
        artifact_id=shard_id, map_namespace=map_namespace,
        derivation_mode=derivation_mode, verification=verification,
        label=overall, rows=rows, declared_count=len(rows),
        artifact_digest=artifact_digest, tokenizer_version=tokenizer_version,
    )


def capture_tokenization_map(store: Store, *, shard_id: str,
                             chunk_artifact_id: str, tokenizer_fn,
                             derivation_mode: str = "position",
                             eod_convention: str = "eod_inside_document_span",
                             tokenizer_version: str | None = None) -> int:
    """Wrapper-written companion map (namespace 'wrapper'), derived by position
    mode or token-matching mode; verification always runs."""
    art = store.get_artifact(shard_id)
    meta = json.loads(art.get("metadata") or "{}")
    docs = read_megatron_indexed(art["path"], meta["idx_path"])
    lines = _input_lines_with_occurrences(store, chunk_artifact_id)
    lines = [{"occurrence_key": k, "locator": l, "fingerprint": fp, "text": t}
             for k, l, fp, t in lines]
    if derivation_mode == "position":
        rows, verification, _ = build_position_map_rows(
            store, shard_id, lines, docs, tokenizer_fn, eod_convention
        )
    else:
        rows, verification, _ = build_token_matching_rows(lines, docs, tokenizer_fn)
    return write_tokenization_map(
        store, shard_id=shard_id, map_namespace="wrapper",
        derivation_mode=derivation_mode, rows=rows,
        verification=verification, artifact_digest=art["content_digest"],
        tokenizer_version=tokenizer_version,
    )


def recover_tokenization_map(store: Store, *, shard_id: str,
                             chunk_artifact_id: str, tokenizer_fn,
                             derivation_mode: str = "position",
                             eod_convention: str = "eod_inside_document_span",
                             tokenizer_version: str | None = None) -> int:
    """Recovery map written to a separate namespace (never overwrites a
    wrapper-written map, 3.3)."""
    art = store.get_artifact(shard_id)
    meta = json.loads(art.get("metadata") or "{}")
    docs = read_megatron_indexed(art["path"], meta["idx_path"])
    lines = _input_lines_with_occurrences(store, chunk_artifact_id)
    lines = [{"occurrence_key": k, "locator": l, "fingerprint": fp, "text": t}
             for k, l, fp, t in lines]
    if derivation_mode == "position":
        rows, verification, _ = build_position_map_rows(
            store, shard_id, lines, docs, tokenizer_fn, eod_convention
        )
    else:
        rows, verification, _ = build_token_matching_rows(lines, docs, tokenizer_fn)
    return write_tokenization_map(
        store, shard_id=shard_id, map_namespace="recovery",
        derivation_mode=derivation_mode, rows=rows,
        verification=verification, artifact_digest=art["content_digest"],
        tokenizer_version=tokenizer_version,
    )
