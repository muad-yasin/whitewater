"""The checkpoint exposure join (Section 3.5, SONNET55-2).

Modules: read the data-order cache files, replay Megatron's index builder from
the run's settings and seed, join (completed step, global sample index) to
(shard, ordinal, token range), and write the stored step trace once at
registration.  No Megatron code is vendored or imported; this implements the
index semantics the documentation and code state (core_v0.20.0; settled by the
diff in Check 1).
"""
from __future__ import annotations

import json
import math
import os
import struct
from pathlib import Path

import numpy

from .errors import LoudCheckError
from .store import Store, canonical_json, sha256_bytes, sha256_file, sha256_text

_INDEX_HEADER = b"MMIDIDX\x00\x00"
_DTYPE_BY_CODE = {1: numpy.uint8, 2: numpy.int8, 3: numpy.int16, 4: numpy.int32,
                  5: numpy.int64, 6: numpy.float64, 7: numpy.float32, 8: numpy.uint16}


def read_idx_metadata(idx_path: str | os.PathLike) -> dict:
    """Read sequence lengths, document indices and dtype from a Megatron .idx."""
    raw = Path(idx_path).read_bytes()
    if raw[:9] != _INDEX_HEADER:
        raise ValueError(f"bad Megatron index header: {idx_path}")
    version = struct.unpack_from("<Q", raw, 9)[0]
    if version != 1:
        raise ValueError(f"unsupported Megatron index version {version}")
    code = raw[17]
    np_dtype = _DTYPE_BY_CODE[code]
    seq_count = struct.unpack_from("<Q", raw, 18)[0]
    doc_count = struct.unpack_from("<Q", raw, 26)[0]
    off = 34
    seq_lengths = numpy.frombuffer(raw, dtype=numpy.int32, count=seq_count, offset=off).copy()
    off += seq_count * 4
    pointers = numpy.frombuffer(raw, dtype=numpy.int64, count=seq_count, offset=off).copy()
    off += seq_count * 8
    doc_indices = numpy.frombuffer(raw, dtype=numpy.int64, count=doc_count, offset=off).copy()
    return {
        "dtype": numpy.dtype(np_dtype).name,
        "dtype_size": numpy.dtype(np_dtype).itemsize,
        "sequence_lengths": seq_lengths,
        "sequence_pointers": pointers,
        "document_indices": doc_indices,
    }


def build_document_index(documents, num_epochs: int, rng: numpy.random.RandomState,
                         separate_final_epoch: bool) -> numpy.ndarray:
    """Exact reading of Megatron core_v0.20.0 _build_document_index."""
    if not separate_final_epoch or num_epochs == 1:
        document_index = numpy.mgrid[0:num_epochs, 0:len(documents)][1]
        document_index[:] = documents
        document_index = document_index.reshape(-1)
        document_index = document_index.astype(numpy.int32)
        rng.shuffle(document_index)
        return document_index
    first = build_document_index(documents, num_epochs - 1, rng, False)
    last = build_document_index(documents, 1, rng, False)
    return numpy.concatenate((first, last))


def build_shuffle_index(num_samples: int, total_size: int,
                        rng: numpy.random.RandomState) -> numpy.ndarray:
    """Exact reading of Megatron core_v0.20.0 _build_shuffle_index."""
    dtype_ = numpy.uint32
    if total_size >= (numpy.iinfo(numpy.uint32).max - 1):
        dtype_ = numpy.int64
    first = numpy.arange(start=0, stop=num_samples, step=1, dtype=dtype_)
    rng.shuffle(first)
    if num_samples == total_size:
        return first
    last = numpy.arange(start=num_samples, stop=total_size, step=1, dtype=dtype_)
    rng.shuffle(last)
    return numpy.concatenate((first, last))


def build_sample_idx(sizes: numpy.ndarray, document_idx: numpy.ndarray,
                     seq_length: int, num_epochs: int, tokens_per_epoch: int,
                     drop_last_partial_sequence: bool = True,
                     add_extra_token_to_sequence: int = 1) -> numpy.ndarray:
    """Exact reading of Megatron core_v0.20.0 helpers.cpp build_sample_idx."""
    if seq_length <= 1:
        raise ValueError("seq_length must be > 1")
    if num_epochs <= 0 or tokens_per_epoch <= 1:
        raise ValueError("num_epochs/tokens_per_epoch invalid")
    if drop_last_partial_sequence:
        num_samples = (num_epochs * tokens_per_epoch - add_extra_token_to_sequence) // seq_length
    else:
        num_samples = math.ceil(
            (num_epochs * tokens_per_epoch - add_extra_token_to_sequence) / seq_length
        )
    sizes = numpy.asarray(sizes, dtype=numpy.int32)
    document_idx = numpy.asarray(document_idx)
    sample_idx_max = max(int(document_idx.shape[0]), int(sizes.max()))
    out_dtype = numpy.int32 if sample_idx_max <= numpy.iinfo(numpy.int32).max else numpy.int64
    sample_idx = numpy.zeros((num_samples + 1, 2), dtype=out_dtype)
    sample_idx_index = 1
    document_idx_index = 0
    doc_offset = 0
    # C++ indexes document_idx[document_idx_index]; shape check uses shape(0)-1.
    n_docs = int(document_idx.shape[0])
    while sample_idx_index <= num_samples:
        remaining = seq_length + add_extra_token_to_sequence
        while remaining != 0:
            doc_id = int(document_idx[document_idx_index])
            doc_len = int(sizes[doc_id]) - doc_offset
            remaining -= doc_len
            if remaining <= 0:
                doc_offset += (remaining + doc_len - add_extra_token_to_sequence)
                remaining = 0
            else:
                if document_idx_index == n_docs - 1:
                    if sample_idx_index != num_samples:
                        raise AssertionError(
                            "sample index ended outside the last document"
                        )
                    doc_offset = int(sizes[document_idx_index]) - add_extra_token_to_sequence
                    break
                document_idx_index += 1
                doc_offset = 0
        sample_idx[sample_idx_index, 0] = document_idx_index
        sample_idx[sample_idx_index, 1] = doc_offset
        sample_idx_index += 1
    return sample_idx


def build_blending_indices(weights: list[float], size: int):
    """Exact reading of Megatron core_v0.20.0 helpers.cpp build_blending_indices."""
    n = len(weights)
    dataset_index = numpy.zeros(size, dtype=numpy.int16)
    dataset_sample_index = numpy.zeros(size, dtype=numpy.int64)
    current = [0] * n
    for sample_idx in range(size):
        sample_idx_double = max(float(sample_idx), 1.0)
        max_error_index = 0
        max_error = weights[0] * sample_idx_double - current[0]
        for i in range(1, n):
            error = weights[i] * sample_idx_double - current[i]
            if error > max_error:
                max_error = error
                max_error_index = i
        dataset_index[sample_idx] = max_error_index
        dataset_sample_index[sample_idx] = current[max_error_index]
        current[max_error_index] += 1
    return dataset_index, dataset_sample_index


def _num_epochs_for(seq_lengths: numpy.ndarray, indices: numpy.ndarray,
                    num_samples: int | None, seq_len: int, add_extra: int) -> int:
    num_tokens_per_epoch = int(numpy.sum(seq_lengths[indices]))
    if num_samples is None:
        return 1
    num_tokens_requested = num_samples * seq_len + add_extra
    num_epochs = 1
    num_tokens = num_tokens_per_epoch
    while num_tokens < num_tokens_requested:
        num_epochs += 1
        num_tokens += num_tokens_per_epoch
    return num_epochs


def build_gpt_dataset_cache(*, seq_lengths: numpy.ndarray, indices: numpy.ndarray,
                            num_samples: int | None, seq_len: int,
                            add_extra: int, seed: int,
                            drop_last: bool = True) -> dict:
    """Replay one GPTDataset's document/sample/shuffle index arrays."""
    num_tokens_per_epoch = int(numpy.sum(seq_lengths[indices]))
    num_epochs = _num_epochs_for(seq_lengths, indices, num_samples, seq_len, add_extra)
    if num_epochs == 1:
        separate_final_epoch = False
        num_samples_sans_final_epoch = None
    else:
        num_samples_sans_final_epoch = (
            (num_epochs - 1) * num_tokens_per_epoch - add_extra
        ) // seq_len
        num_samples_from_final_epoch = None
        num_samples_per_epoch = (num_tokens_per_epoch - add_extra) // seq_len
        # Megatron computes num_samples_from_final_epoch from self.num_samples.
        if num_samples is not None:
            num_samples_from_final_epoch = num_samples - num_samples_sans_final_epoch
            threshold = 0.80
            separate_final_epoch = num_samples_from_final_epoch < int(
                threshold * num_samples_per_epoch
            )
        else:
            separate_final_epoch = False
    rng = numpy.random.RandomState(seed)
    document_index = build_document_index(indices, num_epochs, rng, separate_final_epoch)
    sample_index = build_sample_idx(
        seq_lengths, document_index, seq_len, num_epochs, num_tokens_per_epoch,
        drop_last, add_extra,
    )
    if separate_final_epoch:
        shuffle_index = build_shuffle_index(
            num_samples_sans_final_epoch, sample_index.shape[0] - 1, rng
        )
    else:
        shuffle_index = build_shuffle_index(
            sample_index.shape[0] - 1, sample_index.shape[0] - 1, rng
        )
    return {
        "document_index": document_index,
        "sample_index": sample_index,
        "shuffle_index": shuffle_index,
        "num_tokens_per_epoch": num_tokens_per_epoch,
        "num_epochs": num_epochs,
    }


def replay_segment_settings(settings: dict, shard_idx_paths: dict[str, str]) -> dict[str, numpy.ndarray]:
    """Replay all index arrays for a segment from settings and seed (3.5).

    settings = {
      sequence_length, add_extra_token_to_sequence, random_seed,
      shards: [{shard_id, num_samples, ...}],
      blend: {weights: [...], size: int} or None
    }
    """
    seq_len = int(settings["sequence_length"])
    add_extra = int(settings.get("add_extra_token_to_sequence", 1))
    seed = int(settings.get("random_seed", settings.get("seed", 0)))
    arrays: dict[str, numpy.ndarray] = {}
    shard_seq_lengths = {}
    for sh in settings["shards"]:
        sid = sh["shard_id"]
        meta = read_idx_metadata(shard_idx_paths[sid])
        seq_lengths = meta["sequence_lengths"]
        shard_seq_lengths[sid] = seq_lengths
        indices = numpy.arange(0, len(seq_lengths), dtype=numpy.int32)
        cache = build_gpt_dataset_cache(
            seq_lengths=seq_lengths, indices=indices,
            num_samples=sh.get("num_samples"),
            seq_len=seq_len, add_extra=add_extra, seed=seed,
            drop_last=True,
        )
        arrays[f"datasets/{sid}/document_index.npy"] = cache["document_index"]
        arrays[f"datasets/{sid}/sample_index.npy"] = cache["sample_index"]
        arrays[f"datasets/{sid}/shuffle_index.npy"] = cache["shuffle_index"]
    blend = settings.get("blend")
    if blend:
        weights = list(blend["weights"])
        size = blend.get("size")
        if size is None:
            raise ValueError("blend size required for replay of a blended mixture")
        di, dsi = build_blending_indices(weights, int(size))
        arrays["blend/dataset_index.npy"] = di
        arrays["blend/dataset_sample_index.npy"] = dsi
    return arrays


def save_arrays(arrays: dict[str, numpy.ndarray], out_dir: str | Path) -> dict[str, str]:
    out = Path(out_dir)
    paths = {}
    for role, arr in arrays.items():
        p = out / role
        p.parent.mkdir(parents=True, exist_ok=True)
        numpy.save(p, arr, allow_pickle=True)
        paths[role] = str(p.resolve())
    return paths


def digest_arrays(arrays: dict[str, numpy.ndarray]) -> dict[str, str]:
    out_dir = None
    import tempfile
    digests = {}
    for role, arr in arrays.items():
        # Match numpy.save bytes exactly (including npy header).
        import io
        buf = io.BytesIO()
        numpy.save(buf, arr, allow_pickle=True)
        digests[role] = sha256_bytes(buf.getvalue())
    return digests


class CacheSet:
    """Read data-order cache files by role (dataset/sample/shuffle/document)."""

    def __init__(self, cache_files: dict[str, str]):
        self.files = cache_files
        self.arr: dict[str, numpy.ndarray] = {}
        for role, path in cache_files.items():
            if role.endswith(".npy"):
                p = Path(path)
                if not p.exists():
                    raise FileNotFoundError(f"cache file missing: {role} -> {path}")
                self.arr[role] = numpy.load(p, allow_pickle=True)

    def has_role(self, role: str) -> bool:
        return role in self.arr

    def resolve_sample(self, settings: dict, shard_ids: list[str],
                       sample_index_global: int) -> list[dict]:
        """Resolve a global sample index to rows (shard_id, ordinal, token_start,
        token_end) in global shard token coordinates."""
        seq_len = int(settings["sequence_length"])
        add_extra = int(settings.get("add_extra_token_to_sequence", 1))
        if self.has_role("blend/dataset_index.npy"):
            ds_index = self.arr["blend/dataset_index.npy"]
            ds_sample = self.arr["blend/dataset_sample_index.npy"]
            if sample_index_global >= len(ds_index):
                return []
            dataset_id = int(ds_index[sample_index_global])
            local_sample = int(ds_sample[sample_index_global])
            if dataset_id >= len(shard_ids):
                return []
            shard_id = shard_ids[dataset_id]
        else:
            if len(shard_ids) == 0:
                return []
            shard_id = shard_ids[0]
            local_sample = sample_index_global
        shuffle = self.arr[f"datasets/{shard_id}/shuffle_index.npy"]
        sample_idx = self.arr[f"datasets/{shard_id}/sample_index.npy"]
        doc_idx = self.arr[f"datasets/{shard_id}/document_index.npy"]
        if local_sample >= len(shuffle):
            return []
        row = int(shuffle[local_sample])
        if row + 1 >= len(sample_idx):
            return []
        # Read document metadata from the stored shard artifact metadata.
        sh_meta = settings["shards"][[s["shard_id"] for s in settings["shards"]].index(shard_id)]
        meta = read_idx_metadata(sh_meta["idx_path"])
        seq_lengths = meta["sequence_lengths"]
        doc_indices = meta["document_indices"]
        doc_index_beg, offset_beg = int(sample_idx[row, 0]), int(sample_idx[row, 1])
        doc_index_end, offset_end = int(sample_idx[row + 1, 0]), int(sample_idx[row + 1, 1])
        rows = []

        def seq_to_doc_and_doc_offset(seq_idx: int):
            # find document ordinal d with doc_indices[d] <= seq_idx < doc_indices[d+1]
            d = int(numpy.searchsorted(doc_indices, seq_idx, side="right") - 1)
            if d >= len(doc_indices) - 1:
                d = len(doc_indices) - 2
            first_seq = int(doc_indices[d])
            # token_start/token_end are global shard token coordinates, matching
            # the tokenization map's spans: add the document's global base.
            doc_base = int(numpy.sum(seq_lengths[:first_seq]))
            doc_tok_off = doc_base + int(numpy.sum(seq_lengths[first_seq:seq_idx]))
            return d, doc_tok_off

        if doc_index_beg == doc_index_end:
            seq_idx = int(doc_idx[doc_index_beg])
            d, doc_base = seq_to_doc_and_doc_offset(seq_idx)
            length = offset_end - offset_beg + add_extra
            tok_start = doc_base + offset_beg
            tok_end = tok_start + length
            rows.append({"shard_id": shard_id, "ordinal": d,
                         "token_start": tok_start, "token_end": tok_end})
        else:
            for i in range(doc_index_beg, doc_index_end + 1):
                seq_idx = int(doc_idx[i])
                d, doc_base = seq_to_doc_and_doc_offset(seq_idx)
                off = 0 if i > doc_index_beg else offset_beg
                if i < doc_index_end:
                    length = int(seq_lengths[seq_idx]) - off
                else:
                    length = offset_end + add_extra
                tok_start = doc_base + off
                tok_end = tok_start + length
                rows.append({"shard_id": shard_id, "ordinal": d,
                             "token_start": tok_start, "token_end": tok_end})
        return rows


def _locate_cache_files(cache_dir: str, mixture_shard_ids: list[str]) -> dict[str, str]:
    """Discover cache files in a directory by role when no explicit mapping is
    recorded.  Files are matched by role suffix and shard order."""
    d = Path(cache_dir)
    files = {}
    if not d.exists():
        return files
    doc_files = sorted(d.glob("*-document_index.npy"))
    for i, p in enumerate(doc_files):
        if i >= len(mixture_shard_ids):
            break
        base = str(p)[:-len("-document_index.npy")]
        sid = mixture_shard_ids[i]
        files[f"datasets/{sid}/document_index.npy"] = str(p)
        files[f"datasets/{sid}/sample_index.npy"] = base + "-sample_index.npy"
        files[f"datasets/{sid}/shuffle_index.npy"] = base + "-shuffle_index.npy"
    for p in d.glob("*-dataset_index.npy"):
        base = str(p)[:-len("-dataset_index.npy")]
        files["blend/dataset_index.npy"] = str(p)
        files["blend/dataset_sample_index.npy"] = base + "-dataset_sample_index.npy"
    return files


def register_segment_traces(store: Store, segment_id: str, *,
                            operator_notes: dict | None = None,
                            replay_dir: str | None = None) -> dict:
    """Join and store step traces once when a run segment is registered
    (3.5, Decision 19).

    If cache files are withheld: replay from settings/seed when recorded
    digests exist; reject the replay on any digest mismatch; if no settings or
    recorded digests, no replay is attempted.  A rejected/absent trace leaves
    the segment with "data-order trace missing" (Check 2).
    """
    seg = store.get_segment(segment_id)
    if not seg:
        raise ValueError(f"segment not registered: {segment_id}")
    settings = json.loads(seg["settings_json"]) if seg.get("settings_json") else None
    cache_files = json.loads(seg["cache_files_json"]) if seg.get("cache_files_json") else {}
    cache_digests = json.loads(seg["cache_digests_json"]) if seg.get("cache_digests_json") else {}
    mix = store.get_mixture(seg["mixture_id"]) if seg.get("mixture_id") else None
    shard_ids = mix["shard_ids"] if mix else []
    missing_reason = None
    arrays = None

    if cache_files and all(Path(p).exists() for p in cache_files.values()):
        cs = CacheSet(cache_files)
        # For join resolve_sample we need idx paths in settings; keep from cache metadata.
        pass
    else:
        # Withhold case.  Replay only when settings and recorded digests exist.
        if not settings or not cache_digests:
            missing_reason = "data-order trace missing (no recorded digest)"
            cs = None
        else:
            shard_idx_paths = {s["shard_id"]: s["idx_path"] for s in settings.get("shards", [])}
            try:
                arrays = replay_segment_settings(settings, shard_idx_paths)
            except Exception as e:
                missing_reason = f"data-order trace missing (replay failed: {e})"
                arrays = None
                cs = None
            if arrays is not None:
                replayed_digests = digest_arrays(arrays)
                for role, dg in cache_digests.items():
                    if role in replayed_digests and replayed_digests[role] != dg:
                        missing_reason = (
                            "data-order trace missing (replay digest mismatch for "
                            f"{role})"
                        )
                        break
                if missing_reason is None:
                    out = Path(replay_dir or (Path(store.path).parent / "replay" / segment_id))
                    paths = save_arrays(arrays, out)
                    cs = CacheSet(paths)
                    # make idx paths available to resolver
                    if settings:
                        for sh in settings.get("shards", []):
                            pass
                else:
                    cs = None
    if missing_reason is not None or cs is None:
        # Record the missing-trace reason on the segment metadata and write no
        # traces (so the steps are untraced, condition e).
        with store.conn:
            md = json.loads(seg["metadata"] or "{}") if seg.get("metadata") else {}
            md["trace_missing"] = missing_reason or "data-order trace missing"
            store.conn.execute(
                "UPDATE run_segments SET metadata=? WHERE segment_id=?",
                (canonical_json(md), segment_id),
            )
        return {"traces_written": 0, "missing": missing_reason or "data-order trace missing"}

    if settings is None:
        # cache files present but no settings: cannot resolve shards
        with store.conn:
            md = json.loads(seg["metadata"] or "{}") if seg.get("metadata") else {}
            md["trace_missing"] = "data-order trace missing (settings missing)"
            store.conn.execute(
                "UPDATE run_segments SET metadata=? WHERE segment_id=?",
                (canonical_json(md), segment_id),
            )
        return {"traces_written": 0, "missing": "data-order trace missing (settings missing)"}

    # Make sure shard idx path is present in settings; if cache metadata lacks
    # it, look up from the shard artifact metadata.
    for sh in settings.get("shards", []):
        if "idx_path" not in sh:
            # shard_id may be an artifact id or a label resolved via mixture
            art = store.get_artifact(sh["shard_id"])
            if art:
                ameta = json.loads(art.get("metadata") or "{}")
                if ameta.get("idx_path"):
                    sh["idx_path"] = ameta["idx_path"]
    notes = operator_notes
    if notes is None:
        notes = json.loads(seg["metadata"] or "{}").get("operator_step_notes", {}) if seg.get("metadata") else {}
    batch = int(seg["batch_size"])
    step_start = int(seg["step_start"])
    step_end = int(seg["step_end"])
    sample_offset = int(seg.get("sample_offset") or 0)
    written = 0
    for step in range(step_start, step_end + 1):
        local_step_index = step - step_start
        samples_rows = []
        sample_total_tokens = {}
        for b in range(batch):
            sample_global = sample_offset + local_step_index * batch + b
            rows = cs.resolve_sample(settings, shard_ids, sample_global)
            sample_total_tokens[b] = sum(r["token_end"] - r["token_start"] for r in rows)
            for r in rows:
                samples_rows.append({"sample_index": b, **r})
        coverage_mark = "whole"
        uncovered_range = None
        note = (notes or {}).get(str(step)) or (notes or {}).get(step)
        if note:
            cut = note.get("last_sample_read_tokens")
            if cut is not None:
                last = max(sample_total_tokens) if sample_total_tokens else 0
                total = sample_total_tokens.get(last, 0)
                cut = int(cut)
                if 0 <= cut < total:
                    # "half" is strict: cut_position must equal floor(total/2).
                    coverage_mark = ("half" if cut > 0 and cut == total // 2
                                     else f"partial:{cut}/{total}")
                    uncovered_range = {
                        "sample_index": last,
                        "sample_token_start": cut,
                        "sample_token_end": total,
                        "cut_position": cut,
                    }
                    # Keep only the covered part of the last sample's rows.
                    new_rows = []
                    for r in samples_rows:
                        if r["sample_index"] != last:
                            new_rows.append(r)
                            continue
                        # Determine order-independent coverage: clip rows whose
                        # token range starts beyond sample-relative cut.  For a
                        # packed sample spanning shards/ordinals, walk rows in
                        # insertion order and clip at the cut.
                    # Rebuild in order with cumulative sample token count.
                    covered = 0
                    ordered = [r for r in samples_rows if r["sample_index"] == last]
                    kept = []
                    for r in ordered:
                        length = r["token_end"] - r["token_start"]
                        if covered >= cut:
                            break
                        if covered + length <= cut:
                            kept.append(r)
                            covered += length
                        else:
                            take = cut - covered
                            kept.append({**r, "token_end": r["token_start"] + take})
                            covered = cut
                            break
                    # Reassemble rows preserving sample order.
                    out_rows = []
                    for r in samples_rows:
                        if r["sample_index"] != last:
                            out_rows.append(r)
                    # Keep relative order: interleave kept rows at end (sample rows
                    # are grouped by sample in ascending order).
                    samples_rows = [r for r in samples_rows if r["sample_index"] < last] + kept + [
                        r for r in samples_rows if r["sample_index"] > last
                    ]
        store.write_step_trace(
            segment_id=segment_id, run_id=seg["run_id"], step=step,
            batch_size=batch, samples=samples_rows,
            coverage_mark=coverage_mark, uncovered_range=uncovered_range,
            operator_note=(note.get("note") if isinstance(note, dict) else None),
            consumed_samples=batch,
        )
        written += 1
    return {"traces_written": written, "missing": None}


def cache_is_stale(segment: dict, corrected_mixture_digest: str) -> bool:
    """Stale index caches whose mixture digest differs from the corrected
    mixture are detected and rebuilt (4.4, Check 9)."""
    try:
        md = json.loads(segment.get("metadata") or "{}")
    except Exception:
        md = {}
    training_digest = md.get("mixture_digest_at_training")
    if training_digest is None:
        # Fall back to the recorded cache digest of the dataset index, which
        # changes when the mixture changes.
        cache_digests = json.loads(segment.get("cache_digests_json") or "{}")
        return bool(cache_digests) and corrected_mixture_digest != md.get("mixture_digest")
    return training_digest != corrected_mixture_digest


def rebuild_stale_cache(store: Store, segment_id: str,
                        corrected_settings: dict,
                        corrected_idx_paths: dict[str, str],
                        out_dir: str | Path) -> dict:
    """Rebuild index cache files from corrected settings (4.4, Check 9)."""
    arrays = replay_segment_settings(corrected_settings, corrected_idx_paths)
    paths = save_arrays(arrays, out_dir)
    return {"rebuilt": True, "files": paths, "digests": digest_arrays(arrays)}
