#!/usr/bin/env python3
"""Megatron core_v0.20.0 test-time oracle for the fixture checks.

Imports Megatron-core's own tokenizer, GPTDataset, BlendedDataset and
MegatronPretrainingSampler, runs them CPU-only on the replica's tokenized
shards, and logs the spans each completed step reads:
  (step, sample_index, shard_id, ordinal, token_start, token_end)
in global shard token coordinates (the same coordinate system tokenization
maps use).  It also records the cache files Megatron wrote in role order and
their sha256 digests (3.5, Check 1/2, F3/F5/F6).

The C++ helpers extension could not be built on this machine (no Python.h);
tools/megatron_shim/helpers_shim.py supplies the same three helper functions
in pure Python for the oracle only.  Megatron's Python dataset/sampler code and
tokenizer code run unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

# Python 3.14 torch.compile shim and C++ helpers shim (test harness only).
try:
    import torch
    if hasattr(torch, "compile"):
        torch.compile = lambda fn=None, *a, **kw: (fn if fn is not None else (lambda f: f))
except Exception:
    pass
sys.path.insert(0, str(Path(__file__).resolve().parent / "megatron_shim"))
from helpers_shim import install as install_helpers  # noqa: E402
install_helpers()

import numpy  # noqa: E402

from megatron.core.datasets.blended_dataset import BlendedDataset  # noqa: E402
from megatron.core.datasets.gpt_dataset import GPTDataset, GPTDatasetConfig  # noqa: E402
from megatron.core.datasets.indexed_dataset import IndexedDataset  # noqa: E402
from megatron.core.datasets.utils import Split  # noqa: E402
from megatron.core.tokenizers.utils.build_tokenizer import build_tokenizer  # noqa: E402
from megatron.training.datasets.data_samplers import MegatronPretrainingSampler  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def build_fixture_tokenizer():
    args = SimpleNamespace(
        tokenizer_type="TikTokenizer",
        tokenizer_model=str(ROOT / "fixture" / "tokenizer" / "vocab.json"),
        vocab_size=1256,
        pad_vocab_size=False,
        tiktoken_pattern="v2",
        tiktoken_num_special_tokens=1000,
        special_tokens=None,
        rank=0,
        make_vocab_size_divisible_by=128,
        tensor_model_parallel_size=1,
        vocab_extra_ids=0,
        metadata_path=None,
        chat_template=None,
        tokenizer_sentencepiece_ignore_extra_whitespaces=True,
        tokenizer_sentencepiece_legacy=False,
        tokenizer_hf_no_use_fast=False,
        tokenizer_hf_no_include_special_tokens=False,
        trust_remote_code=False,
        use_gigatoken=False,
        null_tokenizer_eod_id=None,
        null_tokenizer_pad_id=-1,
    )
    return build_tokenizer(args)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_oracle_datasets(settings: dict, cache_dir: Path, tokenizer):
    if cache_dir.exists():
        shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True)
    prefixes = []
    shard_labels = []
    for sh in settings["shards"]:
        prefixes.append(str(Path(sh["prefix"]).resolve()))
        shard_labels.append(sh.get("label", sh["shard_id"]))
    weights = list(settings["blend"]["weights"])
    size = int(settings["blend"]["size"])
    config = GPTDatasetConfig(
        random_seed=int(settings.get("random_seed", settings.get("seed"))),
        sequence_length=int(settings["sequence_length"]),
        blend=(prefixes, weights),
        split="1,0,0",
        path_to_cache=str(cache_dir),
        tokenizer=tokenizer,
        reset_position_ids=False,
        reset_attention_mask=False,
        eod_mask_loss=False,
        add_extra_token_to_sequence=bool(settings.get("add_extra_token_to_sequence", 1)),
    )
    gpt_datasets = []
    for sh, prefix in zip(settings["shards"], prefixes):
        idx = IndexedDataset(prefix)
        numel = idx.sequence_lengths.shape[0]
        indices = numpy.arange(0, numel, dtype=numpy.int32)
        ds = GPTDataset(
            idx, prefix, indices,
            num_samples=int(sh.get("num_samples", size)),
            index_split=Split.train, config=config,
        )
        gpt_datasets.append(ds)
    if len(gpt_datasets) == 1:
        top = gpt_datasets[0]
    else:
        top = BlendedDataset(gpt_datasets, weights, size, config)
    return top, gpt_datasets, prefixes, shard_labels, config


def cache_roles(cache_dir: Path, prefixes: list[str], shard_labels: list[str]) -> dict:
    roles = {}
    for desc in sorted(cache_dir.glob("*description.txt")):
        base = desc.name[: -len("-description.txt")]
        txt = desc.read_text()
        try:
            obj = json.loads(txt)
        except Exception:
            obj = {}
        if obj.get("class") == "BlendedDataset" or "BlendedDataset" in txt:
            roles["blend/dataset_index.npy"] = str((cache_dir / f"{base}-dataset_index.npy").resolve())
            roles["blend/dataset_sample_index.npy"] = str(
                (cache_dir / f"{base}-dataset_sample_index.npy").resolve()
            )
        else:
            path = obj.get("dataset_path")
            label = None
            for pref, lab in zip(prefixes, shard_labels):
                if path and Path(path).resolve() == Path(pref).resolve():
                    label = lab
                    break
            if label is None:
                continue
            roles[f"datasets/{label}/document_index.npy"] = str(
                (cache_dir / f"{base}-document_index.npy").resolve()
            )
            roles[f"datasets/{label}/sample_index.npy"] = str(
                (cache_dir / f"{base}-sample_index.npy").resolve()
            )
            roles[f"datasets/{label}/shuffle_index.npy"] = str(
                (cache_dir / f"{base}-shuffle_index.npy").resolve()
            )
    return roles


def _doc_span(ds: GPTDataset, seq_idx: int):
    """Map a dataset sequence index to (document ordinal, doc token base) and
    return (ordinal, doc_token_base).  One document per sequence in the
    fixture; general fallback uses document_indices."""
    doc_indices = ds.dataset.document_indices
    d = int(numpy.searchsorted(doc_indices, seq_idx, side="right") - 1)
    if d >= len(doc_indices) - 1:
        d = len(doc_indices) - 2
    first_seq = int(doc_indices[d])
    ptr = int(ds.dataset.index.sequence_pointers[first_seq])
    itemsize = ds.dataset.index.dtype_size
    doc_base = ptr // itemsize
    intra = int(ds.dataset.sequence_lengths[first_seq:seq_idx].sum())
    return d, doc_base, intra


def _sample_rows(ds: GPTDataset, local_sample: int, shard_label: str):
    row = int(ds.shuffle_index[local_sample])
    sample_idx = ds.sample_index
    doc_idx = ds.document_index
    add_extra = 1 if ds.config.add_extra_token_to_sequence else 0
    doc_index_beg, offset_beg = int(sample_idx[row, 0]), int(sample_idx[row, 1])
    doc_index_end, offset_end = int(sample_idx[row + 1, 0]), int(sample_idx[row + 1, 1])
    rows = []
    seq_lengths = ds.dataset.sequence_lengths
    if doc_index_beg == doc_index_end:
        seq_idx = int(doc_idx[doc_index_beg])
        d, doc_base, intra = _doc_span(ds, seq_idx)
        length = offset_end - offset_beg + add_extra
        tok_start = doc_base + intra + offset_beg
        rows.append({"sample_index": None, "shard_id": shard_label, "ordinal": d,
                     "token_start": tok_start, "token_end": tok_start + length})
    else:
        for i in range(doc_index_beg, doc_index_end + 1):
            seq_idx = int(doc_idx[i])
            d, doc_base, intra = _doc_span(ds, seq_idx)
            off = 0 if i > doc_index_beg else offset_beg
            if i < doc_index_end:
                length = int(seq_lengths[seq_idx]) - off
            else:
                length = offset_end + add_extra
            tok_start = doc_base + intra + off
            rows.append({"sample_index": None, "shard_id": shard_label, "ordinal": d,
                         "token_start": tok_start, "token_end": tok_start + length})
    return rows


def run_oracle(settings: dict, cache_dir: Path, tokenizer=None):
    tokenizer = tokenizer or build_fixture_tokenizer()
    top, gpt_datasets, prefixes, shard_labels, config = build_oracle_datasets(
        settings, cache_dir, tokenizer
    )
    roles = cache_roles(cache_dir, prefixes, shard_labels)
    digests = {r: _sha256(Path(p)) for r, p in roles.items()}
    batch_size = int(settings.get("batch_size", 4))
    step_start = int(settings.get("step_start", 1))
    step_end = int(settings.get("step_end", step_start))
    sample_offset = int(settings.get("sample_offset", 0))
    total_samples = len(top)
    sampler = MegatronPretrainingSampler(
        total_samples=total_samples,
        consumed_samples=sample_offset,
        micro_batch_size=batch_size,
        data_parallel_rank=0,
        data_parallel_size=1,
        drop_last=False,
    )
    steps = []
    step_iter = iter(sampler)
    n_steps = step_end - step_start + 1
    for local_step in range(n_steps):
        try:
            batch = next(step_iter)
        except StopIteration:
            break
        step = step_start + local_step
        samples = []
        for b, global_idx in enumerate(batch):
            global_idx = int(global_idx)
            if len(gpt_datasets) > 1:
                ds_id = int(top.dataset_index[global_idx])
                local_sample = int(top.dataset_sample_index[global_idx])
            else:
                ds_id = 0
                local_sample = global_idx
            ds = gpt_datasets[ds_id]
            # Call Megatron's own dataset query to confirm the sample resolves
            # and to get document ids/lengths (tokens are not used directly).
            text, doc_ids, doc_lengths = ds._query_document_sample_shuffle_indices(local_sample)
            rows = _sample_rows(ds, local_sample, shard_labels[ds_id])
            for r in rows:
                r["sample_index"] = b
            samples.append({
                "sample_index": b,
                "dataset_id": ds_id,
                "dataset_sample_id": local_sample,
                "megatron_document_ids": [int(x) for x in doc_ids],
                "megatron_document_lengths": [int(x) for x in doc_lengths],
                "rows": rows,
            })
        steps.append({"step": step, "samples": samples})
    shard_documents = {}
    for lab, ds in zip(shard_labels, gpt_datasets):
        di = ds.dataset.document_indices
        lens = ds.dataset.sequence_lengths
        docs = []
        for d in range(len(di) - 1):
            length = int(numpy.sum(lens[int(di[d]):int(di[d + 1])]))
            docs.append({"ordinal": d, "length": length})
        shard_documents[lab] = docs
    log = {
        "megatron_version": "core_v0.20.0",
        "settings": settings,
        "cache_roles": roles,
        "cache_digests": digests,
        "shard_documents": shard_documents,
        "steps": steps,
    }
    return log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    settings = json.loads(Path(args.settings).read_text())
    log = run_oracle(settings, Path(args.cache_dir))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(json.dumps({"steps": len(log["steps"]),
                      "cache_roles": list(log["cache_roles"])}))


if __name__ == "__main__":
    main()
