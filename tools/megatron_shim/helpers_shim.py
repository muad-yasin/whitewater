"""Pure-Python test shim for Megatron's optional C++ dataset helpers.

The pinned Megatron-LM core_v0.20.0 checkout ships `helpers.cpp`; its
`helpers_cpp` extension could not be compiled on this machine because the
Python development headers (Python.h) are absent.  This module implements the
same three functions the Python dataset code imports:
  build_sample_idx_int32 / build_sample_idx_int64,
  build_blending_indices,
  build_exhaustive_blending_indices.
It is installed into sys.modules ONLY by the test oracle before importing
Megatron's dataset code; no Megatron source file is modified and no Megatron
code ships with Waterwhite.  The semantics mirror helpers.cpp at core_v0.20.0.
"""
from __future__ import annotations

import sys
import types

import numpy


def _sample_idx(sizes, document_idx, seq_length, num_epochs, tokens_per_epoch,
                drop_last_partial_sequence, add_extra_token_to_sequence, dtype):
    sizes = numpy.asarray(sizes, dtype=numpy.int32)
    document_idx = numpy.asarray(document_idx)
    if drop_last_partial_sequence:
        num_samples = int((int(num_epochs) * int(tokens_per_epoch) - int(add_extra_token_to_sequence)) // int(seq_length))
    else:
        num_samples = int(__import__("math").ceil(
            (int(num_epochs) * int(tokens_per_epoch) - int(add_extra_token_to_sequence)) / int(seq_length)
        ))
    out = numpy.zeros((num_samples + 1, 2), dtype=dtype)
    sample_idx_index = 1
    document_idx_index = 0
    doc_offset = 0
    n_docs = int(document_idx.shape[0])
    while sample_idx_index <= num_samples:
        remaining = int(seq_length) + int(add_extra_token_to_sequence)
        while remaining != 0:
            doc_id = int(document_idx[document_idx_index])
            doc_len = int(sizes[doc_id]) - doc_offset
            remaining -= doc_len
            if remaining <= 0:
                doc_offset += remaining + doc_len - int(add_extra_token_to_sequence)
                remaining = 0
            else:
                if document_idx_index == n_docs - 1:
                    assert sample_idx_index == num_samples
                    doc_offset = int(sizes[doc_idx_index] if False else sizes[document_idx[document_idx_index]]) - int(add_extra_token_to_sequence)
                    break
                document_idx_index += 1
                doc_offset = 0
        out[sample_idx_index, 0] = document_idx_index
        out[sample_idx_index, 1] = doc_offset
        sample_idx_index += 1
    return out


def build_sample_idx_int32(sizes, document_indices, seq_length, num_epochs,
                           tokens_per_epoch, drop_last_partial_sequence=True,
                           add_extra_token_to_sequence=1):
    return _sample_idx(sizes, document_indices, seq_length, num_epochs,
                       tokens_per_epoch, drop_last_partial_sequence,
                       add_extra_token_to_sequence, numpy.int32)


def build_sample_idx_int64(sizes, document_indices, seq_length, num_epochs,
                           tokens_per_epoch, drop_last_partial_sequence=True,
                           add_extra_token_to_sequence=1):
    return _sample_idx(sizes, document_indices, seq_length, num_epochs,
                       tokens_per_epoch, drop_last_partial_sequence,
                       add_extra_token_to_sequence, numpy.int64)


def build_blending_indices(dataset_index, dataset_sample_index, weights,
                           num_datasets, size, verbose=False):
    weights = numpy.asarray(weights, dtype=numpy.float64)
    current = [0] * int(num_datasets)
    for sample_idx in range(int(size)):
        sample_idx_double = max(float(sample_idx), 1.0)
        max_error_index = 0
        max_error = weights[0] * sample_idx_double - current[0]
        for i in range(1, int(num_datasets)):
            error = weights[i] * sample_idx_double - current[i]
            if error > max_error:
                max_error = error
                max_error_index = i
        dataset_index[sample_idx] = max_error_index
        dataset_sample_index[sample_idx] = current[max_error_index]
        current[max_error_index] += 1
    return None


def build_exhaustive_blending_indices(dataset_index, dataset_sample_index,
                                      sizes, num_datasets):
    sizes = numpy.asarray(sizes, dtype=numpy.int64)
    total_size = int(sizes.sum())
    counts = [0] * int(num_datasets)
    unspent = set(range(int(num_datasets)))
    weights = [sizes[i] / float(total_size) for i in range(int(num_datasets))]
    index_sample = 0
    while unspent:
        sample_double = max(float(index_sample), 1.0)
        argmax = -1
        err_max = -float("inf")
        for i in sorted(unspent):
            err = weights[i] * sample_double - counts[i]
            if err > err_max:
                err_max = err
                argmax = i
        dataset_index[index_sample] = argmax
        dataset_sample_index[index_sample] = counts[argmax]
        counts[argmax] += 1
        if sizes[argmax] - counts[argmax] == 0:
            unspent.remove(argmax)
        index_sample += 1
    return None


def install():
    """Register this shim as megatron.core.datasets.helpers_cpp if absent."""
    name = "megatron.core.datasets.helpers_cpp"
    if name in sys.modules:
        return sys.modules[name]
    mod = types.ModuleType(name)
    mod.build_sample_idx_int32 = build_sample_idx_int32
    mod.build_sample_idx_int64 = build_sample_idx_int64
    mod.build_blending_indices = build_blending_indices
    mod.build_exhaustive_blending_indices = build_exhaustive_blending_indices
    sys.modules[name] = mod
    return mod
