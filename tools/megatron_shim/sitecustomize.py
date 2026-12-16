"""Test-time shim for Python 3.14 + Megatron core_v0.20.0.

torch.compile is not supported on Python 3.14; Megatron only uses the
@torch.compile decorator on functions we do not execute for the CPU-only
tokenizer/dataset/sampler checks, so the decorator is replaced with identity
before Megatron is imported.  No Megatron source file is modified.
"""
import torch
if hasattr(torch, "compile"):
    torch.compile = lambda fn=None, *a, **kw: (fn if fn is not None else (lambda f: f))
# Python 3.14 defaults Linux multiprocessing to forkserver; Megatron's
# preprocess_data passes a local function target which forkserver cannot pickle.
import multiprocessing
try:
    multiprocessing.set_start_method("fork", force=True)
except Exception:
    pass
