# Check 10 recorded evidence fallback

These compact JSON files are recorded evidence from the owner-authorized
local Check 10 runs and the run E fixture store, committed so
`tools/check_check10.py` runs from a fresh checkout without ignored `.work`
artifacts or re-running external tools:

- `dolma_evidence.json`: recorded Dolma 1.2.1 tokenizer/mixer outputs on the
  replica chunks and run E chunks (self-authored BPE tokenizer, no pretrained
  models or research datasets), plus recorded run E provenance.
- `originblame_evidence.json`: recorded OriginBlame 0.2.2 native API outputs
  on copied run E chunk output (document-index entries, sections, blame/show;
  no GPT-2 pretrained tokenizer, so no token-index entries).
- `reference_evidence.json`: recorded run E reference-point sub-answers and
  positions-only trace rows plus Check 1/2 oracle comparison summaries from
  the real fixture runs.

When `.work/testing/check10` or `.work/testing/run_e` evidence is present,
the harness prefers that local evidence and the run E store; otherwise it
falls back to the files here. The fallback is recorded evidence, not a claim
that the external tools were re-run in the fresh checkout.

Residual Megatron limitation recorded in `check10_report.json`: the
core_v0.20.0 tokenizer/GPTDataset/BlendedDataset/MegatronPretrainingSampler
ran natively, but the C++ `helpers_cpp` extension could not compile because
`/usr/include/python3.14/Python.h` was absent; the sample-index/blending
helpers came from the pure-Python shim `tools/megatron_shim/helpers_shim.py`,
so the native C++ helper extension itself was not built or exercised.
