# Waterwhite progress

- Milestone: M0 through M6 built (M0-M4 core, M5 baselines/measurement harness and reading rules, M6 docs/close-out). External testing phase deferred by OWNER-001 is next.
- Last check (own test suite, not external tools): `PYTHONPATH=src:tests python3 -m pytest tests -q` -> 27 passed (recorded in BUILT-LOG.md).
- Next step: final testing phase per OWNER-001 — install/verify remaining test dependencies, run Megatron-LM core_v0.20.0 licence read/tokenizer/dataset/sampler on fixture (F1/F5/F6, Check 1/3), settle fixture spec seed search/end-of-document convention, run Check 4/5 faults, Check 9 repair on 10k, Check 10 Dolma toolkit/OriginBlame baselines, and Section 5.6 measurement grid; record every command and observed result including failures/blockers.
- Owner instruction OWNER-001 (recorded in DECISIONS.md): delay testing (Megatron, Dolma etc.) until everything else is fully built; then do the testing parts.
- Core first-build scope: all six extensions OFF (Section 1.4, Decision 30); only core + off-state built.
- Working name: Waterwhite (plan proposes Headwater, owner decides, Section 7).
- Licence: MIT (decided by owner, Section 7).
- Open external items (not yet run, never reported as passed): F1-F10, Check 1-10 external runs, fixture spec PENDING_ORACLE values (seeds, step-8 cut position, end-of-document convention, oracle log lines), Section 5.6 full grid, baseline Check 10 six subjects.
- Checks completed by hand/code review: C5 citation audit against deliverable sections 1.1-13, Decisions 1-30, Checks 1-10, L1-L12, F1-F10, RK1-RK4 (no dangling section pointer); C8 README/LICENCE say MIT and owner decides name/scope; C9 no extension on-state path built; C6 each architecture choice is a plan Decision or DECISIONS.md entry (B-001 to B-008) with options/choice/what changes it; M6 re-read Sections 11 and 12 against built tool: plan unchanged, every Part 4 id has its Section 11 row, change list matches built core/off-state.

## Testing phase log (OWNER-001 lifted; C&C not yet connected)

- Megatron-LM `core_v0.20.0` checked out in `.deps/Megatron-LM` (commit
  `685fb8bd970185e9ac3283fe32a5d6667bf4b268`). Licence files read: `LICENSE`
  BSD-style with Apache-2.0 parts in source headers; `pyproject.toml` says
  `license = { text = "Apache 2.0" }`; inconsistency recorded (Section 13).
- Installed `megatron-core==0.20.0` and `triton` in `.venv` (inside project);
  verified `megatron.core.tokenizers.utils.build_tokenizer` imports after the
  Python 3.14 `torch.compile` identity shim.
- Megatron's C++ `helpers_cpp` extension failed to compile from
  `.deps/Megatron-LM/setup.py` because Python development headers
  (`/usr/include/python3.14/Python.h`) are absent on this machine; logged as a
  test-environment blocker for the C++ helper only (not Megatron's source).
- Chosen team tokenizer: Megatron `TikTokenizer` with self-authored
  `fixture/tokenizer/vocab.json` (256 byte tokens + 1000 special, vocab-size
  1256, pattern v2), recorded in fixture_spec.md.
- Ran Megatron-LM `tools/preprocess_data.py` unchanged as an external
  subprocess (CPU-only, `CUDA_VISIBLE_DEVICES=""`, via
  `tools/run_megatron_preprocess.py` and `tools/megatron_shim/sitecustomize.py`
  for Python 3.14 multiprocessing/torch.compile compatibility) on
  `fixture/sources/A.jsonl`; exit 0; produced
  `.work/testing/megatron/A_text_document.bin` (308 bytes) and `.idx` (82 bytes).
  F1 preliminary: one document per input line and index boundaries recorded;
  full F1/F5/F6 check still pending dataset/sampler oracle run.

### Testing phase updates after CandC review of f4d4b56
- Fixed hand_table.json Check 5 fault targets: exact edges/maps/digests/artifacts and
  per-artifact expected outcomes now named (no generic "test setup" targets; no
  post-hoc answer source). Added shard/mixture/checkpoint aliases.
- Fixed fixture/plant_list.py: exact source record totals (10000/100000 verified),
  release rows recorded in the plant list, counts() now derives release/action
  counts, source-A retire counts, derived retire ids and promote ids from the
  plant list; added pair classification (same-shard vs split) and kept-shard
  derivation from chunk ids; O(n^2) ordinary-record generation bug fixed.
- Filled fixture_spec.md end-of-document convention from Megatron preprocess
  output: `eod_inside_document_span` (EOD token 2 inside span; A lengths 83,71;
  B 83; C 71; Z 75,61; tokens match Megatron TikTokenizer+EOD; one document per
  input line in input order). F1 preliminary confirmed on fixture.
- Explicitly flagged fixture/seed_search.py as a PLACEHOLDER (not yet a finished
  search) in fixture_spec.md and PROGRESS.md.
- Added fixture_spec run E read-position requirements for the Check 5 fault
  expectations: shard 3 chunk input has the skipped sanitizer line; segment 1
  reads at least one shard 1 record; branch Y reads at least one shard 1 record
  and one non-T shard 3 record.

### Testing phase update before compaction pause
- Committed fixture_spec position (h) fix (C&C re-check).
- Added tools/megatron_shim/helpers_shim.py (pure-Python test shim for
  build_sample_idx_int32/int64, build_blending_indices,
  build_exhaustive_blending_indices because helpers_cpp could not compile: no
  Python.h) and tools/megatron_oracle.py (Megatron core_v0.20.0 tokenizer,
  GPTDataset, BlendedDataset, MegatronPretrainingSampler oracle; logs spans and
  cache roles/digests; CPU-only).
- Verified our index replay matches Megatron's cache arrays byte for byte on a
  two-shard fixture config (document/sample/shuffle/blend arrays, dtypes and
  shapes all equal) and found+fixed a join bug: token_start/token_end were
  document-local for ordinal > 0; now global shard token coordinates, matching
  tokenization map spans and the oracle. Added regression test.
- Prepared run E tokenized shards (shard1/2: X,U,V lengths 83,75,61; shard3:
  T,U,V lengths 91,75,61) via Megatron preprocess_data.py; seed search and
  run E store assembly are next (not yet run).

### Review fixes requested by C&C on 38cdcd2 (before testing continues)
- store.write_map: now requires declared_count to equal the shard artifact's
  record count and rows to cover each shard occurrence ordinal exactly once,
  validated before the write transaction; a refused map leaves no map rows.
  Loud map-count check also compares map declared_count to artifact count.
  Regression test added (2-record shard, 1-row map refused, query not covered;
  duplicate/partial ordinal set refused).
- rebuild._shard_action: mixed candidate sets (some candidates affected, some
  clean, or unresolved candidates) now return unresolved with the missing
  link; build_report lists unresolved shard entries with failing_link. All
  twins affected -> contains/rewrite; test added.
- answers: Answer.__post_init__ rejects direct does-not-contain answers
  without a sealed CoverageProof; CoverageProof._make removed in favour of
  module-private _seal_proof used only by coverage/checkpoints; regression
  test for direct Answer(...) construction added.
- coverage: clean generation edge now merges parent_results generation_edges
  and harness_log_entries, so shard3 under withdraw C proof lists both job-P
  and job-T; assertion added to withdraw-C test.
- Own pytest: 31 passed.
- Implemented fixture/seed_search.py against tools/megatron_oracle.py (oracle
  only, no tool code): searches RUN_E_SEED, D_SEED, Y_SEED and STEP8_CUT_POSITION
  proving positions (a)-(h) from Megatron sampler logs. Ran on prepared run E
  shards: RUN_E_SEED=27, D_SEED=1, Y_SEED=138, STEP8_CUT_POSITION=16; oracle
  logs/cache dirs written under .work/testing/run_e/oracle_{logs,cache}.
  tools/megatron_oracle.py now also logs shard_documents (per-shard ordinal
  lengths) used by the search. Final fixture_spec.md updates and run E store
  assembly are next.
- Fixed C&C-reported regression from 17f07af: coverage.py file-level
  clean branch referenced parent_results before definition. It now collects
  clean parent results in the file-level loop and merges their proof metadata;
  added regression test (legacy import of A answered under withdraw B ->
  does not contain; under withdraw A -> may contain naming fam-A). Own pytest:
  32 passed.

### External testing results: run E fixture (source-partitioned layout)
- Built `.work/testing/run_e/fixture_store/runE_store.sqlite` from fixture
  sources/generations/releases + Megatron-preprocessed shards + chosen oracle
  seeds/caches (tools/build_run_e_store.py). Wrapper position maps for shard1,
  shard2, shard3 all verified `passed`, label `recovered`, 3 rows; shard3 raw
  chunk line 2 (empty) dropped at sanitize and not present in tokenization;
  shard3 spans 0-91, 91-166, 166-227. Replay digest checks vs Megatron oracle
  cache files: all roles match (seg1 8 roles, seg2 11, segD 8, segY 11).
- External test driver `PYTHONPATH=src python3 tools/check_run_e.py` ->
  all_passed true (results at
  `.work/testing/run_e/fixture_store/check_results.json`):
  * Check 1 (source-partitioned part): join rows equal Megatron core_v0.20.0
    oracle log for 21 steps / 114 rows across seg1, seg2, segD, segY; step 8
    last sample clipped at cut 16 (first 16 tokens equal oracle, uncovered
    range 16-33, coverage_mark half, consumed_samples 4); skipped sanitizer
    line drop confirmed; step 8 untraced while ck9 keeps contains. Round-robin
    rebuild diff still pending.
  * Check 2: (i) caches withheld only -> replay byte-identical to recorded
    digests for all roles and replayed traces equal historical traces; ck6/ck9/
    D/Y match Check 8; (ii) caches withheld + seed changed -> replay rejected
    with replay digest mismatch, all checkpoints may contain naming
    data-order trace missing, mixtures stand; (iii) caches/settings/digests
    withheld -> replay not attempted (no recorded digest), checkpoints as (ii),
    mixtures stand.
  * Check 8: ck6 does not contain; ck9 contains (basis whole-sample read
    assumed (F9, L9); untraced step 8 beside chain); D contains same basis;
    Y does not contain; ck9 summary first_exposure 7, no count.
  * Check 7 basic: answers for R1/R2/R1_swapped/A/B/C/Z match hand table;
    R1 actions x=re-source, p/t/s=retire, u=keep; b-x promoted; report no
    unresolved (after dropped-line fix below).
- External Check 7 found a tool defect: build_report counted a
  sanitizer-skipped raw line (recorded as a drop) as an unresolved record.
  Fixed build_report to skip dropped occurrences, added regression test; own
  pytest 32 passed.

### External testing results: round-robin Check 1, Check 4, Check 5
- Round-robin Check 1 second part: `PYTHONPATH=src:tests:tools:tools/megatron_shim
  CUDA_VISIBLE_DEVICES="" .venv/bin/python tools/check_run_e_round_robin.py`
  -> all_passed true: 3 chunks dealt round-robin from the same 9 record
  occurrences ([X,X,T], [U,U,U], [V,V,V]), same run E settings/seed 27; 12
  steps / 65 rows equal Megatron core_v0.20.0 oracle log; all steps fully
  traced (coverage_mark whole, no uncovered range).
- Check 4: `PYTHONPATH=src python3 tools/check_store_integrity.py` ->
  all_passed true: declaring 499 rows for a 500-row shard refused with named
  map count mismatch, no map left, query not covered; child writer killed
  (returncode 77) after 100 map rows, reopened DB map absent; complete 500-row
  map copies with each injected fault (map count 499, map digest, artifact
  digest, edge parent absent, trace consumed_samples 3 vs batch 4) all exit 3
  with named loud error and empty stdout.
- Check 5: `PYTHONPATH=src python3 tools/check_coverage_gate.py` ->
  all_passed true: unmutated withdraw A/C answers and checkpoint answers match
  hand table; all fault rows checked (delete trace step3, half coverage step4,
  delete R2 edge, delete shard1 map + listing, downgrade gen:T file-level,
  corrupt R2 digest loud stop, shard3 label-only observed condition f, mixed
  A/B record file-level B, withdraw C unmutated/P bound/P log outside scope/P
  missing log/S in scope only, unregistered checkpoint); extension row
  withdraw_C_model_entry_row_extension_off not run (extension off per 5.5).
- Check 5 found a tool defect: a checkpoint with both a fault affecting a
  consumed record and the fixture's untraced step 8 returned the untraced
  step's "uncovered range" link instead of naming the faulted consumed link
  (hand table expects ck9/D may contain naming 2.2(b)/(g)/(f) fault). Fixed
  checkpoints._history_answer to report consumed_failures before untraced when
  no contains chain exists; added regression test; own pytest 33 passed.
