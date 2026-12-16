# Waterwhite progress

## Status labels (owner/CandC direction: implementation, review, acceptance)

Each milestone/check is reported with three separate labels:
**implementation-complete** (code/docs/scripts exist), **review-complete**
(CandC approved the relevant commits), **acceptance-verified** (the exit check
actually ran and passed against its external source).  No milestone is marked
acceptance-verified while any exit check is unrun/unverified.

- M0 (fixture, oracle reading, thin end-to-end): implementation-complete yes;
  review-complete yes for approved commits; acceptance-verified: NO (C7
  fixture spec/table/plant-list committed; C3 own tests R1/R2 withdraw A match
  hand table; C5 citation audit re-run before final close; Megatron F1/F5/F6
  fixture runs recorded).
- M1 (capture/recovery/store integrity): implementation-complete yes;
  review-complete yes for approved commits (38cdcd2 amended, 7e21748/1143d32/
  b3a4438, 42a4499/817ec82/18c1667); acceptance-verified: YES (Check 3 passed
  on 100k; Check 6 passed; C9 off-state refusal by tests).
- M2 (checkpoint exposure): implementation-complete yes; review-complete yes
  for approved commits (38cdcd2 amended, 7e21748/1143d32/b3a4438);
  acceptance-verified: YES (Checks 1 source-partitioned and round-robin oracle
  diff, 2 i/ii/iii, 4 store integrity/loud checks, 8 checkpoints all ran and
  passed; F5/F6/F9 verified).
- M3 (coverage gate): implementation-complete yes; review-complete yes for
  approved commits (38cdcd2 amended, 7e21748/1143d32/b3a4438);
  acceptance-verified: YES (Check 5 ran and passed on run E store, all core
  fault rows; extension model-entry row not run, off per 5.5).
- M4 (rebuild/repair): implementation-complete yes; review-complete yes for
  approved commits; acceptance-verified: YES (full Check 7 core rows passed
  incl. swapped-winner attribution/identity and off-state; Check 9 passed on
  10k both layouts + run E restart/exact-rerun/stale-cache/wrong-report).
- M5 (baselines/measurements): implementation-complete yes (reading rules,
  reference points, combination method, Dolma 1.2.1 and OriginBlame 0.2.2 run
  in project-local venvs, 54 Check 10 core records + 12 Phase B extension
  rows, full 5.6 grid); review-complete: YES for core and Phase B commits
  (CandC approved 6f3c214, ca98043, 8597d07, 83cbd18, f00b9a8, 92a0109,
  8df7dcc, 4e9dc20, a218acf); acceptance-verified: YES (Check 10 recorded
  answer for every question x six subjects, check10_complete true; 5.6 80-cell
  grid validates workload beside every figure; C5 audit 0 dangling).
- M6 (close-out): implementation-complete yes for docs/core and Phase B
  generating-model extension off-by-default; review-complete: YES for core
  and Phase B commits through a218acf; acceptance-verified: YES for core
  first-build pass condition (Checks 1-9 passed; Check 10 complete; 5.6
  reported) and hand checks C1/C2/C5/C6/C8/C9 recorded; Phase B independent
  expected tests all six green (43 pytest).

- Working name: Waterwhite (plan proposes Headwater, owner decides, Section 7).
- Licence: MIT (decided by owner, Section 7).
- Scope now: core plus generating-model rule extension on-state implemented
  (OWNER-002, Phase B after tag core-only-snapshot-1), still off by default;
  other five extensions remain out of scope/off.
- Last own test suite: `PYTHONPATH=src:tests python3 -m pytest tests -q` ->
  43 passed (core + Phase B generating-model expected/acceptance checks).
- Phase B generating-model rule extension implemented (OWNER-002, off by
  default) and reviewed/approved via commits 92a0109, 8df7dcc, 4e9dc20; core
  Checks 1-10 and Section 5.6 complete; core-only snapshot tag
  `core-only-snapshot-1` preserved on f00b9a8. Remaining non-blocking idea:
  CLI has no switch flag for generating_model_rule; it is enabled through the
  Python API `ExtensionConfig(generating_model_rule=True)` only (documented in
  README); add an explicit CLI flag later if the owner wants one. No further
  extension work beyond OWNER-002.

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


### External testing results: Check 3 (100k tokenization links)
- Plant list generated for 100000 records (200 pairs) with
  `python3 fixture/plant_list.py generate --n 100000 --out
  .work/testing/generated/100k`; 10k set also generated for Check 9.
- `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:tests:tools:tools/megatron_shim
  .venv/bin/python tools/check_tokenization_links.py` -> all_passed true
  (elapsed 120.4s): 100000 documents across 20 round-robin chunks (seeded
  4242); 4 injected sanitizer drops (blank/empty/unparseable) logged and no
  ordinal shift; Megatron preprocess 20 chunks exit 0; 7 same-shard pairs and
  193 split pairs classified from chunk ids (0 missing); 60 maps checked
  (wrapper position, recovery position, recovery token-matching); every ordinal
  span equals shard index document size/total; every map assignment matches
  planted record tokens/occurrences, same-shard pairs labelled candidates with
  exact two-member candidate sets, split pairs recovered; token-matching map
  equals position recovery for all ordinals; swapped input lines for all 7
  same-shard pairs leave labels/candidate sets unchanged; verification-failed
  shard labelled unknown in both modes.
- Owner authorization received (via CandC): implement generating-model rule
  extension only, Phase B after core Checks 1-9 pass and a core-only
  snapshot/tag; other five extensions stay out/off. Recorded as OWNER-002 in
  DECISIONS.md.


### External testing results: Check 6 (missing evidence / without capture)
- `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:tests:tools:tools/megatron_shim
  .venv/bin/python tools/check_missing_evidence.py` -> all_passed true:
  run made without capture (unobserved copy step, ids dropped at tokenization;
  position-mode recovery since F1 holds) on chunk with skipped empty line,
  two identical X copies from A/B, T unrecorded translation, U: all 4
  documents mapped (ordinals 0/1 candidates with the two chunk occurrences,
  2/3 recovered); skipped line logged as drop on raw artifact with no ordinal
  shift; shard under withdraw A may contain, never does not contain.
  L3 candidate copy step answer may contain with candidate set and source
  names A/B (fixed coverage failing_link to include candidate_keys,
  candidates with artifact/locator/source/member, sources); unrecorded
  translation may contain condition b; legacy text-only import of T reports
  file family and scope needing review with individual parent unresolved.
- Check 6 found a reporting gap: candidate failing_link in coverage omitted
  candidate keys/sources. Fixed coverage candidates branches (edge and shard
  map) to include candidate_keys/candidates/sources/member; own pytest 33
  passed; test_l3 added assertion.


### External testing results: full Check 7 core rows
- `PYTHONPATH=src python3 tools/check_requests.py` -> all_passed true:
  withdraw A answers match hand table; R1 actions x=re-source (to B), p/t/s
  retire, u keep; b-x promoted; R1 chain attributes A; P/T contains carry
  process-evidence note; R2 all keep; R1_swapped byte-identical to R1 but
  different instance id and X occurrence key, attributed to B, actions x keep,
  p/t/s retire, u keep. Off-state: forbid ban/flagged refused extension_off
  (API + CLI), published model not covered/not registered, exposure counts not
  reported (steps/first_exposure only), adapters not read; R3 row not run
  (generating-model rule off, not built in core).

### External testing results: Check 9 (10k repair + run E restart/stale cache)
- Tool fixes made for Check 9: rebuild report now emits source_revision
  occurrences (so source A records retire count is visible for plant-list
  comparison) and marks promotion/alternative occurrences once; shard action
  marks shards whose map rows reference a promoted/re-sourced record as
  rewrite/not keep (per kept-shard definition), with cached ancestor walk;
  run E builder records mixture_digest_at_training in segment metadata.
- `CUDA_VISIBLE_DEVICES="" PYTHONPATH=src:tests:tools:tools/megatron_shim
  .venv/bin/python tools/check_repair.py` -> all_passed true (6m49s):
  both layouts: source_A_records_retired 2511, derived_records_retired 3,
  all_affected_retire_count 2514, release action counts keep4/re-source1/
  retire3/promote1, unresolved 0; R1/R2 actions match plant list; partitioned
  kept shards shard_C/shard_Z keep (B excluded due b-x promotion, A/B rewrite);
  round-robin all 20 chunks rewrite; repaired successor shard bin+idx digests
  equal independent clean-source reference (3 nonempty partitioned, 20
  round-robin); release multisets equal reference R1/R2; wrong report (one
  descendant kept) differs; all successor shards answer does not contain;
  historical R1 still contains. Run E: exposure-free restart ck6; exact-rerun
  restart step 7 equals first oracle diff (corrected shard3 without T, same
  settings/seed); stale cache detected for corrected mixture (not for
  historical), rebuilt cache roles changed 3 and match corrected oracle cache
  byte-for-byte.

### Testing-phase local work while Check 10 dependency approval is pending
- Check 10 reading rules file updated before any baseline run with explicit
  per-question rows for file_level_manifest and positions_only_trace (CandC
  suggestion), retaining category rules; no result assumed.
- baseline.BaselineCombinationSubject now takes the store, reads the
  positions-only trace rows for a checkpoint via checkpoint_history, calls the
  supplied baseline tie lookup per consumed (shard, ordinal, token span), names
  missing tie/field as cannot_answer, and grades checkpoint exposure against
  the supplied expected answer while marking the trace part as the tool's own
  output.
- measure.py: each cell now builds its declared layout (partitioned = one
  shard per source; round_robin = 20 chunks of 5.2) and records shard_count;
  worker count also parallelizes source-file writes and fingerprinting; per-run
  scratch dirs are removed after metrics; normalise_text gains an ASCII fast
  path with identical semantics (tested equivalence) and _make_text uses
  precomputed repeating patterns. 5.6 full grid (3 paired runs) launched in
  background; result pending.
- Check 6 non-blocking note applied: tools/check_missing_evidence.py raw chunk rows
  now use a literal permuted/unseeded order (T, X2, skip, U, X1); rerun
  all_passed true, candidate ordinals 1 and 3, drop line 3, no shift.
- Added tests: reading rules cover all 9 questions for both project reference
  points; measure round_robin cell reports shard_count 20; baseline combination
  checkpoint exposure uses trace rows + tie lookup (ck6/ck9 right, missing tie
  cannot_answer). Own pytest 36 passed.
- Added tools/check_check10.py: records file_level_manifest and
  positions_only_trace outcomes for all 9 questions (18 records,
  check10_complete false / open true, pending existing tools Dolma/OriginBlame
  and their combinations); report at
  .work/testing/check10/reference_points_report.json. No existing-tool result
  assumed before a run; approval request pending.
- 5.6 grid probe exposed an O(n^2) store query path: schema v2 had no index on
  edges.child_key/edge_parents.edge_id/occurrence artifact/map rows. A 100k
  measure cell's build_report exceeded 60s (profiled stack in
  get_edges_for_child); after adding indexes (schema v3) the same report runs
  in 7.6s. Added schema-index regression test; pytest 37 passed. First grid
  run was killed and restarted with schema v3; result pending.


### Section 5.6 measurement grid (completed)
- Full grid: `PYTHONPATH=src python3 -u -m waterwhite.measure --paired-runs 3
  --out .work/measure/report.json` -> 80 cells for default_grid(false), 3
  paired runs each, elapsed ~14.5 min after schema v3 index fix; report copied
  to `measure_report.json` (82K). Validation:
  `PYTHONPATH=src python3 tools/check_measure_report.py` -> all_passed true
  (80/80 cells, 3 paired runs each, 4 round-robin cells with 20 shards,
  partitioned shards = sources, all required figures present, workload beside
  every figure, lines_changed_for_capture 1).
- Figure ranges across cells (all with workload in report): median throughput
  2245-24336 records/s; peak RSS 67,368-606,572 KB; disk 13.4MB-356.2MB;
  metadata bytes/record 356-1039; bytes/parent link 2,072-3,825,664;
  bytes/stored step trace 889,856-18,831,360; query 0.00055-0.00097s;
  coverage-proof walk 0.00054-0.00081s; repair 0.53-8.17s; repair bytes read/
  rewritten 524,590-101,375,980; shard_count 4-20. No claim beyond workload.
- C5 citation audit re-run over src/waterwhite/*.py, README, DECISIONS,
  PROGRESS, fixture_spec and tools/*.py: 36 files, 0 dangling Section/
  Decision/Check/L/F/RK references.


### Check 10 external tool runs (OWNER-003)
- Owner approved local installs of Dolma Toolkit (PyPI `dolma` 1.2.1) and
  OriginBlame (PyPI `originblame` 0.2.2). Exact versions and full dependency
  freezes committed in `fixture/check10_tool_versions.txt`; venvs under
  `.work/venvs/` (ignored). Dolma Python 3.12.13 provisioned locally with uv
  0.11.27; OriginBlame Python 3.14.10. No sudo/system-wide installs, research
  datasets or pretrained models downloaded.
- Dolma runs: self-authored BPE tokenizer trained from fixture/self-authored
  texts (no pretrained model); `dolma tokens --processes 1 --batch_size 1` on
  the 20 Check 3 clean replica chunks -> 100000 companion rows, ids/loc order
  preserved, 20 files; token spans compared to team tokenizer/shard index: all
  100000 spans differ (Dolma's tokenizer differs), recorded as wrong for
  Check 3. Also tokenized runE shard chunks (9 rows) and Check 6 chunk (4
  rows). Dolma mixer run on 20 100k chunks -> 20 output files/100000 documents
  with metadata.provenance matching input file:line for all 100000; runE
  mixer -> 3 files/9 docs matching. Logs in `.work/testing/check10/`; evidence
  summary `.work/testing/check10/dolma_evidence.json`.
- OriginBlame runs: package Python/native API on copied runE replica chunk
  output in `.work/testing/check10/originblame_repo`: init, 3 authors, 3
  sections (fixture B, Z, gen_T), track 9 documents -> native clean merged 9
  document-index entries; native blame line content and show_by_author return
  section sources; no GPT-2 tokenizer downloaded so tokenizers list empty and
  token-index entries 0 (owner condition). OriginBlame 0.2.2 packaging defects
  noted (missing ob.clean module; CLI blame int vs native line-content arg);
  native API used. Evidence `.work/testing/check10/originblame_evidence.json`.
- `PYTHONPATH=src python3 tools/check_check10.py` -> 54 records (6 subjects x
  9 core questions), check10_complete true, check10_open false; report copied
  to `check10_report.json`. Outcomes: file_level_manifest all cannot_answer
  with named missing fields; positions_only_trace check1/check2 right with
  own-output mark/excluded, others cannot_answer; dolma_toolkit check3 wrong
  (token spans differ), others cannot_answer with named missing fields;
  originblame all cannot_answer with named fields (no token index/forget
  bitmask; single-hop); combinations check1/2 right (join's own output),
  dolma+trace check3 wrong, others cannot_answer with trace-part own-output
  marks where trace used. No pass bar/superiority claim.
- Added tools/check_check10.py, check10_report.json,
  fixture/check10_tool_versions.txt.
- C5 citation audit re-run after final Check 10 files: 36 files (src, tools,
  README, DECISIONS, PROGRESS, fixture_spec), 0 dangling Section/Decision/
  Check/L/F/RK references (36 files including tools/check_check10.py). Log pytest counts corrected to 37 after the
  schema-index test.
- Core-only snapshot/tag created after Check 10 completion and before any
  generating-model extension code (tag `core-only-snapshot-1`).

### Phase B (generating-model rule extension, OWNER-002): expected answers before implementation
- Authorized extension only; other five extensions out/off. Core-only snapshot
  tag `core-only-snapshot-1` on f00b9a8 remains before any extension code.
- Committed independent expected answers authored from plan/fixture only
  (W5, no tool output): `fixture/check_generating_model_expected.json` and
  fixture_spec R3 section (G6/G9/GU/GM texts/jobs/models, expected answers,
  report unresolved rows/successor rule, Check5 model-entry row, Check7 R3
  row, L11/2.2(h) behaviours, Check10 applicable extension rows; off-state
  core answers/notes unchanged).
- Added independent acceptance checks
  `tests/test_generating_model_extension_expected.py`: off-state tests and
  recorded-contains-wins test green now; R3 answers/report, Check5 model-entry
  row and downstream unresolved tests marked xfail pending on-state
  implementation; markers to be removed when extension lands.

### Phase B generating-model rule implementation (on-state, OWNER-002)
- Implemented condition 2.2(h) in coverage.eval_edge for generation edges when
  generating_model_rule is on: read model from stored harness log (never job
  statement); allow model "none" or registered checkpoint whose own answer for
  the requested source is does not contain; fail as may contain naming the
  registered checkpoint/model answer (e.g. ck9 / checkpoint 9), unregistered
  model name, or job + missing model entry (missing/None/model_present false);
  recorded contains chain still wins (Decision 20). Proof conditions include h
  and harness_log_entries include model/model_present when present; while off,
  behavior and "generating-model exposure not assessed" note are unchanged.
- checkpoints._history_answer: on-state proof includes condition h and does not
  add the off-state not-assessed note; model-based consumed failures propagate
  through checkpoint history.
- rebuild.Planner generation edge now checks upper bound (g) and on-state
  generating model (h); failing generated records return unresolved with
  failing_link (condition h) so report lists G9/GU/GM unresolved with names,
  G6 keep, R3 artifact unresolved, successor holding unresolved never clean.
- Removed xfail markers; all six independent expected tests pass; full pytest
  43 passed; off-state core answers/notes unchanged (off-state/contains tests
  green, Check5/Check7 external scripts still all_passed true).
- Check10 follow-ups: check_check10.py now fails if Dolma/OriginBlame evidence
  JSON is missing/incomplete; Check10 report gains 12 Phase B extension-row
  records (2 extension questions x 6 subjects, all cannot_answer with named
  missing generating-model fields, no pass bar); check_measure_report.py falls
  back to committed measure_report.json when .work/report.json absent; C5
  file-count text corrected to 36; PROGRESS/BUILT-LOG C5 36 correction applied.
- Status updates: M5/M6 core commits review-complete YES (CandC approved
  6f3c214, ca98043, 8597d07, 83cbd18, f00b9a8 + tag core-only-snapshot-1,
  92a0109); Phase B implementation commit pending CandC review.


### Final Phase B review confirmation
- CandC approved 92a0109, 8df7dcc, 4e9dc20 and a218acf; Phase B
  generating-model rule extension is implementation-complete, review-complete
  and acceptance-verified (all six independent expected tests green; core
  off-state scripts still pass; Check10 has 12 extension rows; extension off by
  default; other five extensions out/off; core-only snapshot tag
  `core-only-snapshot-1` remains on f00b9a8). CLI flag for generating_model_rule
  remains a documented future option only if the owner requests it.

### Astra audit fixes — Commit A (checkpoint lineage, trace detail, partial coverage)
- checkpoint_history now returns (hist, gaps) with with_gaps=True and names
  gaps explicitly: missing parent checkpoint, cycle in lineage, missing
  ancestor segment. _history_answer evaluates available history for a recorded
  contains chain: contains wins with the gap noted beside the chain (Decision
  20); without a contains chain, gaps yield may contain naming the gap (never
  does-not-contain/proof). checkpoint_summary includes lineage_gaps when
  present.
- restart_points exposure-free selection uses complete history (gaps skip
  candidates) and returns from_scratch proven false when no complete clean
  checkpoint remains (e.g. D after ck9 removed).
- Step trace validation in checkpoints: present trace detail rows checked
  against batch/sample positions and positive valid token spans; missing
  token rows, invalid rows/spans, or partial coverage mark make the step
  untraced for negatives; consumed_samples mismatch loud stop preserved.
- Partial-step branch evaluates present covered-prefix rows for positive
  contains evidence (affected tokens in covered prefix -> contains with the
  untraced/uncovered range in notes); clean covered prefix stays may contain
  with uncovered range; uncovered tail is never read as exposure.
- Regressions added in tests/test_lineage_trace_regressions.py (longer chain,
  cycle clean/contains, missing ancestor segment, missing rows, invalid rows,
  partial affected/clean prefix, loud trace count). Audit
  .work/astra_audit/audit/test_flash_regressions.py now 4 passed; own pytest
  50 passed; external check_run_e/check_coverage_gate/check_requests still
  all_passed true (core off fixture unaffected).

### Astra audit Commit A fix (blocking partial-prefix defect)
- Removed dead `and False` partial-row filter. store.get_trace now orders
  step_trace_rows by insertion rowid and records row_order, preserving packed
  sample order within a sample.
- checkpoints partial coverage validation: coverage_mark (half or partial:a/b)
  must agree with uncovered_range (sample_index, sample_token_start ==
  cut_position, sample_token_end, 0 < cut < end); inconsistent metadata
  downgrades the sample (no rows counted) and marks the step untraced.
- For a valid partial sample, rows are walked in sample order; rows extending
  past sample_token_end are not used and mark an inconsistency; only the first
  cut_position tokens across rows are clipped into positive-evidence rows;
  rows wholly past the cut are excluded; if covered-prefix rows sum to less
  than cut, no partial-sample rows count (conservative).
- Tests added: tail-only affected T never contains; crossing row clips to
  covered 3 tokens and contains with chain span 3; rows exceeding uncovered
  range not used; inconsistent coverage metadata downgrades all rows. Audit
  test_flash_regressions.py 4 passed; own pytest 54 passed; check_run_e /
  check_coverage_gate / check_requests all_passed true.

### Astra audit fixes — Commit B (edge provenance, empty parents, selectors)
- Coverage _check_generation_bound now enforces handoff completeness and log
  consistency: every key in stored harness log input_scope must be accounted
  for in edge parents (used/chosen/in_scope_only); log used must equal edge
  used parents; used keys must be listed as reads; existing outside-scope read
  and named-parent-in-scope checks remain. gen_omit_A yields may contain
  condition g naming job and unaccounted handed record(s); Planner uses the
  same check and lists the artifact unresolved with failing_link. gen_both
  Decision 25 weak result preserved.
- Non-file-level edges (observed/mapped/recovered/candidates) with no active
  parents now return may contain condition a naming missing parent chain in
  coverage and unresolved in rebuild Planner; legacy file-level metadata edge
  semantics with no parents preserved.
- Selectors validated against registered source/member records: list locators
  must exist in source member occurrences/locators; file/folder prefix must
  match registered records; nonexistent targets raise
  RecordNotInSourceError (code record_not_in_source) before any answer/rebuild.
  Valid list/file selectors and existing member/unparseable selector behavior
  preserved; CLI emits named error/nonzero/no stdout.
- Added tests/test_commit_b_provenance.py (omit/log consistency/Decision25,
  empty parents all four labels + report, file-level preservation, selector
  request/direct/rebuild/CLI). Audit probe.py now outputs gen_omit_A may
  contain, empty_parents may contain, bad_locator RecordNotInSourceError; own
  pytest 63 passed; check_run_e/check_coverage_gate/check_requests all_passed
  true.

### Astra audit fixes — Commit C (packaging numpy dependency)
- pyproject.toml now declares dependencies = ["numpy>=1.24"] (join and
  tokenization import numpy).
- Added tools/check_wheel.py: builds waterwhite wheel, verifies wheel METADATA
  contains Requires-Dist numpy, creates fresh project-local venv without
  system-site-packages, installs wheel with declared deps (numpy 2.5.5),
  imports waterwhite.tokenization/join and exercises real indexed data
  (write/read Megatron indexed docs, replay segment settings/blend, save and
  read CacheSet arrays, resolve sample rows, digests) -> all_passed true.
- Added tests/test_commit_c_packaging.py (pyproject dependency and wheel
  METADATA/package contents checks). Own pytest 65 passed.

### Astra audit Commit D (measurement correction) — WIP before compaction pause
- Rewrote measure.py measurement method: real source records distributed across
  sources, derivations d per source record across all sources (matched parent
  pairs/hashes), real layout chunks/shards (partitioned per source or 20
  round-robin; distinct shard document counts), deterministic tokenizer
  matched off/on, capture off never opens Store (stores_opened 0, parent
  links 0, trace rows 0, query/proof/metadata explicit N/A), capture on builds
  real Store with source revisions, derived artifact edges, copy edges, shard
  maps, real step traces, mixture/run/checkpoint, query/proof/report timings,
  actual repair read/write byte I/O separately, paired off/on content hash
  match validation.
- Store insert speedups (cursor.lastrowid, executemany occurrences/map rows/
  edge parents); pytest 65 passed; audit check_grid instrumentation now shows
  capture False stores 0 / shard counts [2500,2500,2500,2500] / links 0 /
  trace rows 0; capture True stores 1 / same shard counts / 20000 parent links
  / 16 trace rows; 100k capture-on still slow (profile: write_artifact parsing
  100k derived lines/fingerprints >20s and later report/proof), optimization
  and full corrected 80-cell grid still pending. Original measure_report.json
  preserved as experimental evidence; corrected report not yet generated;
  check_measure_report.py not yet updated for corrected schema.

### Astra audit Commit D (measurement correction) — final
- Final method in `src/waterwhite/measure.py`: real source records distributed
  across sources; d derivations per source record across all sources with
  matched parent pairs/hashes; real layout chunks/shards (partitioned one per
  source, round-robin 20 shards with real distinct records); deterministic
  tokenizer matched capture off/on; capture off never opens Store
  (`stores_opened=0`, `stored_parent_links=0`, `stored_trace_rows=0`,
  query/proof/metadata explicit N/A); capture on builds real Store (source
  revisions, derived parent edges, copy edges, shard artifacts, verified
  tokenization maps, mixture, real step-trace rows/spans, checkpoint, query,
  coverage proof and repair-report timing); actual repair file I/O byte counts
  read vs rewritten measured separately; real per-shard document counts,
  source/derived/shard hashes and repair bytes matched across paired
  capture-off/on cells. Small real release selections wire query (mixed
  sources) and clean proof (B records) to shard records.
- Supporting performance corrections: `normalize.py` printable-ASCII fast path
  preserving normalisation semantics; `store.py` cursor.lastrowid and
  executemany for occurrences/map rows/edge parents plus batched parent
  existence validation. `tests/test_commit_d_measurement.py` added.
- Full corrected 80-cell x 3-paired-run grid run:
  `PYTHONPATH=src python3 -m waterwhite.measure --paired-runs 3 --out .work/measure/report_corrected.json`
  -> 80 cells; `paired_capture_content_match: true`;
  `capture_off_evidence_absent: true`; corrected report copied to
  `measure_report_corrected.json` (158K). Original `measure_report.json`
  (82K) preserved unchanged as experimental evidence.
- Validation: `PYTHONPATH=src python3 tools/check_measure_report.py` ->
  `all_passed: true` (80 cells, 3 paired runs, 4 round-robin cells, real
  derivations/shards, capture-off evidence absent, pairs matched, repair
  read/rewritten separate); audit `check_grid.py` -> capture False stores 0,
  shard counts [2500,2500,2500,2500], links 0, trace rows 0; capture True
  stores 1, same shard counts, 20040 parent links (10000 derived + 10000 copy
  + 40 real release edges), 16 trace rows. Examples: 100k capture off read
  617681288 bytes / rewritten 152400000 bytes; 100k capture on same repair I/O,
  200040 parent links, query 12.25s, proof walk 2.89s, metadata 3428.19
  bytes/record. 10k round-robin 20 shards [500 x20]. `pytest` 68 passed;
  audit `test_flash_regressions.py` 4 passed; `check_run_e.py`,
  `check_missing_evidence.py`, `check_store_integrity.py`,
  `check_coverage_gate.py`, `check_requests.py` all_passed true; check_wheel -> all_passed true. README updated to label original report
  experimental evidence and corrected report/method. `core-only-snapshot-1`
  untouched.

### Astra audit Commit D — FIX after CandC review of 71910cb
- Fixed `lines_changed_for_capture`: counts every ndiff added/removed line
  including indented code lines -> **6** (5 added + 1 removed). Added test
  asserting 6 and validator assertion; regenerated corrected report carries 6.
- Fixed per-cell peak memory: `run_cell` now executes every measurement run in
  a fresh child process (subprocess exec) and records that run's own peak from
  `/proc/self/status VmHWM` (fresh after exec; getrusage can inherit parent
  high-water). Per-cell report figure is median of the three isolated run
  peaks. Regenerated full corrected report: 80 cells x3 paired runs, all 80
  peak values distinct (min 53028 KB, max 1361516 KB; e.g. 10k L2000 d0 s4
  74172 vs s10 74020; 10k L8000 d0 s4 150668 vs s10 150576; 100k capture on
  1361424; 10k round-robin capture on 180824), no cumulative plateaus.
  Auditor call instrumentation (unittest.mock wrappers on measure.Store /
  write_megatron_indexed) is preserved via in-process execution when hooks are
  wrapped; report runs use fresh children. Added test for hook preservation.
- Non-blocking validator note fixed: `tools/check_measure_report.py` now
  validates committed `measure_report_corrected.json` first and also validates
  `.work/measure/report_corrected.json` when present, requiring matching
  content. Updated report copied to committed file; original
  `measure_report.json` unchanged.
- Commands/results: full corrected grid -> paired_capture_content_match true,
  capture_off_evidence_absent true, lines_changed_for_capture 6;
  check_measure_report.py -> all_passed true validating both reports; pytest
  70 passed; audit test_flash_regressions.py 4 passed; audit check_grid.py ->
  capture False stores0/docs [2500x4]/links0/traces0; capture True stores1/
  docs [2500x4]/links20040/traces16. `core-only-snapshot-1` untouched.

### Astra audit Commit E (Check 10 reproducibility/documentation)
- Added committed recorded-evidence fallback under `fixture/check10/`
  (`dolma_evidence.json`, `originblame_evidence.json`,
  `reference_evidence.json`, README) from the real authorized Dolma 1.2.1 /
  OriginBlame 0.2.2 / run E results. `tools/check_check10.py` prefers local
  `.work` evidence/store when present and otherwise uses the fallback, so it
  runs from a fresh checkout without rerunning external tools; fresh-checkout
  simulation (repo copy without .work/.git/.deps/.venv) produced a report
  equal to committed `check10_report.json` (54 core records + 12 Phase B
  extension rows, check10_complete true/open false, no pass bar/superiority
  claim).
- Clarified file_level_manifest partial sub-answers vs combined outcomes:
  check5 R1/R2 file-level manifest sub-answers right while combined Check 5
  outcome is cannot_answer (missing record-level edges/mutable fault records);
  check7 unmutated contains-source sub-answers R1/R1_swapped/R2 right while
  combined Check 7 outcome is cannot_answer (missing record-level edges/
  occurrence locators/actions/instance identity). Added explicit
  partial_sub_answers_are_right/combined_outcome/clarification fields and
  top-level interpretation_notes; recorded in check10_report.json.
- Documented Megatron `helpers_cpp` native residual limitation in report
  tool_run_notes, fixture/check10 README and logs: core_v0.20.0 tokenizer/
  datasets/sampler ran natively; C++ helpers_cpp did not compile because
  `/usr/include/python3.14/Python.h` absent, so sample-index/blending helpers
  used pure-Python `tools/megatron_shim/helpers_shim.py`; native extension not
  built/exercised.
- Fixed Commit D minor validator note: check_measure_report.py compares
  committed and .work reports via canonical JSON SHA-256 instead of dict repr.
- Added tests/test_commit_e_check10_report.py. Commands/results:
  `PYTHONPATH=src python3 tools/check_check10.py` -> 54 records/12 extension
  rows/complete true/open false; fresh-checkout temp copy run -> same report;
  `tools/check_measure_report.py` -> all_passed true; pytest -> 71 passed;
  audit test_flash_regressions 4 passed (recorded below after run).
  `core-only-snapshot-1` untouched.

### Follow-up small Commit B notes (after Commit E approval)
- Member locator scope: `requests.make_withdraw_request` `member_locators` now
  intersects artifact occurrences with the member-declared `locators` subset
  and `locator_prefix` (never unions all artifact occurrences); file/folder
  selectors narrow to exact matching allowed locators and no longer broaden a
  member's declared prefix; list selectors select only allowed declared
  locators (deduplicated).
- Empty `list:` selector: `list:`, `list:[]`, whitespace-only and invalid /
  non-string list entries are refused with `UnsupportedSelectorError` code
  `unsupported_selector` before any answer rather than silently producing
  does-not-contain. CLI help/README document non-empty list selectors.
- `half` coverage mark strictness: checkpoints validation now requires
  `cut_position == sample_token_end // 2` for `coverage_mark == "half"`
  (inconsistent half coverage becomes condition e untraced/may contain);
  join uses strict floor-half (`cut > 0 and cut == total // 2`) when emitting
  "half", otherwise partial:cut/total.
- Added focused tests tests/test_followup_commit_b_notes.py (member subset,
  member prefix, empty declared subset, empty list selectors, strict half
  mismatch vs matching floor half). Commands/results: pytest -> 77 passed;
  audit test_flash_regressions -> 4 passed; check_coverage_gate.py,
  check_requests.py, check_run_e.py -> all_passed true. `core-only-snapshot-1`
  untouched.

### Final review/status after CandC approval of 39f5eb1
- CandC approved all audit commits and queued fixes: A (51beeaf + aa07030),
  B (af794c0), C (b7c6698), D (71910cb + 57dbfe1), E (e983ef7), and the
  Commit B follow-up (39f5eb1). No further audit work pending.
- Optional future hardening noted by CandC, not implemented: refusing empty
  `file:`/`folder:` selector values as unsupported_selector (currently could
  produce TypeError in startswith). Recorded for a future change.
- All audit commits are local; origin/master remains at 58ba078 (push left to
  owner/C&C coordination).
