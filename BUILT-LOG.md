# Waterwhite build log

Per commit: milestone, plan sections served, proposal ids served, checks run.

- `f4d4b56` M0 inputs/logs/fixture: fixture spec (`fixture/fixture_spec.md`),
  hand-written table (`fixture/hand_table.json`), independent plant-list script
  (`fixture/plant_list.py`), seed-search entry point and fixture sources committed
  before the Waterwhite tool code exists. Plan sections 5.1, W5, 5.3, 1.4,
  Decision 30, Section 7. Proposal ids: SONNET55-1 provenance for coverage
  proof rules, DEEPSEEKV41FLASH-2 for tokenization map shape, SONNET55-2 for run
  E fixture. Checks: none (build-start artifacts). Owner instruction OWNER-001
  recorded: external testing deferred.
- `df29ceb` M5 reading rules fixed before baseline runs: added
  `fixture/check10_reading_rules.json` (six subjects, tie/reading rules,
  right/wrong/cannot answer, failed run not an answer), linked from hand table;
  corrected plant-list expected release action counts to match the hand table
  (counts/answers derived from fixture structure and plant list, no tool output).
  Plan sections 5.1, 5.5, Check 10, W5, W7, 1.2. Proposal ids: SONNET55-3 /
  DEEPSEEKV41FLASH-3 provenance for rebuild/verification references. Checks:
  none yet (external baselines deferred by OWNER-001).
- Current working commit (M0-M6 code + docs): implemented core package
  `src/waterwhite/` (store, answers, coverage, requests, tokenization,
  recovery, wraps, join, checkpoints, rebuild, listing, verification, replica,
  baseline, measure, cli), tests 27 passing, MIT LICENSE, README, DECISIONS
  updated with owner switches/review notes/B-001..B-008. Plan sections served:
  1.4, 2.1-2.4, 3.1-3.5, 4.1-4.6, 5.1-5.7, 6 (L1-L12, F1-F10, RK1-RK4),
  7, 8 (Decisions 1-30), 9, 11, 12, 13. Proposal ids served: SONNET55-1
  (typed proof/coverage), SONNET55-2 (exposure join/oracle/step traces),
  SONNET55-3 (rebuild actions/restarts/verification), DEEPSEEKV41FLASH-1
  (SQLite store/loud checks), DEEPSEEKV41FLASH-2 (tokenization companion
  maps/recovery), DEEPSEEKV41FLASH-3 (per-artifact rebuild/verification).
  Commands/results:
  - `PYTHONPATH=src:tests python3 -m pytest tests -q` -> 27 passed (own test
    suite; external Megatron/Dolma/OriginBlame runs still pending by OWNER-001).
  - citation audit script over `src/waterwhite/*.py`, README, DECISIONS,
    PROGRESS, fixture spec -> every cited section 1.1-13, Decision 1-30,
    Check 1-10, L1-L12, F1-F10, RK1-RK4 exists in deliverable.md.
  - `python3 -m py_compile src/waterwhite/*.py fixture/plant_list.py` -> ok.
  - No Megatron/Dolma/OriginBlame external test executed yet (OWNER-001).

- Testing-phase setup commit: added `fixture/tokenizer/vocab.json` and
  `fixture/tokenizer/README.md` (chosen team tokenizer, self-authored),
  `tools/run_megatron_preprocess.py`, `tools/megatron_shim/sitecustomize.py`
  (Python 3.14 compatibility shim only; no Megatron source modified), and
  recorded the first Megatron `preprocess_data.py` run (exit 0, CPU-only) in
  PROGRESS.md/fixture_spec.md. Plan sections: F1, F5, F6, 5.2, 5.3, W3.
  Proposal ids: DEEPSEEKV41FLASH-2 (tokenizer companion map team tokenizer).
  Commands/results: `CUDA_VISIBLE_DEVICES="" PYTHONPATH=tools/megatron_shim
  .venv/bin/python tools/run_megatron_preprocess.py --input
  fixture/sources/A.jsonl ... --tokenizer-type TikTokenizer ...` -> exit 0,
  produced `.bin` (308 B) and `.idx` (82 B); `setup.py build_ext --inplace` ->
  failed: missing Python.h (logged, not hidden).

- Review-fix commit (C&C findings on f4d4b56): hand_table.json Check 5 exact
  fault targets/outcomes; plant_list.py derives expected counts and pair
  placement from plant_list.json/chunk ids and generates exact set sizes
  (10k=10000, 100k=100000 verified); fixture_spec.md records EOD convention
  `eod_inside_document_span` from Megatron preprocess and flags seed_search.py
  as placeholder. Plan sections: 5.1, 5.5 Check 5/Check 3, W5, F1, 1.4.
  Proposal ids: SONNET55-1 (Check 5 fault table), SONNET55-2 (run E), SONNET55-3
  / DEEPSEEKV41FLASH-3 (Check 9 expected counts). Commands/results:
  `python3 fixture/plant_list.py generate --n 10000/100000` -> exact totals
  10000/100000, pairs 20/200; `counts` -> source_A_records_retired 2511,
  derived_records_retired 3, release_action_counts {re-source:1, promote:1,
  retire:3, keep:4}; own pytest 27 passed.

- Testing-phase oracle/shim/join-fix commit: added
  tools/megatron_shim/helpers_shim.py and tools/megatron_oracle.py; fixed
  join.py token_start/token_end to global shard coordinates for ordinal > 0
  (caught by oracle diff), added regression test; added fixture_spec position
  (h) and Megatron EOD/F1 verification. Plan sections: 3.5, 2.2(e), F1, F3,
  F5, F6, Check 1/2/3/5, Decision 19. Proposal ids: SONNET55-2 (join/oracle),
  DEEPSEEKV41FLASH-2 (tokenization spans). Commands/results: Megatron
  preprocess on fixture A/B/C/Z exit 0; F1 tokens match TikTokenizer+EOD, one
  doc per line in order, EOD token 2 inside span; dataset/sampler import/run
  with helpers shim CPU-only; replay arrays byte-identical to Megatron cache on
  two-shard fixture; oracle vs join spans equal after fix; pytest 28 passed.

- Review-fix commit (C&C blocking defects on 38cdcd2): fixed store.write_map
  artifact-count/ordinal completeness and loud check (Check 4; Decision 2/3.4),
  rebuild mixed candidate shard -> unresolved with failing_link (4.1),
  Answer proof gate and private proof sealing (2.2/B-004), coverage proof
  metadata merge across clean generation edges (L8/2.2/Check5 withdraw C).
  Plan sections: 2.2, 3.4, 4.1, 5.5 Checks 4/5/8, B-004. Proposal ids:
  DEEPSEEKV41FLASH-1 (map count), SONNET55-3 / DEEPSEEKV41FLASH-3
  (rebuild actions), SONNET55-1 (proof type/metadata). Commands/results:
  PYTHONPATH=src:tests python3 -m pytest tests -q -> 31 passed.

- Testing-phase seed-search implementation commit: fixture/seed_search.py now
  performs the oracle search for positions (a)-(h) and settles seeds/cut;
  tools/megatron_oracle.py logs shard_documents. Plan sections: 5.1, 5.3,
  Check 1/3/5/8, F1/F5/F6. Proposal ids: SONNET55-2 (run E/seed search),
  DEEPSEEKV41FLASH-2 (tokenization map spans). Commands/results:
  `PYTHONPATH=tools/megatron_shim CUDA_VISIBLE_DEVICES="" .venv/bin/python
  fixture/seed_search.py --start-seed 1 --end-seed 300` -> runE_seed 27,
  D_seed 1, Y_seed 138, step8_cut_position 16; oracle logs exit 0; cache roles
  written for runE_seg1/runE_seg2/runD/runY.

- Review-fix follow-up commit: repaired file-level clean branch in
  coverage.eval_edge (UnboundLocalError on clean file-level edges; L1/Check6,
  Check10 legacy import cases) and added regression test. Plan sections 2.2,
  3.2, L1, Check 6. Proposal ids SONNET55-1 (proof walk). Commands/results:
  PYTHONPATH=src:tests python3 -m pytest tests -q -> 32 passed.

- External-check fix commit: rebuild.build_report skips occurrences recorded
  as drops (sanitizer skip/filter/dedup loser) so a dropped line is not listed
  as an unresolved surviving record (4.1; Check 5/7/9 fixture run). Plan
  sections 3.1, 4.1, 5.5 Check 7/9. Proposal ids SONNET55-3 /
  DEEPSEEKV41FLASH-3 (rebuild actions). Commands/results:
  `PYTHONPATH=src python3 tools/check_run_e.py` found unresolved raw chunk
  shard3_raw.jsonl:2; after fix report unresolved 0; own pytest 32 passed.

- Testing-phase run E fixture/check commit: implemented
  tools/build_run_e_store.py and tools/check_run_e.py; joined run E traces
  from Megatron core_v0.20.0 caches; set join half mark to cut == total//2 (33
  token step-8 sample cut 16); filled fixture_spec.md ORACLE values
  (RUN_E_SEED=27, D_SEED=1, Y_SEED=138, STEP8_CUT_POSITION=16, EOD convention
  and (a)-(h) oracle log lines). Plan sections 5.1, 5.3, 5.5 Checks 1/2/7/8,
  F1/F5/F6/F9, 2.4. Proposal ids SONNET55-2 (join/seed search), SONNET55-1
  (proofs/checkpoint basis), DEEPSEEKV41FLASH-2 (tokenization maps).
  Commands/results: tools/build_run_e_store.py -> maps verified passed
  recovered 3 rows each, replay digests match all 38 roles; tools/check_run_e.py
  -> all_passed true (Check 1 source-partitioned 21 steps/114 rows equal
  oracle; Check 2 i/ii/iii; Check 8; Check 7 basic); own pytest 32 passed.

- External Check 5 fix commit: checkpoints._history_answer now reports a
  consumed-record failure (2.2(b)/(f)/(g)) before the fixture's untraced step
  when no contains chain is recorded, so ck9/D name the faulted link as
  hand_table requires. Plan sections 2.2, 2.4, 5.5 Check 5/8. Proposal ids
  SONNET55-1 / SONNET55-2 (checkpoint proofs). Commands/results:
  PYTHONPATH=src python3 tools/check_coverage_gate.py before fix failed
  ck9 expected file-level got uncovered range step 8; after fix all Check 5
  rows pass; own pytest 33 passed.

- Testing-phase round-robin/Check4/Check5 commit: added
  tools/check_run_e_round_robin.py, tools/check_store_integrity.py,
  tools/check_coverage_gate.py and recorded external results in PROGRESS.md.
  Plan sections 5.5 Checks 1/4/5, 3.4, 5.2. Proposal ids SONNET55-2
  (round-robin join), DEEPSEEKV41FLASH-1 (store integrity/loud checks),
  SONNET55-1 (coverage gate faults). Commands/results:
  tools/check_run_e_round_robin.py -> 12 steps/65 rows equal oracle, all
  traced; tools/check_store_integrity.py -> all_passed true (kill after 100
  rows absent; 5 loud checks exit3 empty stdout); tools/check_coverage_gate.py
  -> all_passed true.


- Check 3 external testing commit: added tools/check_tokenization_links.py
  (100k round-robin 20 chunks, sanitizer skips, Megatron preprocess external
  subprocesses, wrapper/recovered position/token-matching maps, pair/split,
  swap, verification-failure unknown checks). Plan sections 5.1, 5.2, 5.5
  Check 3, 3.3, F1; proposal ids DEEPSEEKV41FLASH-2 (tokenization maps),
  SONNET55-2 (replica run). Commands/results: plant_list generate 100k (total
  100000, 200 pairs); check_tokenization_links.py -> all_passed true, 100000
  docs, 60 maps, 7 same-shard/193 split pairs, 4 sanitizer drops, 7 swaps
  checked, verification-failure unknown, elapsed 120.4s. Also recorded
  OWNER-002 authorization and three-label status reconciliation in DECISIONS.md
  / PROGRESS.md.


- External Check 6 fix commit: coverage candidate failing links now name the
  candidate keys/candidates and their sources/members (3.2, L3, Check 6), and
  shard-map candidate failures include candidate_keys/candidates. Plan sections
  3.2, L3, 5.5 Check 6, 2.2. Proposal ids SONNET55-1 (coverage proof candidates).
  Commands/results: check_missing_evidence.py failed sources B missing before
  fix; after fix all_passed true; own pytest 33 passed.

- Check 6 external testing commit: added tools/check_missing_evidence.py and
  recorded run-without-capture recovery, L3 candidate sources, unrecorded
  translation and legacy import T results. Plan sections 5.4, 5.5 Check 6,
  L1/L3/L5/L8, 3.3, F1. Proposal ids DEEPSEEKV41FLASH-2 (tokenization
  recovery), DEEPSEEKV41FLASH-3 (legacy/copy recovery). Commands/results:
  check_missing_evidence.py -> all_passed true; own pytest 33 passed.


- Check 7/9 external testing + report fixes commit: added
  tools/check_requests.py and tools/check_repair.py; rebuild update so report
  includes source revisions and promotion rows once, shard action accounts for
  promoted/re-sourced ancestors (kept-shard definition); run E builder stores
  mixture_digest_at_training. Plan sections 4.1-4.4, 5.5 Checks 7/9, 2.3, 1.4,
  Decision 29/30, plant-list expected counts. Proposal ids SONNET55-3 /
  DEEPSEEKV41FLASH-3 (rebuild/repair), SONNET55-2 (restart/stale cache).
  Commands/results: check_requests.py -> all_passed true; check_repair.py ->
  all_passed true (10k both layouts counts/kept shards/byte digests/multisets/
  wrong report; runE ck6 restart, exact-rerun step 7 oracle match, stale
  cache detected/rebuilt matches corrected oracle); own pytest 33 passed.

- Measurement/Check10-prep commit: measure layout/workers/cleanup/normalise
  fast path; BaselineCombinationSubject checkpoint combination implementation;
  explicit Check10 reading-rule rows for the two project reference points
  before baseline runs. Plan sections 5.5 Check 10, 5.6, W7, 1.2, L1/L3.
  Proposal ids DEEPSEEKV41FLASH-1 (measurement harness), SONNET55-1/2/3
  (reference-point records). Commands/results: pytest 33 passed; measure cell
  probe n=100000 L=2000 partitioned ~19.7s, n=10000 L=8000 d=2 s=10 ~7.4s;
  full grid running in background.

- Check10 prep/test commit: explicit reference-point tests, measure
  round-robin test, combination checkpoint test; tools/check_check10.py
  records 18 reference-point outcomes and keeps Check 10 open pending the two
  existing tools. Plan sections 5.5 Check 10, 5.6, W5/W7; proposal ids
  SONNET55-1/2/3 and DEEPSEEKV41FLASH-1. Commands/results:
  check_missing_evidence.py rerun all_passed true; check_check10.py -> 18
  reference records, check10_open true; own pytest 36 passed.

- Store index/performance fix commit: schema v3 adds lookup indexes on
  edges(child_key), edges(harness_log_id), edge_parents(edge_id,parent_key),
  occurrences(artifact_id), shard_map_rows(map_id), drops(artifact_id),
  step_trace_rows(trace_id) to remove O(n^2) closure/report scans found by 5.6
  measurement (Decision 2, 3.4, 5.6, RK3). Proposal id DEEPSEEKV41FLASH-1.
  Commands/results: cProfile/faulthandler showed build_report stuck at
  get_edges_for_child; 100k probe report >60s before, 7.6s after; pytest 37
  passed.


- 5.6 measurement report commit: measure.run_cell carries
  workload_beside_every_figure; added tools/check_measure_report.py and
  committed measure_report.json (80 cells x 3 paired runs, 4 round-robin
  cells, workload beside every figure). Plan sections 5.6, W7, RK3; proposal
  ids DEEPSEEKV41FLASH-1, SONNET55-2/3. Commands/results:
  waterwhite.measure --paired-runs 3 -> 80 cells; check_measure_report.py ->
  all_passed true; C5 citation audit 36 files 0 dangling; pytest 37 passed.


- Check 10 external tool install/run commit: pinned Dolma 1.2.1
  (project-local Python 3.12 uv venv) and OriginBlame 0.2.2 (project-local
  Python 3.14 venv), recorded OWNER-003 and freezes in
  fixture/check10_tool_versions.txt; ran Dolma tokens/mixer on replica chunks
  (100k and runE), OriginBlame native API on copied runE chunk output; recorded
  all 54 Check 10 records in check10_report.json (check10_complete true).
  Plan sections 5.5 Check 10, 13 Existing tools, 1.2/W7, Section 7 owner
  approval. Proposal ids DEEPSEEKV41FLASH-2 / SONNET55-2 (baselines/trace),
  SONNET55-1/3 (reference points). Commands/results: dolma tokens 20 chunks
  exit 0 (100000 rows, order/loc preserved, spans differ 100000/100000);
  Dolma mixer 100k exit 0 (20 files, 100000 provenance matches); OriginBlame
  track 9 docs + native clean/blame/show exit 0; check_check10.py -> 54
  records, complete true/open false; pytest 37 passed.

- Core-only snapshot log/tag commit: corrected pytest count to 37 after
  schema-index test; C5 citation audit re-run 36 files 0 dangling; recorded
  core-only snapshot before generating-model extension Phase B (Checks 1-10
  pass/recorded, 5.6 grid reported, all six extensions off; OWNER-002/003).

- Phase B expected-answers commit (OWNER-002): added
  fixture/check_generating_model_expected.json, fixture_spec R3/extension
  section, tests/test_generating_model_extension_expected.py authored from
  plan/fixture before on-state implementation (W5); corrected C5 audit file
  count to 36. Plan sections 1.4, 2.2(h), 3.3, 3.5, 4.1/4.2, 5.1, 5.5, L11,
  Decision 28/30. Proposal ids SONNET55-1 (proof/h), SONNET55-3
  (rebuild/unresolved), DEEPSEEKV41FLASH-3 (actions). Commands/results:
  extension expected pytest -> off-state/contains tests pass, three xfail
  pending implementation; full pytest xfailed 3, others pass.

- Phase B generating-model extension implementation commit: condition 2.2(h)
  in coverage (model from stored harness log; none or clean registered
  checkpoint allowed; unregistered/missing/contains/may checkpoint gives
  may contain naming model/checkpoint/job+missing entry; recorded contains wins
  Decision 20), checkpoint proof condition h/notes, rebuild Planner bound g + h
  unresolved actions/report, all 6 expected acceptance tests green (xfail
  markers removed); check_check10 evidence-required + extension rows;
  check_measure_report committed-report fallback; C5 36-file text corrected.
  Plan sections 1.4, 2.2(h), 3.3, 3.5, 4.1/4.2, 5.1, 5.5 Check5 model-entry &
  Check7 R3 extension rows, L11, Decision 28/30; proposal ids SONNET55-1
  (proof/h), SONNET55-3 (report/unresolved), DEEPSEEKV41FLASH-3 (actions).
  Commands/results: pytest 43 passed; check_coverage_gate.py / check_requests.py
  core off all_passed true; check_check10.py -> 54 core records + 12 extension
  rows, check10_complete true/open false; check_measure_report.py all_passed
  true (80 cells).


- Docs close-out follow-up commit: README updated to current scope (core +
  OWNER-002 generating-model extension off by default; other five out/off),
  external testing results and Check10/5.6 artifacts; DECISIONS owner scope
  bullet updated; PROGRESS M5/M6 review-complete status updated for approved
  core commits through 92a0109 (8df7dcc pending CandC review). Plan sections
  1.4, 5.5, Section 7, Decision 30, OWNER-002/003. Proposal ids
  SONNET55-1/2/3, DEEPSEEKV41FLASH-1/2/3. Commands/results: pytest 43 passed;
  core external check scripts updated earlier.


- Phase B follow-up docs/test commit (CandC minor notes): updated stale
  PROGRESS top block to 43 pytest and Phase B/next-step status; documented
  generating_model_rule as API-only switch (no CLI flag yet) in README and
  DECISIONS; strengthened L11 cost-spread acceptance test with explicit
  downstream shard, mixture and checkpoint holding an unresolved generated
  record (all answer may contain naming unregistered-hosted-model). Plan
  sections 2.2(h), L11, 4.1/4.2, 5.5 Check10 extension rows, OWNER-002.
  Proposal ids SONNET55-1 (proof/h), SONNET55-3 (report/successor). Commands/
  results: pytest 43 passed; core-only snapshot tag unchanged.


- Final Phase B review confirmation commit: PROGRESS M5/M6 review-complete
  updated for CandC approval of 92a0109, 8df7dcc, 4e9dc20, a218acf; Phase B
  generating-model rule extension recorded implementation-complete,
  review-complete and acceptance-verified (off by default; other five
  extensions out/off); core-only snapshot tag untouched on f00b9a8. Plan
  sections 1.4, 2.2(h), 5.5, OWNER-002. Proposal ids SONNET55-1/3,
  DEEPSEEKV41FLASH-3. Commands/results: 43 pytest passed (last code state);
  no code changes.

- Astra audit Commit A: checkpoints checkpoint_history gaps (missing parent/
  cycle/missing ancestor segment), contains-wins-with-gap vs may-contain gap,
  restart_points incomplete-history guard, trace detail row validation and
  partial covered-prefix contains evidence; added
  tests/test_lineage_trace_regressions.py. Plan sections 2.2(e), 2.4, 3.4,
  3.5, 4.3, 5.5 Checks 1/4/5/8, Decision 20, F9/L9. Proposal ids SONNET55-1/2/3,
  DEEPSEEKV41FLASH-3. Commands/results: audit test_flash_regressions.py 4
  passed; own pytest 50 passed; check_run_e/check_coverage_gate/
  check_requests all_passed true. core-only-snapshot-1 untouched.

- Astra audit Commit A fix: enforce covered-prefix cut for partial traces
  (store row_order insertion order; consistency of coverage_mark and
  uncovered_range; clip covered tokens/rows; exclude tail rows; conservative
  downgrade on unordered/incomplete/inconsistent rows); 4 new partial-prefix
  regression tests. Plan sections 3.4, 3.5, 2.2(e), Check1/5/8, F9/L9.
  Proposal ids SONNET55-2 (join/traces), SONNET55-1 (checkpoint proof).
  Commands/results: pytest 54 passed; audit test_flash_regressions.py 4
  passed; check_run_e/check_coverage_gate/check_requests all_passed true;
  core-only-snapshot-1 untouched.

- Astra audit Commit B: generation handoff input_scope completeness + log
  used/reads consistency in coverage condition g and rebuild Planner; empty
  active parent set weak condition a/unresolved for non-file-level edges
  (file-level metadata preserved); selector validation against registered
  records with RecordNotInSourceError; tests/test_commit_b_provenance.py.
  Plan sections 2.2(a)/(g), 2.3, 3.3, 4.1, L7/L8, F10, Check5/7; proposal ids
  SONNET55-1 (proof), SONNET55-3 (report), DEEPSEEKV41FLASH-3 (actions).
  Commands/results: audit probe.py gen_omit_A/empty_parents may contain and
  bad_locator RecordNotInSourceError; pytest 63 passed; check_run_e/
  check_coverage_gate/check_requests all_passed true. core-only-snapshot-1
  untouched.

- Astra audit Commit C: declared numpy>=1.24 dependency in pyproject.toml;
  added tools/check_wheel.py clean-wheel test and
  tests/test_commit_c_packaging.py. Plan sections 3.5/5.2 packaging builder
  discretion, W2/RK3; proposal ids DEEPSEEKV41FLASH-2 (join/tokenization).
  Commands/results: tools/check_wheel.py -> all_passed true (wheel
  waterwhite-0.1.0-py3-none-any.whl, metadata Requires-Dist numpy, fresh venv
  numpy 2.5.5, real indexed join exercise ok); pytest 65 passed;
  core-only-snapshot-1 untouched.

- Astra audit Commit D: corrected Section 5.6 measurement method and report.
  Plan sections 5.6, W7, 3.1/3.3/5.2 inputs/workloads; proposal ids
  SONNET55-1 (proof), SONNET55-3 (report), DEEPSEEKV41FLASH-3 (actions).
  Real source/derivation counts across sources, paired content hashes, real
  partitioned/20-round-robin shard workloads, capture-off no Store/evidence,
  capture-on real Store/maps/traces/query/proof, separate actual repair read
  vs rewritten bytes, per-figure workload. Original measure_report.json kept
  as experimental evidence; measure_report_corrected.json committed (80
  cells x3 paired runs). Commands/results: measure grid -> paired match true /
  capture-off evidence absent true; tools/check_measure_report.py ->
  all_passed true; audit check_grid capture off stores0/links0/traces0,
  capture on stores1/20040 links/16 traces, shard counts
  [2500,2500,2500,2500]; pytest 68 passed; audit test_flash_regressions 4
  passed; check_run_e/check_missing_evidence/check_store_integrity/
  check_coverage_gate/check_requests all_passed true; core-only-snapshot-1
  untouched.

- Astra audit Commit D fix (CandC review of 71910cb): lines_changed_for_capture
  now counts all diff +/- lines = 6 (test+validator asserted); per-run peak
  RSS isolated in fresh child process using VmHWM, regenerated full 80-cell x3
  report with 80 distinct genuine peak values (no cumulative plateaus);
  auditor hooks preserved in-process when wrapped; check_measure_report
  validates committed and .work reports and requires match. Commands/results:
  measure grid -> paired match true/off evidence absent true/lines 6;
  check_measure_report.py all_passed true (both reports); pytest 70 passed;
  audit test_flash_regressions 4 passed; audit check_grid capture False
  stores0 [2500x4] links0 traces0, True stores1 [2500x4] links20040 traces16.
  Original measure_report.json unchanged; core-only-snapshot-1 untouched.

- Astra audit Commit E: Check 10 fresh-checkout fallback and documentation.
  Committed recorded evidence under fixture/check10/; check_check10.py
  prefers .work evidence/store else committed fallback; fresh temp copy
  without .work produced identical check10_report.json (54+12 rows, complete
  true/open false, no pass bar); clarified file_level_manifest partial
  sub-answers right vs combined check5/check7 cannot_answer in evidence and
  interpretation_notes; documented Megatron helpers_cpp pure-Python shim
  residual limitation; check_measure_report canonical JSON hash comparison.
  Added tests/test_commit_e_check10_report.py; pytest 71 passed; audit
  test_flash_regressions 4 passed; check_measure_report all_passed true;
  core-only-snapshot-1 untouched.

- Follow-up Commit B notes: member_locators respects declared locator
  subset/prefix and file/folder narrowing no longer broadens prefix; empty
  list selector refused as unsupported_selector instead of silent
  does-not-contain; checkpoints enforces strict half cut == floor(total/2)
  and join emits half only for strict positive floor-half. Added focused
  tests/test_followup_commit_b_notes.py; pytest 77 passed; audit
  test_flash_regressions 4 passed; check_coverage_gate/check_requests/
  check_run_e all_passed true; core-only-snapshot-1 untouched.

- Review status: CandC approved A (51beeaf+aa07030), B (af794c0), C
  (b7c6698), D (71910cb+57dbfe1), E (e983ef7) and Commit B follow-up
  (39f5eb1); no further work pending. Optional future hardening recorded:
  refuse empty file:/folder: selector values as unsupported_selector.
  origin/master remains 58ba078; local audit commits not pushed (owner/C&C
  coordination).
