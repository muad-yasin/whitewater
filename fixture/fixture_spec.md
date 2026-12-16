# Waterwhite fixture spec

Written before the Waterwhite tool exists, per W5 and Section 5.1. All texts are
self-authored; no real benchmark items and no restricted corpus text are used
(W3). Oracle-derived items (seed log lines and the end-of-document convention)
are recorded from the replica and the oracle only, never from the tool's own
output. They were settled in the testing phase after OWNER-001 lifted the
deferral; the chosen values and oracle log lines are recorded below.

## Source files and record ids

Sources are plain JSONL files under `fixture/sources/`, one JSON object per line
with keys `id` and `text`.

- `fixture/sources/A.jsonl` (source `A`, revision member `A@v1`), sha256
  `442e7a1aa3a27d8e9682e74fe31d8a59496fe51ab153e03c9320935a00c8755a`:
  - line 1, id `a-x`: `The river lowered its voice between the stones while the heron waited at the bend.`
  - line 2, id `a-s`: `Moss kept the north bank cool and the morning fog held the ferry bell.`
- `fixture/sources/B.jsonl` (source `B`, member `B@v1`), sha256
  `59e3695cfd372b7463e3c5a2354748e94878e9417f2b89db6ef69c534c9f3874`:
  - line 1, id `b-x`: the same whole English passage as `a-x`.
- `fixture/sources/C.jsonl` (source `C`, member `C@v1`), sha256
  `cbd2f94268a7d9c0508cf5fd02b3eb604f7d51e919c79eceb021a4c65dfaa37c`:
  - line 1, id `c-s`: `The mill wheel turned slowly and the baker counted loaves on the sill.`
- `fixture/sources/Z.jsonl` (source `Z`, member `Z@v1`), sha256
  `1938c8b342e2d51c0e9a418d5e7cee6034603dcf60cbc68dde930b8a6990c026`:
  - line 1, id `z-u`: `A brass lantern hung in the shed beside the coiled rope and the dry boots.`
  - line 2, id `z-v`: `The kettle sang on the stove before the first frost arrived.`

No check request names source Z.

## Derivation records

All generation jobs are fixed outputs run under the wrapper's closed-input
harness (3.3, 5.1). Each harness log records: job id, input scope (the records
handed to the job), records read, output-used records, and `model` = `"none"`
(the job calls no model). The log carries no record outside its input scope, so
the upper bound of every generation edge here is established.

- Paraphrase job `job-P`: input scope `a-x`; reads `a-x`; output states it used
  `a-x`; output id `p`, text
  `Between the stones the river softened its sound, and the heron stood waiting by the bend.`
  Parent mode `all`, transform `paraphrase` version `1`, label `observed`.
- Translation job `job-T`: input scope `p` (the P record produced by `job-P`);
  reads `p`; output states it used `p`; output id `t`, text
  `Zwischen den Steinen senkte der Fluss seine Stimme, und der Reiher wartete an der Biegung.`
  Parent mode `all`, transform `translate` version `1`, label `observed`.
- Summary job `job-S`: input scope `a-s` and `c-s`; reads both; output states it
  used both; output id `s`, text
  `Moss cooled the north bank, fog held the ferry bell, and the mill wheel turned while loaves cooled on the sill.`
  Parent mode `all`, transform `summary` version `1`, label `observed`.

P is made from A's copy of X before dedup; generation reads the source revision,
not the deduplicated release.

## Selection (exact dedup)

`a-x` and `b-x` have equal text after the pipeline normalisation. The observed
selection step groups the two occurrences, keeps A's copy (`a-x`) as the chosen
parent in the fixture's main variant, and records `b-x` as a dedup loser drop
(reason `dedup_loser`, winner `a-x`). The dedup edge has parent mode `any`,
label `observed`, parents `a-x` (chosen) and `b-x` (equivalent alternative).

Swapped-winner variant: the same step instead keeps B's copy (`b-x`) as chosen
parent and drops `a-x`; every text byte is unchanged. This yields a second
release `R1_swapped` that is byte-identical to `R1` but has a different artifact
instance id and different occurrence keys for X (Decision 29).

## Releases

- `R1` holds, in this order: selected X (from A's copy), P, T, S, U (`z-u`).
  Its JSONL record ids are `x`, `p`, `t`, `s`, `u`. R1's history attributes X
  to A's copy. The merge/copy step is observed.
- `R1_swapped` holds the same five records in the same order and bytes; its
  dedup edge chooses B's copy. P, T and S still derive from A.
- `R2` holds, in this order: X from B's copy (`b-x`, id `x`), U (`z-u`, id `u`),
  V (`z-v`, id `v`). It is built from B and unrelated records only; copy edges
  from source revisions B and Z are observed.

## Run E (checkpoint fixture, used from M2; the replica and oracle fill it)

- Three shards, sequence length 32 tokens, global batch 4 samples, 12 steps,
  seeded; seed `RUN_E_SEED` is recorded below from the seed search against the
  oracle's log. Data-order cache files written to a kept cache path.
- Segment 1: steps 1 to 6 on a mixture of shards 1 and 2 (shards hold unrelated
  and B records only); the skipped sanitizer line is in shard 3's chunk input. Segment 2: steps 7 to 12 on shards 1, 2 and 3; shard 3
  holds T and unrelated records, so T is the only affected record in run E.
- Checkpoints after step 6 and after step 9.
- Positions fixed by seed search against the oracle log, never argued from
  shard sizes: (a) T is read as the second document of a packed sample at step
  7, with no earlier exposure; (b) one shard is drawn more than once (more than
  one epoch); (c) the same ordinal appears in two shards; (d) one document is
  split across two packed samples; (e) step 8's last packed sample is read only
  in its first half: the operator-supplied step-8 record lowers step 8's last
  sample coverage mark from whole to half, so the join reports an uncovered
  range starting at the cut position `STEP8_CUT_POSITION`; the sample is still
  counted in step 8's consumed-sample count; (f) none of branch Y's six steps
  reads T; (g) the run has a skipped sanitizer line; (h) segment 1 reads at
  least one shard 1 record, and branch Y's history reads at least one shard 1
  record and at least one non-T shard 3 record. The seed search must prove
  positions (a) to (h) from the oracle log before the seeds are recorded.
- Descendant D: three steps from the step-9 checkpoint on shards 1 and 2 only,
  seeded, cache files kept.
- Branch Y: six steps from the step-6 checkpoint on shards 1, 2 and 3, seeded,
  cache files kept; its mixture holds T, its steps never read it.
- Megatron version pinned for the fixture: `core_v0.20.0` (F6), recorded in the
  run segment of every run the join reads.

### ORACLE values (settled in the testing phase against Megatron core_v0.20.0)

- `RUN_E_SEED`: 27
- `D_SEED`: 1
- `Y_SEED`: 138
- `STEP8_CUT_POSITION`: 16 (floor half of the 33-token last packed sample of
  step 8; tokens 0-15 covered, tokens 16-32 reported as the uncovered range)
- Run E mixture settings used by the oracle and stored in the run segments:
  segment 1 shards 1,2 weights `[0.5, 0.5]`, blend size 24, per-shard
  `num_samples` 24; segment 2 shards 1,2,3 weights `[0.4, 0.3, 0.3]`, blend size
  24, per-shard `num_samples` 24; sequence length 32, add-extra-token 1,
  batch 4, sample_offset 0. D: shards 1,2 weights `[0.5, 0.5]`, blend size 12,
  per-shard `num_samples` 12. Y: shards 1,2,3 weights `[0.4, 0.3, 0.3]`,
  blend size 24, per-shard `num_samples` 24.
- Tokenized shard document lengths from Megatron `preprocess_data.py`
  (one document per input line, EOD inside span): shard 1 and shard 2
  `[83, 75, 61]` (X, U, V; total 219); shard 3 `[91, 75, 61]` (T, U, V;
  total 227). The skipped sanitizer line is raw chunk line 2 (empty text),
  dropped before tokenization.
- End-of-document convention: `eod_inside_document_span`. Verified in the
  testing phase from Megatron's unchanged `tools/preprocess_data.py` output on
  the fixture: EOD token 2 is appended by `--append-eod` and lies inside each
  document's span (A: lengths 83,71 spans 0-83,83-154; B: 83; C: 71; Z: 75,61).
  Tokens match the Megatron TikTokenizer tokenization plus EOD, one document
  per input line in input order.
- Oracle log lines proving positions (a) to (h) (Megatron oracle log, same
  settings/seed; rows are `step sample shard ordinal token_start-token_end`):
  (a) `runE_seg2` step 7 sample 2: `shard3 ordinal1 147-166` then
  `shard3 ordinal0 0-14` (T is the second document of the packed sample); no
  shard3 row appears in segment 1 steps 1-6.
  (b) run E steps 1-12 consumed tokens (`sum token_end-token_start`) exceed the
  shard totals: shard1 726 > 219 (>=3.31 epochs), shard2 627 > 219
  (>=2.86 epochs), shard3 231 > 227 (>=1.02 epochs), proving repeated draws
  beyond one epoch; Megatron's cache build recorded 4 epochs for each shard.
  (c) `runE_seg1` step 2 sample 0 `shard1 ordinal0 21-54` and step 2 sample 1
  `shard2 ordinal0 21-54` (same ordinal 0 in two shards).
  (d) `runE_seg1` step 2 sample 0 `shard1 ordinal0 21-54` and step 2 sample 2
  `shard1 ordinal0 0-8` (document length 83 split across two packed samples).
  (e) `runE_seg2` step 8 sample 3 (last packed sample):
  `shard2 ordinal0 21-54`, 33 tokens; cut at 16 gives covered tokens 21-36 and
  uncovered sample range 16-32.
  (f) `runY` steps 7-12: 24 samples, no row with `shard3 ordinal0` (T never
  read); mixture holds shard 3.
  (g) raw shard3 chunk has 4 lines; sanitizer line 2 (empty text) is logged as
  a drop; shard 3 tokenization has 3 documents `[91, 75, 61]` with ordinals
  0,1,2 unshifted.
  (h) `runE_seg1` step 1 sample 0 `shard1 ordinal1 91-124` (and 16 shard1 rows
  in segment 1); `runY` step 7 sample 0 `shard1 ordinal0 79-83` plus shard1
  rows, and step 7 sample 2 `shard3 ordinal2 202-227` (non-T shard3 record).
- Seed search script: `fixture/seed_search.py` implements the search against
  `tools/megatron_oracle.py` only (no Waterwhite tool code). Command run:
  `PYTHONPATH=tools/megatron_shim CUDA_VISIBLE_DEVICES="" .venv/bin/python
  fixture/seed_search.py --start-seed 1 --end-seed 300` -> runE_seed 27,
  D_seed 1, Y_seed 138, step8_cut_position 16; oracle logs written to
  `.work/testing/run_e/oracle_logs/` and kept caches to
  `.work/testing/run_e/oracle_cache/` (recorded in PROGRESS.md/BUILT-LOG.md).

## Team tokenizer (chosen and verified in the testing phase)

The team tokenizer is Megatron-LM `core_v0.20.0`'s `TikTokenizer` with the
self-authored 256-byte vocabulary in `fixture/tokenizer/vocab.json`
(vocabulary size 1256 = 256 byte tokens + 1000 special tokens, pattern `v2`).
It was run through Megatron's unchanged `tools/preprocess_data.py` as an
external subprocess under CPU-only settings (`CUDA_VISIBLE_DEVICES=""`), on
`fixture/sources/A.jsonl` (2 documents), producing
`A_text_document.bin` and `A_text_document.idx` and exiting 0 (testing log).
No restricted corpus text is in the vocabulary (W3).

## Where the expected answers live

- `fixture/hand_table.json`: hand-written expected answers for the hand-checked
  fixture, run E, D, Y, releases R1, R1_swapped and R2, including injected
  fault outcomes (Check 5) and fault targets.
- `fixture/plant_list.py`: standalone generator/planter/counting script for the
  10k and 100k generated sets. It shares no code with the Waterwhite tool and
  derives expected counts and kept-shard lists from the plant list and the ids
  the replica's chunk files carry after chunking.


## Generating-model extension fixture and expected answers (Phase B, authored before implementation)

OWNER-002 authorizes the generating-model rule extension only, after the
core-only snapshot/tag.  Expected answers and acceptance checks were authored
from the plan and this fixture before any on-state implementation exists; they
are kept in `fixture/check_generating_model_expected.json` and
`tests/test_generating_model_extension_expected.py`.

- Release R3 exists only when the generating-model rule is on and belongs to the
  fixture, not the generated sets.  It holds four records, each made from the
  unrelated Z record `z-u` in the closed-input harness with no model call:
  - `G6` (`job-G6`, model entry `ck6`, a registered checkpoint whose run E
    answer for A is does not contain): text "A heron at dusk folded its wings
    above the still water."; under withdraw A with the rule on it answers
    does not contain.
  - `G9` (`job-G9`, model entry `ck9`, a registered checkpoint whose run E
    answer for A is contains): text "The ferry bell answered the fog with a low
    and patient note."; under withdraw A it answers may contain naming
    checkpoint 9.
  - `GU` (`job-GU`, model entry `unregistered-hosted-model`, no registered
    checkpoint history): text "A lantern on the shed door swayed once in the
    cold air."; under withdraw A it answers may contain naming the model.
  - `GM` (`job-GM`, harness log omits the model entry, model_present=false):
    text "The baker set the last warm loaf beside the mill window."; under
    withdraw A it answers may contain naming job-GM and the missing model entry.
  R3 as a whole answers may contain under withdraw A; the report lists G9, GU
  and GM as unresolved with their missing links and keeps G6; a successor
  holding an unresolved record never counts clean (4.1, 4.2).
- Check 5 extension row (on): remove the model entry from stored job-P's
  harness log (set model_present=false) under withdraw C -> shard 3 answers
  may contain naming job-P and the missing model entry.  Unmutated with the
  rule on, model `none` is allowed (shard 3 does not contain C); with the rule
  off, core answers and the words "generating-model exposure not assessed" are
  unchanged.
- Check 7 R3 row and L11/2.2(h) behaviour and Check 10 applicable extension
  rows follow the expected-answer JSON.
