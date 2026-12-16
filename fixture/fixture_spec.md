# Waterwhite fixture spec

Written before the Waterwhite tool exists, per W5 and Section 5.1. All texts are
self-authored; no real benchmark items and no restricted corpus text are used
(W3). Oracle-derived items (seed log lines and the end-of-document convention)
are recorded from the replica and the oracle only, never from the tool's own
output; by the owner's instruction OWNER-001 their Megatron run is deferred to
the final testing phase, so those fields are marked PENDING_ORACLE below until
then.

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

### PENDING_ORACLE values (deferred by OWNER-001; settle with the replica and oracle)

- `RUN_E_SEED`: PENDING_ORACLE_SEARCH
- `D_SEED`: PENDING_ORACLE_SEARCH
- `Y_SEED`: PENDING_ORACLE_SEARCH
- `STEP8_CUT_POSITION`: PENDING_ORACLE_SEARCH (half of step 8's last packed sample)
- End-of-document convention: `eod_inside_document_span`. Verified in the
  testing phase from Megatron's unchanged `tools/preprocess_data.py` output on
  the fixture: EOD token 2 is appended by `--append-eod` and lies inside each
  document's span (A: lengths 83,71 spans 0-83,83-154; B: 83; C: 71; Z: 75,61).
  Tokens match the Megatron TikTokenizer tokenization plus EOD, one document
  per input line in input order.
- Oracle log lines proving positions (a) to (h): PENDING_ORACLE_SEARCH
- Seed search script: `fixture/seed_search.py`. It is currently a PLACEHOLDER
  entry point (not a finished search; marked in PROGRESS.md); it must be
  implemented at the testing phase before Check 1/3 positions are claimed
  settled. The search runs against the oracle only, and the chosen seeds and
  log lines are written here.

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
