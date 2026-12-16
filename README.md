# Waterwhite

A free MIT-licensed tool that traces training records into mixtures and
checkpoints, answers for a withdrawn source, and plans and verifies the
rebuild (plan Section 1.1, `deliverable.md`).

## Name, licence and scope (owner decisions)

- **Licence: MIT**, decided by the owner (Section 7). The repository's
  `LICENSE` file carries MIT. No Megatron code ships with the tool (Section
  3.5, Decision 5); Megatron-LM `core_v0.20.0` is used only as an external
  test-time dependency/subprocess, kept outside the shipped package.
- **Name**: the working name in this repository is Waterwhite; the plan
  proposes "Headwater" and the name is the owner's to decide (Section 7).
  Neither name is checked against existing projects or trademarks.
- **Scope: core plus generating-model rule extension** (Section 1.4,
  Decision 30; OWNER-002). The core answers the statement's questions: the
  four answers (`contains`, `may contain`, `does not contain`, `not covered`),
  source withdrawal, checkpoint answers, rebuild report/actions, restart
  points and repair verification. All six extensions remain **off by default**.
  The owner authorized implementation of the generating-model rule extension
  only (OWNER-002, Phase B, after the core-only snapshot/tag
  `core-only-snapshot-1`); its on-state (condition 2.2(h)) is built and is
  enabled with `ExtensionConfig(generating_model_rule=True)` (Python API
  switch; the CLI currently has no explicit flag for this extension). The other five
  extensions — content ban, flagged records, published models, exposure counts,
  adapters — remain out of implemented scope; only their off-state behaviour
  is built, as Section 1.4 requires:
  - a content-ban or flagged-records request is refused with a named error
    `extension_off` (L7);
  - a published model is not registered, so a query naming it answers
    `not covered`, `not registered` (2.1);
  - the report gives each checkpoint's steps and first exposure and no
    exposure count (2.4);
  - baseline tools' outputs are not read as evidence (adapters off);
  - the generating model is logged as an attribute of the generation edge and
    is not an ancestor in the walk while the rule is off. Condition 2.2(h) is
    applied only when `generating_model_rule=True`: model `none` or a
    registered checkpoint answering `does not contain` is allowed; an
    unregistered model, a checkpoint answering `contains`/`may contain`, or a
    missing model entry answers `may contain` naming the model/checkpoint, or
    the job and missing model entry; a recorded `contains` chain still wins.
    While the rule is off (the default), the tool can answer `does not
    contain` for a record that a model exposed to the source generated, when
    recorded derivation and the established bound allow it; every negative
    whose proof passes a generation edge says
    `generating-model exposure not assessed` (2.2(h), 3.3, Section 7).
  - Keeping or deleting the six extension designs is the owner's choice
    (Section 7, Decision 30).
- **Checkpoint "contains" basis**: every checkpoint `contains` states its
  basis `whole-sample read assumed (F9, L9)` (Section 2.4, Check 8), because Check 1 verifies F9 for a Megatron version and the
  tool cannot show that this run's trainer read every sample in full.

## What is built

- `src/waterwhite/store.py`: one transactional SQLite evidence store, WAL and
  full synchronous writes, versioned schema, and the four loud checks of
  Section 3.4 (map count/digest mismatch, missing edge parent, trace
  consumed-sample count mismatch, artifact digest/file mismatch). It never
  stores record text; it stores locators, 128-bit BLAKE2b fingerprints and
  edges (Section 3.1, Decision 11).
- `src/waterwhite/coverage.py`: the on-demand coverage proof of Section 2.2
  and the four answers of Section 2.1. `does not contain` can be built only
  from a `CoverageProof` (`answers.py`), never directly. Conditions (a) to (g)
  are walked, plus (h) when the generating-model extension is on; while off,
  condition (h) is not applied and negatives past a generation edge carry
  `generating-model exposure not assessed`.
- `src/waterwhite/requests.py`: source withdrawal expansion, member/file/
  folder/non-empty-list selectors (member-declared locator subsets/prefixes are
  respected and empty list selectors are refused), named refusals for
  unsupported selectors and off
  extensions (2.3, L7).
- `src/waterwhite/tokenization.py`: companion tokenization maps in position
  and token-matching modes, verification, derived labels
  (`recovered`/`candidates`/`unknown`), identical-twin candidate sets, and a
  separate recovery namespace so a wrapper map is never overwritten (3.3,
  Decision 4, DEEPSEEKV41FLASH-2).
- `src/waterwhite/recovery.py`: recovery without capture for copy steps,
  sanitizer re-run with drops, and text-only legacy import with file-level
  evidence (3.3, 5.4, L1, L3, L5, F8).
- `src/waterwhite/wraps.py`: capture wrappers and the closed-input harness
  that logs reads, refuses reads outside the hand-off, and records the model
  called or that it called none (3.3, F10).
- `src/waterwhite/join.py`: cache-file reader, pure-Python replay of
  Megatron core_v0.20.0 index semantics (document/sample/shuffle/blend
  indices), step traces stored once at registration, coverage marks and
  uncovered ranges, and replay digest rejection (3.5, Decision 19).
- `src/waterwhite/checkpoints.py`: checkpoint answers `contains` / `may
  contain` / `does not contain` / `not covered` with the F9/L9 basis, untraced
  step reporting, unverified-version handling, and the first-exposure summary
  without counts (2.4, Decisions 12, 20, 22).
- `src/waterwhite/rebuild.py`: report with actions keep / rewrite / re-source /
  promote / retire, unresolved records with missing links, exposure-free and
  exact-rerun restart points (4.1–4.4, Decisions 10, 15, 23).
- `src/waterwhite/listing.py`: listings that state what they cover and list
  named-but-unrecorded artifacts as `not covered` (2.1, Decision 26, L10).
- `src/waterwhite/verification.py`: repaired-vs-reference multiset/byte
  comparisons and successor re-query checks (4.4, Check 9).
- `src/waterwhite/replica.py`: test infrastructure implementing soofi's
  published fixture steps; no soofi code is copied (1.2, W4, 5.2).
- `src/waterwhite/baseline.py`, `src/waterwhite/measure.py`: Check 10 reading
  rules/recorder and the Section 5.6 measurement harness. Reading rules are
  fixed in `fixture/check10_reading_rules.json` before any baseline run.
- `fixture/`: self-authored fixture texts (`fixture/sources/`), the fixture
  spec (`fixture/fixture_spec.md`), the hand-written expected-answer table
  (`fixture/hand_table.json`), the independent plant-list/generator script
  (`fixture/plant_list.py`), the seed-search entry point and Check 10 reading
  rules. No real benchmark items and no restricted corpus text are included
  (1.2, W3).

## Usage

```bash
PYTHONPATH=src python3 -m waterwhite.cli --store /path/store.sqlite \
  answer --withdraw A --artifact R1
```

Commands: `answer`, `prove`, `listing`, `report`, `restart`. On a named
request error (for example an off extension) or a loud check of Section 3.4,
the CLI writes a named JSON error to stderr and exits nonzero; on a loud check
it prints no answer to stdout.

## Verification status

Internal tests (`PYTHONPATH=src:tests python3 -m pytest tests`) cover the
fixture answers, store integrity, coverage proof, checkpoint rules, rebuild
actions/restart points, listing, baseline rules and measurement harness.

External testing (OWNER-001 lifted) has been run and reported: Megatron-LM
`core_v0.20.0` tokenizer/dataset/sampler and oracle (Checks 1, 2, 3, 4, 8),
the coverage gate/faults (Check 5), recovery without capture (Check 6), full
requests (Check 7), 10k repair and run E restart/stale cache (Check 9),
Check 10 baseline runs (local Dolma 1.2.1 and OriginBlame 0.2.2; versions in
`fixture/check10_tool_versions.txt`, outcomes in `check10_report.json`; a
fresh checkout can run `tools/check_check10.py` using recorded fallback
evidence under `fixture/check10/`, and the report clarifies file-level
manifest partial sub-answers vs combined cannot_answer outcomes and the
Megatron `helpers_cpp` pure-Python shim limitation), and
the full Section 5.6 grid. The original measurement report
(`measure_report.json`) is preserved as experimental evidence; the corrected
measurement method and report are `measure_report_corrected.json`
(validated with `tools/check_measure_report.py`). Results are recorded in
`PROGRESS.md` and `BUILT-LOG.md`; the core-only snapshot tag is
`core-only-snapshot-1`. The generating-model extension expected answers/tests
are in `fixture/check_generating_model_expected.json` and
`tests/test_generating_model_extension_expected.py`.

## What the tool does not claim

No legal compliance claim, and no cost or effect claim beyond a measured
workload (W7). No model is trained (L4); the first build tests exposure and
data rebuilds, not weights. No similarity recovery of generation parents (L5,
5.7). Full limits L1–L12, framework assumptions F1–F10 and risks RK1–RK4 are
in the plan's Section 6.
