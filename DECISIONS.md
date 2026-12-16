# Waterwhite decisions

Choices are recorded with the plan section they serve, the options considered, the
choice, and what would change it (C6). Plan decisions are in deliverable.md
Section 8; this file records builder-level choices not settled by the plan, plus
the owner's scope switches and review notes carried by HANDOFF.md.

## Owner scope switches (Section 1.4, Decision 30, Section 7)

- First build was core only with all six extensions OFF (content ban,
  flagged records, published models, exposure counts, adapters,
  generating-model rule), including the off-state behaviour of each extension
  (refusals, logged model attribute on generation edges, "generating-model
  exposure not assessed" on negatives past generation edges,
  "not covered"/"not registered" for published models).
- OWNER-002 (Phase B, after core-only snapshot tag `core-only-snapshot-1`)
  authorizes the generating-model rule extension only; its on-state is built
  and still off by default (`generating_model_rule=False`); it is enabled
  through the Python API `ExtensionConfig(generating_model_rule=True)` only
  (CLI has no explicit switch flag). The other five extensions remain out of
  implemented scope and off.
- Licence: MIT, decided by the owner (Section 7).

## Owner instructions received

### OWNER-001: Delay external testing until the build is complete (2026-12-16)
- Instruction from the owner: "please delay testing(megatron, dolma etc) until
  everything else is fully built and your work on this project is done. *Then*
  we can get to the testing parts".
- Effect: M0 work item 1's Megatron run (F1, F5, F6), Check 10's Dolma toolkit
  and OriginBlame runs, and the oracle-derived items of the fixture spec (seed
  search log lines, end-of-document convention) are deferred to the final
  testing phase. The fixtures, fixture spec, hand-written table, plant-list
  script, replica, tool, tests and docs are built first. External runs are then
  executed and their observed results recorded in PROGRESS.md / BUILT-LOG.md.
- Plan sections affected: M0 entry/work item 1, 5.3, Verify first (F1, F5, F6,
  Check 10 tools), 5.5 Checks 3 and 10. The owner gave this instruction; the
  deferral is recorded rather than worked around silently.

### OWNER-002: Authorize generating-model rule extension only (Phase B after core)
- Received via CandC/owner: implement the generating-model rule extension
  only, per Council plan (1.4, 2.2(h), 3.3, 3.5, 4.1/4.2, Decision 28/30, Check
  5 model-entry row, Check 7 R3 row, Check 10 applicable rows). The other five
  extensions (content ban, flagged records, published models, exposure counts,
  adapters) remain OUT of implemented scope and off; do not build their
  on-state paths.
- Sequencing: Phase A finish all outstanding core implementation/verification
  through Checks 1-9, including pending reviews; once core Checks 1-9 pass
  (extension rows off/not run per 5.5), create and commit a clearly labelled
  core-only snapshot/tag before any generating-model extension code lands.
  Phase B: before on-state implementation, commit independent expected answers
  and acceptance checks for the extension, authored from plan/fixture/oracle
  only (W5), never from tool output: R3 records G6/G9/GU/GM; Check 5 model-entry
  row; Check 7 R3 row; report unresolved rows, successor never clean while
  unresolved remains (4.1/4.2); L11/2.2(h) behavior. Keep
  generating_model_rule OFF by default; core answers with it off must stay
  unchanged. Include applicable rows in Check 10 comparison.
- Status labels required for each milestone/check: implementation-complete,
  review-complete, acceptance-verified (recorded in PROGRESS.md).
- Infrastructure: preserve acceptance requirements; report blockers; obtain
  owner approval before additional infrastructure costs beyond current local
  workspace.

### OWNER-003: Local install of Dolma Toolkit and OriginBlame approved for Check 10
- Received via CandC/owner (Option 1, local installs authorized):
  Dolma Toolkit https://github.com/allenai/dolma (PyPI `dolma`);
  OriginBlame https://github.com/tzbkk/rust-originblame (PyPI `originblame`).
- Conditions: verify package identity/compatibility before install; pin and
  document exact versions; use project-local virtualenvs; NO sudo/system-wide
  installs/paid infrastructure/external AI services; use our own generated
  fixtures and replica outputs only; do NOT download original research
  datasets/pretrained models or reproduce papers' experiments; follow Council
  Check 10 faithfully (six subjects, reading rules before runs, failed attempt
  logged/not an answer and check stays open, no substitute without owner
  approval); if a tool cannot execute, document failure and keep relevant check
  open.
- Verified identity on PyPI metadata before install: dolma 1.2.1
  (Apache-2.0, homepage https://github.com/allenai/dolma, requires-python
  >=3.10,<3.13; system Python 3.14 incompatible), originblame 0.2.2 (MIT,
  repo https://github.com/tzbkk/rust-originblame, cp314 wheel,
  requires-python >=3.12). Installed into project-local
  `.work/venvs/dolma` (Python 3.12.13 provisioned locally by uv 0.11.27 under
  `.work/venvs/uv-python`) and `.work/venvs/originblame` (system Python
  3.14.10); full frozen versions committed in
  `fixture/check10_tool_versions.txt`. No sudo, system-wide install, paid
  service, research dataset or pretrained model used. Dolma import downloaded
  its NLTK punkt/punkt_tab helper data; future NLTK_DATA set to local
  `.work/nltk_data`.
- Tool execution notes: Dolma tokens/mixer ran on replica chunks with a
  self-authored local BPE tokenizer (no pretrained model); OriginBlame 0.2.2
  CLI packaging defects (`ob clean` imports missing `ob.clean`; `ob blame`
  passes int line while native blame expects line content string) were worked
  around using the installed package's native clean()/blame()/show_by_author()
  API; OriginBlame tracked 9 runE replica chunk documents; no GPT-2 pretrained
  tokenizer downloaded so no token-index entries exist. Results recorded in
  `check10_report.json` (54 records; check10_complete true; no pass bar/no
  superiority claim).

## Builder choices

### B-001: Language and runtime for the tool and replica
- Plan sections served: Decision 2 (SQLite evidence store), 5.2 (replica is
  test infrastructure), B2.4 (language, package layout, CLI and JSON formats are
  builder discretion).
- Options: (a) Python 3 standard library with built-in sqlite3, external
  subprocesses for Megatron; (b) Node/TypeScript; (c) Go.
- Choice: (a) Python 3. The project already runs Python 3.14, sqlite3 is in the
  standard library, and the oracle/replica invoke Megatron as an external Python
  subprocess anyway.
- Why others lost: (b) has no built-in SQLite driver and adds a toolchain
  outside the plan's target; (c) would add a build toolchain for no benefit to
  test infrastructure.
- What would change it: a measured throughput or memory failure at the 100k
  workload (5.6) that the standard library implementation cannot meet.
- Status: accepted.

### B-002: Megatron placed outside the shipped package
- Plan sections served: 3.5 (no vendored Megatron code), Decision 5, Verify
  first dependency Megatron-LM core_v0.20.0.
- Options: (a) keep a checkout of Megatron-LM core_v0.20.0 in
  `.deps/Megatron-LM`, gitignored, used only as an external test-time
  subprocess/dependency; (b) vendor needed code; (c) pip install megatron-core
  only.
- Choice: (a) plus a separate venv/dependency check for megatron-core; no
  Megatron code is imported by the shipped tool and no Megatron file is
  committed. This preserves the MIT-licensed tool and the unsettled licence
  reading (Section 13, Existing tools).
- What would change it: a settled licence reading from the owner or a lawyer
  (3.5), or the owner switching to a package-only test dependency.
- Status: accepted.

### B-003: Python standard library + sqlite3 package shape
- Plan sections served: Decision 2 (one SQLite file), Decision 9 (local
  store), B2.4 (language, package layout, CLI and JSON formats are builder
  discretion).
- Options: (a) `src/waterwhite` package with stdlib sqlite3 and argparse CLI;
  (b) a server-backed store; (c) a columnar store plus SQLite metadata.
- Choice: (a). WAL plus full synchronous writes give the cross-table atomicity
  Check 4 tests with no server. Metadata volumes at scale are measured by the
  Section 5.6 harness; no claim beyond measurements is made (RK3, W7).
- Why others lost: (b) needs infrastructure the request targets on a laptop
  without GPU (W2); (c) fails the one-transaction map binding rule (3.4).
- What would change it: measured store size/query time beyond the laptop
  budget (Decision 2, RK3).
- Status: accepted.

### B-004: Typed answer and proof sealing
- Plan sections served: Decision 1, Decision 8, Section 2.1, 2.2.
- Options: (a) `Answer.does_not_contain()` accepts only a `CoverageProof`
  created by `coverage.prove()` / internal analysis, and a direct
  `CoverageProof(...)` raises TypeError; (b) an answer dictionary with a
  boolean `proved`; (c) no type gate, rule enforced by tests only.
- Choice: (a), as required by 2.2 ("The answer type has no way to build 'does
  not contain' except from a proof").
- Why others lost: (b) and (c) leave a caller able to assert absence without a
  proof walk.
- What would change it: a typed answer contract revision (Decision 8).
- Status: accepted.

### B-005: Artifact instance identity canonicalisation
- Plan sections served: 3.1, Decision 29, Check 7.
- Options: (a) SHA-256 over canonical JSON of content digest, producing step
  fields, ordered input instance ids and an edge digest over child locators
  and parents' instance ids/locators (no occurrence keys, no own instance id);
  (b) content digest alone; (c) store-assigned sequence ids.
- Choice: (a). Byte-identical R1 and R1_swapped get two instance ids and
  different occurrence keys for X; re-registering the same history is
  idempotent. Source revisions use content digest plus registered member name.
- Why others lost: (b) merges two histories; (c) changes on re-registration
  across machines.
- What would change it: a need for ids that survive a corrected history
  (Decision 29).
- Status: accepted.

### B-006: Replica kept in the package as clearly marked test infrastructure
- Plan sections served: 5.2, Decision 17, Check 9, Check 10.
- Options: (a) `waterwhite/replica.py` and `fixture/` scripts, with the tool
  modules importing only their own core dependencies; (b) a separate repository
  for the replica; (c) no replica (use soofi's code, barred by W4/1.2).
- Choice: (a). The replica is labelled test infrastructure and never imported
  by the answer path; soofi's code is not copied (W4).
- Why others lost: (b) splits the fixture/checks from the tool the first build
  must verify; (c) is barred by 1.2/W4.
- What would change it: the owner choosing an external pipeline as the target
  (Decision 17).
- Status: accepted.

### B-007: External dependency runs deferred to the final testing phase
- Plan sections served: M0 work item 1, 5.3, Verify first (F1, F5, F6, Check
  10), OWNER-001.
- Options: (a) defer Megatron/Dolma/OriginBlame runs until the core, fixture,
  tests and docs are built, then run them and record results; (b) run each
  external tool as its milestone entry is reached.
- Choice: (a) by the owner's instruction OWNER-001. Unverified items stay
  pending and are never reported as passed.
- Why (b) lost: the owner explicitly asked to delay testing until the build is
  done.
- What would change it: the owner asking to bring external testing forward.
- Status: accepted (owner instruction).

### B-008: Reading rules and expected answers kept outside tool code
- Plan sections served: W5, 5.1, 5.5, Check 10, Decision 11.
- Options: (a) commit the fixture spec, hand-written table, independent
  plant-list script and Check 10 reading rules before the tool and never
  generate expected answers from tool output; (b) derive expected answers from
  tests inside the tool.
- Choice: (a). `fixture/fixture_spec.md`, `fixture/hand_table.json`,
  `fixture/plant_list.py` and `fixture/check10_reading_rules.json` were
  committed before the tool code (or before any baseline run for the reading
  rules).
- Why (b) lost: a check graded by the code it tests cannot come out the other
  way (W5).
- What would change it: never for a pass/fail check; a check without an
  outside source is reported unchecked (W5).
- Status: accepted.

## Owner objections, notes and open items (M6)

### Open objections (recorded as carried by HANDOFF.md; closed below 4 there)
- O-0dae83cf, O-3fe96fa0, O-63f03189, O-913fb513: six extension designs lie
  beyond the statement. Resolution for this build: build the core and the
  off-state of each extension only (Section 1.4, Decision 30); keeping or
  deleting the designs is the owner's decision (Section 7). No extension
  on-state path is built or run.
- O-8b5fa0c0: every checkpoint "contains" states its basis "whole-sample read
  assumed (F9, L9)" (2.4, Check 8). Implemented in `checkpoints.py` and tested.
- O-d8088952#3: the generating-model default changes some core answers
  (Section 12 change 2). Stated in README, DECISIONS.md, answer notes and
  implemented: while off, a negative past a generation edge says
  "generating-model exposure not assessed" (2.2(h), 3.3).

### Review notes carried as tasks (none changes the plan; each read here)
- N-1d7afddd: Check 5 in-scope-only clause is core; the build treats the
  in-scope-only question as core (not an extension row) and tests it.
- N-256b9d47: A6.5d row points at its own decline; plan remains unchanged
  (no edit to deliverable.md); the row was read and no code depends on it.
- N-48a8cf15: 4.5's checkpoint clause cites 2.2(a), (g) and, when on, (h);
  read; the build's off-state negatives cite (g)/Decision 25 as applicable.
- N-5cfcaad8: L9 and 2.4 use the same wording for exposure-count conditions;
  the exposure-count extension is off and no count is reported (2.4); summary
  gives steps/first exposure only.
- N-9276955e: Section 12 changes 17–21 move no answer/pass condition; read
  against the built core; no code claims otherwise.
- N-9397163c: F6 per-version verification; implemented via
  `verified_versions` and "data-order trace unverified for this version" (2.4).
- N-a815308a: 3.3 generating-model scoping; extension off, model logged as
  attribute and not an ancestor; negatives carry the not-assessed words.

### Owner's scope switches (recorded)
- First-build scope: core only; all six extensions OFF (Decision 30, Section
  1.4, Section 7). Any switch-on is the owner's; on-state code is deliberately
  not built, so a switched-on extension would need its rule/check built first.
- Name: Waterwhite is the working name here; the plan proposes Headwater; the
  owner decides.
- Licence: MIT, decided by the owner (Section 7).
- Baseline tools: Dolma toolkit and OriginBlame are hard Check 10 dependencies;
  owner may name a substitute if one cannot run (Section 7, Check 10). Not yet
  exercised (OWNER-001).

- **Audit D measurement evidence**: keep `measure_report.json` unchanged as
  the original experimental artifact; measure the corrected Section 5.6 grid
  into `measure_report_corrected.json` with workload beside every figure.
  Capture off builds the pipeline without any evidence store; query/proof/
  metadata figures are explicit N/A off. Capture on uses real parent links,
  shard maps and real step-trace spans. Repair read and rewritten figures are
  separate actual file I/O byte counts. Paired capture-off/on cells must match
  source/derived/shard hashes, counts and repair bytes. Supporting normalise/
  store performance changes preserve semantics and all tests.

- **Audit D fix (peak RSS and changed-line count)**: per-cell peak memory is
  measured in a fresh child process per run using VmHWM, with per-cell median
  of the three isolated runs; cached parent-process maxima are not per-cell
  figures. lines_changed_for_capture counts all added/removed diff lines,
  including indented lines (=6). Auditor wrappers on measurement hooks run
  in-process so their call instrumentation remains observable; normal report
  runs remain child-isolated. Corrected report regenerated and checked against
  both committed and .work copies.

- **Check 10 reproducibility/evidence**: commit compact recorded evidence
  under fixture/check10/ as explicit fresh-checkout fallback; the harness
  prefers local .work evidence/store when present. The fallback records what
  the authorized local tool runs produced and is not presented as a fresh tool
  execution. File-level manifest partial sub-answers that are right do not
  change the combined Check 5/7 cannot_answer outcomes; the report states
  both explicitly. The native Megatron helpers_cpp extension compile failure
  is recorded as a residual limitation (pure-Python shim used; native C++
  extension not exercised).

- **Follow-up Commit B notes**: member selection is the intersection of the
  member artifact's occurrences with the member's declared locator subset and
  prefix; selectors narrow within that scope and never broaden it. Empty or
  invalid list selectors are refused as unsupported_selector before any
  answer. A "half" coverage mark requires cut_position == floor(total/2);
  other cuts use partial:cut/total.

- **Final audit review state**: all audit commits A-E plus the small Commit B
  follow-up are approved locally. No further work pending. Optional
  hardening for empty file:/folder: selector values is deferred (not part of
  the approved scope). Pushing local audit commits (origin/master remains
  58ba078) is left to owner/C&C coordination.
