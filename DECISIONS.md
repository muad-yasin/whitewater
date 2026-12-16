# Waterwhite decisions

Choices are recorded with the plan section they serve, the options considered, the
choice, and what would change it (C6). Plan decisions are in deliverable.md
Section 8; this file records builder-level choices not settled by the plan, plus
the owner's scope switches and review notes carried by HANDOFF.md.

## Owner scope switches (Section 1.4, Decision 30, Section 7)

- Core only is in the first build: content ban OFF, flagged records OFF,
  published models OFF, exposure counts OFF, adapters OFF, generating-model rule
  OFF. Core includes the off-state behaviour of each extension (refusals, logged
  model attribute on generation edges, "generating-model exposure not assessed"
  on negatives past generation edges, "not covered"/"not registered" for
  published models).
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

## Review notes carried by HANDOFF.md (for M6 close-out)

- O-0dae83cf, O-3fe96fa0, O-63f03189, O-913fb513 (six extension designs lie
  beyond the statement: core and off-state only; keep or delete is the owner's,
  Decision 30)
- O-8b5fa0c0 (basis on every checkpoint "contains", Check 8)
- O-d8088952#3 (the generating-model default changes core answers, Section 12
  change 2; say so in the docs)
- Notes as tasks: N-1d7afddd, N-256b9d47, N-48a8cf15, N-5cfcaad8, N-9276955e,
  N-9397163c, N-a815308a
