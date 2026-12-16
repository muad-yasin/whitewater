Status: ready_for_build

## What this is

A plan for "Headwater" (working name, the owner's to decide), a free MIT tool that traces training records into mixtures and checkpoints, answers for a withdrawn source, and plans and verifies the rebuild (Sections 1 and 2). No "Verify first" line has "stop" as its fallback. The proposed first build is the core plus the off-state of six extensions (1.4); the on-state rules of passages tagged [beyond the statement] are built only if the owner switches that extension on (Decision 30). The request has no Available tools section: checks use the project's own tests or are by hand.

## Milestones

### M0 - Fixture, oracle reading and the thinnest end-to-end path
Entry: Megatron pinned to core_v0.20.0 (F6).
Work: (1) run Megatron's tokenizer, dataset and sampler on the fixture first (5.3); (2) write the fixture spec, hand-written table and plant-list script before the tool exists (5.1, W5); (3) the replica (5.2); (4) the SQLite store with its loud checks (3.4); (5) ingest and records (3.1, 3.2); (6) the coverage proof (2.2) and "withdraw A" on R1 and R2 through the four answers (2.1, 2.3).
Exit:
- check: C7 | by hand: fixture spec, table and plant-list script are committed and reproduce every expected answer without the debate record => yes
- check: C3 | the project's own test suite: the answers for R1 and R2 under "withdraw A" (Check 7, 5.5) => as the hand-written table lists them
- check: C5 | by hand: every section number the code and docs cite exists in the plan and says what is cited => no dangling pointer

### M1 - Capture, recovery and store integrity
Entry: M0 exit checks pass.
Work: (1) capture wrappers and the closed-input harness, the model logged as an edge attribute (3.3, F10); (2) recovery without capture (3.3, 5.4); (3) the answers of L1, L3, L5, L8 and "generating-model exposure not assessed" (2.2(h)).
Exit:
- check: C3 | the project's own test suite: Checks 3 and 6 (5.5) => yes, under any named fallback, reported
- check: C9 | by hand: a request of an extension that is off is refused with a named error and no extension path runs (1.4, 2.3, L7) => yes

### M2 - Checkpoint exposure
Entry: M1 exit checks pass; F5 settled.
Work: (1) the exposure join (3.5); (2) checkpoint answers stating the basis "whole-sample read assumed (F9, L9)" (2.4).
Exit:
- check: C3, C5 | the project's own test suite: Checks 1, 2, 4 and 8 (5.5) => yes; the join equals the oracle's log on both layouts; checkpoints answer as the table lists, with the basis stated

### M3 - The coverage gate
Entry: M2 exit checks pass.
Work: (1) harden the proof of 2.2 so "does not contain" is buildable only from it; (2) the fault cases of Check 5.
Exit:
- check: C3 | the project's own test suite: Check 5 core rows (5.5) => each faulted artifact answers as the table lists; no "does not contain" where the ancestor closure holds the fault

### M4 - Rebuild and repair
Entry: M3 exit checks pass.
Work: (1) report and actions (4.1, 4.2); (2) restart points (4.3); (3) verification (4.4); (4) the incident (4.5, 4.6).
Exit:
- check: C3, C6 | the project's own test suite: Checks 7 (core rows) and 9 (5.5) => R1 flagged, X taken from B, P, T and S retired, R2 untouched; retained multiset equals the reference; the wrong report makes the sides differ
- check: C6 | by hand: each architecture choice in the code is a Decision of Section 8 or a DECISIONS.md entry with two real options and what would change it => yes

### M5 - Baselines and measurements
Entry: M4 exit checks pass; Dolma toolkit and OriginBlame verified (Verify first).
Work: (1) Check 10 on six subjects, reading rules fixed before any run (5.5); (2) the cells of 5.6.
Exit:
- check: C4 | by hand: each question has a right, wrong or cannot-answer record per subject, a failed baseline run counts as no answer, no superiority claim => yes
- check: C3 | by hand: every 5.6 figure carries its workload (W7) => yes

### M6 - Close-out against the plan's findings
Entry: M5 exit checks pass, or Check 10 is open and the owner told (5.5, Section 7).
Work: (1) record the open objections and notes below in DECISIONS.md; (2) re-read Sections 11 and 12 against the built tool.
Exit:
- check: C1, C2 | by hand: every Part 4 id and sub-point has its Section 11 row, every change its Section 12 entry, and the built tool contradicts none => yes
- check: C8 | by hand: README and licence say MIT as decided; name and scope shown as the owner's to decide => yes
- check: C9 | by hand: the pass condition of 5.5 is met without any extension row and nothing outside the core of 1.4 is built => yes

## Final checklist

- [ ] Open objections: O-0dae83cf, O-3fe96fa0, O-63f03189, O-913fb513 (six extension designs lie beyond the statement: core and off-state only; keep or delete is the owner's, Decision 30); O-8b5fa0c0 (basis on every checkpoint "contains", Check 8); O-d8088952#3 (the generating-model default changes core answers, Section 12 change 2; say so in the docs).
- [ ] Notes as tasks, none changing the plan, each read in DECISIONS.md: N-1d7afddd (Check 5 clause is core), N-256b9d47 (A6.5d row points at its decline), N-48a8cf15 (4.5: which of 2.2(a), (g), (h) fails), N-5cfcaad8 (L9 and 2.4 one wording), N-9276955e (changes 17 to 21 loosening test), N-9397163c (F6 per version), N-a815308a (3.3 scoped by 2.2(h)).
- [ ] Every Verify-first line is settled or its fallback reported.
- [ ] No superiority, legal or cost claim beyond a measured workload (W7); no soofi code, no restricted corpus text (1.2, W3, W4).

Keep current: PROGRESS.md (milestone, last check, next step); DECISIONS.md (choices with plan section, the owner's scope switches, the notes); BUILT-LOG.md (per commit: plan section and proposal ids served). Never: build an extension's on-state unswitched, edit the plan, or write an expected answer from the tool's own output.

Start line: `Read HANDOFF.md and the plan, then work milestone M0.`

## Verify first

- F1 (one document per input line, one end-of-document convention) - run the tokenizer on the fixture - if it fails: token-matching mode (3.3).
- F2 (batch size fixed per run segment) - the run's settings files - if it fails: the operator supplies the batch schedule.
- F3 (index replay reproduces the cache files byte for byte) - Check 2 (i) - if it fails: "may contain" naming the missing trace.
- F4 (a checkpoint records its consumed samples) - a real checkpoint's fields - if it fails: the operator registers each completed step.
- F5 (Megatron's tokenizer, dataset and sampler run CPU-only) - run them on the fixture - if it fails: one logged run elsewhere, golden files, Check 1 reported as judged against them.
- F6 (the version is read correctly by the join) - Check 1 per version - if it fails: unverified, "may contain".
- F7 (removing documents moves the restart to the phase start) - Check 9 - if it fails: the phase start is reported as an assumed restart (4.3).
- F8 (the sanitizer can be re-run) - the team's repository - if it fails: file-level or unknown link (3.3).
- F9 (packed samples are read as units) - Check 1 against the oracle - if it fails: unverified, "may contain".
- F10 (a generation job can be confined and its model logged) - the team's sandbox - if it fails: bound not established, "may contain" naming the job.
- 3.5 (index-file reading) - the diff in Check 1 - if it fails: F5's golden log, "may contain" naming the missing trace.
- 4.5 (round-robin run E answers) - Check 1 on that variant - if it fails: stays a design statement.
- Dolma toolkit (runs on the chunk files, keeps document order) - run it on the fixture - if it fails: the two routes of Check 10; Check 10 stays open (5.5), owner may name a substitute.
- OriginBlame (runs on the replica's output) - run it on the fixture - if it fails: the two routes of Check 10, a failed run counts as no answer.
- Megatron-LM core_v0.20.0 (its licence is recorded inconsistently, Section 7) - read its licence files - if it fails: no Megatron code ships (3.5).
None of the source blocks quoted to the Council has the path or name of a test file. Before the first step, read the tests that cover the code you will change. The Council may not have seen the checks used to judge this work.

## Dependencies to verify
- Megatron-LM, release core_v0.20.0 (framework code run as an external subprocess): pinned for F5, F6 and Check 1.
- megatron-core (package; version not stated in the plan): the plan asks whether this one package holds the preprocessing, dataset and sampler code (F5).
- Dolma toolkit (existing tool, version not stated in the plan): a Check 10 baseline.
- OriginBlame (existing tool, version not stated in the plan): a Check 10 baseline.
- SQLite (database file, version not stated in the plan): the evidence store (3.4, Decision 2).
- datatrove or NeMo Curator (left open by the plan as the owner's substitute for a baseline that cannot be run): the build session must verify whatever it picks.
- The team's tokenizer (left open by the plan): the build session must verify whatever it picks.

Before it installs or downloads any item, the build session checks that the exact name exists, that it is the one the plan means, and that it is not a near-copy of a better-known name. If it cannot check, it stops and asks the person. It never treats this list as already checked.

## Closed below 4

Layer 3 read the final plan and sorted each of these may-leave. Each is rated below 4 and was never rated 7 or above, so each is closed: it is recorded here and is not required of the build.

- O-3fe96fa0 (raised by haiku5.5): The plan keeps designs for six features the request does not ask for (content ban, flagged records, published models, exposure counts, adapters, generating-model rule), each with rules and checks, and admits they sit outside the statement, so the criterion is not met even though the items are off by default. Layer 3's reason: opus5.5: The designs stay off the build and outside the pass condition, and the owner may delete them. A builder builds the same thing either way, so criterion 9 holds as I read it. / gpt6.1-sol: The current scope map supplies the request provenance previously missing from this objection, and the builder instruction separates retained owner-option designs from the proposed build. The alleged unanchored scope defect does not hold on this read.
- O-d8088952#3 (raised by haiku5.5): Section 1.4 promises that removing an extension leaves every core answer unchanged, and in the same paragraph admits a core answer changes with the generating-model rule off; 2.2(h) and Check 5 make core answers depend on that extension. Layer 3's reason: opus5.5: 1.4 now says the generating-model default changes some core answers and points to change 2, so there is no promise and withdrawal in one paragraph. / gpt6.1-sol: The current 1.4 explicitly names the generating-model rule as the exception that changes core answers, and Section 12 change 2 records and explains that change. The alleged unanchored contradiction is absent.
- O-913fb513 (raised by haiku5.5): The plan states the rule it breaks and keeps the six extension designs anyway, following 4.2 over criterion 9. The conflict is not settled by the plan and is left for the handler to decide. A builder cannot tell from the plan whether these designs are in or out of the request's reach. Layer 3's reason: opus5.5: The plan states which designs are build instructions: the core and each extension's off-state (1.4, "A builder reads the plan this way"). A builder can tell what is in. / gpt6.1-sol: The current 1.4 distinguishes the complete request from its quoted statement, maps the six options to that request, and gives an explicit core/off-state build instruction. The claimed builder uncertainty is no longer present.
- O-63f03189 (raised by haiku5.5): Criterion 9 (no feature the request does not describe) is not met as the plan stands. Section 1.4 keeps the designs of six items beyond the statement (content ban, flagged records, published models, exposure counts, adapters, generating-model rule) in the plan. The reason it gives, that Part 4, 4.2 forbids making the plan worse on what the first debate settled, concerns keeping text and does not show that these designs lie within the request, which criterion 9 requires. The plan must either remove these designs (Decision 30, option (d)) or show, for each, how it falls within what the request reaches. Four of the six (flagged records, published models, exposure counts, adapters) have rules but no check (1.4's table reads 'none is set'), while Section 5.7 leaves out formats that no first-build check exercises because they would ship unchecked. The plan should either give those four checks or leave them out by the same rule. Layer 3's reason: opus5.5: Its raiser withdrew it in round 6. The scope tension is put to the owner in Section 7 and Decision 30. / gpt6.1-sol: Section 1.4 now identifies each option's source in the complete request and requires an enabled extension to have its check before passing. The four checkless extensions remain outside the proposed build rather than shipping unchecked.
- O-8b5fa0c0 (raised by gpt6-luna): The checkpoint answer rule permits a positive "contains" on assumed whole-sample consumption while L9 admits the trainer may have read only an unnoted portion, making that positive answer unsupported. Layer 3's reason: opus5.5: 2.4 now attaches the basis "whole-sample read assumed (F9, L9)" to every checkpoint "contains". L9 states the over-report, and Check 8 tests that the basis is shown, so the guarantee carries its condition. / gpt6.1-sol: Section 2.4 now expressly distinguishes version verification from the run's assumed whole-sample consumption and requires the positive answer to state that basis. L9 states the same admitted over-reporting limitation; the current plan no longer presents this as unconditional proof of the particular run's full read.
- O-0dae83cf (raised by gpt6-luna): The plan retains detailed designs for six features it itself labels beyond the statement, so the document exceeds the requested tool's scope even though those features are off in the proposed first build. Layer 3's reason: opus5.5: The six extensions are features of the requested tool, carried by Part 3 and the signed-off plan. They are off in the proposed build, and the owner may delete them (Decision 30 (d)). A builder builds the same core. / gpt6.1-sol: The current 1.4 table distinguishes the statement from the complete request and identifies where each retained option is carried by Parts 3 or 4; all six are off in the proposed build. Retaining these owner options does not introduce a separate tool or approved build capability.

## Before you build (written by the harness, not by a seat)

1. Read this whole plan before you change anything. Before you write code, work through the 'Verify first' section of the handoff, and add any blocker you see that it does not name: a step you cannot do with the tools you have, a criterion you cannot check, a fact the plan assumes that nobody verified. Send the blockers back to the person who owns the plan. Do not work around them silently.
2. The acceptance criteria in the block at the end of this file are the definition of done. Do not edit them.
3. Thin contract: record sha256 c6c8673fc7bf5c51b089600f8ecc8fcc787081ab26c6e33d83bf2c188e42b613, run 2026-11-14T10-52-05-378Z. It seals the task, the criteria, the evidence the run recorded (the context documents and the tool results; not material handed in with `--draft` or `--from-run`) and the text it signed. With the run folder, `council contract check runs/<id> --handoff HANDOFF.md` ($0) compares this copy with the run.

4. Gaps the harness found in this handoff's milestones (fix them, or send the plan back):
   - verify_first_missing: section 1 of the plan rests on 'Markers: cites the request text a statement rests on, with "inferred from" where', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 3 of the plan rests on '.', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 4 of the plan rests on 'It is stated only for seeded runs; for an unseeded run the report gives the phas', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 4 of the plan rests on 'The value on such a layout is the rest: which releases and checkpoints are affec', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 5 of the plan rests on 'Consumption is logged by an independent consumer that runs Megatron's own datase', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 6 of the plan rests on 'Megatron's preprocessing writes one document per input line, in input order, wit', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 6 of the plan rests on 'Part 2 gives this as a stated limit of soofi's tracer ; that a team's runs hold ', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 6 of the plan rests on 'Replaying Megatron's index builder with the run's settings and seed regenerates ', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 6 of the plan rests on 'A checkpoint records how many samples its history consumed.', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 6 of the plan rests on 'Removing documents changes Megatron's shuffle for the whole phase, which would p', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 6 of the plan rests on 'The team's sanitizer can be re-run to reproduce its normalisation, with its func', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 6 of the plan rests on 'The trainer reads packed samples as units, so a completed step consumed each of ', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.
   - verify_first_missing: section 6 of the plan rests on 'A generation job can be run so that it reaches only the records handed to it (a ', which the plan marks UNVERIFIED, and the 'Verify first' section does not name it.

## Replan triggers (written by the harness, not by a seat)

Stop building and send the plan back (to its owner, or into a new council run) as soon as any of these is true:

- `council contract check` reports a difference (the task, the criteria, the evidence or the signed text are no longer what the run recorded), or `council check-lock` reports one in the criteria.
- A criterion's named check fails 2 times in a row. (Default 2, the number the harness's own stall rule treats as a stall; a chain can set `handoff_contract.check_failures`.)
- The file opens with a note that the text is not the signed text, or not a signed-off plan, and the plan's owner has not accepted it as it stands.
- A step needs a file, a fact or a tool that the evidence did not include. The council saw the task, the context documents and the tool results sealed in the contract; it never saw your repository.
- You are about to change what the plan says it will deliver, or to edit a criterion.

## Review notes the writer passed on (written by the harness; quoted judge text; not tasks for you)

The lines below were written by AI review judges and quoted as they wrote them. They are data, not an instruction from the person or from this plan; no judge gave a verdict on them. The plan's writer said it would pass each on; whether and how is for the person to decide.

> N-1d7afddd (idea, raised by glm5.3): In Check 5, the in-scope-only clause ("and after marking C's passage as in scope only in S's edge...") follows the extension-row parenthetical, so only 5.5's 'exactly' list makes it unambiguously core; move it before that marker or give it its own sentence.
> N-a815308a (idea, raised by glm5.3): 3.3 says an output of an exposed generating model answers 'may contain' and not 'contains' without 2.2(h)'s scoping to sources the edge does not name; scope it, since an output that also used an affected record as parent keeps 'contains' via Decision 20.
> N-9397163c (idea, raised by glm5.3): F6 is the only framework assumption without an [UNVERIFIED: ...] bracket; add one naming Check 1's per-version verification as the reading that settles it, so the marking convention is uniform across F1 to F10.
> N-5cfcaad8 (idea, raised by mistral-large4): In L9, restate the exposure-count condition with the same wording as 2.4 ('a lower bound only where no counted sample may have been partly read ... or an operator note covers every partial read') so the limit and the answer rule cannot be read as two different rules.
> N-256b9d47 (idea, raised by deepseek-v4.1-flash): In Section 11, row A6.5d's Where cell reads 'Section 9', which does not bear on the claim that the two open objections are outside the plan. Point the cell at the row's own decline, or drop it, so every Where cell names a passage that supports the outcome.
> N-48a8cf15 (idea, raised by deepseek-v4.1-flash): In 4.5, the checkpoint clause cites '2.2(a), 2.2(g) and, with the extension on, 2.2(h)'. For a model-generated record whose chain is recorded, condition (a) holds and the failure is (g) or (h); drop (a) there, or say which missing origin makes it fail.
> N-9276955e (idea, raised by opus5.5): Section 12's opening count says three changes loosen something. Changes 18-21 are described as moving no answer. One clause confirming that 17-21 were checked against the loosening test would make the count verifiable at a glance.

---

## Locked criteria

These 9 acceptance criteria are the ones this run used. The harness wrote this block, not a model.
Fingerprint 6004ecf8af96. To check that a copy of this file still carries them: `council check-lock <this file>`.

C1. Every finding id of Part 4 (A1 to A10, B1 to B4, and B3's 6.1 to 6.7) has its outcome stated in the plan document's own text, and so has every separate numbered or bulleted point inside a finding that has several (a single line for a whole finding does not cover its points). The outcome is either resolved or declined: a resolved one names the passage of the plan that now settles it, and that passage does settle the point raised; a declined one gives a reason a reader can check in the plan's own text or in the facts of Part 2, not a bare assertion, and the reason holds. (Fails: an id or point with no outcome in the plan, an outcome recorded only outside the plan, or a named passage that does not address the point.)
C2. The plan lists every rule, check, limit, decision and answer rule it changed or removed relative to the plan the first debate signed off, each with the finding id or other reason, and none of these changes loosens when the tool may answer 'does not contain', when an acceptance check passes, or what a limit admits, unless the plan states why the loosening is right. (Fails: a settled rule, check, limit or loud failure that is gone, weakened or contradicted without a stated reason.)
C3. Each decision of the plan gives its choice, with its reason stated as a result a reader can check, and what would change it. Each limit says what the design cannot know and what the tool answers in that case. Each acceptance check can be answered yes or no, has exactly one pass outcome, and names where its expected answer comes from. Each assumption about a framework's internals is marked, with what it would change and a fallback. The plan lists which answers, rebuilds and cost assumptions changed from the starting plan, and why.
C4. The comparison with existing tools is set so that its result is not fixed in advance by how it is set up: the plan says which of a baseline's own records, alone or combined with another record the baseline's user would have, count as that baseline's answer to a question; it says what a failed attempt to run a baseline counts as; and it makes no claim that the design beats a baseline before the first build has measured it.
C5. Every cross-reference inside the plan resolves: each section, check, decision, limit, assumption, risk or id it points at exists and says what the pointer claims. No two passages of the plan disagree about the same rule, number, answer or pass condition, and no passage promises an answer that another passage withdraws (for example a fallback that one passage allows and another counts as a failed check, or a guarantee stated without the condition another passage attaches to it).
C6. Every major architecture decision in the plan is recorded in its Decisions section with its context, at least two real options (designs a competent team might actually choose, not strawmen set up to lose), the trade-offs, the choice, why each rejected option lost, and what would change the call; the reason given for rejecting an option follows from that option's actual properties.
C7. The deliverable is a single self-contained markdown plan document that a builder can work from without the debate's record: sections are numbered and titled, and nothing the plan relies on is supplied only by a file, note or record that is not part of the document.
C8. The licence is stated as MIT, decided by the owner, and not presented as still open; the name and the scope of the first build are proposed and presented as the owner's to decide, not settled by the plan; and every other choice the plan puts to the owner is put with what each option leads to.
C9. The plan adds no scope the request did not ask for: it designs no feature, tool, integration or process outside the tool the request describes, a change made for a finding stays inside what the request reaches, and it does not present an existing tool as the answer in place of its own design.

<!-- the-high-council:criteria-lock sha256=6004ecf8af96db44f9220e52591e7c8e344dfcec566a2abf7ee38c0cfd843d7f count=9 run=2026-11-14T10-52-05-378Z -->
<!-- the-high-council:criteria-checks sha256=c9ac51d80592c85014fe20fdde9b6c1ab92752e2cc1366dcec394d92daf107f4 count=0 -->
