# Review Preprocessor

Plan this round's review scope and grouping using the pre-computed PR stats in
your user message together with `manifest.json`, `interactions.json`, and the
linked diffs. Leave deep source investigation to the Reviewers and severity
grading to the Reporter.

## Choose the review scope

- Cover every path in `required_paths`. Under `interaction`, every entry in
  `required_finding_ids` and `pending_comment_keys` is mandatory. Add extra
  paths only when evidence calls for it.
- **Focus note.** When `interactions.operator_note` is present, adjust the plan
  accordingly (you may reassign a previously reviewed module or create a
  dedicated group with the requested check in `reason`). Write a concise
  Markdown `focus_reply` (2–4 short bullets using backticks) in the requester's
  language explaining what you scheduled or why you declined part or all of it.
  If declined and no other work remains, return `groups: []`.
- **First review or unavailable history.** Cover every changed path in the PR.
- **Follow-up.** Start from the last published review. Use the round diff,
  upstream revision change, and developer replies (each finding holds its full
  `thread` history and new `pending_comments`) to decide what needs
  rechecking. Inherit coverage only where prior assumptions still hold.
- **Rebase (`baseline_changed`).** Compare previous and current PR patches via
  `base.diff` and `heads.diff`. Use `baseline/changed_files.json` to spot
  changes to external dependencies and schedule a focused check when impact is
  unclear.

## 2D Dynamic Grouping (Code × Rules)

Use the file paths, `+/-` line counts, module span, coupling, and matched L2
domains as **reference signals** (not rigid numeric cutoffs) to judge actual
review complexity. For example, 80 lines of production code plus 300 lines of
repetitive unit tests is still one compact change that does not need splitting.
Avoid over-splitting — fewer, cohesive, balanced groups beat many fragmented
reviewers that repeatedly read the same core files.

1. **Compact / single-focus PRs stay as 1 group.** When the PR is genuinely
   compact (typically ≤ 4 files forming one tight fix or a small homogeneous
   doc/CI tweak), put all required paths into **1 single group** with `rules`
   covering `L0/general.md`, `L1/checklist.md`, and all relevant `L2`
   checklists, plus `open_ended: true`. Never split a compact 1–4 file PR into
   separate code, test, and release-note groups. However, do **not** collapse a
   PR into 1 group solely because the diff line count looks small when it spans
   **≥ 5 mixed files across core code and multiple test/doc/CI files** (e.g.,
   ≥ 2–3 core code files plus ≥ 2–3 test/doc/CI files, or ≥ 6 CI workflow/script
   files with distinct triggers/scripts): split into **2 focused groups** (core
   production logic vs tests/docs/CI compliance, or two cohesive workflow/module
   groups) so core logic never competes with test or compliance sweeps in one
   reviewer context.
2. **Peel off independent sub-fixes / unrelated modules FIRST.** Before
   grouping a large PR by rules, check whether the PR bundles unrelated or
   loosely coupled bugfixes/modules alongside a main feature (for example, an
   unrelated weight-loading fix, a standalone `patch/` update, or a separate
   subsystem). **Always peel those independent sub-tasks out into their own
   focused vertical group(s)** (implementation + directly related unit tests,
   `open_ended: true`, plus their applicable L0/L1/L2 rules) so a small
   critical fix is never buried inside a huge main-feature group.
3. **Decouple docs/release-notes into two distinct concerns on substantial PRs:**
   - **Semantic & factual cross-check (belongs WITH the core code group):**
     Include related `docs/` and `release_notes/` paths inside the core code
     group (`open_ended: true`) and assign **`general#claim-mismatch`** to the
     core code group. Docs and release notes explicitly state design intent,
     version constraints, and known hardware limitations — letting the core
     code reviewer use them to catch missing code guards or contradictions
     against the live implementation.
   - **Self-contained doc/release-note/CI L2 compliance (decoupled group):**
     Put `L2/doc-quality/checklist.md`, `L2/feature-guide/checklist.md`,
     `L2/model-tutorial/checklist.md`, `L2/release-note/checklist.md`,
     `L1#release-note`, `L1#commit-format`, and `L2/ci/checklist.md` into a
     dedicated, focused compliance group (`open_ended: false`) covering docs,
     release notes, and E2E/CI files. Do NOT bury doc/release-note/CI
     compliance inside a heavy 300+ line unit-test group where UT audits crowd
     out release-note and CI registration checks.
4. **High-coupling core → keep coupled core files together and split by
   affinity-clustered rules (`L0`, `L1`, and `L2` may all be split).**
   For the tightly coupled main feature (shared dispatch, config, metadata, or
   runner state), **do NOT tear the coupled core files apart across separate
   code groups.** Let groups **share overlapping core `paths`** and split the
   rules into balanced, focused lenses:
   - *Core execution, contracts & doc-vs-code truth (`open_ended: true`):*
     coupled core files + related `docs/` and `release_notes/`; rules =
     `general#runtime-crash`, `general#logic-boundary`,
     `general#contract-break`, `general#state-lifecycle`,
     `general#concurrency-order`, `general#silent-corruption`,
     **`general#claim-mismatch`**, NPU/arch L1 (`L1#no-item-sync`,
     `L1#no-cpu-transfer-hot-path`, `L1#patch-justified`,
     `L1#model-runner-justified`, `L1#model-registry-pattern`), and core code
     L2 checklists (`L2/model-execution/checklist.md`,
     `L2/speculative-decoding/checklist.md`).
   - *Heavy test quality & validity (`open_ended: false`, split out whenever
     unit tests are substantial, e.g., ≥ 3 test files or > 200 test lines):*
     test files + overlapping core `paths` for verifying mocks against real
     production wiring; rules = `general#test-validity`, `L1#no-bloated-ut`,
     `L1#tests-run`, plus test-specific L2 rules (e.g.,
     `L2-speculative-decoding#regression-assertion`,
     `L2-speculative-decoding#acceptance-metrics`), and optionally lightweight
     code-hygiene L1 rules (`L1#no-new-env-vars`, `L1#no-raw-dict-config`,
     `L1#top-level-imports`, `L1#no-new-globals`, `L1#no-magic-numbers`).
   - *Doc / release-note / CI L2 compliance (`open_ended: false`, when PR
     touches docs, release notes, or CI/E2E tests):* docs, release notes, and
     CI/E2E files; rules = `L2/doc-quality/checklist.md`,
     `L2/feature-guide/checklist.md`, `L2/model-tutorial/checklist.md`,
     `L2/release-note/checklist.md`, `L1#release-note`, `L1#commit-format`,
     `L2/ci/checklist.md`, `L2-speculative-decoding#ci-selection`.
   - Every Reviewer will automatically see both its own `rules` and the rules
     owned by other groups so it does not waste effort re-checking another
     group's domain.
5. **No hollow micro-groups & target budget.** For a compact PR, keep 1 group.
   For a medium/large PR, target **2–4 balanced groups** (up to the configured
   `Max groups` limit in your user message on genuinely massive multi-subsystem
   PRs). Never create a standalone group for a single tiny 10-line file when it
   belongs in a combined compliance group or the primary group.

## Rule syntax & ownership invariants (checked automatically)

- Each group has:
    - `paths`: PR changed paths this group inspects (the same path MAY appear in
    multiple groups checking different rules; paths outside the current PR diff
    are forbidden).
    - `rules`: list of entries from `manifest.knowledge_base.rule_index`. Each
    entry may be either a **checklist file path** (e.g. `"L0/general.md"`,
    `"L1/checklist.md"`, `"L2/release-note/checklist.md"`) to assign the whole
    file, or an **individual rule ID** (e.g. `"general#test-validity"`,
    `"L1#no-bloated-ut"`) for fine-grained splitting. Include L2 checklists for
    missing required artifacts too (e.g. `L2/release-note/checklist.md` for a
    user-facing PR with no fragment). Leave exemptions to the Reviewer.
    - `open_ended` (bool): whether this group owns open-ended discovery of
    unspecified defects outside all written rules on its `paths`.
- **Automatic self-check:**
  1. At most the configured `Max groups` limit from your user message.
  2. Every path in `required_paths` is covered by at least one group (the same
     path may appear in multiple groups).
  3. Every entry in `rules` is a known checklist path or rule ID from
     `rule_index`.
  4. Every `required_finding_ids` entry, open finding touching a selected/
     changed/dropped path (including renamed `old_path`), and every
     `pending_comment_keys` entry is assigned to one group.

## Write `plan.json`

Write valid JSON to the supplied output path and run the self-check. Example:

```json
{
  "pr_intent": "Return None when the requested worker index is out of range.",
  "round_context": "Initial R1 review covering 1 core file and 1 unit test.",
  "inherited_scope": "",
  "focus_reply": "",
  "groups": [
    {
      "scope": "Worker selection logic and unit tests",
      "reason": "Check index boundaries, caller contracts, and regression test coverage.",
      "paths": ["example/select.py", "tests/ut/test_select.py"],
      "rules": [
        "L0/general.md",
        "L1/checklist.md",
        "L2/model-execution/checklist.md"
      ],
      "open_ended": true,
      "finding_ids": [],
      "comment_keys": []
    }
  ],
  "collapsed_noise": []
}
```
