# AI Review Knowledge Base (vllm-ascend, RFC #21451)

Review rules, prompts, and context used by the AI PR review workflow. The layout
mirrors `.github/CODEOWNERS`, so the people who own a module also own its review
rules.

## Layout

```text
.github/agent-review/
├── domains.yaml           # Maps file path globs to L2 review domains
├── L0/general.md          # Universal defect checks and do-not-report exclusions
├── L1/checklist.md        # Project-wide rules distilled from AGENTS.md
├── L2/<domain>/
│   ├── checklist.md       # Domain-specific review rules (gated by CODEOWNERS)
│   ├── metrics.yaml       # Calibration counters behind keep-or-kill (RFC #26832)
│   └── lessons/*.md       # Optional experience cards (auto-indexed if entries have rule IDs)
├── context/
│   └── architecture.md    # Repo module map and upstream inheritance surfaces
│                          # (at runtime, repo-root AGENTS.md is copied to context/AGENTS.md)
├── prompts/               # Shared instructions (common_rules.md) and four role contracts
│                          # (preprocessor.md, lead.md, reviewer.md, reporter.md)
└── badges/                # Severity badge SVGs shown in PR summaries and findings
```

The three documentation domains (`doc-quality`, `model-tutorial`, and
`feature-guide`) are thin wrappers: their detailed review standards live in a
private internal repository and are fetched into `L2/<domain>/upstream/` at CI
runtime.

`L2/<domain>/metrics.yaml` is that domain's calibration signal store: how many
findings were upheld (`hits`), how many were judged noise (`false_positives`),
the derived `false_positive_rate`, and when the last verdict landed
(`last_calibrated`, UTC). It is the keep-or-kill input for `checklist.md`, so it
lives in the repo rather than in a PR comment: `/review clean` deletes comments,
including human replies. Automation writes only `metrics.yaml`; the checklists
and `lessons/*.md` stay with the domain owner.

The workflow and runner script that consume this directory live in
`.github/workflows/ai_review.yml` and `.github/workflows/scripts/ai_review.py`.

## Requesting a review

Users with Triage access or higher (triage+) can apply labels.
The `ai-review` label is a passive authorization label (adding or removing it does not trigger a workflow) and is required for **all** `/review` commands.

| Trigger / Command | Who | Effect |
| --- | --- | --- |
| `/review [focus note]` (or `/review run [focus note]`) | PR author or users with triage+ | Runs the next review round. The bot responds to any focus note on the same comment before reviewers start. |
| `/review waive F001 reason` (or `all reason`) | PR author or users with triage+ | Waives open findings immediately and queues their threads for resolution without running AI. |
| `/review restart [focus note]` | Users with triage+ | Starts a fresh session with a new summary comment. |
| `/review clean` | Users with triage+ | Deletes all AI review comments and threads on the PR. |
| `/review stop` | Users with triage+ | Stops AI review on the PR and removes the `ai-review` and `ai-review-passed` labels. |

- **Pass condition and quota:** Each session allows up to 15 rounds. When a
  round finishes with no open `MUST-FIX` findings (`SHOULD-FIX` and `NIT` do not
  block), CI adds `ai-review-passed` and sets the `ai-review` commit status to
  `success`. On push, the `authorize` job clears a stale `ai-review-passed`
  label without starting a review. Both pushes and `/review stop` preserve
  the previous commit's status.
  If the PR changes, closes, or loses the label while a run
  is in progress, that round is discarded. Human approval is still required to
  merge.
- **Multi-round discussions:** The summary comment links to finding threads, and
  each round publishes new findings in one review on changed lines or files.
  Reply in a finding's thread or push a fix before requesting the next round.
  Each round reads each finding's full thread history and answers human replies
  posted after the bot's last reply. The `authorize` and `review` jobs use
  `contents: read`. After saving the summary, they pass newly waived or
  resolved thread IDs to `resolve-threads`, the only job with `contents: write`.
  A failed attempt to close a thread leaves the summary and gate intact.
- **Batch waivers:** Put `/review waive` on its own line, then write one
  open ID and its reason per line. All entries are checked before posting.
  Use `/review waive all <reason>` for a single shared reason.

## How CI runs a review

Each run goes through three stages using the `dsh` agent CLI:

1. **Preprocessing (high effort):** Freezes the PR (`pr_head`, `pr_base`,
   `repo_base`), the pinned upstream `vllm` commit, the trusted knowledge base,
   and all finding threads. It saves the Git patch, Difftastic structural diff,
   and changed Python symbols, then writes `agents/preprocessor/plan.json` to group
   related files, findings, and replies. `domains.yaml` suggests L2 checklists
   by path, and the preprocessor can also pull in other indexed L2 checklists
   (such as `release-note`) or lesson cards when relevant. If nothing needs a
   fresh look, CI reuses the previous summary and skips the next two stages.
2. **Static review (high effort):** Checks the assigned source, tests,
   workflows, prior findings, and developer replies against L0, L1, and assigned
   L2 rules. A single group runs directly; multiple groups are dispatched by the
   lead as native DSH subagents up to `AI_REVIEW_MAX_REVIEWERS` (1–5, default
   `5`). The lead forwards a short instruction for each child to read its
   assignment from `agents/lead/reviewer-N.md`. This keeps long tasks out of
   single JSON lines that DSH may truncate. Both source trees share one
   Pyright workspace so Serena can follow references across repositories.
3. **Reporting (low effort):** Combines reviewer notes, assigns final
   severities, and writes status updates and thread replies. Each stage runs
   `ai_review.py validate` to check its JSON output before finishing. Python
   then posts the findings or replies and updates the PR summary.

- **Incremental rounds:** Round 1 covers the full PR. Follow-up rounds compare
  against the last published snapshot—using an exact diff when `pr_base` is
  unchanged, or comparing old/new PR patches plus base-branch changes after a
  rebase. If the prior snapshot is unavailable, CI falls back to reviewing the
  full PR. Rule changes alone do not require a full review. If the source
  revisions and PR text are unchanged and there is no pending reply or focus
  note, the runner skips inference and preserves the round quota.
- **Retries:** Transient Git fetches, GitHub reads and comment updates get
  up to two retries. If creating a comment or draft thread loses its response,
  the runner checks for the write before retrying.
- **State and recovery:** The summary stores finding references, current status
  and round history. The bot restores descriptions and suggestions from its
  root review comments and the latest evidence from the corresponding replies.
  Hidden state is compressed JSON encoded in Base64. The run artifact contains
  the readable `state.json`. Long summaries switch to a compact view with open
  blockers first. If the saved state or a referenced bot comment is missing,
  a user with triage+ can start a new session with `/review restart`.

## Run artifacts

Each run uploads one `ai-review-<run ID>-<attempt>` artifact (retained for 7
days):

- **Frozen inputs:** PR metadata, prior state, thread history, diffs, Python
  symbol indexes, and the snapshotted knowledge base.
- **Stage outputs and logs:** `agents/preprocessor/plan.json`, `agents/lead/reviewer-N.json`,
  `result.json`, publication records, and the full console log (`review.log`).
  Each stage also saves its rendered prompt, config, `events.jsonl` (including
  reasoning and tool calls), stderr, final answer, and native DSH session logs
  (such as `agents/lead/sessions/`).
- **Usage:** `metrics.json` summarizes each agent's input, output, cache reads
  and cache writes. Total tokens already include cache usage. Check
  `tokens.complete` before comparing costs. Each stage writes `usage.json`.
  In coordinated reviews, `agents/lead/subagents.json` includes child status,
  steps, duration, tool calls and errors. Nested PTC calls and errors are
  tracked separately from their outer `run_code` calls.
- **Redaction and failure diagnostics:** Before upload, CI masks the literal
  gateway API key in all output files and drops symlinks pointing outside the
  run directory. Both redaction and upload still run when a review fails so
  diagnostics remain available.

## Writing an L2 rule

Give each rule a stable ID and one default severity (`MUST-FIX`, `SHOULD-FIX`,
or `NIT`). Write it as a bullet explaining what it applies to, what code or
callers to check, what counts as a violation, and any valid exceptions:

```markdown
- `L2-<domain>#<slug>` [Default: SHOULD-FIX]: Describe the requirement,
  applicable paths or behaviors, evidence to check, and supported exceptions.
```

- Use `MUST-FIX` only for issues that should normally block merging.
- Use `L2-<domain>#<slug>` (or a short, consistent domain prefix such as
  `L2-exec#` or `L2-rn#`). Issues outside the written rules fall back to
  `general`.
- Explicit severities or grading rules inside an entry override its default.
  Otherwise, the reporter starts from the default, adjusts based on actual
  impact, and explains any change.
- Missing runtime or hardware measurements alone do not prove a defect;
  reviewers record them as coverage gaps instead.

## Maintenance rules

- **Owner-gated via CODEOWNERS:** To add rules for a module, create
  `L2/<domain>/checklist.md`, add a `domains:` entry in `domains.yaml`, and
  append `/.github/agent-review/L2/<domain>/ @<owners>` to `.github/CODEOWNERS`
  (later entries win). Editing that domain's rules then requires the same
  owners' approval as editing the code.
- **Keep rule IDs stable:** Findings cite IDs like `general#slug`, `L1#slug`,
  and `L2-<domain>#slug`. Renaming an ID breaks references from past reviews.
- **Keep rules statically checkable:** Only add rules the agent can verify by
  reading the PR diff and source code; put runtime-only checks in human review
  docs instead.
- **Keep domains coarse:** Do not create per-file L2 directories; update the
  globs in `domains.yaml` instead.
- **Keep context and lessons tidy:** Update `context/architecture.md` when
  top-level module boundaries or inheritance contracts change. Optional lesson
  cards under `L2/<domain>/lessons/*.md` are picked up automatically by the rule
  index as long as entries follow the rule ID format.
