# AI Code Review

The AI review agent provides deep, on-demand code review for pull requests. It complements — never replaces — human review: first-pass screening (CODEOWNERS routing, gemini-code-assist comments) and CI run automatically on every PR, while the AI review agent handles the deep rounds that a reviewer explicitly requests. The agent can never approve or merge; its verdict is advisory input for the human reviewer.

The mechanism was proposed in [RFC #21451](https://github.com/vllm-project/vllm-ascend/issues/21451).

## How it works, end to end

```text
user with triage+ applies "ai-review" label (passive authorization, 0 runs)
        │
        ▼
author or triage+ comments /review [focus]
        │
        ▼
freeze PR, last published snapshot and pending discussion replies
        │
        ▼
preprocessor groups changes → reviewers inspect code → reporter grades evidence
        │
        ▼
first round: post summary → publish findings → fill in discussion links
later rounds: publish findings and replies → update the existing summary
        │
        ▼
new top-level /review comment ──► next round
```

### Requesting a review

- Users with Triage access or higher (triage+) add the `ai-review` label to authorize AI review on the PR. Adding or removing the label alone does **not** trigger a workflow run.
- Once the `ai-review` label is present, the PR author and users with triage+ can request reviews (`/review [focus]` or `/review run [focus]`) and waive findings (`/review waive <ID|all> <reason>`). Users with triage+ can restart a review (`/review restart [focus]`), delete review comments (`/review clean`), or stop AI review (`/review stop`, which removes the `ai-review` and `ai-review-passed` labels). All `/review` commands require the `ai-review` label.
- GitHub Actions shows progress while the agents work. The bot posts the round summary after the reporter finishes.

### Review rounds

The workflow freezes the current PR, the pinned upstream source and developer
replies. The first round reviews the full PR. In later rounds the preprocessor
compares the new evidence with the last successfully published review and
identifies the scope whose previous coverage still applies. After a rebase
it also considers changes on the base branch. If the old Git objects are
unavailable, the next round uses the current full diff and the saved findings.

The preprocessor groups related paths, historical findings and developer
replies by the evidence needed to investigate them. Several replies about
one guard can share a reviewer. Independent questions can go to different
reviewers even when the round contains only replies. A single group goes
directly to a reviewer. Multiple groups go to native reviewers, with up to
five active by default and the remaining groups dispatched as slots open.
The reporter reconciles the review agents' evidence and assigns final severities. The review reads source, tests and
workflow files statically. It does not run tests or wait for CI results.

### Documentation changes

When the current PR diff changes either root README (`README.md` or `README.zh.md`), Markdown in `docs/`, `vllm_ascend/ops/triton/docs/`, or `vllm_ascend/ops/tilelang/docs/`, or Chinese translations in `docs/source/locale/zh_CN/LC_MESSAGES/`, the agent reviews the documentation against internal standards and reports documentation findings alongside code findings in the same round.

If you withdraw a documentation change, reply with the reason in the finding discussion. The agent can mark that finding `resolved` after verifying the affected content was withdrawn. If you moved the content and the problem persists, the finding stays open.

### Multi-round interaction and termination

The first summary appears after inference and before the first review threads.
The bot posts each round's new findings together in a single review. Later
rounds update the same summary. Open findings are visible immediately.
Resolved findings, waivers and round history normally appear in expandable
tables. Long summaries switch to a compact view with open blockers first.
The review threads retain the details. Keep the bot's comments intact so
the next round can restore its history. If a required comment is missing,
a user with triage+ can start over with `/review restart`.
During a run or after a failure, the board shows a status message
and retains the last published review. The Actions artifact contains stage
outputs. **Review passed** means no `MUST-FIX` remains open.

| Event | Effect |
|---|---|
| PR author or user with triage+ comments `/review [focus note]` (or `/review run [focus note]`) | The preprocessor explains on the command what it will recheck or why it declined the request. The round also processes mandatory changes and pending replies. Requires the `ai-review` label. |
| PR author or user with triage+ comments `/review waive F003 reason` or `/review waive all reason` | Immediately waive one or all open finding IDs (reason required) and update the summary without running AI. Update the gate if the reviewed commit is still current. Requires the `ai-review` label. |
| User with triage+ comments `/review restart [focus note]` | Ignore prior state, run a fresh full review from Round 1 and publish a new summary comment. Requires the `ai-review` label. |
| User with triage+ comments `/review clean` | Remove all AI review comments and threads on this PR and clear `ai-review-passed`. Requires the `ai-review` label. |
| User with triage+ comments `/review stop` | Stop AI review on this PR and remove `ai-review` and `ai-review-passed`. Requires the `ai-review` label. |
| No `MUST-FIX` remains open | Apply `ai-review-passed` and set commit status to `success`. |
| A contributor pushes a new commit | Clear the previous commit's `ai-review-passed` label. Comment `/review` to request a new round. |

A plain `/review` skips inference and preserves the quota when the source revisions and PR text are unchanged and there are no pending replies. Add a focus note to request another check.

To waive several open findings with different reasons, put the command on its own line. The bot validates all IDs and reasons before posting any replies.

```text
/review waive
F001 The caller already checks this condition.
F004 This version is outside the supported range.
```

Waived IDs stay archived in the PR summary after a push. Before reporting a new problem, the agent consults the waiver list to avoid repeating a behavior and impact the reviewer already accepted. A distinct defect or an impact outside the waiver can receive a new ID, even on the same line.

The summary shows counts by severity and a linked round history. Open a finding
to see the original problem, evidence and suggested fix. Each finding's full
thread conversation is supplied to the agents; any human replies posted after
the bot's last reply are answered in the next round. New findings appear on a
changed line or directly on a changed file. A missing companion change is
discussed at the change that requires it. The bot posts the evidence or waiver
reason and updates the summary. A separate job then closes the threads for
newly fixed or waived findings. If GitHub refuses, the decision still stands
and you can resolve the thread manually. Previously closed threads that a
person reopens are left available for discussion.

Each PR allows one running review job and one pending job. When another authorized request enters a full queue, it replaces the pending job.

## For PR authors

1. Ask someone with triage+ access to apply the `ai-review` label to your PR (passive authorization; does not start a run by itself).
2. Comment `/review` (or `/review <focus>`) to start Round 1, then follow a finding link in the summary to read its evidence and reply in that discussion.
3. Push your fixes and submit a separate top-level `/review` comment to request the next round.
4. Everything is optional: without the label your PR flow is unchanged.

## Knowledge base maintenance

The review rules live in `.github/agent-review/` and follow the project's ownership model — the people who own a module own the review rules for it:

```text
.github/agent-review/
├── prompts/               # shared rules and four role contracts
├── context/architecture.md # module map and inheritance contracts
├── L0/general.md          # general defect and evidence criteria
├── domains.yaml           # coarse path-glob → domain registry (maintainers)
├── L1/checklist.md        # cross-domain global rules (maintainers)
├── L1/principles.md       # three-step review logic chain (purpose → implementation → architecture)
├── L1/reviewer-rules.md   # reviewer-experience rules (L1#rb-*)
└── L2/<domain>/           # one directory per domain, owned by that
    └── checklist.md       #   domain's CODEOWNERS owners
```

- **Ownership is enforced by CODEOWNERS.** Each `L2/<domain>/` directory gets one CODEOWNERS entry naming that domain's owners (later entries win over the `/.github` wildcard). Editing a domain's rules then requires those owners' approval — the same gate as editing the code itself.
- **Updating rules** is an ordinary PR against the checklist file. Changes are effective for the next review round; there is no deployment step.
- **Adding a domain** takes three steps: create `L2/<domain>/checklist.md` with stable rule IDs (`L2-<domain>#slug`), add a coarse glob entry to `domains.yaml`, append the CODEOWNERS entry. Keep domains coarse — per-file directories are explicitly avoided.
- **Rule discipline**: rule IDs are stable API (findings cite them); every rule must be decidable from the diff and repository files (things needing test runs or hardware belong to human review); explicitly exclude what the agent should not report.

## Components

| Path | Role |
|---|---|
| `.github/workflows/ai_review.yml` | command authorization, pass label cleanup on push, review and thread resolution on the self-hosted CPU pool |
| `.github/workflows/scripts/ai_review.py` | authorization, source collection, agent stages, publication and artifact files |
| `.github/workflows/dockerfiles/Dockerfile.ai-review` | preinstalled agent image (Node + dsh CLI + uv/Serena/Pyright) |
| `.github/workflows/_schedule_ai_review_image_build.yaml` | image build workflow (Dockerfile changes or manual dispatch) |
| `.github/agent-review/` | instructions, knowledge base, domain registry |
