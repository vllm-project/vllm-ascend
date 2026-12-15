# AI Code Review

The AI review agent provides deep, on-demand code review for pull requests. It complements — never replaces — human review: first-pass screening (CODEOWNERS routing, gemini-code-assist comments) and CI run automatically on every PR, while the AI review agent handles the deep rounds that a reviewer explicitly requests. The agent can never approve or merge; its verdict is advisory input for the human reviewer.

The mechanism was proposed in [RFC #21451](https://github.com/vllm-project/vllm-ascend/issues/21451) and is currently in a **gray release** (limited reviewers, opt-in per PR).

## How it works, end to end

```text
reviewer applies "ai-review" label
        │
        ▼
workflow checks the reviewer's allowlist membership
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
new top-level /ai-review comment ──► next round
new push ──► ai-review-passed revoked
```

### Triggering and the gray-release gate

- An operator listed in `.github/agent-review/allowlist.txt` can start a review by applying the `ai-review` label to a PR. If the PR has no summary yet, the bot posts a usage guide and starts Round 1. If a summary already exists, reapplying `ai-review` only resets the round quota without running AI. If an unlisted person applies the label, the bot posts a notice and removes it.
- Once enabled, the PR author and listed operators can request reviews (`/ai-review`) and waive findings (`/ai-review-waive`). Listed operators can also run `/ai-review-restart` to start a fresh session with a new summary, or `/ai-review-clean` to remove all AI review comments on the PR. To join the pilot, comment on RFC #21451.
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
an allowlisted operator can start over with `/ai-review-restart`.
During a run or after a failure, the board shows a status message
and retains the last published review. The Actions artifact contains stage
outputs. **Review passed** means no `MUST-FIX` remains open.

| Event | Effect |
|---|---|
| PR author or allowlisted operator comments `/ai-review [focus note]` | The preprocessor explains on the command what it will recheck or why it declined the request. The round also processes mandatory changes and pending replies. |
| Author pushes a commit | Revoke `ai-review-passed`. The next `/ai-review` considers the changes since the last published review. |
| PR author or allowlisted operator comments `/ai-review-waive F003 reason` or `/ai-review-waive all reason` | Immediately waive one or all open finding IDs (reason required), resolve their threads and update the summary and gate without running AI. |
| Allowlisted operator comments `/ai-review-restart [focus note]` | Ignore prior state, run a fresh full review from Round 1 and publish a new summary comment. |
| Allowlisted operator comments `/ai-review-clean` | Remove all AI review comments and threads on this PR and clear `ai-review-passed`. |
| Someone removes `ai-review` | Remove `ai-review-passed` and preserve the existing commit status and history. |
| No `MUST-FIX` remains open | Apply `ai-review-passed` and set commit status to `success`. |
| Round quota exhausted (15 rounds) | An allowlisted reviewer can remove and reapply `ai-review` to reset the quota without running AI or losing existing findings. |

A plain `/ai-review` skips inference and preserves the quota when the source revisions and PR text are unchanged and there are no pending replies. Add a focus note to request another check.

To waive several open findings with different reasons, put the command on its own line. The bot validates all IDs and reasons before posting any replies.

```text
/ai-review-waive
F001 The caller already checks this condition.
F004 This version is outside the supported range.
```

Waived IDs stay archived in the PR summary after a push. Before reporting a new problem, the agent consults the waiver list to avoid repeating a behavior and impact the reviewer already accepted. A distinct defect or an impact outside the waiver can receive a new ID, even on the same line.

The summary shows counts by severity and a linked round history. Open a finding
to see the original problem, evidence and suggested fix. Each finding's full
thread conversation is supplied to the agents; any human replies posted after
the bot's last reply are answered in the next round. New findings appear on a
changed line or directly on a changed file. A missing companion change is
discussed at the change that requires it. The bot replies with the evidence or
waiver reason before resolving the affected thread. Previously closed threads
that a person reopens are left available for discussion.

Each PR allows one running review job and one pending job. When another authorized request enters a full queue, it replaces the pending job.

## For PR authors

1. When you want a deep review, ask an allowlisted reviewer to apply the `ai-review` label to your PR.
2. Follow a finding link in the summary to read its evidence and reply in that discussion.
3. Push your fixes and submit a separate top-level `/ai-review` comment to request the next round.
4. Everything is optional: without the label your PR flow is unchanged.

## Knowledge base maintenance

The review rules live in `.github/agent-review/` and follow the project's ownership model — the people who own a module own the review rules for it:

```text
.github/agent-review/
├── prompts/               # shared rules and four role contracts
├── context/architecture.md # module map and inheritance contracts
├── L0/general.md          # general defect and evidence criteria
├── allowlist.txt          # operators who can start reviews and use bot commands
├── domains.yaml           # coarse path-glob → domain registry (maintainers)
├── L1/checklist.md        # cross-domain global rules (maintainers)
└── L2/<domain>/           # one directory per domain, owned by that
    └── checklist.md       #   domain's CODEOWNERS owners
```

- **Ownership is enforced by CODEOWNERS.** Each `L2/<domain>/` directory gets one CODEOWNERS entry naming that domain's owners (later entries win over the `/.github` wildcard). Editing a domain's rules then requires those owners' approval — the same gate as editing the code itself.
- **Updating rules** is an ordinary PR against the checklist file. Changes are effective for the next review round; there is no deployment step.
- **Adding a domain** takes three steps: create `L2/<domain>/checklist.md` with stable rule IDs (`L2-<domain>#slug`), add a coarse glob entry to `domains.yaml`, append the CODEOWNERS entry. Keep domains coarse — per-file directories are explicitly avoided.
- **Rule discipline**: rule IDs are stable API (findings cite them); every rule must be decidable from the diff and repository files (things needing test runs or hardware belong to human review); explicitly exclude what the agent should not report.

During the gray release, maintainer feedback on the agent's inline comments (agree/disagree/corrections) is the main input for checklist iteration. Collect it and land checklist updates in small weekly batches rather than one change per finding.

## Components

| Path | Role |
|---|---|
| `.github/workflows/ai_review.yml` | trigger orchestration (label / comment / push), gates, agent job on the self-hosted CPU pool |
| `.github/workflows/scripts/ai_review.py` | authorization, source collection, agent stages, publication and artifact files |
| `.github/workflows/dockerfiles/Dockerfile.ai-review` | preinstalled agent image (Node + dsh CLI + uv/Serena/Pyright) |
| `.github/workflows/_schedule_ai_review_image_build.yaml` | image build workflow (Dockerfile changes or manual dispatch) |
| `.github/agent-review/` | instructions, knowledge base, allowlist, domain registry |
