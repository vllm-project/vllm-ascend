# Submit a pull request

This page follows a change from a local commit to a merged pull request. The order is the order to do things in:

1. [Write the commit](#commit-messages-and-dco).
2. [Choose the title](#pr-title).
3. [Fill in the description](#write-the-pr-description), including the [release note decision](#release-note-decision).
4. [Start CI and respond to the bots](#after-you-open-the-pr).
5. Wait for the [owner approvals](#codeowners-approval-gate).

One pull request should do one thing. Smaller pull requests are reviewed faster.

Before you open it, run the local checks: `bash format.sh ci`, the unit tests that cover your change, and the new-test registration described in [Write and run tests](./testing.md).

## Commit messages and DCO

Each commit needs a `Signed-off-by:` line. It certifies that you have the right to submit the change under the [Developer Certificate of Origin](https://developercertificate.org/). Pass `-s` to `git commit` to add it. If you installed the hooks with `pre-commit install`, the hook adds the line for you.

Follow the [Conventional Commits](https://www.conventionalcommits.org/) format:

```bash
git commit -s -m "<type>: <summary>" -m "<body>"
```

The valid types are `feat`, `fix`, `perf`, `refactor`, `test`, `docs` and `chore`. CI does not check commit messages, but reviewers read them.

Keep the body short and give it three parts:

- **Problem**: when the issue occurs and how it affects users or developers. For a feature, explain which capability is missing.
- **Fix**: what this commit changes and why that addresses the problem.
- **Validation**: what you checked and the outcome, in one sentence. Mention a check that is still pending.

Put detailed accuracy and performance results in the pull request description, not in the commit message.

## PR title

Include one change-type tag in the title. The [CI title check](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/pr_test.yaml) accepts exactly these tags, case-insensitively. A title without one of them fails before any test runs.

| Tag | Use for |
| --- | --- |
| `[Feature]` | New capabilities, including new model, hardware, and operator support |
| `[Performance]` | Performance optimizations |
| `[BugFix]` | Bug fixes |
| `[Refactor]` | Refactoring that does not change behavior |
| `[Test]` | Tests |
| `[CI]` | Build or continuous integration changes |
| `[Doc]` | Documentation changes |
| `[Community]` | Community processes such as committer and code-owner nominations |
| `[Misc]` | Changes that fit none of the above. Use it sparingly |
| `[Revert]` | Revert pull requests |

A second bracketed tag may name the module, as in `[BugFix][KV Pool] Fix ...`. Tags such as `[Kernel]` or `[ModelRunner]` do not count as a change-type tag.

## Write the PR description

The [pull request template](https://github.com/vllm-project/vllm-ascend/blob/main/.github/PULL_REQUEST_TEMPLATE.md) has three sections. Fill in all of them.

### What this PR does and why we need it

Describe the change and its purpose. For a bug fix, state the symptom and when it occurs, and link the issue.

### Does this PR introduce any user-facing change

Answer with one of these two lines:

- `No — <what the change is and why users cannot observe it>`
- `Yes — release_notes/fragments/<PR number>.yaml`

The answer decides the release note. See [Release note decision](#release-note-decision).

### How was this patch tested

Report only what you ran. Write down:

- The tests you added or updated, with their file paths.
- The commands you ran and what you observed.
- The CI jobs or hardware runs that provide more evidence.
- Every check that failed, was skipped or was not run, why, and what validation is still needed.

If you added no test, say which existing tests cover the change, or why validation is still pending.

For accuracy, name the model, the dataset and its split and sample count, and the metric. Give the baseline and the pull request scores under the same evaluation settings. For performance, name the model, the NPU type and the card count, and say whether prefill and decode are colocated or disaggregated. For disaggregated serving, give the instances per side and the cards per instance. Report input and output lengths and the request concurrency, then compare the same workload and give both values, their units, and the change.

Without NPU hardware, write "CI testing only" and let CI produce the hardware evidence. Never report an NPU or performance result that you did not produce. [Choose coverage for your change](./testing.md#choose-coverage-for-your-change) lists the evidence expected for each kind of change.

### Release note decision

A release note fragment is written for users of the released wheel or Docker image. It is needed only when the change is visible to them.

Decide by writing one sentence: "Users can now ...", "Users no longer ...", or "Users should be aware that ...". It must describe what changes for someone who installs the new version.

- If you cannot write the sentence, or it only restates the diff ("refactored X", "prepared Y"), the pull request does not need a fragment. Say `No - <reason>` in the description.
- If you can, that sentence is the content of the fragment, followed by what the user needs in order to act: the exact switch, name, or migration step.

Being unsure is not a reason to add a fragment. A missing entry is hard to recover at release time, and a vague extra entry has to be checked against the pull request before it can be dropped.

To add a fragment, open the pull request first to get its number, then add `release_notes/fragments/<PR number>.yaml` in the same pull request. Use [`release_notes/TEMPLATE.yaml`](https://github.com/vllm-project/vllm-ascend/blob/main/release_notes/TEMPLATE.yaml) for the format. The categories, the text rules, and the rules for fixes and reverts of unreleased changes are in [`release_notes/README.md`](https://github.com/vllm-project/vllm-ascend/blob/main/release_notes/README.md).

## After you open the PR

A pull request is reviewed by maintainers and by bots. The bots tell you what to do next, so read their comments first when something is not moving.

### What the bots do

- **The welcome comment** lists the commands you can use and the labels that control the test scope.
- **CI Gate Status** updates the `- vLLM main:` line when a PR CI suite reports success or failure for the current commit on a PR targeting `main`. The link points to the version pinned in that commit’s `.github/vllm-main-verified.commit`. A push or review alone leaves the description unchanged. Keep the line when editing via API or CLI.
- **The gate comment** reports the current `ci-gate` verdict, why it failed, and what is missing. It is edited in place on each evaluation and updates to a success note when the gate passes.
- **The coverage comment** reports which lines of your change are covered by tests.
- **Review labels** help maintainers [find pull requests to review](#find-pull-requests-to-review). PR Create can add `first-time-contributor` when you open a PR and never removes it. CI Gate Status and PR Labeler manage `fast-track`. Neither label changes CI scheduling or merge requirements.

### Start CI

Opening or reopening the pull request starts the basic checks. For PRs targeting `main`, a push cancels the previous PR CI run without starting tests on the new commit.

- `/ci run` runs the PR gate on the latest commit, with the test scope that the labels of the pull request select. Do this after each push.
- `/ci rerun` reruns only the failed jobs, for example after a flaky failure.
- `/ci e2e <test path>` runs only the named E2E tests while you are iterating on one of them. See [Run E2E tests on a PR](./e2e_ci_test.md).

The PR author and users with triage permission or above can use these commands. [Slash Commands](../../community/slash-commands.md) lists every command with its syntax and who may use it.

### Ask for a test label

Whether the E2E suite runs on your pull request depends on a label. Only users with triage permission or above can add one.

| Label | What runs |
| --- | --- |
| None | The pre-commit checks and the recommended unit tests. E2E tests do not run. |
| `ready-precise` | The E2E tests that cover the changed lines, on NPU runners. |
| `main2main` | PRs targeting `main` run the full suite against both the verified vLLM main commit and the matched release tag. PRs targeting release branches test only the release tag. |

A pull request that changes source code cannot merge until a labeled run has passed. Source code means `vllm_ascend/`, `csrc/`, the build files, `tools/`, and the PR E2E tests under `tests/e2e/pull_request/`. A pull request that only changes the unit tests under `tests/ut/` needs no label: pre-commit and the CPU unit tests are enough. If nobody has added a label, ask for `ready-precise` in a comment. [How CI works](./ci.md) explains what each label selects and which paths count as source.

### Keep the pull request mergeable

- Resolve merge conflicts when the bot adds the `merge-conflicts` label.
- If you rename or delete a file, update [`.github/CODEOWNERS`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/CODEOWNERS) in the same pull request. An entry that points to a removed path fails the gate for every pull request.
- If a reviewer requests changes, push the fixes and reply. That review blocks the merge until the same owner reviews again. An approval, on the other hand, survives pushes, so an owner does not approve again after every commit.

## CODEOWNERS approval gate

Alongside the DCO and the CI gate, every changed file must be approved by at least one of its [CODEOWNERS](https://github.com/vllm-project/vllm-ascend/blob/main/.github/CODEOWNERS) owners before the pull request can merge.

- Any owner listed in `.github/CODEOWNERS` counts as an approver, regardless of their repository role. Owners without org membership are intentional.
- The pull request author never counts as an approver, even when listed as an owner.
- A pending "changes requested" review from any owner of a changed file blocks the merge even if another owner has approved. Address the feedback, then ask that owner to review again and approve.
- An approval stays in place until its owner withdraws it. To withdraw an approval, the owner submits a new review that requests changes. Dismissing the review does not revoke it.
- Approvals survive pushes. The repository dismisses reviews on every push, but the gate ignores dismissals, so owners do not need to approve again after each commit. An owner's latest approve or request-changes review is what counts.
- Files whose only owner is the pull request author do not need an additional approval, because a sole owner cannot approve their own change. The failure comment lists such files, so the module can gain a co-owner over time.
- Owners are cumulative down the directory tree. When a parent directory and a child directory have separate owners, for example `/vllm_ascend/model_loader` and `/vllm_ascend/model_loader/rfork/`, a change in the child needs one approval from either owner, and a "changes requested" from either owner blocks it. A more specific rule adds owners for the subtree. It does not transfer ownership away from the parent owner.
- Submitting or dismissing a review re-evaluates the gate without re-running the heavy CI jobs. Green CI results on the same commit are kept.
- The gate comment is posted by a bot that runs in the base repository, so it also works for pull requests from forks. Its **Missing owner approvals** section lists the files and the owners who can approve each one.
- The gate also checks that `.github/CODEOWNERS` is healthy. An entry that points to a deleted or renamed path fails the gate for everyone. Files without an owner yet are reported as warnings that do not block. Maintainers claim unclaimed modules over time.
- Paths marked `SKIP(owner)` in the file, for example `tests/ut/`, are deliberately unowned and do not need an approval.
- A maintainer with write permission or above can waive the approval for files with an `/ci ignore-owner [path ...]` comment. The argument names the files to waive by path, directory, or glob, not an owner's handle. A bare `/ci ignore-owner` waives the whole pull request, and `/ci ignore-owner clear` revokes it. The newest valid command replaces earlier ones, and a command from a user without write permission is ignored. The waiver persists for the lifetime of the pull request, and each waived file is reported in the gate comment. The health check cannot be waived. A waived file gets no owner review at all, so use this for small changes that a maintainer can judge directly.
- If an owner is unresponsive, contact the module's other owners or a maintainer. Maintainers can merge with an admin override in exceptional cases.

The check logic lives in [`.github/workflows/scripts/codeowner_gate.py`](https://github.com/vllm-project/vllm-ascend/blob/main/.github/workflows/scripts/codeowner_gate.py), with its tests in `test_codeowner_gate.py` next to it. Run them with `pytest .github/workflows/scripts/test_codeowner_gate.py`. The `cpu-ut` CI partition only covers `tests/ut`.

## Submission checklist

- [ ] The title contains a change-type tag from the [list above](#pr-title).
- [ ] Every commit has a `Signed-off-by:` line.
- [ ] `bash format.sh ci` passes.
- [ ] The description answers the release note question and reports the tests that were run.
- [ ] A new test file is registered as described in [Write and run tests](./testing.md).
- [ ] `.github/CODEOWNERS` is updated if the change renames or deletes a file.
- [ ] `/ci run` was commented after the last push.
- [ ] A maintainer has been asked for a test label if the change touches source code.

## Find pull requests to review

Use these searches to filter the GitHub pull request list.

- `is:pr is:open label:first-time-contributor` finds contributors who may need extra guidance. When a PR opens, including a draft, the bot adds this label if the author is human and has no merged PRs in this repository.
- `is:pr is:open label:fast-track` finds PRs to review first. Authors qualify if they have at least five merged PRs in this repository or if the current head commit is newer than the latest review by another person. The check ignores bot reviews and who pushed the commit.

Authors on `FAST_TRACK_ALLOWLIST` need at least one merged PR in this repository and can skip the review follow-up check. All other checks still apply. `FAST_TRACK_DENYLIST` blocks automatic `fast-track` labeling even for authors on the allowlist.

The PR must also be out of draft, have no known merge conflicts and come from a returning contributor. When CI reports results for the current commit, CI Gate Status adds `fast-track` to qualifying PRs if all tests selected by the current labels pass. Owner approval can still be pending. A failure in those tests removes `fast-track`. PR Labeler also removes it on a new push or a merge conflict. A request for changes alone leaves it in place.

If a person adds or removes either label, the bot leaves that label under manual control for the rest of the PR.
