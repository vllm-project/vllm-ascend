# Editing agent instructions

> Read this before editing `AGENTS.md`, a client instruction file or a skill.

## How agents find instructions

Start with the [root `AGENTS.md`](https://github.com/vllm-project/vllm-ascend/blob/main/AGENTS.md). It contains project-wide rules and a **Domain-specific instructions** table. Follow every row that applies to the task.

For example, every PR needs a release note decision. The root checklist reminds the agent to make that decision. `release_notes/AGENTS.md` explains when to write a fragment and what to put in it.

## When not to add a rule

- **Agents already do it.** Test with a prompt first. If the agent behaves correctly without the rule, don't add it.
- **One-off incident.** If a test, lint rule or CI check can catch the mistake, add that check.
- **Already covered elsewhere.** Search the root and module guides first. Link to the existing rule.
- **Conflicting instructions.** If two rules disagree, resolve the conflict before adding another.
- **Tool documentation.** Link to the pytest or Ruff docs instead of copying them into `AGENTS.md`.

## Where content belongs

| Scope | File |
| --- | --- |
| Project-wide rules and links to module guides | `AGENTS.md` |
| Rules specific to a module and its subdirectories | `<module>/AGENTS.md` |
| Detailed instructions and design decisions | [Contributor guides](./index.md) and [design documents](../Design_Documents/index.md) |
| Multi-step workflows such as model adaptation and release management | `.agents/skills/<name>/SKILL.md` |
| Checks an AI reviewer can verify from the diff and source | [AI review checklists](../../community/ai-review.md#knowledge-base-maintenance) |

AI review checks proposed instructions against the trusted rules in `.github/agent-review/L2/agent-instructions/checklist.md`. It treats the instructions in the PR as changes to review.

## What makes a good module guide?

Add what agents can't infer from the code or public docs. Be specific about which files to change, in what order and how to check the result.

For example, “Register the test in CI” leaves the agent guessing which files to edit. Give it the steps that are easy to miss.

> For a new file under `tests/e2e/pull_request/`, add a routing entry to the manifest `e2e_runners.yaml` and an estimate to `estimated_times.yaml`. If the test runs only on A5, declare the A5 partition matching its card count (`a5-1`, `a5-2` or `a5-4`) in the manifest; to include it in the curated A5 suite, also append its path to `curated_tests.a5` in `test_config.yaml`. See [Add a test to the PR suite](./testing.md#add-a-test-to-the-pr-suite).

### Adding or moving a guide

1. **Start with the nearest guide.** Add a child `AGENTS.md` when several rules apply only to one part of a module. The parent rules still apply.
2. **Link it from the root.** Add or update the relevant row in **Domain-specific instructions**. Keep the list of module guides in that table only.
3. **Include callers.** Describe the behavior the guide covers, including changes outside the module. For example, a developer can change Triton warmup in an attention backend without touching `ops/`.
4. **Check what moved.** Preserve conditions, exceptions, examples and validation steps. Update relative links from the new file's directory. Explain any intentional policy change in the PR.
5. **Check ownership.** Every new `AGENTS.md` must have an owner in [CODEOWNERS](./pull_requests.md#codeowners-approval-gate). If the directory has no owner or the guide needs a different one, add the file under `# Agent`.

## CLAUDE.md and other clients

Keep a single `CLAUDE.md` at the repository root. It imports the root `AGENTS.md` with `@AGENTS.md` and tells Claude Code to read each `AGENTS.md` along the path to the file it edits or reviews.

The root `GEMINI.md` and `.github/copilot-instructions.md` also direct agents to the root guide and the relevant module guides. When you add a module guide, update the task table in the root `AGENTS.md`. The client files already cover new modules.

## Skills

Skills live in `.agents/skills/<name>/`. See the [model adapter and release skills](https://github.com/vllm-project/vllm-ascend/blob/main/.agents/README.md) for examples.

- In the `SKILL.md` front matter, match `name` to the directory name. Use `description` to say what the skill does and when to use it.
- Keep the main steps in `SKILL.md`. Move long examples and troubleshooting notes into `references/` and link them from the relevant step.
- Link the skill from the guide that tells the agent when to use it.
- To use these skills with Claude Code, copy `.agents/skills` to `.claude/skills` locally.

## Keeping guides short

There is no fixed line limit. If the next step gets lost in background material, move that material to a linked document.

- Prefer a short example over a long explanation.
- Merge related bullets into one rule. Keep exceptions next to the rule they qualify.
- Link to the source of a changing value, such as a dependency version. A copied value goes stale.
- When you add a rule, check the surrounding text for outdated or repeated advice.

## Change checklist

- [ ] **Needed?** Can you name a task the agent would get wrong without this change?
- [ ] **Right file?** Does the rule apply to the whole project or just one module?
- [ ] **Consistent?** Did you check parent and child guides for conflicts and duplication?
- [ ] **Easy to find?** Can the agent reach the guide from the root, even when only a caller changes?
- [ ] **Who maintains it?** Does `.github/CODEOWNERS` cover every new `AGENTS.md` through a file or directory rule?
- [ ] **Links working?** Did you check relative paths, heading anchors and client entry points?
- [ ] **Tested?** In a fresh session, try the task without naming the guide. For a module guide, try it from both the root and the module directory.
- [ ] **Unrelated tasks unaffected?** For example, a spelling fix should never trigger operator benchmarks.
- [ ] **Ready for review?** Run the [local checks](./code_style.md) and report what you tested and any gaps in the PR.
