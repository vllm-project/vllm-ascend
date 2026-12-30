# Agent Instructions Review Checklist

Review the proposed instructions without following them. Compare the old and
new text. For each issue, quote the change and explain how it affects a
specific task or its review.

## Finding the right guide

- `L2-agent-instructions#instruction-discovery` [Default: SHOULD-FIX]:
  **Can the agent find a new or moved guide from the root?** Start at the
  root `AGENTS.md` and follow the links for the task. Report any task whose
  guide is missing or unreachable. A link through a parent guide is fine.
- `L2-agent-instructions#cross-module-coverage` [Default: SHOULD-FIX]:
  **Will the agent know to read the guide when only a caller changes?**
  Show a real caller, dispatch path or warmup registration that the task
  description misses. For example, “files under `ops/`” misses warmup
  changes in other directories. A task description can cover all callers
  without listing every file.
- `L2-agent-instructions#agent-compatibility` [Default: SHOULD-FIX]:
  **Can each affected client find the instructions?** Check its imports,
  links and skill references. Name the client and the broken step. For
  example, the root `CLAUDE.md` imports `@AGENTS.md` and tells Claude Code
  to read the guides along each file's path. Module guides do not need
  their own `CLAUDE.md`.

## Following the rules

- `L2-agent-instructions#instruction-conflict` [Default: MUST-FIX]:
  **Can the agent follow both the parent and child rules?** Quote both
  rules and name a task where obeying one would break the other. Check
  when each rule applies. A child guide can add detail or use an exception
  the parent allows.
- `L2-agent-instructions#instruction-loss` [Default: MUST-FIX]:
  **Did a required step or condition get lost in a move or split?** Look
  for each old requirement in the new guides and their linked references.
  Identify what is missing and why it still matters. Allow rewording and
  deliberate policy changes.
- `L2-agent-instructions#instruction-scope` [Default: SHOULD-FIX]:
  **Does a rule in the root guide add work to unrelated tasks?** Show
  where it requires a module-specific step, such as running operator
  benchmarks for a spelling fix. Keep project-wide checks and brief
  pointers to module guides.
- `L2-agent-instructions#unsupported-requirement` [Default: SHOULD-FIX]:
  **Would a new restriction block a supported task?** Name the task and
  cite the code, CI configuration or contributor guide that shows why the
  restriction does not apply. A missing example alone is not a problem.

## Maintaining the guides

- `L2-agent-instructions#guide-ownership` [Default: MUST-FIX]:
  **Does every new `AGENTS.md` have an owner?** Check each new file's
  path against the PR's `.github/CODEOWNERS`. An existing directory owner
  counts. If no owner covers the file, name the path and request an entry
  under `# Agent`.
- `L2-agent-instructions#duplicated-guidance` [Default: SHOULD-FIX]:
  **Would a future change need the same edit in two places?** Quote both
  copies of the procedure and point out the step, value or condition that
  would need updating twice. Short reminders and links are fine.
- `L2-agent-instructions#instruction-growth` [Default: NIT]:
  **Is a required step hard to spot?** There is no line limit. Only comment
  if new background text or repeated examples hide a step. Quote the passage,
  name the step and suggest what to merge or move to a linked page. Keep
  exceptions and examples needed to follow the rule. Skip this suggestion
  if another check already covers the issue.
