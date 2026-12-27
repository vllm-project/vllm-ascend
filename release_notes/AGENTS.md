# Release Notes

Every PR with a user-facing change must ship a release note fragment in the same PR. The
fragment is written for users of the released wheel or Docker image, not for reviewers:
a reader who never sees the diff should be able to tell what changed for them and whether
they need to do anything.

**Write a fragment for**: new models, hardware, or operators; new features; changes to
user-facing APIs, parameters, environment variables, or configuration; breaking changes,
deprecations, and default behavior changes; dependency and toolchain updates (CANN,
TorchNPU, Triton-Ascend, vLLM alignment); performance improvements; and bug fixes users
could have hit (hangs, OOM, wrong outputs, broken metrics).

**Do not write a fragment for**: internal refactors, code moves, logging and typing
cleanups; tests, CI, build scripts, development tooling; documentation typo fixes and
small edits (guides for brand-new scenarios are the exception, category `documentation`);
and plumbing for future features that is still invisible to users. If the only honest
sentence is "refactored X" or "prepared Y for Z", users cannot observe the change — no
fragment.

**How to write the text** (full rules and examples in
[release_notes/README.md](README.md#writing-the-text)):

- Say what the user gets, not what the code does. Name user-facing switches exactly (env
  vars, config keys, CLI flags); skip file, class, and kernel-level narration.
- Name model components the way the model's user docs do (tutorial, support matrix); a
  name that exists only in the source tree is narration — say what the deployment gets
  instead.
- Performance entries: state what was done — components named as the model's docs name
  them — then what it achieved (measured metric and magnitude with its conditions, or the
  concrete user-visible mechanism when there is no benchmark). Never invent numbers; an
  effect within the benchmark's run-to-run variance gets no entry.
- Length is a hard ceiling: one to three short sentences per entry; longer means split the
  entry or cut the scope. A default change (a port, a pool size, numeric outputs) gets its
  own `config` or `breaking` entry, never a clause inside a performance or feature entry.
- Breaking and config entries: old behavior → new behavior, the exact switch, the
  migration step, and what happens if the user does nothing.
- Bug fixes: the user-visible symptom and when it occurs, not the internal root cause.
- The unit of a release note is the net change relative to the previous release. A fix for
  a bug **already shipped in a released version** needs a `bugfix` fragment; a fix for a
  bug that never reached a released artifact needs no fragment of its own. A revert of a PR
  merged after the last release needs no fragment either. In both unreleased cases, remove
  the cancelled PR's not-yet-archived fragment in the fix/revert PR. See
  [release_notes/README.md](README.md#changes-that-cancel-out-before-a-release).

Add `release_notes/fragments/<PR number>.yaml` following `release_notes/TEMPLATE.yaml` — open the PR first to get its number, then push the fragment to the same PR.

**Decide with this procedure instead of defaulting to "add one":**

1. Write the one-sentence user statement: "Users can now ...", "Users no longer ...", or
   "Users should be aware that ...". It must name what changes when they install the new
   wheel or image — not a file, class, kernel, or what the diff did.
2. If you cannot write it, or it only describes the implementation ("refactored X",
   "prepared Y", "adjusted Z to ..."), there is **no** fragment. Say "no user-facing
   change: <reason>" in the PR body instead.
3. If you can, the fragment's `text` **is** that sentence, plus what the user needs to act:
   the exact switch, name, or migration step. No preamble about the code.

"Unsure" is not a reason to add a fragment; it is a reason to redo step 1. The cost runs both
ways: a missing entry is hard to recover at release time, and a vague extra entry has to be
re-investigated against the PR before it can be dropped. Reviewers confirm the inclusion
decision and the wording together with the code; there is no CI gate.

For release management workflows (release checklist issues, critical bug triage, fragment aggregation), use the [vllm-ascend-release skill](../.agents/skills/vllm-ascend-release/SKILL.md).
