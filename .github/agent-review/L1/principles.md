# Review Principles: Purpose → Implementation → Architecture

These principles guide how reviewers judge a PR before grading individual
findings. They are not a rule list; cite `L1#rb-*` or `general#*` for specific
defects. Apply the three-step logic chain to every PR.

## 1. What is the PR's purpose? Is the purpose itself reasonable?

- Infer the problem, the beneficiary, and the expected benefit (correctness,
  performance, usability, maintainability) from the PR description, linked
  issue, and diff.
- Check whether the need is real, whether an equivalent implementation already
  exists, and whether the change belongs upstream instead of in vllm-ascend.
- If the purpose is not justified (duplicate work, a workaround for an upstream
  limitation that should be fixed upstream, or a benefit that is not
  demonstrated), report a finding explaining why and suggest the alternative.
  Use `MUST-FIX` when the PR should not merge in its current form; otherwise
  use `SHOULD-FIX`.

## 2. Given the purpose, why implement it this way? Is there a better approach?

- Check whether the change is the smallest necessary change, whether it reuses
  existing extension points or upstream capabilities, and whether it puts logic
  in the right file.
- If the purpose is reasonable but the implementation is unnecessarily complex,
  duplicated, or hard to maintain, report a `SHOULD-FIX` finding with a concrete
  alternative (a simpler design, an existing interface to reuse, or a branch to
  remove). Do not ask for a refactor without naming the better approach.

## 3. If the purpose is important and the current implementation is the only feasible one, request upstream work and a sunset plan.

- Identify the dependency that forces the workaround (upstream vLLM, torch_npu,
  CANN/operators, or another owner's module).
- Check whether the dependency owner has been asked to fix it (upstream PR,
  issue, operator request, or cross-module issue). If not, ask the author to
  file one.
- Require a TODO comment next to the workaround explaining why it is needed,
  who owns the dependency, and when it can be removed (upstream PR/issue number
  or version). Do not let the framework fork the behavior indefinitely.

## Recording the reasoning

Upstream review output has no separate verdict or logic field. Record the
three-step reasoning in the candidate's `evidence` and `suggestion` fields:
state the purpose you inferred, the implementation alternative you checked,
and the upstream request or sunset condition that is missing. The specific
`L1#rb-*` rules in `L1/reviewer-rules.md` decide the individual findings.
