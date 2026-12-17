# L2 CI Domain Checklist

Rules for PRs touching `.github/`, CI scripts, and workflow files. Owned by
the CI maintainers (see CODEOWNERS). Entries cite stable IDs (`L2-ci#slug`).

## Workflow authoring

- `L2-ci#minimize-job-count` [Default: SHOULD-FIX]: Keep the number of jobs as small as possible to
  minimize runner and container creation/teardown overhead. Merge sequential lightweight
  orchestration steps (context resolution, path/language detection, comment replies, in-place
  gate evaluation) and mutually exclusive mode jobs instead of splitting them across separate
  jobs, and omit `container:` on jobs that only need host stdlib/CLI tools (the explicit
  exception to `L2-ci#container-contract`: name the host tools the job relies on).
- `L2-ci#skip-by-default-and-gate-triggers` [Default: MUST-FIX]: Do not run jobs by default when
  they are not needed; conserve runner capacity through explicit, controlled triggers (slash
  commands such as `/ci run`, `/ci e2e`, `/image build`, `/review` paired with passive
  authorization labels) rather than broad automatic triggers (`synchronize`, `labeled`, or
  unfiltered PR/push events). Filter at the job `if:` level — never allocate a runner only to
  skip its steps.
- `L2-ci#self-hosted-bot-jobs` [Default: SHOULD-FIX]: Bot/orchestration jobs run on the self-hosted
  CPU pool (`linux-amd64-cpu-2-hk` and friends). Never place bot jobs on
  GitHub-hosted runners, and never let them consume NPU machines.
- `L2-ci#container-contract` [Default: SHOULD-FIX]: Jobs that need tooling must declare a
  `container:` image; do not assume tools exist on the runner host. Images
  come from `.github/workflows/dockerfiles/` built by the `_schedule_*_image_build`
  workflows.
- `L2-ci#comment-body-not-argv` [Default: MUST-FIX]: Untrusted text (PR titles, comment bodies,
  branch names) travels through files or env, never interpolated into shell
  command lines.
- `L2-ci#persist-credentials-false` [Default: SHOULD-FIX]: `actions/checkout` uses
  `persist-credentials: false` unless the job explicitly needs to push.
- `L2-ci#untrusted-code-isolation` [Default: MUST-FIX]: Workflows triggered by fork PRs must not
  execute PR code in steps that hold credentials; privileged credentials only
  appear in workflows defined by main-branch code.
- `L2-ci#concurrency-group` [Default: SHOULD-FIX]: Flammable/comment-driven workflows define a
  `concurrency` group keyed by PR/issue number so bursts do not interleave.

## Flakiness and known traps

- `L2-ci#known-flaky` [Default: SHOULD-FIX]: sleep_wake tests (#19063/#19686) and test_d3
  (accelerate/import-order, #21410) are upstream-known flaky; do not block on
  them, but flag unexplained new failures.
- `L2-ci#main-snapshot-first` [Default: SHOULD-FIX]: When shared-lane CI fails, first suspect the
  "Rebase on main snapshot" breakage before blaming the PR.

## Test selection

- `L2-ci#select-tests-hints` [Default: SHOULD-FIX]: New/changed tests should be reachable by the
  select-tests machinery (merge_extra_recommended_tests.py /
  estimated_times.yaml) or CI coverage silently shrinks.
- `L2-ci#e2e-needs-npu` [Default: SHOULD-FIX]: E2E and performance changes must be validated by
  NPU CI lanes; never claim local NPU results without hardware.
