# vLLM PR compatibility with vllm-ascend

This directory is collected by vLLM's existing Ascend NPU job. It contains the interface compatibility test and
incubating behavioral contract tests (see [Incubating behavioral contract tests](#incubating-behavioral-contract-tests)).
`test_vllm_pr_interface_compatibility.py` performs a source-only compatibility check between the checked-out vLLM PR
and the vllm-ascend revision installed by that job. The analysis does not import either project and does not require NPU
execution.

All implementation code for this check is kept in this directory:

```text
tests/e2e/vllm_interface/
├── vllm_interface_contracts/  # source analyzer and CLI
├── contract_incubation/       # incubating vendor-neutral contract tests (pure CPU)
├── adapters/                  # bucket-1 adapters reusing tests/ut sentinels (mirrors tests/ut layout)
├── platform_ut/               # bucket-2 sentinels pinning patch assumptions (mirrors vllm_ascend/patch layout)
├── test_vllm_pr_interface_compatibility.py
└── README.md
```

## Overall flow

1. Detect the vLLM source checkout at `/workspace/vllm`.
2. Fetch vLLM `main` and calculate this PR's exact `merge-base -> HEAD` range.
3. Record the current vllm-ascend Git revision.
4. Run `python -m tests.e2e.vllm_interface.vllm_interface_contracts`; this package has one fixed `vllm-interface`
   analysis scope and does not expose a main2main scenario switch.
5. Parse vLLM Python files in bounded batches with a process pool, build the vllm-ascend source index, and then run
   relation comparison, direct-import analysis, and direct-call analysis concurrently inside the same job.
6. Render the compatibility summary in memory and print it directly to the pytest job log, together with the selected
   revisions and phase timings. The CI path does not create report files.
7. Skip the pytest case when the analyzer reports an introduced break; fail it only when the analyzer cannot complete a valid analysis.

## Analysis phases

### Input verification

The analyzer verifies that the vLLM checkout is at this PR's head SHA, its base SHA is an ancestor, and
the vllm-ascend checkout matches the recorded revision. Missing Git metadata or an invalid range is an analysis
failure rather than a compatibility result.

### Dependency discovery

The analyzer reads vllm-ascend first and discovers direct imports, verified overrides, and exact vllm-ascend
calls to vLLM. Inheritance and C3 MRO are resolved lazily only to prove override ownership. Monkey patches,
inheritance-only findings, and broad generator reviews are intentionally outside this vLLM PR check; their
collector and report implementations are not included in this directory.

Known wrapper semantics are matched only after the decorator resolves to an exact canonical symbol. They are not
pinned to whole-repository commits, and this check does not require or build an external PyTorch source index.

### PR base/head contract comparison

Each proven dependency is resolved independently against this PR's base and head snapshots. The analyzer compares symbol
presence, callable argument binding, constrained return use, and replacement return contracts. A finding is actionable
only when it is newly introduced by this PR and the vllm-ascend relationship is statically proven.

### In-job parallel analysis

Inheritance/MRO discovery remains ahead of override discovery because override ownership depends on the completed MRO.
After relation generation finishes, the analyzer runs three independent branches in one Python process: relation
comparison, direct-import analysis, and direct-call discovery/comparison. The branches use isolated base/head Git snapshot
caches and their findings are merged in a fixed order before the existing deterministic finding sort. The vLLM PR CI
entry uses three workers. Use `--analysis-workers 1` to reproduce the serial execution path.

### Process-parallel vLLM indexing

Each run parses the complete vLLM source tree. Python files are grouped into bounded batches and analyzed with a
`ProcessPoolExecutor`; the vLLM PR CI entry uses four index workers. The parent process merges fragments in sorted
source order and always runs global class-variant, star-import, dataclass, callable-alias, and consistency finalization.
This keeps cross-module results deterministic. Use `--index-workers 1` to use the serial indexing path.

The CI implementation does not write or restore persistent repository-index or file-fragment data. This avoids relying
on state that is not preserved by the job's ephemeral container.

### Avoiding repeated work within a run

The scope interpreter copies an already-normalized state when there is only one execution path, instead of sorting
and merging every name again. Multiple paths still use the existing binding-alternative merge.

Each base/head snapshot computes a module or class's final namespace once and reuses named bindings, fingerprints,
and resolved API contracts. Call-contract reuse is keyed by the target expression, access kind, receiver type,
member, and invocation kind; argument binding and return-use checks still run separately for every call site.
Snapshots remain isolated between revisions and analysis branches.

Each snapshot lazily starts one `git cat-file --batch` process and requests source blobs only when needed, avoiding
a separate `git show` process for every file. Responses are read as length-delimited binary data before decoding, so
empty files, CRLF content, and non-ASCII source retain the previous behavior. Malformed or failed Git reads raise an
analysis error rather than being treated as missing symbols. Git processes and temporary stderr streams are closed
on successful completion and on exceptions. This does not introduce a persistent source cache or preload all files.

Execution-path state copies also reuse their immutable binding tuples while retaining independent dictionaries.

Repository indexing derives always-bound module names from the final namespace already computed for that module,
instead of interpreting its body again. Decorator and direct-call resolution reuse namespace states for identical
statement prefixes and version-guard settings. Each prefix memo is limited to 256 entries and is replaced for each
module. It stores AST objects rather than numeric IDs and returns independent state dictionaries. Only namespace
states are reused: expression resolution and caller-specific fallback rules still run for every query. Source trees
are treated as immutable for the lifetime of the memo; nothing is shared between revisions, workers, or CI runs.

Symbol alias resolution checks the full qualified name and successively shorter dot-delimited prefixes directly in
the alias table. This preserves longest-prefix lookup and cycle protection without sorting and scanning all aliases
for each query. The current table is read on every lookup, including while index finalization is updating aliases.

Import checks first resolve symbol presence without computing unused signatures or return contracts. Full endpoint
details are still produced for findings, and all affected import locations are retained. Import discovery also reuses
the already-parsed vllm-ascend module trees, with a source-reading fallback for files absent from the index.

Import presence is determined from the final module namespace, not from whether an assignment or import appeared
earlier in the file. A later `del` removes a binding; an annotation without a value does not create one or remove an
existing one. Constants, functions, classes, and re-exports that remain bound can be imported. A P1 requires presence
at the PR base and absence at its head to be proven. Path-dependent bindings, star imports, and module `__getattr__`
exports remain unresolved when their presence cannot be established, rather than being treated as definite removals.
Package-submodule fallback is retained when a missing package attribute can still be imported as a submodule.

These are in-process optimizations only: no pickle files, persistent cache, new environment variables, or reduced
analysis scope are required. Complete source indexing and input verification still run for every PR.

### Classification and result

New incompatibilities are reported as introduced breaks. Historical incompatibilities are not attributed to the PR,
and ambiguous bindings remain review or unresolved evidence. The pytest entry uses `--fail-on introduced`, so an
introduced break skips this test (reported as non-blocking in the CI job) while a valid report with no introduced
break passes.

### Current CI presentation

The vLLM PR CI entry renders the same Markdown content previously written to `vllm-interface-pr-summary.md` and sends
it directly to standard output. It does not create JSON, CSV, Markdown, or
metadata report files, upload Buildkite artifacts, or create a separate Buildkite annotation. The selected revisions
and phase timings appear before the summary in separate collapsible log sections. Each finding identifies the vLLM API,
the affected vllm-ascend source location, and the proven compatibility impact without prescribing a fix in either
repository. The vLLM Ascend NPU job is
currently soft-fail, so this integration provides early awareness rather than a required merge gate. The analysis
itself is CPU-only. The Qwen sampler smoke test has been removed from this directory; image-build and dependency
installation changes must be made separately in vLLM's NPU job script. The combined image-build and analysis duration
must still fit the existing job timeout.

## Local commands

Running the E2E entry outside the vLLM Ascend NPU image skips it because `/workspace/vllm` is not present:

```bash
pytest -q tests/e2e/vllm_interface/test_vllm_pr_interface_compatibility.py
```

Run an exact range with the same in-job parallel settings used by the vLLM PR CI:

```bash
python -m tests.e2e.vllm_interface.vllm_interface_contracts analyze-range \
  --vllm-root /workspace/vllm \
  --ascend-root . \
  --old <old-sha> \
  --new <new-sha> \
  --expect-ascend-sha <ascend-sha> \
  --analysis-workers 3 \
  --index-workers 4
```

## Incubating behavioral contract tests

`contract_incubation/` holds vendor-neutral, pure-CPU contract tests for vLLM itself (no `vllm_ascend`/`torch_npu`
imports, no NPU execution, no fixtures). They incubate in this channel to accumulate a real-run track record, then
graduate to vLLM upstream `tests/` with the `cpu_test` marker; the copy here is removed after the upstream PR merges.

The upstream Ascend NPU job currently invokes only `test_vllm_pr_interface_compatibility.py` (single-file pytest), so
files in this subdirectory are not collected by that job yet. Directory collection and the runtime installation they
need will be proposed separately in vLLM's NPU job script, consistent with the note above.

Run locally against an installed vLLM:

```bash
pytest -q tests/e2e/vllm_interface/contract_incubation/
```

## Adapters and platform UT sentinels

`adapters/` (bucket 1) holds thin adapters that re-pin existing `tests/ut` sentinels to the real upstream contract in
this interface channel. Each adapter mirrors the original's `tests/ut` relative path (for example
`adapters/patch/platform/test_initial_expert_layout.py` mirrors `tests/ut/patch/platform/test_initial_expert_layout.py`)
and reuses the original test bodies via `pytest.importorskip`, which doubles as the skew guard: if the skewed vllm@main
breaks the imports behind the original module, the adapter skips gracefully. Reuse is a **snapshot-style explicit
function list** (each `test_xxx = _orig.test_xxx`): new functions added to the original UT do not enter this channel
automatically, and `importorskip` guards import failure but not a renamed module/function (that raises `AttributeError`,
not a skip); keeping the list in sync is a manual/review step. The originals stay in `tests/ut`.

`platform_ut/` (bucket 2) holds sentinels pinning the assumptions that vllm-ascend patches make about vLLM internals.
Each sentinel mirrors the guarded patch's `vllm_ascend/patch/` relative path (for example
`platform_ut/worker/test_patch_input_batch.py` guards `vllm_ascend/patch/worker/patch_input_batch.py`). These tests need
the torch_npu + vllm-ascend stack installed (they import `vllm_ascend` or the vLLM worker modules the patches target),
but remain pure CPU and do not require an NPU card.

The paired vLLM NPU job script PR (vllm-project/vllm#78045) collects this directory in **two pytest processes** to
isolate import-time patch pollution: `adapters/` import `vllm_ascend`, whose patch modules run module-level `_patch_*()`
calls at import time and rewrite upstream classes process-wide, while `platform_ut/` and `contract_incubation/` import
only upstream / pure-CPU symbols. Mixing them in one process would let the adapters' patches pollute the clean group
during collection, so the job keeps them separate (both processes run even if the first is red).

Run locally against an installed vLLM + vllm-ascend stack, mirroring the job's two processes:

```bash
# process 1: clean upstream group (no vllm_ascend.patch imports)
pytest -q tests/e2e/vllm_interface/contract_incubation/ tests/e2e/vllm_interface/platform_ut/
# process 2: platform-patch group (adapters import vllm_ascend)
pytest -q tests/e2e/vllm_interface/adapters/
```
