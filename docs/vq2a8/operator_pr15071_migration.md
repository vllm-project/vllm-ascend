# PR 15071 operator migration

The GS32 operator is imported in full from [CANN ops-transformer PR 15071](https://gitcode.com/cann/ops-transformer/pull/15071/),
commit `a984d12b1751af0dcba4c1ab783d90f86b925b54`.
The operator subtree is `b29eeb72bd3d1a7d2d0bce80a58ecab1f5993a8b`.
All 104 upstream operator files replace the former implementation. The required
shared headers `gmm/common/op_api/gmm_tensor_storage_check.h` and
`common/include/op_host/tiling_base.h` come from the same commit.
The manifest at `csrc/upstream/vq2a8_gs32.json` records every file's Git blob and SHA256.
Framework integration and tests live outside the imported directory. Do not apply
local patches or automatic formatting inside that directory.

## Source and ABI

Run the following before building or testing:

```bash
python tools/check_vq2a8_upstream.py
```

This checks the complete source inventory, hashes and unexpected files. Generated
`__pycache__` files are excluded. It proves source identity, not compilation or
the identity of an installed operator package.

The imported operator retains upstream Version 6, 1664-byte tiling data and its
single BF16 output. Rebuild the framework extension and the custom operator package
together. An old extension or package exposing a second intermediate-scale output
is incompatible. Restart workers after installation and verify the loaded library
paths and hashes; a correct Torch schema cannot identify a stale ACLNN library.
The external bridge describes dense ND tensors using their
logical dimensions and rebased data pointers, and checks device, alignment and
contiguity before submission.

Build and startup entry points are unchanged. For this first ABI migration, stop
workers using the checkout and run the complete build from the repository root
on Linux Ascend950, after sourcing the target CANN environment:

```bash
python tools/check_vq2a8_upstream.py
COMPILE_CUSTOM_KERNELS=1 python -m pip install -e . --no-build-isolation --no-deps -v
source "$PWD/vllm_ascend/_cann_ops_custom/vendors/custom_transformer/bin/set_env.bash"
```

This rebuilds and installs both ACLNN and the Torch extension. An ACLNN-only
`bash csrc/build_aclnn.sh "$PWD" ascend950` update is appropriate only for later
operator changes that preserve the ABI. `SOC_VERSION` is normally detected by
`npu-smi`; an explicit override must match the actual Ascend950 variant. The
vendored path remains `csrc/gmm`, so no experimental build switch is needed.

If compilation reports `op_host/tiling_base.h: No such file or directory`, update
this branch before rebuilding. This header belongs to the upstream repository's
shared Host utilities, outside the operator subtree. It is included in the pinned
source manifest and resolves through the existing `csrc/common/include` search
path. It also requires the SDK header `op_host/util/op_const_def.h` under a CANN
`include/op_common` root; a missing SDK header is a separate dependency problem.

In a new process, check registration before using the existing serving command
with its original model and TP/EP/DP options:

```bash
: "${MODEL:?Set the source-v3 checkpoint directory}"
python tools/serve_vq2a8.py --model "$MODEL" --no-dspark --check-native-only
```

Serving needs no core-count option. The operator queries device resources;
`--expect-aic-cores` below is an acceptance check, not a launch override.

## Logical routes and native launch counts

The framework keeps two independent device count tensors. Logical counts retain
the actual expert routing and live-row total. Native launch counts assign the
unused capacity to the last expert, ensuring `sum(launch_counts) == M` for every
nonempty native launch. Before submission, excluded rows contain zero E4M3 bytes
and neutral E8M0 scales (`127`). After submission, the framework zeros excluded
output rows using logical metadata.

Invalid routes remain invalid even though a safe native launch can execute: their
logical counts are zero, the last launch count is `M`, and the owning forward's
validity flag is false. A shape with `M == 0` bypasses the native operator. This
design does not depend on the upstream implementation skipping host count checks
for device-resident tensors.

With positive capacity, an empty logical rank still executes `M` dummy rows.
Measure empty-rank and low-occupancy costs as well as fully occupied launches.

Input, route and finite live-output checks remain observable. The single-output
ABI no longer exposes the internal intermediate-scale sentinel. A nonfinite
intermediate that becomes finite inside the operator cannot be detected through
that removed output. Final-output numerical acceptance therefore remains essential;
the existing NRMSE `0.005` and peak-error ratio `0.02` limits are unchanged.

## Hardware acceptance

Run the existing kernel suite on a real 28-AIC machine, then repeat it on a 32-AIC
machine as a regression check:

```bash
python tools/tests/run_vq2a8_npu_ci.py \
  --model /path/to/source-v3-checkpoint --devices 0 --suite kernels \
  --expect-aic-cores 28 --result-dir benchmark-results/npu-ci-28
```

The preflight saves source provenance, registered schema, installed artifact
identity and each visible device's reported cube/vector core counts. An explicit
expected AIC count fails if the counts are unavailable, disagree, or lack two AIV
cores per block. `resource_limited_block_dim` is derived from reported resources;
`observed_launch_block_dim` remains unknown until actual profiling supplies launch
evidence. A machine name or available core count alone does not prove the launched
block dimension.

Acceptance includes the following independent checks:

- Real W2/W2, W2/W4 and W4/W4 experts against the existing oracle and thresholds.
- Identical compact and padded inputs around candidate wide-scheduling thresholds
  and larger capacities, with geometry and per-FFN timing recorded. Padding can
  change tiling and accumulation order; neither equality nor performance is assumed.
- Captures made with no logical routes, followed by repeated empty/live/mixed
  count updates, capacity changes, poisoned tails, invalid inputs and recovery.
- E4M3/E8M0 inputs through preparation, native FFN and finish in eager and graph
  execution, including in-place scale updates and invalid live-scale recovery.
  This input-path test does not execute or certify MC2 collectives.
- Separate multi-card serving and MC2 acceptance using the existing PR/nightly
  suites, plus the 32-AIC regression run.

Missing checkpoint precision pairs are coverage gaps, not passing numerical tests.
The existing explicit missing-pair option permits only named missing-data skips;
hardware skips, unexpected skips and xfails remain failures.

The upstream source targets Ascend950/DAV3510 and its examples reference CANN 9.2.0.
The deployment toolchain must compile the imported intrinsics and install the
resulting package successfully. `DynamicShapeSupport` registration and CPU tests
do not prove graph capture/replay or 28-core execution. Those gates require the
actual CANN/NPU environment, profiler evidence and recorded numerical results.

CPU contract checks can run independently:

```bash
python tools/run_vq2a8_cpu_tests.py --suite contracts
python tools/run_vq2a8_cpu_tests.py --suite kernel-host
```

The external host harness compiles the real bridge and extracted workspace macro;
it requires a working C++ compiler and development headers. A compiler skip or
missing SDK is not bridge validation. None of these CPU checks replaces hardware
acceptance.

## Validation of this change

On the Windows development host, Python 3.12 and CPU PyTorch 2.10 ran the complete
VQ2A8 contract suite: **2,272 passed, 4 skipped**. The modified CPU-runner, NPU-CI,
topology and source-provenance tool tests reported **195 passed, 3 skipped**.
All 28 changed framework/test/tool Python files passed Ruff lint, Ruff formatting
and AST parsing. The initial 104 operator files and one shared dependency passed
the byte-for-byte source check; symbolic Meta and integration whitespace checks
also passed. These results do not certify the upstream examples' numerical reports.

The two external host tests compiled and ran successfully with the verified
official Zig 0.17.1 toolchain (`c++ -target x86_64-windows-gnu -std=c++17
-Wall -Wextra -Werror`). They exercise the real bridge and queued workspace macro
against test Tensor/ACL types; they do not compile the CANN device kernel or the
complete Torch extension. The initial MSVC attempt could not compile because its
Windows SDK/UCRT development headers were missing.

The missing-Host-header follow-up imports the second shared dependency unchanged
and checks all 106 pinned files. Two preprocessing regressions cover the actual
Host source's repository include tree, test-mode linkage and rejection of a missing
shared header. They use empty placeholders for eight external SDK headers, so they
do not validate CANN header availability, C++ types or device compilation.

The broader tool suite could not pass on this host: it assumes Linux `resource`,
symlink privileges, Bash and installed vLLM. After installing `pre-commit`,
`bash format.sh ci` ran but did not pass: existing files have spelling, Markdown
and forbidden-import findings; some hooks require unavailable `/bin/bash`,
`shellcheck` or `python3` executables on this Windows host. Automatic formatting
of unrelated files was reverted. No CANN/NPU execution was performed: the configured
remote host timed out, and the local host has no Ascend runtime. Real 28/32-core,
graph, collective, precision and performance acceptance remains outstanding.
