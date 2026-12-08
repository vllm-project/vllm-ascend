# GDN RecoverSSM operators

## Functionality and production integration

The tensor-only package `gdn_recoverssm/` implements verification,
acceptance planning, convolution-history compaction, state commit, metadata
staging and align-mode running-column updates. Framework initialization selects
hardware using `HardwareProfile`; the operator package never probes the device
family. Workers use upstream `tilelang.ascend.language` with target `ascend`.
There is no embedded AscendC source or external operator package loader.

The metadata builder binds group-owned descriptors once. The synchronous
recovery coordinator calls `stage_commit_metadata` before replay and
`postprocess_align` after accepted-state commit. Both graph and eager recovery
use the selected TileLang implementation. A missing A5 runtime or invalid
geometry is reported at initialization instead of silently switching providers.
Other hardware continues to use its existing implementation.

The mathematical reference is the existing paged GDN recovery implementation:
verification records speculative updates, and commit applies only the accepted
prefix. This backend preserves its checkpoint/replay ABI and reserved NULL
page while changing implementation and launch organization.

## Parameters and constraints

| Entry point | Main inputs | Outputs / mutations | Constraints |
| --- | --- | --- | --- |
| `verify` | BF16 Q/K/V and gates, checkpoint, FP32 replay, offsets, page IDs | Output activations and replay records; checkpoint unchanged | K=V=128; integral GQA 1–16; window 1–32; BF16 or FP32 checkpoint |
| `bind_commit` / `commit` | Contiguous six-row INT32 plan, address/stride tables, accepted counts, page IDs, offsets, optional align metadata | Checkpoint and convolution pages; replay unchanged | Common layer geometry/dtype/device; positive strides; NULL page ID 0 |
| `stage_commit_metadata` | INT32/INT64 counts, indices, offsets and optional mapping/table/computed lengths | Caller-owned contiguous graph metadata; inputs unchanged | One device; valid sampler mapping; input/output storage separate |
| `postprocess_align` | Scheduler slot mapping, accepted counts, computed lengths, optional compacted-row mapping | Running columns and copy-bias counts | Positive block size/table width; negative scheduler slots are skipped |

BF16 four-token verification uses fused Cube/SIMT when strides and alignment
permit. Other valid layouts use SIMT without projection workspaces. BF16 short
commits use the fixed four-row DMA pipeline; FP32 or longer windows use SIMT.
Compaction loads both histories before writing, preserving in-place and pooled
cache semantics. Mixed layer convolution strides are read from the pointer
table instead of assuming the first layer's stride.

Metadata staging pads unused page IDs, counts, mappings and table rows with
zero, and extends offsets using the final real offset. Accepted counts are
copied once for the first group. Align bookkeeping updates running columns
only after state commit and resets the copy bias to one.

## Compilation and startup warmup

| Cache | Key / specialization fields | Runtime fields |
| --- | --- | --- |
| Verify | Tensor layouts/dtypes, heads/pages, window, tiling and arithmetic options | Tensor addresses and contents |
| Plan / Commit | Layouts/dtypes, batch geometry, window/capacity, align/commit modes, strides | Counts, page IDs, table contents and pointers |
| Staging | Dtypes/strides, output bucket/capacity/table width, mapping/align/copy modes | Source extents, live batch/sampler rows, contents and pointers |
| Align | Dtypes/strides, block size/table width, mapping mode | Extents, live row count, contents and pointers |

Host caches use bounded `lru_cache` instances calling static `tilelang.compile`
(rather than `@tilelang.jit`). New static fields above trigger host-side
compilation; changing source extents or live batch sizes within the same
staging bucket does not. Staging and align use the TVM FFI backend and its
current PyTorch NPU stream callback. Verify's static host compilation does not
enqueue NPU stream operations during ACL Graph capture, while commit and
staging specializations are explicitly warmed before each recovery graph
capture.

Startup warms staging with direct and mapped NULL inputs before each graph
capture. Align's two mapping modes compile without allocations or kernel
execution, using the actual group and output layouts. The warmup window is
owned by recovery startup; there is no online graph capture. In eager mode,
ordinary first-use JIT costs remain and should be measured separately.

## Accuracy and tests

Integer/index metadata and convolution-history copies require exact equality
(`atol=0`, `rtol=0`). Verification uses an independent scalar reference;
activation comparisons use `atol=8e-3`, `rtol=8e-3`, and replay comparisons use
`atol=2e-4`, `rtol=2e-4`. Commit tests compare checkpoints to the existing
implementation with `atol=8e-3`, `rtol=8e-3`; exact DMA pipeline tests also check
bit equality. These are test acceptance criteria, not a claim of completed
model accuracy validation.

CPU wrapper, key stability and compiler frontend checks:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q \
  tests/ut/ops/tilelang/test_tilelang_gdn_dispatch.py \
  tests/ut/ops/tilelang/test_tilelang_gdn_metadata.py \
  tests/ut/ops/tilelang/test_tilelang_gdn_metadata_lowering.py
```

Single-card numerical tests on an available A5:

```bash
pytest -q \
  tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_gdn_recoverssm.py \
  tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_gdn_commit.py \
  tests/e2e/nightly/single_node/ops/tilelang/test_tilelang_gdn_metadata.py
```

Coverage includes pooled and heterogeneous strides, BF16/FP32 checkpoints,
mapped/direct requests, empty/tail rows, align boundaries, negative scheduler
slots and repeated graph replay. Model accuracy, non-default streams and
unprofiled throughput still require real NPU runs at matching workload settings.
