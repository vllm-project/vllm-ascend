# A3 fused ChunkGDN for Qwen3.8 Flash Next

## Scope and validation

This experimental backend is opt-in through `gdn_prefill_config`. The Next target
model binds a per-stage adapter; other models and the default configuration retain
their existing GDN path. No model-name branching or global operator replacement
is added.

The qualified compilation contract is A3, eager pure prefill, HK8/HV24 (Next TP2),
Chunk64, head dimension 128, BF16 Q/K/V/processed beta, FP32 gates and FP32
contiguous V-first state. Optional output fusion is RMSNorm followed by sigmoid
gating. Graph capture, PCP, ubatching, mixed prefill/decode, checkpoint export and
other head layouts are not enabled. MTP does not bind this adapter.

This refactor has offline compilation and CPU checks only. Numerical accuracy,
async lifetime, memory budgeting and performance still require hardware gates.
Historical measurements do not qualify a changed adapter or binary.

## Ownership and architecture

- `models/qwen4_exp/gdn.py` owns model eligibility, Norm attributes, parameter
  adaptation and workspace preparation requests.
- `models/qwen4_exp/model.py` binds the adapter to eligible local target layers
  after construction, preserving existing layer and parameter identities.
- `attention/gdn.py` exposes optional adapter calls and keeps convolution,
  state gather/scatter, KV connector ordering, decode and fallback authoritative.
  It never imports the Next model module.
- `ops/tilelang/gdn/` owns tensor contracts, computation, build/load and workspace.
  Independent operator calls do not need a Next model.
- Worker memory profiling retains a small call that prepares bound adapters.
  Both automatic and explicit KV budgets use it. Removing it requires hardware
  proof of equivalent budgeting and stream coverage via layer profiling alone.

Disabled or ineligible models do not load bundles or allocate fused workspaces.
Unsupported request tensors fall back before launch; corrupt manifests and ABI
mismatches are errors, not silent performance fallbacks. If output Norm attributes
do not match, the core can run with the model's existing unfused Norm.

## Algorithm

Prepare fuses strided Q/K loads, L2 normalization, inclusive gate prefix sums,
block-triangular solve and U/W construction. Each task owns two K heads and six V
heads. Each AIV processes three siblings with 2+1 publication; Cube consumes
local heads 0,1,3,4,2,5. Compact BF16 URaw/WRaw occupies 4.5 MiB across 24 blocks.
Logical GM traffic remains; reduced HBM traffic must be measured.

H/O keeps FP32 recurrent state across chunks, optionally fuses sigmoid/RMSNorm,
and writes into the framework destination. The refactor preserves arithmetic,
rounding and synchronization order. It removes the ratio2/ratio4 two-window and
SiLU branches. Source simplification alone is not a measured kernel speedup.

## Offline build and checked lowering

The pinned A3 TileLang 0.1.4 ascendc backend needs checked native replacements:
two vector markers preserve liveness, and a Cube ABI/resource stub is replaced
as a whole scope before CCE. The stub's GEMM and copies do not execute. Private
L1 buffers start above the compiler allocations, which must remain below 64 KiB.
These helpers reside in `prepare_primitives.h`.

```bash
ASCEND_RT_VISIBLE_DEVICES=-1 python -m vllm_ascend.ops.tilelang.gdn.compiler   --output /absolute/new-next-bundle --max-tokens 8192 --max-chunks 256
```

Use a prepared matching offline toolchain and a new output directory. The G0
harness additionally blocks device initialization. There are no head-count or
activation CLI switches. Capacity still accounts for fragmented sequences; a
step's token limit is not the total request context limit.

The manifest records the tensor specification, scalar ABI, generated code,
binary hashes, runtime source hashes, Torch/NPU versions and CANN fingerprint.
Workers load precompiled libraries and never import TileLang or invoke a compiler.

After hardware qualification, select the bundle with `--enforce-eager` and:

```json
{"gdn_prefill_config":{"backend":"tilelang_fused","artifact_dir":"/absolute/new-next-bundle","fuse_norm":true}}
```

## Synchronization and workspace

CrossCore flags 0/1 publish QK/Gram; 2/4 publish inverse groups; 3/5 publish RHS
groups. Cube waits before prefetching the next group. Each task drains before GM
slots are reused. HardEvent bank IDs 4/5 and compute ID6 are separate from
CrossCore IDs. Static site checks are not a device liveness proof.

The native bridge preserves the same-stream fast path for framework tensors;
external callers retain cross-stream recordStream protection. Workspaces are
owned by WorkspaceManager execution slots, with separate device/stream arenas.
Core and fused Norm share a pool. No tensor requiring device synchronization is
stored in a model-global request cache.

CPU model tests cover target binding, routing, early-return preparation and both
Worker memory-profile branches. CPU operator tests cover tensor/stride/capacity,
bundle integrity, owner isolation and locked growth. Multiple layers must share
their arena, and device memory must be accounted before KV allocation. After the
manager is locked, a missing arena/ring/output cannot grow silently. Returned
state/output views are borrowed; clone before retaining them across calls.

## Validation entry points

- `tests/ut/models/qwen4_exp/test_gdn_prefill.py`: model and profile hooks.
- `tests/ut/ops/test_fused_chunkgdn.py`: independent operator contracts.
- `tests/e2e/pull_request/one_card/fused_chunkgdn_validation.py`: device numerical checks.
- `tests/e2e/pull_request/one_card/fused_chunkgdn_lifetime.py`: device lifetime checks.

Hardware commands require separate authorization. Compare output, complete Norm
chain and final state independently; do not substitute another model's state
errors. Full-model performance uses an unprofiled run and an independent,
approximately two-second complete model capture. Operator-only traces do not
replace GDN-layer and forward evidence.
