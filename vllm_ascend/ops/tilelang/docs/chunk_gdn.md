# A3 fused ChunkGDN (offline precompiled candidate)

## Scope and current validation status

Opt-in `gdn_prefill_config.backend=tilelang_fused` uses an explicit `artifact_dir`.
The default FLA path is unchanged. This implementation supports A3, eager pure
prefill, Chunk64, head dimension 128, BF16 Q/K/V/beta and FP32 gate/state.
The target input contracts at TP2 are HK8/HV16 with SiLU
(Qwen3.6-35B-A3B), HK8/HV24 with sigmoid (Qwen3.8 Flash Next), and HK8/HV32
with SiLU (Qwen3.5-397B-A17B). Model names do not control dispatch. Each
requires its own matching offline bundle. Other TP layouts, including the
397B TP4 HK4/HV16 layout, remain unsupported and retain FLA.
Graph capture, mixed prefill/decode and other head counts are not qualified.

These Prepare candidates are **offline-compiled only**. G1 numerical,
lifetime and performance tests, followed by G2 full-model measurements, are
required before deployment. Historical state rtol=0.02/atol=0.01 passed, but the
stricter FP32 state criterion did not: close fractions 19.23–53.82%, maximum
absolute error up to 0.009642 on HK8/HV16. These are state elements, not GPQA scores.
A one-token decay probe isolated a BF16 state rounding difference in FLA; it does
not explain all multistep differences. The test reports both worst coordinates
and relative errors (denominator floored to float32 tiny); thresholds are unchanged.

## Algorithm and fusion boundary

Prepare fuses strided Q/K loads, L2 normalization, inclusive gate prefix sums,
block-triangular solve and U/W construction. H/O keeps FP32 state local across
chunks and optionally fuses RMSNorm with sigmoid/SiLU output gating. It writes
the framework destination directly and retains V-first state layout.

For ratio2, one task handles four KH/eight VH in two windows. Each AIV scans its
own four gate columns once. Window0 completes both inverse and RHS publication
before its UB is reused for window1. Ratio3 retains two KH/six VH and 2+1 sibling
publication. Compact BF16 URaw/WRaw is partitioned by physical core (24 blocks),
6 MiB/4.5 MiB total per device for ratio2/ratio3. It improves locality; logical GM
write/read bytes are **not eliminated**, and actual HBM savings need PMU evidence.
For ratio4, each task owns two KH/eight VH. Each AIV normalizes one KH once
and scans four sibling gate columns; two windows each keep two siblings live.
Cube consumes local heads 0,1,4,5 then 2,3,6,7, using the same six flags and
6 MiB Raw allocation. Both windows read the same per-AIV Gram, so the task
requires only two Gram slots. The window loop is shared with ratio2; only
compile-time K-head and sibling offsets differ. Ratio3 retains its existing path.

Initial-state arithmetic and coefficient rounding are unchanged. H/O's input
assertion accepts HV32; its arithmetic is unchanged. Existing HK8/HV16 and
HK8/HV24 generated H/O sources are checked against their frozen baselines;
HK8/HV32 is a new specialization and has no historical binary-equality claim.
The optional 64-row Vector path was not selected: the first candidate retains
32-row buffers and its established rounding order.

## Compilation and minimal backend shim

`python -m vllm_ascend.ops.tilelang.gdn.compiler --help` is the offline build CLI.
It requires ASCEND_RT_VISIBLE_DEVICES=-1; the experiment harness additionally
blocks aclInit/SetDevice/CreateContext. A3 uses the pinned TileLang 0.1.4 ascendc
backend. This is distinct from the 950-oriented tvm_ffi integration.

The backend drops generic call_extern. Two vector markers with explicit liveness
are replaced by checked primitive calls. A small Cube resource/ABI stub is replaced
as one complete scope before CCE compilation, rather than maintaining a second
inverse implementation. Its single GEMM/copies retain compiler resources and GM
bindings only; no stub instructions execute in the final kernel. Generated L1
allocations must stay below 64 KiB; private double buffers begin at that boundary.
All helper primitives and the Cube schedule are in `prepare_primitives.h`.

| Input | Specialization / cache behavior |
|---|---|
| HK/HV and beta dtype | Affect Prepare shapes, task partition and primitive specialization |
| State dtype, token/sequence capacity, norm mode, activation | Affect recurrent PrimFunc and generated ABI |
| Actual nc/nseq, sequence boundaries, runtime strides | Launch metadata, not new compiler variants |
| Generated source, target/platform and CCE synchronization flags | Content-addressed binary identity |
| Torch/torch_npu versions, CANN path/install fingerprint, runtime source hashes | Checked at bundle load; mismatches require rebuilding |

The complete manifest records specialization and ABI. No worker imports TileLang
or starts a compiler. Rebuild into a new output directory; never overwrite an
in-use bundle. H/O generated C++ is compared with the frozen baseline during G0.

For example, build each bundle offline in the prepared environment:

```bash
ASCEND_RT_VISIBLE_DEVICES=-1 python -m vllm_ascend.ops.tilelang.gdn.compiler \
  --output /absolute/new-35b-bundle --value-heads 16 --activation silu \
  --max-tokens 16384 --max-chunks 384
ASCEND_RT_VISIBLE_DEVICES=-1 python -m vllm_ascend.ops.tilelang.gdn.compiler \
  --output /absolute/new-next-bundle --value-heads 24 --activation sigmoid \
  --max-tokens 8192 --max-chunks 256
ASCEND_RT_VISIBLE_DEVICES=-1 python -m vllm_ascend.ops.tilelang.gdn.compiler \
  --output /absolute/new-397b-bundle --value-heads 32 --activation silu \
  --max-tokens 16384 --max-chunks 384
```

After the relevant hardware gates pass, select the matching bundle through
`--additional-config '{"gdn_prefill_config":{"backend":"tilelang_fused","artifact_dir":"/absolute/matching-bundle","fuse_norm":true}}'`
with `--enforce-eager`. Unsupported device, graph or tensor contracts retain FLA.
SiLU and Swish names are equivalent for the fused output gate; sigmoid is distinct.

## Synchronization and ownership

CrossCore flags: 0 = Q/K ready; 1 = Gram ready; 2/4 = inverse cohort ready;
3/5 = RHS cohort ready. Ratio2 cohort publication follows window0 then window1;
ratio3 follows its existing 2+1 ordering; ratio4 publishes its first two
siblings per AIV, then its last two siblings per AIV. Cube waits before prefetching a new
cohort. The previous task drains and completes its PIPE_ALL barrier before the
next task publishes flag1; Vector must wait for that flag before reusing private
GM slots. HardEvent bank IDs 4/5 and compute ID6 are separate from CrossCore IDs.
Static checks verify generated sites and bounds; only G1 can verify device progress.

Framework tensors are produced/consumed on the same execution stream. The native
bridge uses stream_ordered=True there, avoiding a demonstrated same-stream
recordStream pending-free stall in torch_npu 2.10.post7. External calls retain
cross-stream recordStream protection. Neither path adds implicit host sync.

WorkspaceManager.get_persistent_resource owns pools per ubatch/lane, with separate
(device,stream) arenas/descriptors. Standalone operator validation uses its explicit
bundle-local pool when no manager exists. Warmup accounts the arena before KV
budgeting; after manager.lock(), missing streams, descriptor rings and optional
output buffers cannot allocate. All layers share the arena. Cached tensor views
also include arena identity to prevent cross-lane reuse. Returned state/output
are borrowed; clone them before retaining across calls or using state as next input.

## Tests

CPU contracts: `tests/ut/ops/test_fused_chunkgdn.py` (dispatch, strides, tails,
capacity, integrity, preallocation, execution-slot isolation, locked growth,
view ownership, task coverage). Hardware diagnostic CLIs were moved out of the
production package:

```bash
python -m tests.e2e.pull_request.one_card.fused_chunkgdn_validation \
  --artifact-dir /absolute/bundle --output-json numerical.json
python -m tests.e2e.pull_request.one_card.fused_chunkgdn_lifetime \
  --artifact-dir /absolute/bundle --output-json lifetime.json
```

Run these only with authorized hardware. Preserve current strict errors alongside
historical compatibility results. Full-model performance uses a separate no-profile
run and an independent approximately two-second **complete model** capture for both
TP ranks. Operator-only traces do not replace the full GDN/forward comparison.
