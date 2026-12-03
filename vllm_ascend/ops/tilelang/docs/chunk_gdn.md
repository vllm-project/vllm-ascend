# A3 fused ChunkGDN (offline precompiled candidate)

## Scope and current validation status

Opt-in `gdn_prefill_config.backend=tilelang_fused` uses an explicit `artifact_dir`.
The default FLA path is unchanged. This implementation supports A3, eager pure
prefill, Chunk64, head dimension 128, BF16 Q/K/V/beta and FP32 gate/state.
Choose the offline bundle by the **rank-local GDN** K/V heads and output gate.
The table gives the build dimensions for each model. The GQA KV heads used by
the attention cache are a separate model parameter.

| Model | TP1 K/V | TP2 K/V | TP4 K/V | TP8 K/V | Gate | GQA cache in this integration |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 16/32 | 8/16 | 4/8 | 2/4 | SiLU | `int8_qfa` |
| Qwen3.5-397B-A17B | 16/64 | 8/32 | 4/16 | 2/8 | SiLU | `int8_qfa` |
| Qwen3.8-27B | 16/48 | 8/24 | 4/12 | 2/6 | SiLU (Swish) | `int8_qfa` |
| Qwen3.8 Flash Next | 16/48 | 8/24 | 4/12 | 2/6 | sigmoid | Model's QSA cache path |

The TP columns describe kernel geometry. Deployments must also meet the model's
parallelism and memory requirements. TP16 has one local K head and uses the
framework fallback. Eager pure-prefill batches on an A3 PD producer, or on a
co-located worker, can dispatch the kernel. Decode-only workers, graph
execution, PCP, mixed decode and speculative-decode batches use their existing
implementations. Framework-scheduled prefill splits retain the final state.
Layers responsible for intermediate checkpoint export use their usual
checkpoint recurrence throughout the request, including on a prefix-cache hit.

### INT8 GQA KV cache

Use `--kv-cache-dtype int8_qfa` on both P and D with matching calibration.
Q and K are quantized per token and head. The page stores the FP32 K descale
beside the two INT8 payloads. V uses the per-head `fa_v.scale` from the
checkpoint when available. GDN computes its recurrent state in FP32. A
BF16 persistent SSM cache is widened on gather and rounded on writeback.
For the three GQA models, the layout supports ordinary pages and hybrid cache
pages with padding, a nonzero storage offset or a fragmented block table.
KV writes address the K, descale and V views with their respective strides.
P and D use one packet per scheduler block. When the runner expands its block
table into smaller kernel pages the reader converts those IDs back to physical
packet IDs. Run the same packet implementation on both ends of PD transfer.
For hybrid PD deployment, use matching TP, SSM precision and scheduler block
size on both workers. The CPU transfer tests cover the Mooncake hybrid
connector and the Mooncake V2 component layout. QFA requires dense causal
GQA with PCP and DCP both set to one. Flash Next uses its model-specific QSA
backend and should keep its supported QSA cache dtype.
See the [INT8 GQA implementation in PR #21570](https://github.com/vllm-project/vllm-ascend/pull/21570).

### Numerical qualification

All 16 model/TP configurations in the table have been built offline for A3
with Torch 2.10.0+cpu, torch-npu 2.10.0.post7 and CANN 9.3.0.P257.
Each bundle loaded its three native kernel handles with NPU initialization
disabled. A3 numerical, lifetime and full-model qualification is pending.
CPU tests cover routing, layout and allocation. Historical
HK8/HV16 state checks at rtol=0.02/atol=0.01 passed, but the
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

For ratio2, one task handles up to four KH/eight VH in two windows. With two
local K heads the task uses one window and both sides skip the second
publication. In the two-window schedule each AIV scans its
own four gate columns once. Window0 completes both inverse and RHS publication
before its UB is reused for window1. Ratio3 retains two KH/six VH and 2+1 sibling
publication. Compact BF16 URaw/WRaw is partitioned by physical core (24 blocks).
The total is 3 MiB for the single-window ratio2 schedule, 6 MiB for the
two-window ratio2 schedule and 4.5 MiB for ratio3. It improves locality; logical GM
write/read bytes are **not eliminated**, and actual HBM savings need PMU evidence.
For ratio4, each task owns two KH/eight VH. Each AIV normalizes one KH once
and scans four sibling gate columns; two windows each keep two siblings live.
Cube consumes local heads 0,1,4,5 then 2,3,6,7, using the same six flags and
6 MiB Raw allocation. Both windows read the same per-AIV Gram, so the task
requires only two Gram slots. The window loop is shared with ratio2; only
compile-time K-head and sibling offsets differ. Ratio3 retains its existing path.

Recurrent state addressing and the Prepare Cube schedule use the bundle's
rank-local heads. The Vector path retains its 32-row buffers and rounding order.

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

Bundle format 3 records specialization and ABI. At first use the loader verifies
the manifest checksum, Torch and torch-npu versions, active CANN path and install
fingerprint, installed GDN sources, bridge and all three kernels before loading
native code. An invalid or incomplete bundle raises an error. Build into an empty
directory, including when upgrading a format-2 bundle.

For example, build the Qwen3.5-397B-A17B TP4 bundle offline. Substitute the
local K/V counts and gate from the table for another model or TP layout.

```bash
ASCEND_RT_VISIBLE_DEVICES=-1 python -m vllm_ascend.ops.tilelang.gdn.compiler \
  --output /absolute/new-397b-tp4 --key-heads 4 --value-heads 16 --activation silu \
  --max-tokens 16384 --max-chunks 384
```

After the relevant hardware gates pass, select the matching bundle through
`--additional-config '{"gdn_prefill_config":{"backend":"tilelang_fused","artifact_dir":"/absolute/matching-bundle","fuse_norm":true}}'`
with `--enforce-eager`. Other execution modes use the configured framework fallback.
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
