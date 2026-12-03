# A3 fused ChunkGDN (offline precompiled candidate)

## Scope and current validation status

An A3 worker automatically selects its installed ChunkGDN bundle by the
rank-local GDN K/V heads and output gate. A missing specialization uses the
framework prefill implementation. The fused kernel uses 64-token chunks,
head dimension 128, BF16 Q/K/V/beta and FP32 gate/state.

| Model | TP1 K/V | TP2 K/V | TP4 K/V | TP8 K/V | Gate |
| --- | --- | --- | --- | --- | --- |
| Qwen3.6-35B-A3B | 16/32 | 8/16 | 4/8 | 2/4 | SiLU |
| Qwen3.5-397B-A17B | 16/64 | 8/32 | 4/16 | 2/8 | SiLU |
| Qwen3.8-27B | 16/48 | 8/24 | 4/12 | 2/6 | SiLU (Swish) |
| Qwen3.8 Flash Next | 16/48 | 8/24 | 4/12 | 2/6 | sigmoid |

The TP columns describe kernel geometry. Deployments must also meet the model's
parallelism and memory requirements. TP16 has one local K head and uses the
framework fallback. Pure-prefill batches on an A3 PD producer or a co-located
worker can dispatch ChunkGDN in eager execution and at the GDN attention
boundary of a piecewise graph. At that boundary the attention core runs
outside captured regions and reads the current batch's sequence boundaries
on each call. Full graph execution and active stream capture use the framework
path. Decode-only workers, PCP, mixed decode and
speculative-decode batches use their existing implementations.
Framework-scheduled prefill splits retain the final state.
Layers responsible for intermediate checkpoint export use their usual
checkpoint recurrence throughout the request, including on a prefix-cache hit.

GDN computes the recurrent state in FP32. When the persistent SSM cache uses
BF16, the worker widens the selected rows on gather and rounds them on writeback.

## Kernel and bundle contract

Prepare loads strided Q/K/V, normalizes Q/K, computes the gate prefix sums,
solves the triangular systems and constructs U/W. The recurrent kernel updates
the V-first FP32 state and writes the output directly to the framework buffer.
Eager execution can fuse the output RMSNorm and SiLU or sigmoid gate.
Piecewise execution applies the output norm and gate after the attention split.

Two Vector lanes serve each Cube task. For two V heads per K head, a task
handles up to four K heads. For three or four V heads per K head, a task handles
two K heads. The four-sibling case processes two siblings per lane at a time.
The Cube schedule and vector primitives in `prepare_primitives.h` share these
head offsets and cross-core flags. The compiler checks generated call sites
and L1 allocations before replacing the TileLang markers.

## Offline compilation

Install a matching A3 TileLang compiler on the build host. The loader checks the
bundle manifest, Torch and torch-npu versions, the CANN installation path and
fingerprint, the packaged sources, the native bridge and all three kernels.
An incomplete or mismatched installed bundle raises an error.

Run the offline compiler as the serving user to install the 16 model/TP
bundles in the table. Each supports up to 16,384 tokens, 128 sequences and 384
chunks per batch.

```bash
ASCEND_RT_VISIBLE_DEVICES=-1 python -m vllm_ascend.ops.tilelang.gdn.compiler
```

For a single specialization, pass the local K/V counts and gate from the
table. This example builds Qwen3.5-397B-A17B TP4.

```bash
ASCEND_RT_VISIBLE_DEVICES=-1 python -m vllm_ascend.ops.tilelang.gdn.compiler \
  --key-heads 4 --value-heads 16 --activation silu \
  --max-tokens 16384 --max-chunks 384
```

The compiler installs the bundle under the vLLM cache root at
`ascend/chunk_gdn/a3/k4-v16-silu` for this example. For an offline build on
another machine, use `--output` to stage the bundle, then copy the complete
directory to the same specialization path under the serving user's vLLM cache
root on each host before starting the server with its usual arguments. Each
layer retains its bundle selection for the lifetime of the worker. Requests that
exceed a bundle's token, sequence or chunk capacity use the framework path.
SiLU and Swish share an output-gate specialization. Sigmoid has its own bundle.

## Workspace and streams

The worker reserves an arena and descriptor ring for each installed specialization
used by eligible layers before KV-cache budgeting. Core and fused-norm calls
share these buffers on the same device, execution lane and stream. A new lane
or stream encountered after the workspace manager locks uses framework GDN.
Standalone callers must clone a borrowed output or state before retaining it
across calls. The native bridge records cross-stream use for standalone calls.

## Tests

CPU coverage includes dispatch, strides, tails, capacity, preallocation and
workspace ownership in `tests/ut/ops/test_fused_chunkgdn.py`. Routing tests in
`test_fused_chunkgdn_routing.py` cover pure prefill, piecewise attention
boundaries, capture fallback and checkpoints. `test_fused_chunkgdn_bundle.py`
checks bundle discovery and integrity. Use the hardware diagnostics for
numerical and lifetime checks:

```bash
python -m tests.e2e.pull_request.one_card.fused_chunkgdn_validation \
  --artifact-dir /absolute/bundle --output-json numerical.json
python -m tests.e2e.pull_request.one_card.fused_chunkgdn_lifetime \
  --artifact-dir /absolute/bundle --output-json lifetime.json
```

The numerical check reports attention output and FP32 final state separately.
In the A3 TP2 checks across all four model geometries, the output passed the FLA
comparison. The final state exceeded the strict FP32 tolerance. Model-level
accuracy and PD state transfer require separate validation.
