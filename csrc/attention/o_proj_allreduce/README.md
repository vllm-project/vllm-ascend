# AscendC W8A8 output projection and TP AllReduce

On Ascend A3, a single mixed Cube and Vector kernel fuses the local attention output
projection and tensor-parallel sum for **1 to 8 unpadded decode requests** in eager
mode or FULL ACL graph replay.

## Eligibility

The worker selects the operator automatically. There is no fusion switch or heap setting.

| Property | Initial scope |
| --- | --- |
| Device | One A3 host, at least 24 Cube and 48 Vector cores per rank, direct MTE peer access |
| TP | 2, 4, 8 or 16 ranks, ordinary row-parallel SUM on one submission stream |
| Layer | `*.o_proj` with sharded input, no linear bias, BF16 output, static or dynamic INT8 W8A8 |
| Local shapes | `[M, K] @ [K, N]`, K divisible by 64 up to 1024, N divisible by 256 up to 6144 |
| Request | 1 to 8 target-model decode requests, one token each, eager or an exact FULL graph with DP = 1 |

A one-token prompt tail, mixed batch, dummy run, speculative decoding, padding, a different
shape or an unsupported input keeps the native path. LoRA, sleep mode, context or sequence
parallelism, fine-grained output TP, quantized AllReduce and layers that already have a custom
operator are excluded.

For `FULL`, `FULL_DECODE_ONLY` and the FULL portion of `FULL_AND_PIECEWISE`, the ACL graph
manager records the fused projection in the existing small FULL buckets. HCCL windows and
packed weights keep fixed addresses. Only exact, unpadded decode batches replay these graphs.
Prompt tails, mixed batches and padded requests that would use the same bucket run the
native projection through the mixed PIECEWISE path when available, or without graph replay.
Graph fusion is disabled for microbatching and fault-tolerant execution.

## Build and loading

Use the project's matching PyTorch, torch-npu and CANN development environment for A3.
Activate the CANN environment and rebuild the native extension before testing a
checkout with a different kernel or workspace layout. The extension uses the HCCL
channel APIs in CANN 9.2.1 and links against `hcomm` and `c_sec` from the toolkit.

```bash
python -m pip wheel --no-deps --no-build-isolation . -w dist
unzip -l "$(ls -t dist/vllm_ascend-*.whl | head -1)" | grep libvllm_ascend_o_proj_allreduce.so
```

The root build adds the optional target only for `RUN_MODE=npu` and `ascend910_93*`.
The ACLNN directory scan skips this target. If the HCCL channel calls cannot compile
and link, CMake skips the optional build. Check CMake output for `Skipping o_proj_allreduce`.
After installing the wheel, run these commands outside the source tree.

```bash
pkg=$(python -c 'import pathlib, vllm_ascend; print(pathlib.Path(vllm_ascend.__file__).parent)')
readelf -d "$pkg/libvllm_ascend_o_proj_allreduce.so" | grep NEEDED
ldd "$pkg/libvllm_ascend_o_proj_allreduce.so"
python -c 'from vllm_ascend.worker.v2.o_proj import OProjFusion; f = OProjFusion(); assert f.ctx is not None, f.load_error'
```

No separate communication package is required. A missing or incompatible extension keeps
the native path. Failures after starting a device collective are fatal, as switching one
rank to the native path can strand its peers.

## Interface and data flow

```python
torch.ops._C_ascend.o_proj_allreduce(
    x, packed_weight, scale, offset, deq_scale, quant_bias,
    out, workspace, rank, world, dynamic,
)
```

All tensors are contiguous on the same device. The operator writes `out` and `workspace`
in place and returns nothing. The input, packed weight, per-channel tensors and output
start on 32-byte boundaries.
TP ranks must agree on the logical input shape, dtype and quantization mode.
The Python wrapper normalizes local activation and scale layouts as needed so that
differences in strides or storage offsets cannot change the collective selected by a rank.

- `x` is BF16 or prepared INT8 with shape `[M, K]`. BF16 quantization happens inside the
  kernel. The prepared path consumes INT8 directly. Count upstream quantization separately.
- The INT8 weight is packed once from logical `[K, N]` into flattened
  `[N/256, K/32, 256, 32]`. Each layer owns an extra K × N bytes for this copy.
- Static quantization uses one FP32 reciprocal scale and offset from the layer.
  The INT32 `quant_bias[N]` correction is added once on rank zero for ModelSlim.
  Symmetric compressed-tensors layers use zero correction. `deq_scale[N]` is FP32.
- Dynamic quantization derives each token's scale from its local K slice or reads
  a contiguous FP32 scale vector of shape `[M]` for prepared INT8 input. `deq_scale[N]` holds the current channel weight scales.
  Each rank dequantizes before communicating. The all-zero input produces zero dot products.
- Cube computes all M rows in one 16-row fragment. Each of the two Vector lanes
  exchanges M rows of 128 channels per tile in a single payload per butterfly round.
  Each round adds the BF16 operands in FP32 and rounds back to BF16. The final `out` has shape `[M, N]`.

## Lifetime and ordering

After loading weights, all ranks agree on layer names, shapes and quantization modes.
TP rank zero shares HCCL root information over the TP CPU group. The C++ `OProjHcclContext`
creates a dedicated communicator so ordinary TP collectives cannot overwrite the inboxes.
The workspace needs `512 + 24 * (16896 + 4352 * log2(P))` bytes for P ranks. Rounding up
to whole MiB sets the communicator's `hcclBufferSize` to 1 for all supported TP sizes.
HCCL also manages the output buffer and channel resources.

During initialization, A3 uses `COMM_ENGINE_AICPU_TS` to establish HCCS channels to
the XOR neighbors (four per rank for TP16). The host places their HCCL buffer addresses
in the workspace header. The fused kernel accesses these windows directly via MTE.
All ranks must be on one host. A local setup failure disables fusion once the TP group
agrees. CPU collective and device synchronization errors propagate.

Each layer shares the same workspace in stream order. Each tile, lane and round uses its own inbox,
ready flag and acknowledgement. A sender waits for the previous payload to be consumed
before reusing its slot. All ranks must issue calls in identical order. Do not overlap
submissions on multiple streams, retain the workspace after close, or reuse it for another TP group.
Before capture or recapture, the runner drains the device and releases the stream binding.
The communicator, window addresses and synchronization counters stay intact.

Successful target updates and reloads refill the packed weights and quantization buffers
in place. Draft and failed updates skip refresh. An incompatible layer plan disables fusion
on the group. Before TP teardown, workers drain device work and unbind layers. They destroy
the dedicated communicator only after every rank reaches the CPU barrier.

## Verification

Use a matching editable installation on one A3 host. Start with TP2, then repeat
with 4, 8 and 16 ranks by changing `--nproc_per_node` on a compatible host.
Keep an external timeout because device-side polling has no timeout.

```bash
python tools/check_symbolic_meta.py csrc/attention/o_proj_allreduce/op_host/torch_binding.cpp
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
    tests/ut/ops/test_linear.py tests/ut/worker/test_worker_v1.py \
    tests/ut/worker/test_model_runner_v2.py \
    -k 'o_proj or W8A8OProj or test_load_model_starts_dump_before_capture_in_graph_mode'
timeout --kill-after=30s 600s torchrun --standalone --nproc_per_node=2 \
    -m pytest --noconftest -qs -x tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_o_proj_allreduce.py
```

Expect eight eager and eight graph cases per rank at M = 1, 3 and 8. Run the test again
in fresh workers to check teardown and initialization. The test uses the worker's HCCL setup.

The device test compares each rank with native quantized matmul, a BF16 butterfly reference
and HCCL SUM. It checks zeros, nonzero rank-zero correction, varying local activation ranges
and eight outputs per case. Graph tests replay four input pairs across two captures on
different streams and check that the workspace address stays fixed.

For a model run, use an eligible W8A8 checkpoint with `--enforce-eager`, ordinary TP and
one to eight active decoding requests. Look for `Bound AscendC o_proj + AllReduce` during weight loading.
For graph mode replace `--enforce-eager` with
`--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,3,4,5,6,7,8]}'`.
Check that the graph count matches the baseline for the same capture sizes.
For contiguous, aligned ND inputs, use the NPU profiler to confirm one `o_proj_allreduce_kernel`
per eligible projection with no extra activation copy, quantization or AllReduce.
Repeat with a one-token prompt tail,
M > 8 and a padded bucket to verify native fallback. Compare against the same build without the
optional library, recording layer latency, TPOT P50/P99, startup time and peak memory.
Repeat after a weight reload and compare with a fresh load of the same checkpoint.
