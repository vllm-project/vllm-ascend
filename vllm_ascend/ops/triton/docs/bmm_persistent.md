# bmm_persistent

## Description

- **Location**: `vllm_ascend/ops/triton/batch_invariant/matmul.py` — `_bmm_persistent_kernel`, warmup wrapper `BmmBatchInvariantKernel`, public wrappers `bmm_batch_invariant` and `bmm_out_batch_invariant`, and warmup helper `register_bmm_batch_invariant_warmup`
- **Function**: Batch-invariant 3D batched matrix multiplication `a @ b` with fp32 accumulation and IEEE fp32 dot precision (`input_precision="ieee"`), ensuring bitwise identical per-row results regardless of batch size or row position. In batch-invariant mode (`VLLM_BATCH_INVARIANT=1`), `vllm_ascend/batch_invariant.py::enable_batch_invariant_mode` registers `bmm_batch_invariant` for `aten::bmm` and `bmm_out_batch_invariant` for `aten::bmm.out` on the NPU dispatch key whenever Triton is available, even when the AscendC `batch_invariant_ops` package is installed (since `batch_invariant_ops` does not provide a batched matrix multiplication operator). When `VLLM_BATCH_INVARIANT=1` and JIT warmup is enabled, `vllm_ascend/model_executor/warmup/kernel_warmup.py` precompiles the 12 tile and layout variants for the model's data type before Ascend Computing Language (ACL) graph capture.
- **Formula** (per batch `b` and output element `(m, n)`, accumulated in fp32):
    - `out[b, m, n] = Σ_k a[b, m, k] · b[b, k, n]`
    - Inputs are loaded in their native data type, multiplied with `tl.dot(..., input_precision="ieee")` into an fp32 accumulator tile across fixed `BLOCK_K = 64` chunks, and cast to the input data type on store.
- **Algorithm flow** (single-launch 1D persistent grid across all batches and output tiles):
  1. Validate 3D shapes, matching batch and contracting dimensions, matching dtype and device, supported dtype, and optional `out` constraints (resizing `out` in place to `(B, M, N)` when its shape differs per ATen `bmm.out` semantics, rejecting overlapping broadcasted `out` strides when `out.shape == (B, M, N)`, and isolating aliased `out` storage via a temporary buffer with final `copy_`). Empty outputs (`B == 0`, `M == 0`, or `N == 0`) return directly; `K == 0` zeroes the output and returns without launching a kernel.
  2. Normalize unused strides on singleton matrix dimensions (`rows == 1` or `cols == 1`) to positive canonical values so 2D Ascend FIXP stores never receive zero strides.
  3. For single-column contiguous products (`N == 1` with unit `b.stride(1)`, `a.stride(2)`, and `result.stride(1)`), execute the equivalent transposed product `(b^T @ a^T)^T` so the wide `M` dimension maps onto `BLOCK_N = 128` tiles.
  4. Select a deterministic compile key (`block_m`, `block_n`, `transpose_b`, `strided`, `large_offset`):
     - Dense fast paths (`a.stride(2) == 1`, `out.stride(2) == 1`, and either `b.stride(2) == 1` or transposed `b.stride(1) == 1`, with element span under `2^31`) choose `(block_m, block_n)` from `{(16, 128), (32, 128), (64, 128), (128, 128), (128, 64)}` using AI-Core wave balancing while keeping `BLOCK_K = 64` fixed.
     - General non-contiguous, broadcasted, or large-offset (`span >= 2^31`, promoting `pid_b` and matrix indices to `tl.int64`) inputs use the compact `(16, 32)` strided kernel with zero-stride 1D flattened loads and stride-safe stores (transposed store when `stride_cm == 1`, flat 1D scatter store when `stride_cn != 1`).
  5. Launch a single 1D persistent grid of size `min(total_tiles, num_aicore, 65535)` where each program iterates over `(batch, m_tile, n_tile)` output tiles with a grid-stride loop and writes directly into `out`.
- **Supported modes**: Atlas A2 and Atlas A3 (works in both eager execution and ACL graph capture and replay modes).

## Parameters

> [!NOTE]
> `a` and `b` are required; `out` is optional for `bmm_batch_invariant` and required as a keyword argument for `bmm_out_batch_invariant`.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `a` | Input | Left batched matrix `[B, M, K]`; supports contiguous, transposed, strided, and zero-stride broadcast views | fp16 / bf16 / fp32 | ND |
| `b` | Input | Right batched matrix `[B, K, N]`; supports contiguous, transposed, strided, and zero-stride broadcast views | fp16 / bf16 / fp32 | ND |
| `out` | Output | Optional destination tensor matching `a`'s dtype and device; resized in place to `[B, M, N]` when its shape differs, and written directly when non-overlapping | fp16 / bf16 / fp32 | ND |

## Constraints

- `a` and `b` must be 3D tensors on the same device with identical dtype in `{float16, bfloat16, float32}`, matching batch size `a.shape[0] == b.shape[0]`, and matching contracting dimension `a.shape[2] == b.shape[1]`.
- When `out` is supplied, its dtype and device must match `a`; if its shape differs from `(B, M, N)`, it is resized in place to `(B, M, N)` (matching ATen `bmm.out`), and when its shape already matches it must not have overlapping broadcasted strides (`size > 1 and stride == 0`).
- Empty dimensions (`B == 0`, `M == 0`, `N == 0`, or `K == 0`) are supported without launching a Triton kernel.
- `BLOCK_K` is fixed at `64` across all tile sizes and layouts; accumulation is always fp32 with `input_precision="ieee"`.
- Only for inference on NPU with batch-invariant mode enabled.

## Origin and Differences

- **Origin**: Inspired by upstream vLLM's `bmm_kernel` and `bmm_batch_invariant` in `vllm/model_executor/determinism/batch_invariant.py` (introduced in vLLM PR #29345 and tuned for CUDA in PR #69655), written specifically for Triton Ascend.
- **Differences**:
    - NPU adaptation for performance: replaces upstream's 2D `(B, num_m * num_n)` grid and CUDA SM/warp/stage heuristics with an Ascend AI-Core bounded 1D persistent grid (`min(total_tiles, num_aicore, 65535)`), wave-aware `(BLOCK_M, BLOCK_N)` tile selection for both dense and transposed `b`, and an `N == 1` transposed fast path;
    - NPU adaptation for hardware constraints and compilation hygiene: suppresses scalar and pointer alignment specialization (`do_not_specialize` / `do_not_specialize_on_alignment`), uses explicit compile-time unit inner strides on dense fast paths, isolates arbitrary strides into a compact `(16, 32)` tile with zero-stride flattened loads and stride-safe stores, promotes `pid_b` and matrix offsets to `tl.int64` when element span reaches `2^31`, and integrates with `AscendTritonJitKernel` / `kernel_warmup.py` for pre-capture JIT warmup.

## Test Cases

NPU single-card tests cover precision across fp16, bf16, and fp32 for transposed, strided, zero-stride broadcast, narrow (`N == 1`), empty resized `out`, transposed `out` (`stride_cm == 1`), stepped `out`, singleton zero-row-stride `out`, and fp32 exact-integer inputs, plus bitwise batch invariance (`torch.equal`) across tile-size transition boundaries (`M` from `1` to `257`) for both contiguous and transposed weights. CPU unit tests cover `aten::bmm` / `aten::bmm.out` registration, single-launch dispatch, input and `out` validation, in-place `out` resizing, aliased `out` handling, empty tensors, 64-bit offset detection, and `VLLM_BATCH_INVARIANT`-gated warmup registration.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv tests/ut/core/test_batch_invariant.py tests/ut/model_executor/warmup/test_kernel_warmup.py
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_batch_invariant_ops.py -k bmm
```
