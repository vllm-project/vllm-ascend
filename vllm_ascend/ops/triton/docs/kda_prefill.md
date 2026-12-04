# KDA Triton prefill

## Description

- **Function**. Compute Kimi Delta Attention (KDA) output and the optional final recurrent state
  for packed prefill sequences on Ascend. GLM-5.3-Flash's experimental 32-token path calls
  `chunk_kda_with_fused_gate` after gathering the per-request state and applying Q/K L2
  normalization.
- **Formula**. For each head and token, `g` is the log decay per key channel and `beta` is the
  sigmoid-transformed update gate. In key-major notation, the recurrent reference computes
  `S_decay = exp(g) * S_prev`, broadcasting over value channels,
  `S = S_decay + beta * k * (v^T - k^T S_decay)`, and `o^T = scale * q^T S`.
- **Algorithm flow**. Expand the raw gate in the wrapper, compute the chunk-local gate sum and
  intra-chunk products, solve the existing triangular system, then run W/U recomputation,
  inter-chunk state propagation, and attention output calculation. The model casts the final state to
  the cache dtype and scatters the state to the active requests.
- **Supported modes**. The 32-token serving option applies to GLM-5.3-Flash on Atlas A2 and
  Atlas A3. It requires prefill and decode context parallel sizes of `1` and Mamba cache mode
  `none` or `align`. The default setting of `64` selects the AscendC prefill path for this model.

## Parameters

The table describes the serving call to `chunk_kda_with_fused_gate`. `T` is the packed token
count, `H` is the local head count, `K` and `V` are the head dimensions, and `N` is the number
of nonempty sequences.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q`, `k` | Input | Query and key after model-side L2 normalization. | FP16 or BF16 | `[1, T, H, K]` |
| `v` | Input/Output | Values in a writable contiguous buffer. The operator stores the attention output in this buffer. | FP16 or BF16 | `[1, T, H, V]` |
| `raw_g`, `A_log`, `g_bias` | Input | Gate projection, per-head log decay parameter, and optional per-channel bias. | Floating-point tensors | `[1, T, H, K]`, `H` elements, `H * K` elements, respectively |
| `beta` | Input | Sigmoid-transformed update gate. | FP32 in the GLM call | `[1, T, H]` |
| `initial_state` | Input | Gathered recurrent state. Fresh sequences start from zero. | FP32 | `[N, H, V, K]` |
| `cu_seqlens` | Input | Cumulative token lengths for the packed sequences. | Integer tensor | `[N + 1]` |
| `prebuilt_meta` | Input | Serving metadata with the same `cu_seqlens`, the chunk indices, and chunk offsets. | Integer tensors on NPU | One `(sequence_id, chunk_id)` pair per chunk and `[N + 1]` offsets |
| `chunk_size` | Attribute | Chunk tiling size. The Triton wrapper accepts `32` and `64`, with `64` as its default. | Integer | Scalar |
| `scale`, `safe_gate`, `lower_bound` | Attribute | Query scale defaults to `K**-0.5`. The safe gate uses the bounded gate transform. | Float, bool, float | Scalars |
| `output_final_state`, `use_qk_l2norm_in_kernel` | Attribute | GLM requests final states and performs Q/K normalization before this call. | Bool | Scalars |
| `output`, `final_state` | Output | Attention result backed by `v`, plus the final state when requested. | Input value dtype and FP32, respectively | `[1, T, H, V]`, `[N, H, V, K]` |

## Constraints

- The 32-token serving path uses packed sequences and the model's head geometry (`K = V = 128`).
  The operator also takes partial final chunks. Chunk indices and offsets must correspond to
  the selected chunk size.
- Serving uses metadata built from scheduler lengths. Standalone variable-length calls without
  prebuilt metadata build the 32-token descriptors from a host copy of `cu_seqlens`.
- Internal prefill checkpoints are unsupported for the 32-token path. The final state remains
  available for the model's regular state cache.
- The Triton output overwrites `v`. The GLM caller supplies a contiguous clone so the model's
  projected value tensor is preserved.
- The chunk size participates in the existing Triton specialization. Graph-mode compatibility
  and specialization counts on the current revision remain to be validated on NPU.

## Origin and Differences

- **Origin**. Reuses the Ascend Triton KDA implementation adapted from Flash Linear Attention,
  including `solve_tril_kda`'s existing 32-token triangular solve.
- **Differences**. The prefill wrapper now selects a consistent chunk size and its descriptors
  for every stage. GLM uses this wrapper for the 32-token option. The chunk algorithm, gate
  preprocessing contract, and V-first state layout are shared with the existing code.

## Test Cases

The single-card test compares output and final state against a per-token FP32 recurrent
reference adapted from FLA. The boundary matrix covers 31/32/33 and 63/64/65 tokens with
32- and 64-token chunks in FP16 and BF16. The test rejects NaNs and checks a relative RMSE
below `0.005` for each result unless maximum absolute error is within `1e-6`.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_chunk_kda_npu.py
```

The model contract test checks dispatch, buffer reuse, and cache state handling. The
metadata test checks packed chunk descriptors. The configuration tests cover the default,
invalid chunk sizes, and incompatible serving options.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -sv \
  tests/ut/models/test_glm5next_kda_contracts.py \
  tests/ut/ops/test_gdn_attn_builder.py \
  tests/ut/test_ascend_config.py
```

NPU accuracy, end-to-end GLM behavior, and prefill performance for the current revision
remain pending hardware validation.
