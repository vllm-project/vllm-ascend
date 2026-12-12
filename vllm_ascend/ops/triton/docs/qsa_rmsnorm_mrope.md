# QSA RMSNorm MRoPE

## Description

- **Location**: `vllm_ascend/ops/triton/linearnorm/qsa_rmsnorm_mrope.py`.
- **Function**: Fuses weighted RMS normalization with Qwen3.8-Next QSA rotary position embedding for prefill and decode query projections.
- **Formula** (per token `t`, head `h`, and channel `d`, with the RMS reduction in fp32):

  ```text
  r[t,h] = rsqrt(mean(x[t,h,:]^2) + eps)
  n[t,h,d] = bf16(x[t,h,d] * r[t,h] * (weight[d] + 1))
  y_first  = bf16(bf16(n_first * cos) - bf16(n_second * sin))
  y_second = bf16(bf16(n_second * cos) + bf16(n_first * sin))
  ```

  Channels outside `rope_dim` retain their normalized values. For MRoPE, temporal, height, and width cache rows are selected lane by lane according to `mrope_section`.
- **Algorithm flow** (partitioned across physical AIV cores):
  1. Launch a 1D persistent grid capped at the physical vector core count (`min(cdiv(num_tokens, BLOCK_T), get_vectorcore_num())` for batched tokens, `min(num_tokens * num_heads, get_vectorcore_num())` when `SPLIT_HEADS=True`, else `min(num_tokens, get_vectorcore_num())`), assigning each core a contiguous work span.
  2. Hoist the RMSNorm weight (`weight + 1`) and MRoPE lane masks once per physical core outside the work loop.
  3. For power-of-two head layouts (`num_heads * head_dim <= 2048`), load `BLOCK_T` contiguous tokens (up to `BLOCK_T=8` for `H=1` and `BLOCK_T=4` for `H=4` when token and rotary layouts are contiguous; `BLOCK_T=1` for strided views such as `qk.split(...)`) in a single 1D DMA burst and apply a unified 2D `axis=1` FP32 RMSNorm + BF16-rounded RoPE (`_apply_qsa_norm_rope_2d`) before storing into a contiguous `torch.empty` output tensor.
  4. In direct-position mode, read scalar temporal/height/width positions and load contiguous 1D rotary rows before selecting MRoPE axes in registers with `tl.where`; in legacy gathered mode, load contiguous 1D rotary bursts with zero 2D strided indexing. Non-power-of-two or head-strided inputs use pure 1D per-head loads through the same 2D `axis=1` norm+RoPE helper.
- **Supported modes**: Atlas A2, A3, and 950DT (A5) Qwen4Exp / Qwen3.8-Next inference, covering the model-shaped prefill and decode inputs below.

## Parameters

`positions` is optional; other parameters are required.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `tensor` | Input | QSA projection, shape `[num_tokens, num_heads, head_dim]` | BF16 | Contiguous head rows |
| `weight` | Input | RMSNorm weight, shape `[head_dim]`; the kernel applies `weight + 1` | BF16 | Strided 1D |
| `cos_sin` | Input | MRoPE cache `[3, num_tokens, rope_dim]` or RoPE cache `[num_tokens, rope_dim]` | BF16 | Strided ND with contiguous rotary width |
| `positions` | Input, optional | With positions, `cos_sin` is instead the full `[cache_rows, rope_dim]` table; positions are `[num_tokens]` or `[3, num_tokens]` | int32/int64 | Strided, same device as input |
| `eps` | Attribute | RMS normalization epsilon | float | Scalar |
| `mrope_section` | Attribute | Temporal, height, and width MRoPE section sizes | `list[int]` | Three elements for MRoPE |
| `rope_dim` | Attribute | Even rotary width, no greater than `head_dim` | int | Scalar |
| Return value | Output | Fused normalized and rotated projection, same shape as `tensor` | BF16 | Contiguous `[num_tokens, num_heads, head_dim]` |

## Constraints

- `tensor` and `weight` must be BF16. The last dimension of `tensor` and `weight` must match.
- `tensor` must have three dimensions and contiguous head rows.
- `weight` is one-dimensional; its element stride is passed as a compile-time kernel parameter, including strided views and views with a storage offset. Each weight layout reuses its compiled variant across token counts.
- Without `positions`, `cos_sin` must have two dimensions for RoPE or three dimensions for MRoPE. Gathered MRoPE requires exactly three cache axes.
- With `positions`, `cos_sin` is always a two-dimensional full table. MRoPE uses three position axes instead of three cache axes. Both MRoPE modes require three section values.
- Without `positions`, the token count in `cos_sin` must equal `tensor.shape[0]`.
- With `positions`, the full cache must be nonempty, BF16, on the input device, and contiguous along rotary width. Position values are clamped to `[0, cache_rows - 1]` inside the kernel. Position token count must match the input.
- `rope_dim` must be positive, even, and no greater than `head_dim`.
- An empty token dimension returns an empty output without launching the kernel.
- Forward inference only; no autograd backward implementation is provided.
- The custom op provides a fake implementation for compilation and shape propagation. The single-operator tests below validate eager device execution.

### Direct-position mode

The QSA model passes the full rotary table and original positions. Each token/head
program reads positions using their actual strides, chooses the MRoPE axis for
each rotary lane, clamps the position and loads only the required cosine/sine.
This replaces external clamp/contiguous/gather preparation; it does not change
the normalization or BF16 rotary arithmetic. The contiguous three-axis reads
described above remain the legacy mode when `positions=None`.

This mode also serves the decomposed compressed-key reference. It returns a new
tensor, without mutating positions, weights or the rotary table. Graph replay
reads current position contents, not captured Python values.

The wrapper uses one Triton entry point for gathered-cache and full-cache
inputs, selected by the compile-time `GATHER_CACHE` flag. The unused lookup
branch is eliminated during compilation. The current QSA production caller
supplies positions; gathered-cache mode remains available for reference tests
and interface compatibility.

Token count, outer/head/cache/position strides, and cache row count are runtime
parameters listed in `do_not_specialize`, including the changing axis stride of
contiguous `[3, T]` positions, while inner unit head/rotary strides remain
specialized for contiguous 1D vector DMA. Gathered-cache calls pass a `None`
position pointer and zero position strides; the cache row count is unused in
this mode. Weight stride and `FLAT_HEADS` are compile-time layout parameters so
Ascend lowers strided weight loads and flattened multi-head bursts cleanly;
token counts and outer strides reuse a single compiled binary across prefill
and decode.

### Specialization and Compilation Analysis

#### White-Box Parameter Specialization Table

| Parameter | Kind | Compile-Time Cardinality | Rationale |
| --- | --- | --- | --- |
| `num_tokens`, `cache_rows` | Runtime (`do_not_specialize`) | 1 (dynamic) | Avoids serving recompilations across prefill/decode batch lengths and cache capacities |
| `input_stride_token`, `input_stride_head`, `output_stride_token`, `output_stride_head`, `cos_sin_stride_axis`, `cos_sin_stride_token`, `position_stride_axis`, `position_stride_token` | Runtime (`do_not_specialize`) | 1 (dynamic) | Handles contiguous `[3, T]` position axis stride changes and non-contiguous `qk.split` views without recompiling |
| `weight_stride` | Specialized scalar | 1 (unit) or 2 (strided UT) | Preserves contiguous 1D weight DMA while supporting strided views |
| `NUM_HEADS`, `HEAD_DIM`, `ROPE_DIM`, `BLOCK_DIM`, `MROPE_SECTION_H`, `MROPE_SECTION_W`, `EPS` | `tl.constexpr` | Fixed per model/layer | Model-static geometry (e.g., `H=1/4/16`, `D=128`, `rope_dim=64`) |
| `HAS_MROPE`, `GATHER_CACHE` | `tl.constexpr` | Fixed per caller mode | Dead-code eliminates unused lookup path at compile time |
| `FLAT_HEADS`, `BLOCK_T`, `SPLIT_HEADS` | `tl.constexpr` | Bounded by head geometry (`BLOCK_T in {1,2,4,8}`, independent of `num_tokens`; `SPLIT_HEADS in {False, True}` for non-power-of-two/head-strided layouts) | Enables 1D contiguous multi-token bursts (`H=1 -> BLOCK_T=8`, `H=4 -> BLOCK_T=4`) and small-batch head splitting without per-length recompilation |

#### Black-Box Compilation Count Verification

| Scenario (`HEAD_DIM=128, ROPE_DIM=64, GATHER_CACHE=True`) | Dynamic `num_tokens` Sweep | Startup Compiles | Serving Recompiles |
| --- | --- | --- | --- |
| `H=4` non-contiguous `packed[:, :4]` (`FLAT_HEADS=True, BLOCK_T=1`) | `1, 8, 32, 129, 1024` | 1 | 0 |
| `H=1` contiguous (`FLAT_HEADS=True, BLOCK_T=8`) | `1, 7, 32, 129, 1024` | 1 | 0 |
| `H=3` small-batch head split (`FLAT_HEADS=False, SPLIT_HEADS=True`) | `1, 4, 8, 16, 32` | 1 | 0 |

## Origin and Differences

- **Origin**: Developed for the Qwen3.8-Next QSA projection path in `vllm_ascend/models/qwen4_exp/qsa.py`.
- **Differences**:
    - Fuses RMSNorm and MRoPE into one persistent Triton operator instead of materializing an intermediate normalized tensor.
    - Uses a 1D persistent grid capped at the physical AIV core count (`get_vectorcore_num()`), hoisting norm weights and MRoPE masks once per core and eliminating 2D strided/indirect head indexing (`tl.minimum(head_id, NUM_HEADS - 1)`).
    - Reads scalar t/h/w axis positions and loads contiguous 1D cosine/sine rows before selecting axes in registers with `tl.where`, removing indirect rotary-table lane gathers in direct-position mode.
    - Preserves the existing BF16 arithmetic order, rotary layout, wrapper signature, and model semantics with zero serving recompilations across varying token counts.
- **Reason**: Performance optimization for Qwen3.8-Next QSA prefill and decode on Ascend. The contiguous cache-row loads remove the scalar lane-dependent addressing bottleneck without introducing a new configuration switch.
- **Side effects**: The operator allocates and returns a new output tensor. Input tensors and cache contents are not modified, and no process-global state or external tensor layout is changed.

## Test Cases

[test_qsa_rmsnorm_mrope.py](../../../../tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_rmsnorm_mrope.py)
compares direct-position lookup with legacy gathered-cache inputs using
`rtol=0, atol=0`. Cases cover 0/1/32/129 tokens, 1/3 position axes,
non-contiguous query rows, strided positions and Norm weights, position clamping
and NPUGraph replay after updating positions. The compressed-key fallback test
compares the published cache against a PyTorch reference using the same logical
strided weights, and against the contiguous fused-compression path, with and
without the position ring. The A3 device regressions cover strided weights, cache publication and graph
replay. The reference test also covers padded head tiles (three heads) and
multiple head tiles (eight heads).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qsa_rmsnorm_mrope.py
```
