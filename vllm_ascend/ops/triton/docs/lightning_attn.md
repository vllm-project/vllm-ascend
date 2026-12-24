# LightningAttention

This document covers the four Triton kernels in `vllm_ascend/ops/triton/mamba/lightning_attn.py`:
`_fwd_diag_kernel`, `_fwd_kv_parallel`, `_fwd_kv_reduce` and `_fwd_none_diag_kernel`.
They have no individual entry point — they only ever run as one pipeline dispatched by
`_attention.forward` — so they share a single document.

## Supported Products

| Product | Supported |
| ------------------------------------------------------------ | :------: |
|<term>950PR&950DT Products</term>|      √     |
|<term>Atlas A3 Products</term>|      √     |
|<term>Atlas A2 Products</term>|      √     |
|<term>Atlas 200I/500 A2 Inference Product</term>|      ×     |
|<term>Atlas Inference Series Accelerator Card Product</term>|      ×     |
|<term>Atlas Training Series Product</term>|      ×     |

> The operator does not go through `DeviceOperator`: A2/A3 and 950PR&950DT Products receive
> identical launch parameters and there is no adaptor branch.
> On 310P, `HAS_TRITON` is False and BailingMoE linear attention does not take this path.
> `_fwd_diag_kernel` additionally passes the Triton-Ascend private compilation options
> `multibuffer` / `set_workspace_multibuffer` / `tile_mix_vector_loop` / `tile_mix_cube_loop`.
> Those are Ascend-backend specific, so the launch code cannot be reused as-is on other backends.

## Description

- **Function**: forward operator for the prefill stage of BailingMoE linear attention
  (lightning attention), the NPU replacement for `MiniMaxText01LinearKernel` on GPU.
  Given $Q, K, V$ and a per-head decay rate $s$, it computes causal linear attention with
  exponential decay and writes the KV state at the end of the sequence back into
  `kv_history` (the mamba cache), from which the decode steps continue the recurrence.
  The caller is `AscendBailingMoELinearAttention._prefill_and_mix_infer`
  (`vllm_ascend/ops/bailing_moe_linear_attn.py`), which promotes QKV to float32 before
  calling this operator.

- **Formula**: the algorithm tiles the sequence with `BLOCK = 256` and computes the
  intra-block (diagonal) and cross-block (non-diagonal) parts separately, matching the
  exact token-by-token recurrence $S_t = e^{-s} S_{t-1} + K_t \otimes V_t,\; O_t = Q_t \cdot S_t$:

    $$
    O_t = \underbrace{\sum_{j \le t,\ \lfloor j/B \rfloor = \lfloor t/B \rfloor} e^{-s (t-j)} (Q_t \cdot K_j) V_j}_{\text{\_fwd\_diag\_kernel}}
        + \underbrace{\sum_{j < t,\ \lfloor j/B \rfloor \ne \lfloor t/B \rfloor} e^{-s (t-j)} (Q_t \cdot K_j) V_j
        + e^{-s (t+1)} \, Q_t \cdot KV_{\text{hist}}}_{\text{\_fwd\_kv\_parallel} \to \text{\_fwd\_kv\_reduce} \to \text{\_fwd\_none\_diag\_kernel}}
    $$

    The KV state is updated as:

    $$
    KV_{\text{hist}}' = e^{-s n} KV_{\text{hist}} + \sum_{j=0}^{n-1} e^{-s (n-1-j)} K_j \otimes V_j
    $$

    where $B$ is `BLOCK` and $n$ is the sequence length.

- **Algorithm flow**:

    | Step | Kernel | Role |
    |---|---|---|
    | 1 | `_fwd_diag_kernel` | intra-block causal attention, writes `Out` directly |
    | 2 | `_fwd_kv_parallel` | each block independently computes $\sum_j e^{-s(B-1-j)} K_j \otimes V_j$ into `KV[b, h, block]` |
    | 3 | `_fwd_kv_reduce` | **exclusive** prefix scan of `KV` along the block axis: `KV[i]` is overwritten with the state in front of block `i`, and the final state is written back to `KV_HISTORY` |
    | 4 | `_fwd_none_diag_kernel` | $Q_t \cdot KV[\text{block}] \cdot e^{-s\,(t_{\text{local}} + 1)}$, **accumulated** onto the `Out` of step 1 |

- **Dispatch chain**:

    ```text
    AscendBailingMoELinearAttention._prefill_and_mix_infer   vllm_ascend/ops/bailing_moe_linear_attn.py
      └─ linear_attention_prefill_and_mix(prefix_fn=...)     vLLM upstream
           └─ AscendLightningAttentionKernel.jit_linear_forward_prefix   this file
                └─ lightning_attention_npu                   this file (d-dimension chunking)
                     └─ lightning_attention_npu_ = _attention.apply      this file
                          ├─ _fwd_diag_kernel                Triton kernel
                          ├─ _fwd_kv_parallel                Triton kernel
                          ├─ _fwd_kv_reduce                  Triton kernel
                          └─ _fwd_none_diag_kernel           Triton kernel
    ```

- **Task partitioning**:

    | Kernel | Grid | Notes |
    |---|---|---|
    | `_fwd_diag_kernel` | `(b*h*NUM_BLOCK, BLOCK//32)` | dim-0 flattens batch-head and block index (`off // NUM_BLOCK` / `off % NUM_BLOCK`); dim-1 is the 32-row sub-tile within a block |
    | `_fwd_kv_parallel` | `(b*h, NUM_BLOCK, NUM_EFBLOCK)` | dim-2 splits `e` into `NUM_EFBLOCK = e // E_FBLOCK` column tiles (`E_FBLOCK = e // 2` for `e >= 32`, else `e`) to stay within UB |
    | `_fwd_kv_reduce` | `(b*h, NUM_EFBLOCK)` | the block axis must stay serial (prefix scan); only batch-head and the `e` tiles are parallel |
    | `_fwd_none_diag_kernel` | `(b*h, NUM_BLOCK*(BLOCK//64), NUM_EFBLOCK)` | dim-1 flattens block index and the 64-row sub-tile |

    `NUM_BLOCK = cdiv(n, 256)`. UB budget estimates are in the comments of `_attention.forward`.

## Parameters

### Python API `AscendLightningAttentionKernel.jit_linear_forward_prefix`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
|-------|------------|------|---------|-----|
|`q`|Input|Queries, shape `[h, n, d]` (unsqueezed internally when 3-D) or `[1, h, n, d]`.|fp32 / bf16 / fp16|ND|
|`k`|Input|Keys, same shape as `q`.|fp32 / bf16 / fp16|ND|
|`v`|Input|Values, shape `[h, n, e]`.|fp32 / bf16 / fp16|ND|
|`kv_caches`|Input/Output|KV state (mamba cache), shape `[h, d, e]`, **updated in place** with the state at the end of the sequence.|fp32|ND|
|`slope_rate`|Input|Per-head decay rate $s$, shape `[h]` or `[1, h, 1, 1]`, cast to float32 internally.|fp32|ND|
|`block_size`|Attribute|**Currently ignored**; the tile length is fixed at 256. See Constraints.|int32|-|
|`layer_idx`|Attribute (optional)|Unused; present only to match the upstream `prefix_fn` signature.|int32|-|
|return value|Output|Shape `[n, h*e]`, produced by `rearrange(o, "h n d -> n (h d)")`.|same as `q`|ND|

### Python API `lightning_attention_npu`

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
|-------|------------|------|---------|-----|
|`q` / `k`|Input|Shape `[b, h, n, d]`.|fp32 / bf16 / fp16|ND|
|`v`|Input|Shape `[b, h, n, e]`.|fp32 / bf16 / fp16|ND|
|`ed`|Input|Decay rate; reshaped internally with `view(1, -1, 1, 1)` when 1-D.|fp32|ND|
|`block_size`|Attribute|**Ignored**.|int32|-|
|`kv_history`|Input (optional)|Shape `[b, h, d, e]`; a zero tensor is allocated when None, otherwise it is `clone()`d so the caller's tensor is not modified.|fp32|ND|
|return value 0|Output|Attention output `[b, h, n, e]`.|same as `q`|ND|
|return value 1|Output|`kv`, shape `[b, h, NUM_BLOCK+1, d, e]`; the first `NUM_BLOCK` entries are the exclusive prefix states of each block and the trailing entry is the final state.|fp32|ND|

### Kernel APIs

Common to all four kernels: `b`, `h`, `d`, `e` and `BLOCK` are `tl.constexpr`.
`n` and `NUM_BLOCK` are `tl.constexpr` in `_fwd_diag_kernel` / `_fwd_kv_parallel` and
runtime parameters in `_fwd_kv_reduce` / `_fwd_none_diag_kernel`.
**No parameter carries `do_not_specialize`**, so every new `(b, h, n, d, e)` combination
triggers a recompilation.

#### `_fwd_diag_kernel`

| Parameter | Input/Output/Attribute | Description | Data type |
|-------|------------|------|---------|
|`Q` / `K` / `V`|Input|Contiguous tensors, addressed as `off_bh * n * d` (or `* n * e`).|fp32 / bf16 / fp16|
|`Out`|Output|`[b, h, n, e]`; this kernel **writes** (does not accumulate), so it must run before `_fwd_none_diag_kernel`.|same as `Q`|
|`S`|Input|Per-head decay rate, read as a scalar at `off_h = off_bh % h`.|fp32|
|`CBLOCK`|Attribute|`tl.constexpr`, rows per sub-tile within a block; the wrapper fixes it at 32.|int32|
|`NUM_BLOCK`|Attribute|`tl.constexpr`, number of blocks; also used to recover `off_bh` / `off_block` from `program_id(0)`.|int32|

#### `_fwd_kv_parallel`

| Parameter | Input/Output/Attribute | Description | Data type |
|-------|------------|------|---------|
|`K` / `V`|Input|As above.|fp32 / bf16 / fp16|
|`K_decay`|Input|`[h, BLOCK]`, precomputed by the wrapper as `exp(-s * (BLOCK - (arange+1)))`.|fp32|
|`KV`|Output|`[b, h, NUM_BLOCK, d, e]`; each block writes its own slice.|fp32|
|`D_FBLOCK`|Attribute|`tl.constexpr`; the wrapper always passes `d` (the `d` axis is not split).|int32|
|`E_FBLOCK`|Attribute|`tl.constexpr`; `e // 2` when `e >= 32`, else `e`.|int32|
|`NUM_FBLOCK`|Attribute|`tl.constexpr`; passed in but **unused** inside the kernel.|int32|
|`CBLOCK` / `NUM_CBLOCK`|Attribute|`tl.constexpr`, 64 and `BLOCK // 64 = 4`.|int32|

#### `_fwd_kv_reduce`

| Parameter | Input/Output/Attribute | Description | Data type |
|-------|------------|------|---------|
|`S`|Input|Per-head decay rate.|fp32|
|`KV`|Input/Output|`[b, h, NUM_BLOCK, d, e]`, overwritten **in place** with the exclusive prefix scan.|fp32|
|`KV_HISTORY`|Input/Output|`[b, h, d, e]`, overwritten **in place** with the final state.|fp32|
|`n` / `NUM_BLOCK`|Attribute|Runtime parameters (not `constexpr`), used to compute the real tail-block length `min(n - i*BLOCK, BLOCK)`.|int32|

#### `_fwd_none_diag_kernel`

| Parameter | Input/Output/Attribute | Description | Data type |
|-------|------------|------|---------|
|`Q`|Input|As above.|fp32 / bf16 / fp16|
|`Out`|Input/Output|Reads back the result of `_fwd_diag_kernel`, accumulates onto it and stores, so the intermediate result is rounded to `q.dtype` once.|same as `Q`|
|`S`|Input|Per-head decay rate.|fp32|
|`KV`|Input|The prefix states produced by `_fwd_kv_reduce`.|fp32|
|`E_FBLOCK` / `CBLOCK` / `NUM_CBLOCK`|Attribute|`tl.constexpr`, `e // 2` (or `e` when `e < 32`), 64 and 4.|int32|

## Constraints

- Inference forward only. `_attention` subclasses `torch.autograd.Function` and calls
  `save_for_backward`, but **implements no `backward`** — a backward pass raises.
- **Exact cross-block decay and arbitrary-split chunked prefill.** `_fwd_none_diag_kernel`
  uses `q_decay = exp(-s * (t_local + 1))` (aligned with upstream vLLM #63446), so both
  cross-block terms and incoming `kv_history` follow the exact token-by-token recurrence
  $S_t = e^{-s} S_{t-1} + K_t \otimes V_t,\; O_t = Q_t \cdot S_t$. Segmented prefill
  produces the same result as one-shot prefill regardless of whether split points align to
  256.
- **Feature-dimension chunking (`d > 128`).** `lightning_attention_npu` chunks `d` into
  128-wide tiles, passes each chunk's contiguous `kv_history[:, :, start:end, :]` slice to
  `_attention.apply`, accumulates output across chunks, and concatenates the returned KV
  states along `dim=3` (aligned with upstream vLLM #72895). Every chunk width must be a
  power of two `>= 16`, and `e` must be a power of two in `[16, 128]` (required by
  `tl.arange`, Cube `tl.dot`, and `_fwd_diag_kernel`'s UB budget).
- **Empty sequences (`n == 0`).** `_attention.forward` returns an empty output `[b, h, 0, e]`
  and `kv_history.unsqueeze(2).clone()` directly without launching Triton kernels.
- **`block_size` is ignored.** Both `jit_linear_forward_prefix` and
  `lightning_attention_npu` accept `block_size`, but `_attention.forward` hardcodes
  `BLOCK = 256`.
- `kv_history` / `kv_caches` must be float32 and contiguous; `_fwd_kv_reduce` **writes
  them in place**. A test calling `lightning_attention_npu_` directly must `clone()`
  before dispatching, while the outer `lightning_attention_npu` clones and slices
  `kv_history` so the caller's tensor is untouched.
- Prefix semantics: the returned `kv[:, :, i]` is the state **in front of** block `i`
  (exclusive scan), so `kv[:, :, 0]` always equals the incoming `kv_history` and the final
  state is `kv[:, :, -1]`.
- **Padding re-masking and causal future non-finite isolation.** All masked loads of `q`,
  `k`, `v`, and `Out` across `_fwd_diag_kernel`, `_fwd_kv_parallel`, and
  `_fwd_none_diag_kernel` apply an explicit `tl.where` reset after `tl.load` (#10276) so
  Ascend vector-to-cube padding residue cannot enter `tl.dot`. On the diagonal sub-block
  (`j == i`), `_fwd_diag_kernel` masks strictly-future `qk` scores with `tl.where` and
  sanitizes non-finite `v` entries before `tl.dot`, then causally propagates `NaN`/`Inf`
  only to positions at or after the offending token.
- Pointer base offsets across all four kernels are promoted to `int64` to avoid 32-bit
  overflow on large `b * h * n * d` products.
- For the tail block, `_fwd_kv_parallel` uses `left_shift` to move the sub-tiles left so
  they align to the end of the block, so the first sub-tile reads addresses **in front of**
  the start of the block (masked off). For the first block of a sequence with `n < 64`,
  that address is before the start of the tensor, which relies on the masked load not
  faulting.
- Variable-length / multi-sequence batching is not handled here:
  `jit_linear_forward_prefix` asserts `output.shape[0] == 1`, so the batch dimension must
  be 1; upstream `linear_attention_prefill_and_mix` splits multiple sequences and calls
  this operator per sequence.
- With no `do_not_specialize`, every change of `(b, h, n, d, e)` triggers four
  recompilations. That is a first-token latency characteristic, not a correctness issue,
  but it bounds how large a test shape grid can reasonably get.

## Test Cases

Numerical tests: `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_lightning_attn.py`

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_lightning_attn.py
```

The four kernels have no individual dispatch site, so the tests reach them through the
three Python entry points. The file has 16 test functions, 30 cases after
parametrization:

| Test function | Cases | Coverage |
|---|---|---|
|`test_lightning_attention_npu_single_chunk`|4|Baseline numerical comparison of `lightning_attention_npu_`: `n` below and equal to `BLOCK`, unaligned `n`, `d = 64/128`, `e != d`, bf16/fp16/fp32|
|`test_lightning_attention_npu_single_chunk_with_kv_history`|2|Non-zero incoming `kv_history`, plus the final state|
|`test_lightning_attention_npu_multi_block`|2|`n > BLOCK` (300 / 768): the cross-block path and the final state, with NaN / Inf assertions|
|`test_lightning_attention_npu`|4|The outer `lightning_attention_npu` (the d-chunking entry point) with `kv_history=None`|
|`test_lightning_attention_npu_with_kv_history`|2|As above, with a non-zero `kv_history`|
|`test_ascend_lightning_attention_kernel_prefix`|5|The production entry point `jit_linear_forward_prefix`: the `[h, n, d]` layout, the `[n, h*e]` output and the in-place `kv_caches` update|
|`test_ascend_lightning_attention_kernel_prefix_with_history`|1|As above, with non-zero `kv_caches`|
|`test_ascend_lightning_attention_kernel_prefix_multi_block`|1|A multi-block sequence through the production entry point, with shape and NaN / Inf assertions|
|`test_lightning_attention_npu_output_shapes` / `test_ascend_kernel_prefix_output_shape`|2|Output shapes|
|`test_lightning_attention_output_no_nan`|1|Output free of NaN / Inf (related to #10276)|
|`test_lightning_attention_causal_property`|1|Causality: rewriting `V` after $t$ must not change the output before $t$|
|`test_lightning_attention_decay_effect`|1|Different decay rates produce different outputs, each matching the reference|
|`test_lightning_attention_cross_block_decay_and_chunked_prefill`|1|Block-boundary decay (`t=255 -> t=256`), `n in (0, 1, 255, 257)` boundaries, and non-256-aligned chunked-prefill equivalence (`128 + 128 == 256`)|
|`test_lightning_attention_feature_split`|2|`d = 256` and `d = 384` feature chunking with and without `kv_history`|
|`test_lightning_attention_causal_future_nonfinite`|1|Future `NaN`/`Inf` isolation in `K` and `V` (single-column, `(+inf)*(+inf)`, `(+inf)+(-inf)`, `0*(-inf)`, cross-block)|

The reference is an independent float64 token-by-token causal recurrence
($S_t = e^{-s} S_{t-1} + K_t \otimes V_t,\; O_t = Q_t \cdot S_t$) rather than a replica
of the four-kernel tiling, plus CPU unit tests in `tests/ut/ops/test_lightning_attn.py`
for host-side feature chunking, `E_FBLOCK` selection, and `n == 0` early return.
Additional E2E regressions cover:

- `test_lightning_attention_cross_block_decay_and_chunked_prefill`: block-boundary decay
  (`t=255 -> t=256`, `exp(-1)`), `n in (0, 1, 255, 257)` boundaries, and non-256-aligned
  chunked-prefill equivalence (`100 + 200 == 300`).
- `test_lightning_attention_feature_split`: `d = 256` and `d = 384` feature chunking with
  and without `kv_history`.
- `test_lightning_attention_causal_future_nonfinite`: future `NaN`/`Inf` isolation in `K`
  and `V` (including single-column isolation and cross-block boundaries).

Tolerances:

| dtype | rtol | atol |
|---|---|---|
| float32 | 1e-3 | 1e-3 |
| float16 / bfloat16 | 2e-2 | 2e-3 |

The low-precision tiers are wider because `Out` is rounded to the input dtype once
between the two kernels (the diagonal result is stored, then read back and accumulated
by the non-diagonal kernel). Inputs are drawn at a small scale with small decay rates,
and the multi-block cases shrink `ed` further, to about 0.01, to keep the cross-block
error in range.

Per kernel:

| Kernel | Reached by |
|---|---|
|`_fwd_diag_kernel`|All numerical cases (the intra-block term is always present); `test_lightning_attention_causal_property` targets its causal mask directly; the unaligned-`n` cases exercise tail-block padding (#10276)|
|`_fwd_kv_parallel` / `_fwd_kv_reduce`|The `n > BLOCK` cases, and every case checking the final KV state (`kv[:, :, -1]`); the non-zero `kv_history` cases cover the `kv_pre` load path|
|`_fwd_none_diag_kernel`|The `n > BLOCK` cases (only they produce cross-block terms) and the non-zero `kv_history` cases (the history term is replayed through it)|

Not covered, and why:

- **Recompilation behaviour.** The per-shape recompilation caused by the absence of
  `do_not_specialize` is a performance characteristic, and detecting it depends on Triton's
  internal JIT cache structure, which is unstable across versions.
- **Backward.** The operator implements no `backward`; inference does not need one.
- When adding cases, keep the shape grid small: `b/h/n/d/e` are all `constexpr`, so every
  new combination costs four recompilations, and the nightly conftest skips the remaining
  cases of a file once five of them exceed 120s — a combinatorial grid ends up "passing"
  while its tail never runs.

## Change Log

| PR | Description |
|---|---|
|[#8657](https://github.com/vllm-project/vllm-ascend/pull/8657)|Introduced the four kernels for BailingMoE linear attention|
|[#8702](https://github.com/vllm-project/vllm-ascend/pull/8702)|Switched from monkey-patching to `PluggableLayer` registration; the caller became `AscendBailingMoELinearAttention`|
|[#10276](https://github.com/vllm-project/vllm-ascend/pull/10276)|Fixed the NaN caused by uncleared tail-block padding: `_fwd_diag_kernel` now re-masks `q` / `k` with `tl.where` after `tl.load`|
