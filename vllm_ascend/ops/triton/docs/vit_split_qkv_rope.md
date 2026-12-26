# vit_split_qkv_rope

Fused QKV split + NeoX-half RoPE for the Qwen2-VL vision encoder, registered
as `torch.ops.vllm.vit_qkv_rope`.

## Description

The upstream `Qwen2VisionAttention.forward` materialises several intermediates
per block before attention consumes them (QKV split copies, `cat([q, k])`,
cos/sin concatenation, rotary application, padding). This operator performs
the QKV split and the NeoX-half 2D RoPE in one Triton kernel and returns
`[batch, sequence, heads, head_dim]`-ready tensors, removing those
intermediate buffers and their kernel launches.

- **Inputs**:
    - `qkv`: `[sequence, batch, num_q_heads*head_size + 2*num_kv_heads*head_size]`,
      contiguous, fp16 or bf16. The packed QKV projection output (bias already
      applied inside the `qkv` linear).
    - `cos`, `sin`: `[sequence, head_size // 2]`, contiguous, same device and dtype as
      `qkv`. Qwen2-VL 2D combined layout (per-token `[cos_h, cos_w]` halves).
    - `num_q_heads`, `num_kv_heads`, `head_size`: the vision attention
      geometry (16/16/80 for MinerU2.5-Pro-2605-1.2B).
- **Outputs**: `q`, `k`, `v` shaped `[batch, sequence, heads, head_size]`
  (Q/K rotated in fp32 and rounded once to the input dtype; V passed through
  bit-exactly).
- **Production caller**: `Qwen2VisionAttention.forward` via the self-guarded
  patch `vllm_ascend/patch/worker/patch_qwen2vl_vision.py` (Qwen2-VL family,
  e.g. MinerU2.5-Pro). Model-specific operator.

## Worker integration

The [worker patch](https://github.com/vllm-project/vllm-ascend/pull/24518)
replaces `Qwen2VisionAttention.forward` because the upstream split and
rotary calls are separate. It keeps the original projection and attention
layers. Once supported vLLM versions provide a backend hook for vision
QKV preparation, register the fused operator there and remove the patch.

## Parameters

| Parameter | Type | Description |
| --- | --- | --- |
| `qkv` | `Tensor[sequence, batch, 3*heads*head_dim]` | Packed QKV projection output, contiguous, fp16/bf16 |
| `cos` | `Tensor[sequence, head_dim//2]` | Cosine half-vectors, Qwen2-VL 2D combined layout |
| `sin` | `Tensor[sequence, head_dim//2]` | Sine half-vectors, same layout as `cos` |
| `num_q_heads` | `int` | Query heads per partition (16) |
| `num_kv_heads` | `int` | Key/value heads per partition (16, MHA) |
| `head_size` | `int` | Attention head dimension (80; must be even) |

## Constraints

- **Device**: dispatch requires `HardwareCapability.VIT_QKV_ROPE_FUSION`,
  currently granted to the Atlas A2 (910B family) profile only; validated on
  Ascend 910B3. Other A2 SoC variants share the dispatch path but have not
  been individually validated. Atlas A3 / 310P / 950 do not grant the
  capability and keep the upstream unfused forward; extending the grant to A3
  (same dispatch path) is the planned first step for wider device coverage.
- **Parallelism**: TP=1 only. The upstream `split_qkv` all-gathers the local
  shard across TP ranks, which this kernel does not do; TP>1 inputs keep the
  upstream forward.
- **Head geometry**: `head_dim` must be even (NeoX-half rotation); the wrapper
  rejects odd values.
- **Normalization**: no Q/K RMSNorm, no projection bias (already applied by
  the `qkv` linear), no gate, full-width RoPE only. Models requiring those
  belong to the `split_qkv_rmsnorm_rope` family instead.
- **Empty inputs**: a zero-length sequence or batch returns empty Q, K and V
  with the requested layout without launching a Triton kernel.
- **Validation**: the wrapper raises `ValueError` on unsupported shapes,
  layouts or dtypes (fp16/bf16 only) — a recoverable exception that the
  caller's fallback handles, rather than an out-of-bounds kernel access.
- **Recompilation**: all dynamic scalars (`front_core_num`,
  `num_tokens_each_front_core`, `num_tokens_each_tail_core`, `sequence`,
  `batch`) are listed in `do_not_specialize`, so varying token counts can reuse a kernel.
  Head counts and widths are compile-time constants for the tile shapes,
  offsets and RoPE slices. Changes in head geometry, input dtype or pointer
  alignment can still produce distinct variants.

## Origin and Differences

The kernel body is adapted from `fae_ops.triton.src.split_qkv_rmsnorm_rope`
(the `split_qkv_rmsnorm_rope` family in this repository). Differences:

- The RMSNorm, bias, gate and partial-RoPE constexpr branches are removed
  (dead code for this operator — see Description).
- The fused kernel computes Q/K in fp32 and rounds once to the input dtype.
  The upstream input-dtype rotation can round intermediate products. Only
  V is required to be a bitwise copy.
- The output is the `[batch, sequence, heads, head_dim]` triple; the family's
  gate output and per-part weight/bias arguments do not exist here.

## Test Cases

- CPU unit tests (registration, fallbacks, validation, launch grid):

```bash
pytest -q tests/ut/ops/test_vit_qkv_rope.py \
  tests/ut/patch/worker/test_patch_qwen2vl_vision.py
```

- The A2 single-card test compares against a decomposed CPU fp32 reference
  rounded to the output dtype. It covers head dimensions 56, 64, 72 and 80,
  token counts around the core boundaries, batch 3 and a 5,476-token page.
  For Q and K separately, at least 99% of elements must satisfy
  `abs(actual - expected) <= atol + rtol * abs(expected)`. Both tolerances
  are 2^-9 for fp16 and 2^-6 for bf16. Maximum absolute errors must also
  stay within 0.01 for fp16 and 0.02 for bf16. V is checked bitwise.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_vit_qkv_rope_triton.py
```

- Serving-path profile (torch profiler via `/start_profile`, one vision
  forward, MinerU2.5-Pro 1024x1024 page, T=5,476): the QKV split + RoPE
  segment drops from 10.18 ms / 362 kernels to 2.60 ms / 32 kernels
  (-74.5% / -91.2%), with the fused kernel at ~81 us per call.

## Example

```python
import torch
from vllm_ascend.ops.triton.linearnorm.vit_split_qkv_rope import vit_qkv_rope

seq, batch, heads, head_dim = 5476, 1, 16, 80
qkv = torch.randn(seq, batch, 3 * heads * head_dim, dtype=torch.bfloat16, device="npu")
cos = torch.rand(seq, head_dim // 2, dtype=torch.bfloat16, device="npu")
sin = torch.rand(seq, head_dim // 2, dtype=torch.bfloat16, device="npu")

q, k, v = vit_qkv_rope(qkv, cos.contiguous(), sin.contiguous(), heads, heads, head_dim)
# q, k, v: [batch, sequence, heads, head_dim] — ready for attention
```
