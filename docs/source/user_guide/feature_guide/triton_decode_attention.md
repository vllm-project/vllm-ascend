# Triton Decode Attention

## Background

On Ascend, fused infer attention (FIA) receives `actual_seq_lengths_q` and
`actual_seq_lengths_kv` as **host lists**. When decode runs inside an ACL graph,
the host still has to re-submit every layer's task on each step so the kernel
sees the new sequence lengths. At 28 layers this is a fixed per-step cost of
roughly 4–5 ms, independent of context length.

Two ways to remove that cost exist:

1. **FIA graph replay** binds all layers' KV-length arguments to a single
   device-side buffer, so replay reads the current lengths from device memory
   and performs zero host updates. This is the preferred fix, but its gate is
   narrow: it requires `FULL_DECODE_ONLY`, one KV group, `decode_query_len == 1`,
   no varlen decode, DP=1, no speculation/LoRA, bf16 without quantization, and
   a recognised FIA launch layout.
2. **Triton decode attention** (`triton_decode_attn`) replaces FIA with a
   page-granular Triton kernel that takes `seq_lens` and the block table as
   device tensors. It is captured as an ordinary graph node and needs no host
   re-submission either.

This feature is option 2. It exists as a fallback for deployments that fall
outside the FIA replay gate (for example `FULL_AND_PIECEWISE`, another model
architecture, or a CANN/kernel variant whose launch layout is not recognised).
When FIA replay is available it should be preferred: on those configurations
the Triton kernel is slower because it pays a per-step cost proportional to
`padded_batch × context_tokens`.

## How it works

`vllm_ascend/ops/triton/paged_decode_attn.py` implements one program per
`(token, local_kv_head)`. It walks the whole context in a single pass over the
block table, keeps the online-softmax state in registers, and writes the query
head group directly to the output. There is no split/combine kernel.

`AscendAttentionBackendImpl._triton_decode_active()` checks every
precondition; any failure falls back to FIA without raising, because this code
runs while a graph is being recorded. The static page bound is the block table
width (`ceil(max_model_len / block_size)`), so the kernel always covers the
configured maximum context.

## Enable

```bash
vllm serve <model> \
    --additional-config '{"triton_decode_attn": true}'
```

The switch is off by default.

## Constraints

The Triton path is used only when **all** of the following hold; otherwise the
request falls back to FIA:

- attention state is decode-only, attention type is decoder;
- no sliding window and no attention sinks;
- not C8/MXFP quantized; KV cache dtype is bf16 or fp16;
- no PCP/DCP decode sharding;
- block table is contiguous `int32`; `seq_lens` is `int32`;
- `head_dim` is a power of two no larger than 256, and
  `num_heads % num_kv_heads == 0`;
- KV cache layout is `[blocks, block_size, kv_heads, head_dim]` or
  `[blocks, kv_heads, block_size, head_dim]`.

## Performance

The kernel cost grows with `padded_batch × context_tokens` (about
0.08 µs per token per sequence), while the host cost it removes is a fixed
4–5 ms per step. Without FIA replay, the Triton path wins when

```
padded_batch × max_ctx_tokens ≲ 80k
```

and loses above that. Measured on 910B3 with dots.ocr (28 layers, 12 Q / 2 KV
heads, head_dim 128), single card, TP=1, greedy decode of 256 tokens:

| ctx \ client concurrency | 6 | 12 | 16 | 24 | 32 |
|---|---|---|---|---|---|
| 2048 | −43.7% | −33.1% | −31.3% | −20.8% | −5.1% |
| 4096 | −34.5% | −16.7% | −9.8% | +5.4% | +29.8% |
| 8192 | −16.4% | +14.7% | +28.9% | +54.6% | +91.5% |
| 16384 | +19.4% | +50.6% | +65.5% | +83.1% | +124.9% |

Negative values mean the Triton path has lower inter-token latency than FIA.
These numbers are **without FIA graph replay**; with it enabled the same
configurations become 3%–140% slower on the Triton path, which is why the two
mechanisms are mutually exclusive in practice and FIA replay wins when it
applies.

## Validation

The kernel is covered by `tests/ut/ops/test_paged_decode_attn.py`, which
compares against a float32 reference for MHA/GQA/MQA, both KV layouts,
`block_size` 16/128, bf16/fp16, and context lengths around page boundaries.
`tests/ut/attention/test_triton_decode_gate.py` covers the fallback gate,
including the cases that must return `False` instead of raising during graph
capture.

End-to-end, greedy outputs are token-identical to FIA on Qwen3-0.6B in both
`FULL_AND_PIECEWISE` and `FULL_DECODE_ONLY` capture modes, and on dots.ocr in
`FULL_AND_PIECEWISE` mode.
