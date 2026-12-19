# Qwen C8 full attention on Ascend 950

Enable with `ascend_fusion_config.qwen_c8_full_attention` for the Qwen3.5/3.6
C8 MXFP8 backend. The default is off.

## Interface

`prepare_qfa` takes contiguous BF16 Q, K and V with local shapes
`[T, GH, 256]`, `[T, H, 256]` and `[T, H, 256]`. H is the local KV head count,
and G is the local query heads per KV head (4 or 8).
The reciprocal V scale has 256H channels. For at most 128 tokens, each program handles one contiguous
query group or one KV head. Larger chunks use native Q quantization and a 128-token fused K/V
packet writer. A step-shared slot-run plan enables contiguous writes within physical pages;
non-contiguous tiles use the same kernel's indexed scatter path. Q and K use the maximum exponent of each 32-channel group
minus eight, with zero groups encoded by scale byte zero. V uses the
checkpoint reciprocal per channel. Values saturate at ±448 before E4M3 conversion.

Q scales are written in TND or N2TGD order according to the QFA plan.
K and V payloads and K scales are updated in place through the 512-token
PA_NZ packet views. Negative slots skip writes. Each live slot must be unique.
The runner owns static V scales. Unsupported layouts return None before launch.
Token count and page count are runtime arguments. Head count, layout and
packet pitch select compiled variants.

`sanitize_qfa_lengths` clamps and takes prefix maxima of query boundaries and
clamps KV lengths to one. The tiled reduction covers batches up to 512 requests.
The first layer shares the outputs for the step, including graph replay.

`gate_qfa_output` takes contiguous BF16 attention and gate rows and writes
the live prefix of the output buffer. It rounds the sigmoid to BF16 before
multiplication. The attention custom op carries the gate across the graph split.

## Large eager prefill

For contiguous gated BF16 inputs with interleaved partial RoPE and at least
1024 tokens, `try_rotary_table` shares a compact 64-channel table across
layers in the same forward context. A change of positions, rotary cache or
section layout invalidates reuse. Tiled RMSNorm and rotation operate on
256-channel heads. Unsupported inputs use the original split operator.

The default tiled path keeps native Q quantization. The experimental
`qwen_c8_packed_prefill` path reads the original projection and writes
TND Q data and scales, gate rows, and paged K/V data and K scales. Both
paths use the main-branch cache order (K, K scale, V, V scale). Static V
scales remain unchanged. The packed kernel uses indexed writes for tiles
that cross pages or contain holes. The compile-time parameters include
head counts, rotary width, epsilon, page pitch and tile sizes.

With `tiled_prefill_gate`, `try_gate` uses one gate per element for attention
and one gate per row for shared experts. Unsupported layouts fall back to
the previous gate implementation. The attention path mutates only the live
prefix of the provided output, while the shared-expert path returns a new tensor.

## Verification

Run `pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mxfp_k_scale_scatter.py -k qwen_c8`
on Ascend 950. The reference uses torch_npu quantization and cache scatter.
Compare full cache bytes, Q bytes, scales, lengths and gated output across replays.

From the repository root, run the following on Ascend 950.

```bash
cd tests/e2e/nightly/single_node/ops/singlecard_ops/triton
pytest test_tiled_qwen_mrope.py test_packed_qfa_prefill.py test_prefill_gate.py
```

The tiled path compares all four BF16 outputs exactly with the original
direct-gather operator. The packed path compares Q, scales and the complete
cache against native quantization and scatter, including fragmented pages
and padding. Gate tests check exact agreement and the untouched output tail.
