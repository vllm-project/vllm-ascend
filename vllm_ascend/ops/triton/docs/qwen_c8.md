# Qwen C8 full attention on Ascend 950

Enable with `ascend_fusion_config.qwen_c8_full_attention` for the Qwen3.6-35B
C8 MXFP8 backend. The default is off.

## Interface

`prepare_qfa` takes contiguous BF16 Q, K and V with local shapes
`[T, 8H, 256]`, `[T, H, 256]` and `[T, H, 256]`. H is 2 for TP1 or 1 for TP2.
The reciprocal V scale has 256H channels. TP1 decode assigns one contiguous group of eight Q heads or one KV head
to each program. TP2 decode assigns one eight-head Q group or four KV tokens per program.
TND prefill uses native quantization and scatter while keeping the fused split and gate. Q and K use the maximum exponent of each 32-channel group
minus eight, with zero groups encoded by scale byte zero. V uses the
checkpoint reciprocal per channel. Values saturate at ±448 before E4M3 conversion.

The fused path writes Q scales in N2TGD order.
K and V payloads and K scales are updated in place through the 512-token
PA_NZ packet views. Negative slots skip writes. Each live slot must be unique.
The runner owns static V scales. Unsupported layouts return None before launch.
Token count and page count are runtime arguments. Head count, layout and
packet pitch select compiled variants.

`sanitize_qfa_lengths` clamps and takes prefix maxima of query boundaries and
clamps KV lengths to one. The tiled reduction covers batches up to 512 requests.
The serving path keeps native clamp and cummax during graph capture and
replay. The first layer shares the outputs for the step.

`gate_qfa_output` takes contiguous BF16 attention and gate rows and writes
the live prefix of the output buffer. It rounds the sigmoid to BF16 before
multiplication. The attention custom op carries the gate across the graph split.

## Verification

Run `pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_mxfp_k_scale_scatter.py -k qwen_c8`
on Ascend 950. The reference uses torch_npu quantization and cache scatter.
Compare full cache bytes, Q bytes, scales, lengths and gated output across replays.
