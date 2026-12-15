# vit_split_qkv_rope

Fused QKV split + NeoX-half RoPE for the Qwen2-VL vision encoder, registered
as `torch.ops.vllm.vit_qkv_rope`. The kernel body is adapted from the
`split_qkv_rmsnorm_rope` family with the RMSNorm, bias, gate and partial-RoPE
paths removed: the Qwen2-VL vision encoder has no Q/K normalization and no
gate, its projection bias is applied inside the `qkv` linear, and it always
uses full-width NeoX-half RoPE, so those branches would be dead code here.

The Qwen2-VL vision encoder has `embed_dim=1280` with 16 heads, so the
attention head dimension is even and `rope_dim == head_size`.

## Dispatch conditions

The `Qwen2VisionAttention.forward` patch
(`vllm_ascend/patch/worker/patch_qwen2vl_vision.py`) dispatches to the fused
op only when all of the following hold:

- the device profile enables `HardwareCapability.VIT_QKV_ROPE_FUSION`
  (currently granted to the Atlas A2 / 910B family only);
- the Triton op is registered (`HAS_TRITON`);
- tensor parallelism is disabled (`tp_size == 1`);
- the attention head dimension is even.

On any unsupported configuration the upstream forward runs unchanged, and the
resolved op is cached on the patched class: a first-call kernel exception
disables the fused path (one-shot fallback, logged once).

## Supported modes

- **Atlas A2 (910B family)**: validated on Ascend 910B3 with the
  MinerU2.5-Pro-2605-1.2B vision encoder (16 heads, head_dim 80, one
  1024x1024 page per request). Other A2 SoC variants share the same dispatch
  path but have not been individually validated.
- **Atlas A3 / 310P / 950**: the capability is not granted; these profiles
  keep the upstream unfused forward.

Accuracy on the validated configuration: the fused output matches the
decomposed split + NeoX-half RoPE reference at T=32 and T=5,476 (one MinerU
1024x1024 page) in fp16 and bf16 within the Q/K tolerances used by
`test_vit_qkv_rope_matches_reference` (fp16 1e-2, bf16 2e-2) — the measured
max deviation is 0 (bit-exact) — and within 1-2 bf16 ulp of the upstream
unfused op chain across head_dim 56/64/72/80 and T in {32, 64, 128, 300,
5476}. The V pass-through is bit-exact.
