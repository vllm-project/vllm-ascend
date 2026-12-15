feat(mhc): wire the AscendC mHC bridge into glm5next instead of raw kernels

## Background

`Glm5NextDecoderLayer` and `Glm5NextModel.combine_hidden_states` called
`torch.ops._C_ascend.npu_hc_pre_v2` / `npu_hc_post` directly. That makes the
model depend on two things being true at once:

1. the running `vllm_ascend_C` build actually ships those fused kernels, and
2. every call lands inside the kernel's `TORCH_CHECK` envelope
   (hidden_size in `_HC_SUPPORTED_D`, `hc_fn` shaped `[(2+hc)*hc, hc*d]`, …).

When either is false the model fails at runtime with no recovery path — on a
stack built before the ops landed, or on a shape the kernel does not accept.

`vllm_ascend/ops/mhc_ascendc.py` already implements exactly that bridge:
availability probing, dtype/shape validation, the model's post-mult scale, the
input RMSNorm folded into the same launch, and a `mhc_pre_torch` /
`mhc_post_torch` fallback. Nothing called it.

## Change

- `hc_pre` routes through `hc_pre_ascendc`, which applies
  `mhc_post_mult_value`, folds `norm_weight`/`norm_eps` into the fused call,
  and returns `post` already keepdim'ed exactly as the old
  `post_mix.unsqueeze(-1)` did.
- `hc_post` and `combine_hidden_states` route through `hc_post_ascendc`.
- The bridge's `[B, S, ...]` ↔ `[T, ...]` and packed/stream residual layout
  handling absorbs the `unsqueeze(0)` / `squeeze(0)` envelopes the call sites
  used to spell out by hand.

## Why this is safe

When the fused kernels are present the bridge calls the same ops with the same
arguments, so numerics are unchanged. When they are not, the model falls back
to the torch reference instead of raising. `GLM53_HC_ASCENDC=0` forces the
fallback for A/B measurement.

## Validation

- `python -m pytest tests/ut/ops/test_mhc_ascendc.py` — 558 lines covering the
  envelope checks, the scale/RMSNorm folding, the fallback contract and the
  packed/stream layout normalisation.
- Confirmed no `torch.ops._C_ascend.npu_hc_*` call sites remain in
  `glm5next/model.py`.

Supersedes #15429; the bridge layer is unchanged from it, the wiring is new.