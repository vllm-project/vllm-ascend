# GDN State Pool Quantization

Gated delta net (GDN) models — Qwen3-Next, Qwen3.5 and Qwen3.5-VL — keep a
per-layer recurrent state pool (`ssm_state`) in fp32 by default. With long
contexts and deep mamba blocks this pool can become a significant share of
the KV-cache budget. `VLLM_ASCEND_GDN_STATE_QUANT=1` stores the pool as
int8 rows plus per-group fp32 scales (quantize on write, dequantize on
read), shrinking the ssm-state page footprint to about one quarter, with
optional fused decoding through the compiled
`GdnFusedRecurrentQuant` operator.

## Enabling

```bash
# Quantize the GDN ssm-state pool (int8 rows + fp32 scales).
export VLLM_ASCEND_GDN_STATE_QUANT=1

# Optional: quantization bit width. Supported: 4, 6, 8 (default 8).
# The pool container is int8 for every width; only the symmetric range
# (qmax = 7 / 31 / 127) changes.
export VLLM_ASCEND_GDN_STATE_BITS=8

# Optional: route the decode legs through the compiled fused operator,
# which dequantizes on load and requantizes on store inside the kernel
# (in fp32 math) instead of running the dequant-gather / quant-scatter
# scratch cycle. Requires VLLM_ASCEND_GDN_STATE_QUANT=1, bit width 8,
# and Dk == Dv (Qwen3.5's 128/128 layout qualifies). Precondition
# violations raise a config error instead of falling back silently.
export VLLM_ASCEND_GDN_FUSED_RECURRENT=1
```

All three switches default to off; with them unset every GDN state-pool
path is bit-identical to the unquantized behavior.

## Pool layout

With `VLLM_ASCEND_GDN_STATE_QUANT=1` the per-layer KV page binds three
states instead of two:

| index | state | dtype | shape |
| --- | --- | --- | --- |
| 0 | conv state | unchanged | unchanged |
| 1 | ssm state rows | int8 | `[slots, Nv, Dv, Dk]` |
| 2 | ssm scale | float32 | `[slots, Nv, Dv, 1]` |

The scale pool is one fp32 scalar per `(slot, value head, Dv-row)` group,
computed along the innermost Dk axis: `scale = amax / qmax`, zero-amax
groups keep `scale = 1.0` (they dequantize strictly to zero), values are
rounded half away from zero and clamped to `[-qmax, qmax]`. Dequantization
is `q * scale` in fp32. The fused operator (when enabled) reproduces the
same quantization formula in-kernel.

Page sizing, block alignment and the hybrid-KV allocator derive from the
same descriptors, so enabling the switch needs no manual cache-size
configuration.

## Interactions and current limitations

The following features are disabled automatically when the switch is on
(each with a one-time warning in the log):

- **ReplaySSM / RecoverSSM** (`--use-replayssm`): the RecoverSSM commit
  writes final states straight into the pools through raw page addresses
  and cannot carry the scales. Speculative decoding falls back to the
  plain per-draft-slot state layout.
- **GDN internal prefill checkpoints** (`--additional-config
  gdn_internal_prefill_checkpoints`): the checkpoint exporter writes raw
  recurrent states and cannot fill the scale pool; prefill dispatch falls
  back to the fla/fused-chunk/Triton paths, which go through the
  quantizing scatter.
- **Mooncake layerwise transfer**: address-level transfers cannot carry
  the scale state; a quantized pool raises an error instead of sending
  the peer int8 rows with a stale scale pool.

All other paths — prefill (fla prefill, fused chunk, Triton chunk),
decode (spec decode and mixed batches), prefix-cache copy specs and the
hybrid-KV manager — consume the pools through the quantizing gather and
scatter kernels transparently.

## Accuracy expectations

Quantization is symmetric per `(slot, head, Dv)` group with an int8
range; per-step output deviation against the fp32 pool stays within one
quantization step (rel-err ≤ 1/254 in the operator test suite). Long-run
drift is bounded by per-step requantization: the decode legs requantize
after every step, so the deviation does not grow with the sequence
length. For the hard numbers, see the
`tests/e2e/pull_request/one_card/test_gdn_state_quant_ops.py` and
`test_gdn_state_quant_drift.py` suites.

## Test coverage

- `tests/ut/ops/test_gdn_state_quant.py`: CPU tests of the quantization
  reference semantics, the scratch-cycle helpers and the wrapper checks.
- `tests/ut/ops/test_gdn_fused_dispatch.py`: CPU tests of the switch
  matrix, the RecoverSSM guard and the pool descriptors.
- `tests/e2e/pull_request/one_card/test_gdn_state_quant_ops.py` (A2):
  the 11-case operator hard gate (shapes, recursion, determinism, extreme
  amax, illegal indices, accepted tokens, scale attribute).
- `tests/e2e/pull_request/one_card/test_gdn_state_quant_drift.py` (A2):
  the long-run drift gate — 512 steps in CI, `VLLM_GDN_L2_FULL_STEPS=16384`
  for the full gate.
