# Split QKV, RMSNorm and MRoPE

## Description

- **Location**: `vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py`.
- **Function**: shared wrapper `triton_split_qkv_rmsnorm_mrope` splits packed
  Q/K/V and optional Gate, normalizes Q/K and applies rotary encoding.
- **Formula**: normalize Q and K by `rsqrt(mean(x**2) + eps)`, multiply by their
  effective norm weights, optionally add biases, then apply MRoPE to the rotary
  dimensions. V and pre-sigmoid Gate are extracted without normalization.
- **Algorithm flow**: distribute token work across vector cores, read packed
  heads and norm weights, select rotary values, compute Q/K and write outputs.
- **Caller**: the QSA `AscendQwen4ExpQSAAttention._project_qkv_gate` uses the new
  direct-position mode. Qwen3-VL and Qwen3.5 compute cos/sin inline for
  eligible projections.
- **Supported modes**: NPU shared operator; new QSA-mode tests select A3 only.
  No new cross-device or cross-model validation is claimed by this document.

## Parameters

| Parameter | Role | Meaning |
| --- | --- | --- |
| `qkv` | Input | Packed projection `[tokens, q_size + gate_size + 2*kv_size]` |
| `q_weight`, `k_weight` | Input | Per-channel norm weights `[head_size]` |
| `cos_sin` | Optional input | Gathered rows, or full cache with positions. Omit for inline calculation |
| `num_q_heads`, `num_kv_heads`, `head_size` | Attributes | Local projection geometry |
| `eps`, `mrope_section`, `is_interleaved` | Attributes | Norm and rotary configuration |
| `rope_dim` | Optional attribute | Rotary width, defaults to head size |
| `q_bias`, `k_bias` | Optional inputs | Per-channel normalization biases |
| `has_gate` | Attribute | Whether packed Q also contains a per-head gate |
| `positions` | Optional input | int32/int64 `[tokens]` or `[3, tokens]` |
| `inv_freq` | Optional input | Contiguous FP32 inverse frequencies of length `rope_dim / 2` |
| `cos_sin_scale` | Optional attribute | Cosine and sine amplitude in inline mode, default 1.0 |
| Return | Output | Flattened Q, K, V and Gate tensors; independent allocations |

## Constraints

Legacy callers omit positions and provide gathered rotary rows and effective
norm weights (including any unit offset). In direct-position mode, QKV must be
contiguous BF16, and positions/cache must be on the same device. The full cache
is nonempty BF16 `[cache_rows, rope_dim]` with contiguous rotary width. Weights
are contiguous `[head_size]` on the QKV device in BF16, FP16 or FP32.

Direct-position mode adds one to raw Q/K weights **in their parameter dtype**
before normalization; legacy mode does not. Do not pass pre-offset weights to
the direct-position mode. Positions are clamped inside the kernel and may have
non-contiguous token/axis strides. Single-axis inputs reuse the position across
the three rotary axes. QSA keeps this mode to preserve the cache's exact
rotary values. On-device sin/cos can round differently from the precomputed
values in BF16.

Inline mode takes one or three position axes and FP32 inverse frequencies.
For YaRN, pass the model's corrected inverse frequencies and its amplitude
scale. The kernel multiplies the FP32 cosine and sine by this scale before
rounding them to the QKV dtype. Pass effective Q/K weights as for pre-gathered
rows and use valid model position IDs. Qwen3-VL and Qwen3.5 use this mode
for eligible projections.

The Qwen4Exp QSA integration requires an enabled output gate, head size 256,
rotary width 64, NeoX-style interleaved sections `[11, 11, 10]`, and exact packed
geometry. QSA MTP layers and unsupported QSA layouts keep the upstream path.
Qwen3-VL uses inline mode without an output gate and supports other eligible
power-of-two head sizes.

Projection GEMM, KV-cache publication and sigmoid gating are not fused.

**Side effects**: inputs are not mutated; outputs are newly allocated. Empty
tokens return empty outputs without launching. The custom op has a fake
implementation; graph replay reads current positions. Callers must provide
compatible Q/K normalization epsilon because the API takes a single epsilon.

## Origin and Differences

Extends the existing shared split/norm/MRoPE operator. PR #22086 adds optional
direct rotary lookup and in-kernel unit weight offsets, and routes eligible
QSA model calls through it. Omitting positions preserves the legacy semantics.

The wrapper uses one Triton launch entry for gathered-cache and full-cache
inputs and inline cos/sin, containing the normalization and rotary computation. Lookup mode is
selected by the compile-time `GATHER_CACHE` flag. Gathered-cache calls pass `None` for the
position pointer, both position strides, cache stride and cache row count.
These parameters are unused in that mode.

Full-cache calls pass the actual position strides, cache stride and cache row
count as runtime parameters listed in `do_not_specialize`. This includes the
changing axis stride of contiguous `[3, T]` positions. Vector dimensions and
other existing specialization policies are unchanged. CPU launch tests check
the mode and metadata contract; device compilation and timing are validated
separately.

## Test Cases

New QSA-mode tests compare against legacy gathered inputs and pre-offset
weights with `rtol=0, atol=0`. They include 0/1/32/129 tokens, 1/3 position axes,
BF16/FP32 weights, Q heads 2/12, KV heads 1, head size 256, partial width 64,
and graph replay. These cases target direct-position mode and do not validate
every shared caller.

Inline tests compare against pre-gathered rows and a PyTorch reference. The
BF16 long-position cases cover one and three axes through the last cache
row for default MRoPE and YaRN and update the position buffer across two
ACLGraph replays.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope.py
```
