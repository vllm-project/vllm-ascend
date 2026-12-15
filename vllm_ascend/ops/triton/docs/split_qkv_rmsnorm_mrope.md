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
| `weight_offset` | Optional attribute | Explicit offset applied to Q/K weights in their parameter dtype; defaults to zero |
| `inv_freq` | Optional input | Contiguous FP32 inverse frequencies of length `rope_dim / 2` |
| `cos_sin_scale` | Optional attribute | Cosine and sine amplitude in inline mode, default 1.0 |
| Return | Output | Flattened Q, K, V and Gate tensors; independent allocations |

## Constraints

Legacy callers omit positions and provide gathered rotary rows and effective
norm weights (including any unit offset). In direct-position mode, QKV must be
contiguous BF16, and positions/cache must be on the same device. The full cache
is nonempty BF16 `[cache_rows, rope_dim]` with contiguous rotary width. Weights
are contiguous `[head_size]` on the QKV device in BF16, FP16 or FP32.

Direct cache-gather mode adds one to raw Q/K weights **in their parameter dtype**
before normalization; legacy mode does not. Inline cos/sin callers pass
`weight_offset=1.0` when their model uses `1 + weight`, and pass zero otherwise.
Do not pass pre-offset weights when requesting a nonzero offset. Positions are
clamped inside the kernel and may have non-contiguous token/axis strides.
Single-axis inputs reuse the position across the three rotary axes. QSA keeps
this mode to preserve the cache's exact rotary values. On-device sin/cos can
round differently from the precomputed values in BF16.

Inline mode takes one or three position axes and FP32 inverse frequencies.
For YaRN, pass the model's corrected inverse frequencies and its amplitude
scale. The kernel multiplies the FP32 cosine and sine by this scale before
rounding them to the QKV dtype. Pass raw Q/K weights and set `weight_offset` to
reproduce the model's normalization weights. Use valid model position IDs.
Qwen3-VL and Qwen3.5 use this mode for eligible projections. The Q-head tile is
padded to the next power of two,
so the query-head count may be any positive integer; KV-head count, head size
and rotary width must remain powers of two.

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

### Stable gate output

`triton_split_qkv_rmsnorm_mrope_with_gate_out` accepts a caller-owned contiguous
`[tokens, q_size]` gate buffer on the QKV device, with matching dtype. It returns
Q/K/V and writes the pre-sigmoid gate into that buffer. The registered custom op
declares `gate_output` as mutated. This avoids copying an allocated temporary
gate into the model's stable output buffer; fallback projection must still
populate that buffer before returning.

Both wrappers accept `weight_offset`. A nonzero offset is applied exactly once,
including when direct positions are supplied. With offset zero, direct-position
mode retains its historical implicit unit offset; gathered-cache mode retains
its historical effective-weight interpretation. QSA passes raw weights and an
explicit unit offset. Weight addition rounds to the parameter dtype before
normalization, matching a separately materialized Gemma norm weight.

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

Additional A3/A5 device tests cover caller-owned gate output and explicit unit
offset in gathered/direct-position modes at 0/1/32/129/3584 tokens, using local
12-head QSA geometry. These compare all Q/K/V/gate outputs exactly against the
legacy gathered-cache launch with materialized effective weights. The tests
are provided independently of whether hardware validation has completed for
the current PR revision.

Inline tests compare against pre-gathered rows and a PyTorch reference. The
BF16 long-position cases cover one and three axes through the last cache
row for default MRoPE and YaRN and update the position buffer across two
ACLGraph replays. The YaRN cases sample across the cache for Qwen3.5 and
Qwen3-VL shapes and check the Q and K mismatch rates and maximum absolute errors.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope.py
```

## Qwen4Exp separate-projection Indexer preparation

`triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out` also accepts an optional
`index_projection` BF16 tensor. When supplied, the first input contains only main
QKV/gate, and the second contains replicated Indexer Q/K. Both inputs must be
contiguous, on the same device and have equal token counts. No projection inputs
or weights are concatenated in this path. Without the optional input the existing
packed INT8 projection caller is unchanged.

The kernel writes main Q, interleaved K/V, normalized/rotated Indexer Q, raw
Indexer K, the caller's gate buffer, and an INT32 PCP payload. Its first 64 INT32
columns bit-pack 128 BF16 K elements; the last three columns store RoPE positions.
Consumers may gather the payload once and restore its row mapping, rather than
gathering K and positions separately. Positions can have one axis or three axes,
including non-contiguous axis views. Model integration selects the separate-input
path for compatible MXFP8 projections, including eager MTP. MTP graph capture
retains the existing rotary-workspace fallback; a single operator replay test
does not validate the complete model's captured workspace lifetime.

Input widths and head counts remain JIT specializations. Token counts and rotary
strides keep the existing non-specialization controls; the optional input adds one
static packed/separate variant. No new warmup registry or runtime switch is added.

CPU wrapper contracts are covered in `tests/ut/ops/test_rope_cache_specialization.py`.
For NPU checks of gate output, packed and separate Indexer projections,
and PCP payloads, run
`pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope.py`.
