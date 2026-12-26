# Split QKV, RMSNorm and MRoPE

## Description

- **Location**: `vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope.py`.
- **Function**: shared wrapper `triton_split_qkv_rmsnorm_mrope` splits packed
  Q/K/V and optional Gate, normalizes Q/K and applies rotary encoding.
- **Formula**: normalize Q and K by `rsqrt(mean(x**2) + eps)`, multiply by their
  effective norm weights, optionally add biases, round the normalized head to
  the activation dtype, then apply MRoPE to the rotary dimensions with each
  product rounded to the activation dtype before the sum. V and pre-sigmoid Gate
  are extracted without normalization.
- **Algorithm flow**: distribute token work across vector cores, read packed
  heads and norm weights, select rotary values, compute Q/K and write outputs.
- **Caller**: the QSA `AscendQwen4ExpQSAAttention._project_qkv_gate` uses the new
  direct-position mode. Other shared callers may retain the legacy mode.
- **Supported modes**: NPU shared operator. QSA direct-position tests target A2, A3 and A5.

## Parameters

| Parameter | Role | Meaning |
| --- | --- | --- |
| `qkv` | Input | Packed projection `[tokens, q_size + gate_size + 2*kv_size]` |
| `q_weight`, `k_weight` | Input | Per-channel norm weights `[head_size]` |
| `cos_sin` | Input | Legacy gathered rows, or full cache with positions |
| `num_q_heads`, `num_kv_heads`, `head_size` | Attributes | Local projection geometry |
| `eps`, `mrope_section`, `is_interleaved` | Attributes | Norm and rotary configuration |
| `rope_dim` | Optional attribute | Rotary width, defaults to head size |
| `q_bias`, `k_bias` | Optional inputs | Per-channel normalization biases |
| `has_gate` | Attribute | Whether packed Q also contains a per-head gate |
| `positions` | Optional input | int32/int64 `[tokens]` or `[3, tokens]` |
| `weight_offset` | Optional attribute | Explicit offset applied to Q/K weights in their parameter dtype; defaults to zero |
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
the three rotary axes.

The model integration is narrower than the shared API: enabled output gate,
head size 256, rotary width 64, NeoX-style interleaved sections `[11, 11, 10]`,
and exact packed geometry. MTP layers and unsupported layouts keep the upstream
path. Projection GEMM, KV-cache publication and sigmoid gating are not fused.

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

The kernel rounds normalized Q/K heads to the activation dtype before RoPE and
rounds each RoPE product to the activation dtype before adding. This matches the
eager RMSNorm/GemmaRMSNorm storage boundary and vLLM's decomposed RoPE
arithmetic, and matches the Indexer QSA RMSNorm/MRoPE kernel. Keeping the
combined rotation in FP32 otherwise diverges from the eager path and changes
BF16 greedy/MTP acceptance on Qwen3.8-Flash-Next and Qwen4-35B-A3B.

The wrapper uses one Triton launch entry for gathered-cache and full-cache
inputs, containing the normalization and rotary computation. Lookup mode is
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

Additional A2/A3/A5 device tests cover caller-owned gate output and explicit unit
offset in gathered/direct-position modes at 0/1/32/129/3584 tokens, using local
12-head QSA geometry. These compare all Q/K/V/gate outputs exactly against the
legacy gathered-cache launch with materialized effective weights. The tests
are provided independently of whether hardware validation has completed for
the current PR revision.

`test_split_qkv_rmsnorm_mrope_activation_rounding` pins BF16/FP16 RMSNorm and
RoPE activation-dtype boundaries with exact `rtol=0, atol=0` comparisons. Its
constant-magnitude fixture fixes the RMS variance so any removed rounding cast
changes the output.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope.py
```

## Qwen4Exp joint QKV and Indexer preparation

`triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out` also accepts an optional
`index_projection` BF16 tensor. When supplied, the first input contains only main
QKV/gate, and the second contains replicated Indexer Q/K. Both inputs must be
contiguous, on the same device and have equal token counts. No projection inputs
or weights are concatenated in this path. Without the optional input the existing
packed INT8 projection caller is unchanged.

The kernel writes main Q, K/V, normalized/rotated Indexer Q, raw
Indexer K, the caller's gate buffer, and an INT32 PCP payload. Its first 64 INT32
columns bit-pack 128 BF16 K elements; the last three columns store RoPE positions.
Consumers may gather the payload once and restore its row mapping, rather than
gathering K and positions separately. Positions can have one axis or three axes,
including non-contiguous axis views. Model integration selects the separate-input
path for compatible MXFP8 projections, including eager MTP. MTP graph capture
retains the existing rotary-workspace fallback; a single operator replay test
does not validate the complete model's captured workspace lifetime.

The Qwen4Exp target can merge projections for eligible MXFP8 C8 layers
with an E4M3 Indexer, no PCP, no LoRA and no HiSparse. After merging, fallback
uses the merged weights because the separate Indexer projection no longer
exists. The model passes `planar_kv=True` for MXFP8 C8 at the joint wrapper
boundary. Other callers retain the default interleaved output.

Both layouts expose KV shape `[T, 2, D]`, where `D = num_kv_heads * head_size`.
Planar storage uses a transposed view of `[2, T, D]` so the K and V slices are
individually contiguous. The fake implementation mirrors the real strides.
Only the gate buffer is mutated. The planar test uses 129 rows because at one
row both layouts have contiguous slices.

The token strides of the two outputs are constexpr values. At fixed geometry
they change from `2 * D` to `D` together, so using both layouts can add one
variant per existing configuration. Neither stride depends on token count.
Input widths and head counts remain JIT specializations. Token counts and rotary
strides keep the existing non-specialization controls; the optional input adds one
static packed/separate variant. No new warmup registry or runtime switch is added.

CPU wrapper contracts are covered in `tests/ut/ops/test_rope_cache_specialization.py`.
For NPU checks of gate output, packed and separate Indexer projections,
and PCP payloads, run
`pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope.py`.

### Optional Indexer payload

The joint operator defaults to writing the PCP payload. Non-PCP callers set
`write_index_payload=False` and receive an empty INT32 tensor of shape
`[tokens, 0]` in the same output slot. The zero compile-time payload width
removes both packing and stores while preserving raw Indexer K. At D128 this
avoids 268 bytes of output per token. This flag is independent of KV layout.
