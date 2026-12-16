# Split-QKV RMSNorm MRoPE

## Description

- **Function**: `triton_split_qkv_rmsnorm_mrope` splits a packed Q/K/V projection, applies per-head RMSNorm and multimodal RoPE to Q/K, and copies V and an optional Q gate to separate outputs. It serves Qwen3-VL, Qwen3.5 and the QSA attention path.
- **Formula**: For a Q/K head `x`, compute `y = x * rsqrt(mean(x^2) + eps) * weight + bias` in FP32, with bias omitted when absent. Rotate the prefix as `[y_1 * cos - y_2 * sin, y_2 * cos + y_1 * sin]`; copy the normalized suffix without rotation. The three MRoPE sections select temporal, height and width coefficients.
- **Algorithm flow**: Select a tile, partition work across vector cores, load shared weights, normalize and rotate Q/K, then store Q/K and copy V/Gate. Row and position address products use int64.
- **Supported modes**: NPU inference, optional gate, paired Q/K bias, partial RoPE, and interleaved or contiguous sections. Device measurements use Ascend910B3 with the actual vector-core count.

Here `T` is the token count, `D` is `head_size`, `R` is `rope_dim`, and `Q`/`KV` are the local Q/KV head counts multiplied by `D`.

### Input modes

- **Gathered coefficients** (`positions=None`): `cos_sin` is contiguous `[3, T, R]`, with a cosine half followed by a sine half per row. The caller supplies effective RMSNorm weights.
- **Direct lookup**: `cos_sin` is a nonempty BF16 cache `[C, R]` with contiguous columns; its row stride may exceed `R`. Positions are int32/int64 `[T]` or `[3, T]` on the input device, with actual strides preserved. A single position axis is reused for all three axes. Positions are clamped to `[0, C-1]` before lookup. QKV is contiguous packed BF16; contiguous weights `[D]` may be BF16, FP16 or FP32. The kernel adds one to raw zero-centered weights and rounds in the weight dtype before normalization.

Both modes use the same selector and kernel, return four separately allocated outputs, and leave inputs unchanged. `T=0` skips the kernel launch.

### Automatic tiling

`M` is the number of token rows processed per loop iteration. It is distinct from the number of heads and the total token range assigned to a core. The selector considers eligible single-token head grouping first, then M4, M2 and ordinary M1.

| Route | Work per iteration | Main selection conditions |
| --- | --- | --- |
| Head-grouped M1 | One token, heads distributed across cores | `T=1`, usable UB capacity, BF16 domain below, `2 <= max(num_q_heads, num_kv_heads) <= core_num` |
| M4 | Four token rows | BF16 domain below, at most two KV heads, both head counts at most 40, `working_set(4) < min(UB capacity, 192 KiB)` |
| M2 | Two token rows | Matching BF16/FP16 inputs, `D <= 256`, `working_set(2) < UB capacity` |
| Ordinary M1 | One complete token row | Other valid inputs |

The BF16 domain for grouped M1 and M4 is D256/R64, gate enabled, no bias, interleaved sections `(11, 11, 10)`, `eps=1e-6` with a positive actual vector-core count. Adaptive inputs use matching dtypes and contiguous packed layouts; direct cache/position views retain the strides described above. M2/M4 also require complete Q-head tiles (`num_q_heads % min(num_q_heads, 12) == 0`) and at least 24 tokens in the smallest active per-core partition. Head-grouped M1 uses independent Q/Gate and K/V head-validity masks.

Direct head grouping additionally requires a conservative two-row, single-Q/K-head working-set estimate plus 192 bytes for position/address carriers to be below UB capacity; gathered head grouping does not use this extra screen.

The shared UB (Unified Buffer) getter supplies detected capacity or its 192 KiB compatibility default. Device properties use the existing process-local cache. The integer resource estimate follows ordinary RoPE's tiling approach while accounting for MRoPE coefficients and Gate data:

```text
WorkingSet(M) = max(initialization, Q/K computation, output/V, complete single-row tail)
```

It includes weights/biases, compact and expanded coefficients, FP32 intermediates and retained K data. The tail budgets all Q heads. This is an empirical routing estimate rather than a compiler allocation bound.

M2/M4 share a body with Q-head tiles of `min(num_q_heads, 12)`, `multibuffer=False`, `num_stages=1` and `num_warps=32`; remainder rows use the complete single-row body. M1 keeps backend-default buffering. Direct-half RoPE applies on all routes.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `qkv` | Input | Fused projection `[T, (1 + has_gate) * Q + 2 * KV]`, where `Q = num_q_heads * head_size` and `KV = num_kv_heads * head_size`; with a gate, each Q head is followed by its gate head | Floating point | 2D ND, contiguous packed layout |
| `q_weight` | Input | Per-head Q RMSNorm scale `[head_size]` | Floating point | 1D ND |
| `k_weight` | Input | Per-head K RMSNorm scale `[head_size]` | Floating point | 1D ND |
| `cos_sin` | Input | Gathered planes `[3, T, rope_dim]`, or direct table `[C, rope_dim]` | Floating point | 3D or 2D ND |
| `num_q_heads` | Attribute | Local Q head count | Integer | Scalar |
| `num_kv_heads` | Attribute | Local K/V head count | Integer | Scalar |
| `head_size` | Attribute | Q/K/V head width and RMSNorm reduction width | Integer | Scalar |
| `eps` | Attribute | Positive RMSNorm stability constant | Float | Scalar |
| `mrope_section` | Attribute | Temporal, height, and width half-RoPE section lengths | Three integers | 1D list |
| `is_interleaved` | Attribute | Select interleaved rather than contiguous MRoPE frequency layout | Boolean | Scalar |
| `rope_dim` | Optional attribute | Rotated prefix width; defaults to `head_size` | Integer or `None` | Scalar |
| `q_bias` | Optional input | Post-norm Q bias `[head_size]` | Floating point or `None` | 1D ND |
| `k_bias` | Optional input | Post-norm K bias `[head_size]` | Floating point or `None` | 1D ND |
| `has_gate` | Attribute | Whether each Q head has a corresponding gate head in `qkv` | Boolean | Scalar |
| `weight_offset` | Optional attribute | Explicit Q/K weight offset; zero preserves the historical direct +1 or gathered effective-weight semantics | Float | Scalar |
| `positions` | Optional input | Direct positions `[T]` or `[3, T]`; defaults to `None` | int32/int64 | Actual strides preserved |
| `q_output` | Output | Normalized and rotated Q `[T, Q]` | Same as `qkv` | 2D ND |
| `k_output` | Output | Normalized and rotated K `[T, KV]` | Same as `qkv` | 2D ND |
| `v_output` | Output | Unmodified V `[T, KV]` | Same as `qkv` | 2D ND |
| `gate_output` | Output | Unmodified gate `[T, Q]`, or `[T, 0]` when absent | Same as `qkv` | 2D ND |

## Constraints

- Packed inputs and weights reside on the same NPU. M1 fallback does not add arbitrary-stride QKV support.
- Head counts and `D` are positive integers; `R` is positive, even and no greater than `D`. `mrope_section` contains three non-negative integers with `2 * sum(mrope_section) == R`; `eps` is finite and positive.
- `q_bias` and `k_bias` are supplied together or both omitted. Outputs use fresh storage; backward is not implemented.
- Token count, partition sizes and direct cache/position strides use runtime parameters with `do_not_specialize`. Route, head geometry, RoPE settings, pointer dtype and compiler options can still create JIT variants. Direct lookup reads current positions during execution; no host coefficient cache is introduced.

## Origin and Differences

- **Origin**: The existing vLLM-Ascend Split-QKV RMSNorm MRoPE operator; public signature and output layouts are preserved.
- **Differences**: Compute RoPE halves directly to reduce temporaries; batch eligible rows with bounded Q-head tiles; distribute eligible single-token head jobs across cores. Both input modes load each complete T/H/W coefficient row contiguously before axis selection and omit redundant coefficient and Q/Gate/K/V row masks on complete multi-row blocks.

## Test Cases

Host tests cover resource arithmetic, selection boundaries, launch arguments, addressing and ownership:

```bash
pytest --confcutdir=tests/ut/ops tests/ut/ops/test_split_qkv_rmsnorm_mrope_dispatch.py tests/ut/ops/test_rope_cache_specialization.py
```

Single-card tests compare Q/K against a CPU FP32 reference, cast to output dtype. They cover BF16/FP16, gate/no-gate, both section layouts, and natural M2/M4 routes with remainders in both input modes. Q/K must be finite, with at least 99% within `atol + rtol * abs(reference)` and an independent max-absolute-error limit:

| Output dtype | atol | rtol | Maximum absolute error |
| --- | --- | --- | --- |
| BF16 | 2^-6 | 2^-6 | 1 |
| FP16 | 2^-9 | 2^-9 | 0.1 |
| FP32 | 2^-16 | 2^-10 | 0.01 |

V/Gate copies are byte-exact, including signed zero. FP32 raw weights in direct BF16 calls still produce BF16 outputs. See the [contribution accuracy criteria](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_split_qkv_rmsnorm_mrope.py
```

Representative B3 public-entry checks cover all four routes in both input modes. The complete NPU suite, additional devices, workload-level JIT and model accuracy/performance/graphs remain pending; measured results are summarized in the PR.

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

## Integration validation boundary

Ordinary gathered/direct and caller-owned gate calls share the optimized body.
The separate Indexer preparation retains the upstream fused body and default
single-row launch; it does not use the ordinary M2/M4 selector. Grouped eligibility
uses the actual core count and retains `2 <= max(Q_heads, KV_heads) <= core_num`.
M4 retains its geometry, workload and UB screens without a fixed 40-core requirement.
The working-set estimate is unchanged and is not a compiler allocation guarantee.

Historical B3/A2 operator tables describe their tested snapshots. Additional A3
six-pair results cover P3 grouped (gathered 1.4620x, direct 1.6321x versus the frozen
PR ordinary M1) and H8/K2 direct M4 (1.4975x versus frozen upstream single-row main).
They are separate baselines and cannot be combined or multiplied. Full target raw
artifacts were not independently checked; these results retain report-only review
status. The historical optimized M2-to-M4 H8 regression remains recorded; the
accepted routing policy targets benefit over the frozen original baseline.

This final merged source adds upstream weight-offset/stable-gate compatibility;
its native compilation, numerics and performance have not been run. Prior kernel
objects are not final-source binary validation. The v0.34 public eager four-cell
comparison has unresolved negative results. Isolated natural M2/M4 remainder
operator checks do not establish the complete nightly suite, workload JIT behavior,
model accuracy or eager/graph performance. Those remain open integration work.
