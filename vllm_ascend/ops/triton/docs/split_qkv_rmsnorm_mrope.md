# Split-QKV RMSNorm MRoPE

## Description

[Implementation](../linearnorm/split_qkv_rmsnorm_mrope.py)

- **Function**: `triton_split_qkv_rmsnorm_mrope` splits a packed Q/K/V projection, applies per-head RMSNorm and multimodal RoPE to Q/K, and copies V and an optional Q gate to separate outputs. It serves Qwen3-VL, Qwen3.5 and the QSA attention path.
- **Formula**: For a Q/K head `x`, compute `y = x * rsqrt(mean(x^2) + eps) * weight + bias` in FP32, with bias omitted when absent. Rotate the prefix as `[y_1 * cos - y_2 * sin, y_2 * cos + y_1 * sin]`; copy the normalized suffix without rotation. The three MRoPE sections select temporal, height and width coefficients.
- **Algorithm flow**: Select a tile, partition work across vector cores, load shared weights, normalize and rotate Q/K, then store Q/K and copy V/Gate. Row and position address products use int64.
- **Supported modes**: NPU inference, optional gate, paired Q/K bias, partial RoPE, and interleaved or contiguous sections. Tiling uses the actual vector-core count and the shared UB-capacity getter.

Here `T` is the token count, `D` is `head_size`, `R` is `rope_dim`, and `Q`/`KV` are the local Q/KV head counts multiplied by `D`.

### Input modes

- **Gathered coefficients** (`positions=None`): `cos_sin` is contiguous `[3, T, R]`, with a cosine half followed by a sine half per row. With `weight_offset=0`, the caller supplies effective RMSNorm weights.
- **Direct lookup**: `cos_sin` is a nonempty BF16 cache `[C, R]` with contiguous columns; its row stride may exceed `R`. Positions are int32/int64 `[T]` or `[3, T]` on the input device, with actual strides preserved. A single position axis is reused for all three axes. Positions are clamped to `[0, C-1]` before lookup. QKV is contiguous packed BF16; contiguous weights `[D]` may be BF16, FP16 or FP32. With `weight_offset=0`, the kernel adds one to raw zero-centered weights and rounds in the weight dtype before normalization.

The ordinary wrapper uses the same selector and kernel for both modes, returns four separately allocated outputs, and leaves inputs unchanged. `T=0` skips the kernel launch. The caller-owned Gate and fused Indexer variants are described below.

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

## Caller-owned Gate output

`triton_split_qkv_rmsnorm_mrope_with_gate_out` accepts the ordinary wrapper's
QKV, weights, coefficients and geometry, plus a required contiguous Gate buffer
`[T, Q]` with the QKV dtype and device. It always uses the gated packed layout.
It returns `(q_output, k_output, v_output)` and writes the unmodified pre-sigmoid
Gate into the supplied buffer. Its registered custom op declares `gate_output`
as mutated. Other inputs remain unchanged. It shares the ordinary selector and
kernel, including single-row and grouped processing and multi-row remainders.

Both ordinary wrappers accept `weight_offset`. A nonzero value is added exactly
once to each Q/K weight, including in direct mode. With zero, gathered mode uses
weights as supplied and direct mode uses the implicit unit offset described
above. The addition rounds to the parameter dtype before FP32 normalization.
This matches separately materializing an effective RMSNorm weight. The caller
must supply a Gate buffer even for `T=0`; the empty call skips the kernel.

## Fused Indexer preparation

`triton_split_qkv_indexer_qk_rmsnorm_mrope_with_gate_out` prepares main QKV/Gate,
Indexer Q/K and a context-parallel (PCP) payload in one launch. It uses its dedicated single-row
kernel and does not enter the ordinary M2/M4 selector. Its required attributes
are the main Q/KV head counts and `head_size`, `index_num_q_heads`,
`index_head_size`, `eps`, `index_eps`, `mrope_section` and `rope_dim`. Let
`I = index_head_size` and `N = index_num_q_heads`.

The projection inputs are contiguous BF16 tensors with equal token counts on
the same NPU. Two layouts are supported:

- **Packed**: `projection` has shape `[T, 2*Q + 2*KV + (N+1)*I]`. The main
  per-head Q/Gate region and K/V region are followed by Indexer Q then Indexer K.
  `index_projection=None`.
- **Separate**: `projection` has shape `[T, 2*Q + 2*KV]` and `index_projection`
  has shape `[T, (N+1)*I]`. No concatenation is required before the call.

The cache and positions follow direct-lookup rules. `I` is positive and even,
with `rope_dim <= I`. `index_q_weight` is contiguous BF16 `[I]` on the projection
device. Main Q/K weights follow the direct-mode dtype rules. Main Q/K use a unit
weight offset; Indexer Q uses `(1 + index_q_weight)` in its RMSNorm and applies
the same MRoPE axis selection to its rotary prefix. This variant always uses
interleaved MRoPE sections and has no bias arguments. The Indexer Q weight
offset is evaluated in FP32; normalized Indexer Q is rounded to BF16 before
RoPE, whose products and sums are also rounded to BF16. A caller-owned `[T, Q]` Gate buffer is required and written in place.

The return value is `(q_output, kv_output, index_q_output, index_k_output,
index_payload)`:

| Output | Shape | Contents |
| --- | --- | --- |
| `q_output` | `[T, Q]` | Main normalized and rotated Q |
| `kv_output` | `[T, 2, KV]` | Normalized/rotated K at index 0, copied V at index 1 |
| `index_q_output` | `[T, N, I]` | Normalized and rotated Indexer Q |
| `index_k_output` | `[T, 1, I]` | Unmodified Indexer K |
| `index_payload` | `[T, I/2 + 3]` | INT32 packed Indexer K bits and raw positions |

All outputs except the INT32 payload are BF16. The first `I/2` payload words
pack adjacent BF16 K elements into the low/high 16 bits of each INT32 word.
The final three words contain the original T/H/W positions converted to INT32,
before cache-lookup clamping; a one-axis position is repeated for all three.
For `I=128`, the payload width is 67. Empty-token calls return empty outputs
without launching. Token counts and position/cache strides retain runtime
non-specialization; the packed/separate layout is a static JIT variant. These
shapes describe the interface and payload layout; device qualification is
limited to tested geometries.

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

Operator checks cover representative routes and input modes. The complete NPU/CI suite, workload-level JIT behavior, and matched model accuracy and eager/graph performance remain separate validation work. Kernel-duration benchmarks do not establish model-level speedups.
