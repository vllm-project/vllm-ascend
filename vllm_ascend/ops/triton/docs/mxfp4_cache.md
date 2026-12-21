# MXFP4 V quantization and KV cache writes

- [`quantize_mxfp4_v`](#quantize_mxfp4_v) returns packed V bytes.
- [`write_mxfp4_cache`](#write_mxfp4_cache) quantizes V and updates the paged cache in place.

## `quantize_mxfp4_v`

### Description

- **Function** — Apply static per-channel V scales and return a new packed
  tensor. [`write_mxfp4_cache`](#write_mxfp4_cache) uses this tensor on
  the unfused C4A4 path. Quantization alone leaves all inputs unchanged.
- **Formula** — For channel `c` of head `h`, compute
  `x = float32(value[t,h,c]) * float32(reciprocal[h,c])`.
  Round the magnitude to the nearest E2M1 level in
  `{0, 0.5, 1, 1.5, 2, 3, 4, 6}`, breaking ties toward the even code.
  Magnitudes above 6 saturate to 6. Bit 3 stores the sign, including signed zero.
  Each output byte is `code[2*i] | (code[2*i+1] << 4)`.
- **Algorithm flow** — Load one reciprocal per channel, split adjacent
  channels into even and odd lanes, multiply in FP32 and pack each pair.
  Each program reuses its reciprocals across token tiles.
- **Supported modes** — Ascend 950 C4A4, eager execution and ACL Graph replay.
  A2/A3 model integration is outside the target configuration.

### Parameters

[`quantize_mxfp4_v(value, reciprocal)`](../mxfp4_cache.py) requires both inputs.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `value` | Input | V before quantization | BF16 in C4, FP16 and FP32 also tested standalone | `[T,H,D]`, contiguous or strided |
| `reciprocal` | Input | Positive inverse V scales in head-major order | BF16 in C4, FP16 and FP32 also tested standalone | `H*D` elements, contiguous or strided |
| Packed V | Output | Two E2M1 codes per byte | uint8 | Contiguous `[T,H,D/2]` |

### Constraints

- `T` is the token count, `H` the number of local KV heads and `D` the head
  dimension. Use positive `H` and positive even `D`. For `T=0`, the function
  returns an empty packed tensor without launching the kernel.
- Use finite floating-point inputs on the same NPU. Flatten the reciprocals
  in head-major order so index `h*D + c` scales channel `c` of head `h`.
- Graph replay retains captured addresses, shapes, strides and dtypes.
  Update input contents in place. The graph includes any copies needed
  to make strided inputs contiguous.

### Origin and Differences

- **Origin** — Ascend-specific implementation for static V scaling in C4A4.
- **Differences** — Each program processes up to 8,192 channels. Smaller
  token tiles expose more parallelism during decode. Larger tiles reuse
  scales over more tokens during prefill.

### V quantization JIT specialization and recompilation

The kernel compiles lazily with default compiler options. `WIDTH = H*D`
determines the row stride. `CHANNEL_TILE` rounds the width up to a power of
two, capped at 8,192. `TOKEN_TILE` determines the number of rows per tile.
All three are compile-time constants. The loop and tail mask use the runtime
argument `num_tokens` with `do_not_specialize`.

The wrapper chooses a target of 2,048 elements when `T * CHANNEL_TILE`
is at most 16,384, 8,192 when it reaches 2,097,152, and 4,096 in between.
It sets `TOKEN_TILE = max(1, target // CHANNEL_TILE)`.

| Local KV heads at D256 | Token count and corresponding `TOKEN_TILE` |
| --- | --- |
| 2 | 1–32 → 4, 33–4,095 → 8, 4,096 and above → 16 |
| 1 | 1–64 → 8, 65–8,191 → 16, 8,192 and above → 32 |

The first request in a new tile range can trigger compilation even after
graph capture. Within a range, changing the token count reuses the executable
when the other keys, including input dtypes and pointer alignment, stay fixed.

In the [writer probe](#measured-variants), quantization
compiled four variants during startup and one more at 4,096 tokens with
two heads. In the separate [model run](#model-run),
the V kernel compiled once during initialization and once each at 80 and
4,096 tokens. Repeated requests added no variants.

### Test Cases

The parameterized `test_quantize_mxfp4_v` runs 18 accuracy cases and four
invalid-input cases. At D256, the TP1 and TP2 shapes cover one-token decode,
four-token MTP verification and both token tile transitions for each head
count. Other inputs exercise D128, empty and partial tiles, a non-power-of-two
width and a second channel tile beyond 8,192 channels.

For each valid input, `_quantize_mxfp4_v_cpu` multiplies in FP32, searches the
E2M1 codebook with even codes first to resolve ties, and packs adjacent
channels into bytes. Directed cases check signed zero, rounding midpoints
and their neighbors, saturation, FP32 multiplication and nibble order.
The strided reciprocal case recomputes the CPU reference with changed inputs
for graph replay. All comparisons require an exact match (`rtol=0`, `atol=0`).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_triton_mxfp4_kv_cache_write.py -k test_quantize_mxfp4_v
```

## `write_mxfp4_cache`

### Description

- **Function** — `AscendC4MXFPAttentionBackendImpl.forward` uses this
  [writer](../mxfp4_cache.py) on the unfused C4A4 path when the layer owns
  K and V. The fused TileLang path writes directly to the cache.
- **Formula** — For token `t` with a valid slot, compute
  `page, offset = divmod(slot_mapping[t], B)`. Store the token's packed K,
  packed V and K scales at this page and offset in the selected layout.
- **Algorithm flow** — Call [`quantize_mxfp4_v`](#quantize_mxfp4_v) to
  pack V, then scatter all three sections. FlashInfer QFA reads static V
  scales from the layer, so the cache has three views.
- **Supported modes** — Ascend 950 C4A4, eager execution and ACL Graph replay.
  A2/A3 model integration is outside the target configuration.

### Parameters

`write_mxfp4_cache(key, value, key_scale, reciprocal, kv_cache, slot_mapping, *, kv_layout="PA_NZ")`
updates the cache in place and returns `None`. Only `kv_layout` is optional.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `key` | Input | Already packed K | FP4 byte pairs | Contiguous `[T,H,D/2]` |
| `value` | Input | V before quantization | BF16 in C4 | `[T,H,D]`, contiguous or strided |
| `key_scale` | Input | One E8M0 scale per 32 K channels | E8M0 bytes | Contiguous `[T,H,D/64,2]` |
| `reciprocal` | Input | Positive inverse V scales in head-major order | BF16 in C4 | `H*D` elements, contiguous or strided |
| `kv_cache` | Input/Output | K, V and K scale views, in that order | uint8 views | Paged layouts below |
| `slot_mapping` | Input | Physical slot per token | int32 or int64 | `[T]`, contiguous or strided |
| `kv_layout` | Attribute | Physical cache layout | str | `PA_NZ` (default), `PA_BBND` or `PA_BNBD` |

### Constraints

- `T` is the token count, `H` the positive number of local KV heads and `D`
  the head dimension. Use finite inputs on the same NPU. For `T=0` the
  writer leaves the cache unchanged.
- The writer requires `D=128` or `D=256`. For `P` pages of `B` tokens, use
  `mxfp4_paged_cache_views` with `B` a positive multiple of 64. The page stride
  includes padding. The physical sections are K, K scales, then V.
- Use distinct valid slots in `[0, P*B)` and `-1` for padding. The page and row
  are `divmod(slot, B)`. The caller orders writes before QFA reads or page reuse.
- Replay uses the captured tensor addresses, shapes, strides and dtypes.
  Update tensor contents in place before replay. Contiguous copies of strided V
  and reciprocal inputs are part of the captured operations.

| Layout | Packed K and V | K scales |
| --- | --- | --- |
| PA_NZ | `[P,H,D/64,B,32]` | `[P,H,B/16,D/64,16,2]` |
| PA_BBND | `[P,B,H,D/2]` | `[P,B,H,D/64,2]` |
| PA_BNBD | `[P,H,B,D/2]` | `[P,H,B,D/64,2]` |

### Origin and Differences

- **Origin** — Ascend-specific C4A4 implementation. The PA_NZ path reuses
  the C8 byte scatter for packed K and V.
- **Differences** — PA_NZ scatters K scales separately in 16-token segments.
  PA_BBND and PA_BNBD use a Triton row scatter for each section, with
  token-major and head-major row order respectively.

### Scatter JIT specialization and recompilation

The writer first runs [V quantization](#v-quantization-jit-specialization-and-recompilation).
The scatter kernels compile lazily with default compiler options. Types,
pointer alignment and integer specialization can affect reuse. The launch
grid and tensor contents are outside the compile key.

| Kernel | Compile-time inputs and purpose | Runtime inputs |
| --- | --- | --- |
| PA_NZ K scales | `HEADS`, `GROUPS`, `SLOT_STRIDE`, `BLOCK_TOKENS`, `PAGE_STRIDE` define addressing. `TILE` bounds the address vector. | `num_scales` bounds the tail. `slot_capacity` masks invalid slots. |
| Dense scatter | `HEADS`, `WIDTH`, `HEAD_MAJOR`, `BLOCK_TOKENS`, `PAGE_STRIDE` define row order and offsets. `TILE` sets the vector length. | `tokens` bounds the tail. Slot stride and capacity retain default specialization. |

The scatter kernels use `do_not_specialize` for `num_scales` and `tokens`.

#### Measured variants

The following counts are specific to Ascend 950DT, triton-ascend 3.6.0.post2,
torch-npu 2.13.0.post1 and vLLM 0.35.0. A Triton compilation listener counted
V quantization, PA_NZ K-scale scatter and dense row scatter. The counts
exclude the shared C8 byte scatter. A cache miss counted as a compilation, a disk
hit as a restore. In-process reuse and graph replay do not invoke the compiler.

An isolated writer probe used BF16 V and reciprocals, contiguous int32 slots,
D256 and 512-token pages. It ran PA_NZ with two then one local KV heads,
followed by PA_BBND and PA_BNBD with two heads. For each configuration it
started with 1, 4, 16 and 3,325 tokens, then submitted 2, 8, 32, 33, 64, 65,
128, 4,095 and 4,096 tokens and repeated both sequences. All four configurations
shared a process and cache.

| Dense scatter setting | Startup compiles | Request compiles | Repeat compiles | New process with populated cache |
| --- | ---: | ---: | ---: | --- |
| Default token specialization | 14 | 1 | 0 | 15 restores, 0 compiles |
| Exclude `tokens` | 10 | 1 | 0 | 11 restores, 0 compiles |

The default specialized `tokens=1` separately for two layouts and two row
widths (128 bytes for K/V and 8 for K scales). Excluding the token count
reduced dense scatter variants from 8 to 4. The five V quantization and two
NZ K-scale variants were unchanged. The one new request variant was the
4,096-token V tile with two KV heads.

On the same device type, 21 alternating NPU-event samples per case timed
the public writer after five warmup replays (10 replays of 16 calls per
sample). With two KV heads, D256 and 1, 4, 128 or 4,096 tokens across the
two dense layouts, median per-call time changed by −0.15% to +0.27%.
This measures steady graph replay, excluding compilation.

#### Model run

A separate cold Qwen3.6-35B-A3B run used TP1, MTP with three draft tokens,
`FULL_DECODE_ONLY`, a 4,096-token batch budget and at most four sequences.
The test process disabled TileLang to exercise the unfused PA_NZ writer.
The model uses two local KV heads, D256, BF16 V and reciprocals, int32
slots and 512-token blocks. Only PA_NZ ran in the model, so the dense
scatter change does not affect these counts.

| Model phase | New compilations | Trigger |
| --- | ---: | --- |
| Initialization through graph capture | 2 | V tile 4 and the NZ K-scale scatter |
| First two prompts | 0 | 17 and 27 tokens |
| Same prompts doubled | 1 | 80 tokens selected V tile 8 |
| Input lengths 1, 4, 32, 33, 128, 4,095 and 4,096 | 1 | 4,096 tokens selected V tile 16 |
| Repeat those lengths with different prefixes | 0 | All variants already compiled |

### Test Cases

The five cases exercise all three layouts with 512-token pages. PA_NZ
covers Qwen3.6-35B-A3B at D256 with two local KV heads at TP1 and one at
TP2, plus D128. The tests use int32 and int64 slots, strided inputs,
page boundaries, padding slots and an out-of-range slot.

The CPU reference places known bytes by slot. The tests compare the entire
allocation, including padding, a nonzero storage offset and a guard page,
before and after graph replay with changed inputs and slot assignments.
All bytes must match exactly (`rtol=0`, `atol=0`).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_triton_mxfp4_kv_cache_write.py -k test_mxfp4_writer_targets_paged_bytes
```
