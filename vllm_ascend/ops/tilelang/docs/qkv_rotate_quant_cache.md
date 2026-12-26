# qkv_rotate_quant_cache

## Description

- **Function**. [`qkv_rotate_quant_cache`](../qkv_rotate_quant_cache.py) returns
  packed MXFP4 queries and their scales. In the same launch, it writes packed
  keys, packed values and key scales into a paged cache. V uses static
  per-channel scales, so the operator never writes V scales.
- **Formula**. For each Q or K row `x`, compute `bf16(x @ qk_rotation_t.T)`
  with FP32 accumulation. Quantize each group of 32 channels to E2M1 using
  one dynamic E8M0 scale (`scale_alg=2`, `dst_type_max=7.25`). For V, use
  `y = bf16(v @ v_rotation_t.T)` when a rotation is supplied, or `y = v`
  otherwise. Convert `bf16(y * v_scale_reciprocal)` to E2M1. Each byte holds
  two FP4 values.
- **Supported products**. Ascend 950PR and 950DT. Single-card tests ran on 950DT.

### Algorithm flow

1. Each row represents one token and one head. The host splits `T.Kernel`
   blocks into Q, K and V ranges. Let `R = T * (H + 2 * K)` and
   `C = min(cube_cores, vector_cores // 2)`. Use 32 rows per tile when
   `R <= 64 * C`, 128 when `R >= 1280 * C`, and 64 otherwise. All sizes
   use double buffering.
2. If the tiles fit in one wave, each tile gets one block. Otherwise, K and V
   start with a share proportional to their row counts. K gets up to one
   extra block for TND or two for N2TGD to write scales. Q gets the remaining
   blocks, with at least one reserved for Q.
3. Cube accumulates each rotation in FP32 in L0C. Two Fixpipe `T.copy`
   transfers round the result to BF16 directly in the paired Vector UBs.
   The first subblock receives the leading half. The second receives the
   full tile and processes the trailing half. Both transfers start at the
   L0C matrix origin. Ready and release events protect buffer reuse.
   Without V rotation, Vector loads V directly into UB.
4. `T.SimdVF` computes Q/K scales and packs the FP4 data. Vector combines
   consecutive valid slots within a page into contiguous writes. For
   scattered slots, `T.SimtVF` writes individual payload words and K scales.

## Parameters

`T` is the token count, `H` and `K` are the local Q and KV head counts,
`D` is the head size, `P` is the page count and `B` is the page size in tokens.
Only `kv_layout` and the keyword-only `v_rotation_t` have defaults.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q` | Input | Query | BF16 | `[T,H,D]` |
| `k`, `v` | Input | Key and value | BF16 | `[T,K,D]` |
| `qk_rotation_t` | Input | Transposed Q/K rotation matrix | BF16 | `[D,D]` |
| `v_scale_reciprocal` | Input | Inverse V scale per head and channel | BF16 | `K * D` elements in head-major order |
| `slots` | Input | Physical cache slot per token | int32 or int64 | `[T]` |
| `k_cache`, `v_cache` | Input/Output | Packed K and V, updated in place | uint8 | Paged views below |
| `k_scale_cache` | Input/Output | Dynamic K scales, updated in place | uint8 | Paged view below |
| `n2tgd` | Attribute | Select the Q scale layout | bool | Scalar |
| `kv_layout` | Attribute | Cache layout, defaults to `PA_NZ` | str | Scalar |
| `v_rotation_t` | Input | Transposed V rotation matrix, defaults to `None` | BF16 | `[D,D]` |
| `q_packed` | Output | Packed query | uint8 | `[T,H,D/2]` |
| `q_scales` | Output | Dynamic Q scale pairs | uint8 | `[T,H,D/64,2]` when `n2tgd=False`, `[K,T,H/K,D/64,2]` otherwise |

### Paged views

| Layout | K and V | K scales |
| --- | --- | --- |
| `PA_NZ` | `[P,K,D/64,B,32]` | `[P,K,B/16,D/64,16,2]` |
| `PA_BBND` | `[P,B,K,D/2]` | `[P,B,K,D/64,2]` |
| `PA_BNBD` | `[P,K,B,D/2]` | `[P,K,B,D/64,2]` |

## Constraints

- All tensors must reside on the same NPU. `D` is 128 or 256, `1 <= K <= 16`,
  `H` is a positive multiple of `K`, and `max(T, 1) * H <= 2**32 - 1`.
  The wrapper makes strided Q/K/V inputs contiguous. Rotation matrices,
  reciprocals and slots must already be contiguous.
- `P > 0` and `B` is 128, 256, 512 or 1024. The three cache views have
  disjoint, contiguous page payloads and a common page stride. Base addresses
  and page strides must be 32-byte aligned.
- Use distinct valid slots. Slots outside `[0, P * B)` skip cache writes.
  An empty input leaves the cache unchanged.
- At `D=256` with 128 rows, each Cube uses 256 KiB of L1 and 256 KiB of L0C.
  Each Vector subblock uses two 64 KiB BF16 input buffers, 16 KiB for packed
  data and 16 KiB for Q/K scales. V reciprocals use up to 8 KiB. The three
  branches share output buffers. No persistent workspace is required.
- The per-device JIT key includes tile height, cache layout, V rotation,
  slot dtype, Q and KV head counts and head size. Token count, page geometry,
  block counts and Q scale layout remain dynamic. The first eager call
  compiles the selected variant on demand. ACL Graph capture reuses the
  executable from the matching eager forward and raises on a cache miss.
  The standalone Python wrapper does not support `torch.compile(fullgraph=True)`.

## Attention integration

MXFP4 attention automatically uses this operator for eligible layers with Q/K
rotation when TileLang is installed. Both `D=128` and `D=256` are supported.
Other layers use unfused preparation. In both paths, FlashInfer QFA reads
static per-channel V scales directly from the layer (`quant_mode=14`).
Cross-layer KV sharing is unsupported.

## Test Cases

The single-card test compares Q/K against FP32 rotation followed by TorchNPU
dynamic MX quantization. The V reference applies per-channel scaling and
rounds E2M1 ties to even. Packed outputs, scales and the full cache allocation,
including guard bytes, must match exactly. Cases cover both head sizes, all
three layouts, partial tiles, invalid slots, strided inputs and ACL Graph replay.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/tilelang/test_qkv_rotate_quant_cache.py
```

## Example

For two tokens, 16 Q heads, two KV heads and a head size of 256, the default
`PA_NZ` layout uses three cache views. This call skips V rotation.

```python
from vllm_ascend.ops.tilelang.qkv_rotate_quant_cache import qkv_rotate_quant_cache

q_packed, q_scales = qkv_rotate_quant_cache(
    q, k, v, qk_rotation_t, v_scale_reciprocal, slots,
    k_cache, v_cache, k_scale_cache, n2tgd=True,
)
assert q_packed.shape == (2, 16, 128)
assert q_scales.shape == (2, 2, 8, 4, 2)
```
