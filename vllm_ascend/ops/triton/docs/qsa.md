# Qwen4 Exp FP8 indexer and MXFP8 KV cache writes

## Description

Qwen3.8-Flash-Next uses two scale formats on Ascend 950. The optional FP8
LightningIndexerV2 ranks four-token groups with one FP32 scale per indexer
row and head. The main attention cache stores E4M3 keys and values with
E8M0 scales. Both paths use [QSA Triton kernels](../qwen4_exp/qsa.py).

For an MXFP8 layer, a prefill-only KV producer can restore selected history
to a temporary BF16 workspace and overlay the current K/V rows. Direct GBSA
consumes the persistent MXFP8 cache in quantization mode 6, including during
decode. Layers skipped by the cache recipe can keep BF16 KV. A2/A3 INT8 C8 cache
writes and query preparation are documented in [qwen4_exp_c8.md](qwen4_exp_c8.md).
See [Union prefill](union_cache.md) and [GBSA input preparation](qwen4_exp_qsa_dispatch.md).

## Parameters

### quantize_qsa_indexer_rows(x)

| Parameter | Direction | Shape and dtype | Layout |
| --- | --- | --- | --- |
| `x` | Input | BF16 `[N, H, 128]` | Token, index head, channel. The kernel reads all three strides. |
| Codes | Output | E4M3 `[N, H, 128]` | Contiguous |
| Scale | Output | FP32 `[N, H, 1]` | Contiguous |

For each row and head, compute `s = max(abs(float32(x))) / 448`, using
`s = 1` for an all-zero vector. Return `E4M3(x / s)` and `s`. The wrapper
selects the tile size from the total number of independent rows, `N * H`.
One Triton kernel processes 8 rows per program below 1,024 rows and 32 rows
per program otherwise. On Ascend 950, smaller tiles reduce padding for short
decode batches, while larger tiles reduce the number of programs for long
prefills. The last tile masks unused rows. Empty inputs skip the launch.

The kernel corrects the FP32 quotient using the remainder computed by a
fused multiply-add. This matters at E4M3 rounding boundaries. For a row
starting with 84 and 57 and otherwise zero, the scale is exactly 0.1875
and the second code is `0x7a`. Multiplying by a rounded reciprocal of 448
can change that code to `0x79`.

The compressed index key needs 132 bytes per state for one KV head. A packed
page holds all 128-byte code vectors followed by all four-byte FP32 scales.
The scale region requires four-byte alignment. The indexer also accepts
separate code and scale views. See [indexer cache views](../../../models/qwen4_exp/lightning_indexer.py).

### store_qsa_mxfp8_kv(key, value, scale, key_cache, value_cache, scale_cache, slots, *, v_scale=None, v_scale_cache=None)

The caller dynamically quantizes K in groups of 32 channels and quantizes V
with the reciprocal of the checkpoint's per-channel scale. The Triton kernel
copies the resulting bytes in one launch. Here `P` counts 128-token kernel
pages and `D` is the head dimension. `H` counts local KV heads. The table shows NHD.
HND swaps the token and head axes of K, V and K scales. V scales use
`[P, H, 2, D, 2]` in HND and `[P, 2, H, D, 2]` in NHD.

| Parameter | Direction | Shape and dtype | Layout |
| --- | --- | --- | --- |
| `key`, `value` | Input | E4M3 `[N, H, D]` each | Contiguous |
| `scale` | Input | E8M0 byte (uint8) `[N, H, D/32]` | Contiguous dynamic K scales |
| `slots` | Input | Integer `[S]` | Physical token IDs, made contiguous before launch |
| `key_cache`, `value_cache` | In-place output | E4M3 `[P, 128, H, D]` each | Contiguous within a page. Each tensor supplies its own page stride. |
| `scale_cache` | In-place output | uint8 `[P, 128, H, D/32]` | Contiguous within each page, with its own page stride |
| `v_scale` | Optional input | E8M0 bytes, `H * D` elements | Contiguous per-channel V scales |
| `v_scale_cache` | Optional in-place output | E8M0 `[P, 2, H, D, 2]` | Contiguous within each page, with its own page stride |

For the first `min(N, S)` rows, slot `s` addresses page `s // 128` and token
`s % 128`. The kernel skips slots outside `[0, 128 * P)`. Valid destinations
must be unique within the launch. Other slots keep their previous contents.
QSA MXFP8 requires Ascend 950, Triton and `D = 256`. The wrapper rejects incompatible
cache layouts before launch and skips the launch for an empty update.

## Constraints

The allocator exposes the four planes as views with contiguous page interiors.
A manager block may span multiple kernel pages. Use the view
strides when addressing payloads. The scale regions have these byte layouts
for one KV head in a kernel page.

| Region | Bytes per page | Interpretation |
| --- | ---: | --- |
| K scales | `128 * D / 32` | One exponent per token and 32 channels. GBSA views the last axis as `[D/64, 2]`. |
| V scales | `4 * D` | Two 64-token groups, each holding two copies of each channel exponent. |

An E8M0 byte `b` represents `2 ** (b - 127)` for `0 <= b <= 254`. Byte
255 denotes NaN. During V calibration loading, QSA rejects 255 and maps
zero-absmax channels encoded as byte 0 to unit scale (127) before computing
reciprocals. Per head, D256 uses 2,048 K-scale bytes and 1,024
V-scale bytes per page, in addition to 32,768 bytes each for K and V.
The decode query is dynamically quantized with the same grouping as K.

V scales are static across tokens. For dedicated scales, bind, resident weight reload and wake-up
populate the same dedicated pages. Weight updates refresh the reciprocal
in place so captured decode graphs keep a valid address. A weights-only wake
defers page writes until KV storage is mapped. Recycling a shared Mamba page
leaves the dedicated QSA V scales intact.

For [HiSparse resident pages](../../../models/qwen4_exp/hisparse_resident.py), pass both
optional arguments. The first valid write in each run of slots targeting the same
page restores both copies of every V scale in both 64-token groups. This also
covers partial writes to a recycled page. Omitting both arguments leaves V scales
untouched. The store specializes on page strides and uses device slot IDs,
which can change on graph replay with fixed tensor geometry.

The [MXFP4 store](../qwen4_exp/mxfp4.py) uses the same
[static V-scale writer](../qwen4_exp/qsa_mx_store.py) for resident C4 pages.
The optional scale inputs in that path target single-head D256 pages with
the token dimension before the head dimension. Regular MXFP4 writes retain
their existing head and layout support when both inputs are omitted.

## Origin and differences

These Ascend kernels implement the Qwen4 Exp indexer and cache contracts.
The model handles quantization and dispatch for the main K/V cache, and
Triton fuses the cache writes for D256. See the [model caller](../../../models/qwen4_exp/qsa.py),
[allocator](../../../models/qwen4_exp/cache_config.py) and [JIT analysis in PR #24381](https://github.com/vllm-project/vllm-ascend/pull/24381).

## Test cases

From the repository root, run the layout and scale lifecycle tests. The last
two commands require Ascend 950 and check FP8 rounding, paged writes and graph replay after reload.

```bash
pytest -q tests/ut/models/qwen4_exp/test_unified_c8_framework.py
pytest -q tests/ut/models/qwen4_exp/test_gbsa_adapter.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_qsa.py -k "indexer_fp8_rounding or mxfp8_store"
pytest -q tests/e2e/pull_request/one_card/aclgraph/test_qsa_v_scale_reload_a5.py
```

For an independent indexer reference, apply the FP32 formula above with
PyTorch, then cast to `torch.float8_e4m3fn`. Compare scale arithmetic using
the [FP32 accuracy criteria](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria).
Check the cache store byte-for-byte against indexing the three source tensors
by valid destination slots. Use distinct channel scales to expose axis swaps
and verify untouched pages separately. The graph test compares replay bytes
with eager execution after changing the calibration.
