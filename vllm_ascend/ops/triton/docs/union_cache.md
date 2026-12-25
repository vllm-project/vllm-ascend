# Qwen4 Exp Union prefill cache

## Description

On Ascend A5 ([MXFP4](qwen4_exp_qsa_dispatch.md) and [MXFP8](qsa.md)) and
Ascend A2/A3 ([INT8 C8](qwen4_exp_c8.md)), the Qwen4 Exp prefill-only KV
producer can run Union GBSA on BF16 pages while retaining quantized history
for subsequent chunks and decode. Each step builds a compact page table. Each
layer restores its own historical K/V, then writes the current BF16 rows into
that workspace. This preserves the current chunk's precision even when its
first token shares a page with history.

## Parameters

All tensor arguments reside on the same device. A kernel page contains 128
tokens. Let `P` count physical pages, `R` requests, `C` block-table columns,
`N` query rows and `G` complete-group slots per row (normally 512).

### prepare_union_pages

| Parameter | Direction | Shape and dtype | Meaning |
| --- | --- | --- | --- |
| `num_pages` | Attribute | Positive integer `P` | Physical pool capacity |
| `slots` | Input | Integer `[N]` | Physical token slots for current K/V |
| `indices` | Input | int32 `[N, G+3]` | Complete groups followed by three tail slots. Sparse marking uses the actual row and column strides. |
| `positions`, `requests` | Input | Integer `[N]` each | Logical token position and request ID |
| `lengths`, `history_lengths` | Input | Integer `[R]` each | Live sequence lengths and optional historical prefix lengths |
| `table` | Input | int32 `[R, C]` | Logical-to-physical page IDs, with explicit row and column strides |
| `request_page_limit`, `active_table_cols` | Attribute | Integers | Positive values bound the request scan. A positive request limit selects request-level marking. |
| `superset_page_budget_ok` | Attribute | Boolean | Allows request-level marking for a padded table whose active pages fit the budget |
| `pages` | Output | int64 `[M]` | Compact index to physical page |
| `destinations` | Output | int64 `[N]` | Compact token slots, with `-1` for skipped writes |
| `page_map` | Output | int32 `[P]` | Physical to compact index, with `-1` for absent pages |
| `restore_indices` | Output | Optional int32 vector | Compact pages that need history. None restores all selected pages. An empty vector skips restoration. |

1. Sparse marking follows each visible complete group `g` to table column
   `g // 32`. It also marks the incomplete tail page when present. Request-level
   marking instead scans the active page table. The latter can include extra
   pages because the attention mask still enforces the exact sparse selection.
2. A prefix sum over marked physical IDs gives the compact index. Shared
   prefixes occupy one copy. With historical lengths, a second mask selects
   every page containing history for **any** request. The launcher reads both
   counts together to allocate the two lists, then `_compact_pages` writes
   their IDs. Without historical lengths, `torch.nonzero` produces the page list.
3. For a valid physical token slot `s` on a selected page, the destination is
   `128 * page_map[s // 128] + s % 128`. The caller remaps the request tables
   and shares mappings across eligible layers within the same step.

### materialize_prepared_pages

| Parameter | Direction | Shape and dtype | Meaning |
| --- | --- | --- | --- |
| `cache` | Input | Four MX tensors or three INT8 tensors | MXFP8 E4M3 K/V `[P, 128, H, D]` or packed MXFP4 E2M1 K/V `[P, 128, H, D/2]`, uint8 K scales `[P, 128, H, D/32]` and V scales `[P, 2, H, 2D]`. INT8 uses K/V `[P, 128, H, D]` and FP32 K scales `[P, H, 128, 1]`. |
| `v_scale` | Input | FP32 `[H, D]` | Per-channel V scales required only for INT8 C8. |
| `current_kv` | Input | Two BF16 tensors `[N, H, D]` | Current K/V before cache quantization. Row and channel strides may differ between tensors. |
| `pages`, `destinations`, `restore_indices` | Input | Integer vectors | The MX path makes each planner vector contiguous. INT8 expects contiguous vectors. The bounded single-request path also permits padded entries. |
| Returned K/V | Output | Two contiguous BF16 tensors `[max(M, 1), 128, H, D]` | Temporary storage owned by this call |

Each packed E2M1 byte holds two channels, with the even channel in the low nibble.
For both MX formats, restore K channel `d` by multiplying the decoded payload
by the E8M0 scale at `d // 32` for that token. Restore V using the first copy of the
static scale at channel `d`. Multiplication uses FP32 before conversion to
BF16. Four 32-token tiles per KV head restore a page.

With JIT warmup enabled, a dedicated C4 producer registers the indexed
history restore path. After cache binding, the runner compiles once per
distinct layout, including the K and V page strides. It uses tensor metadata
without reading cache contents. The source, output and task counts are
runtime values. An unindexed restore (`restore_indices=None`) has a separate
signature and remains lazy. Decode consumers do not register this warmup.

For INT8 C8, `_restore_int8_pages` restores K by multiplying the INT8 payload
`[P, 128, H, D]` or `[P, H, 128, D]` by the per-token FP32 K scale `[P, H, 128, 1]` and restores V
by multiplying the INT8 payload by the calibrated per-channel FP32 `v_scale`
`[H, D]` in FP32 before converting to BF16, processing 64-token tiles per KV
head (`_RESTORE_INT8_ROWS = 64`).

For all three formats, `_scatter_current` runs a vector-core-bounded persistent loop
that copies each current BF16 row to its nonnegative destination within
`[0, max(M, 1) * 128)`, overwriting any restored value there. Only visible rows
can be consumed. An empty page list returns a single zero page for each output.

On A2/A3, large sparse batches use vectorized page marking. The Triton kernels
for sparse marking, history restoration and current-row scatter each launch at
most one program per vector core. Each program processes successive logical
tasks in grid strides. Invalid page IDs or slots skip only that task.

## Constraints

- `H` is the local KV head count and `D` is the logical head dimension
  (192 or 256 for MXFP4, 256 for MXFP8 and INT8 C8). The table shows NHD.
  HND swaps the two axes after the page axis for all four MX cache tensors
  and both restored outputs. INT8 C8 K/V pages and restored outputs use
  NHD or HND, with FP32 K scales always in `[P, H, 128, 1]`.
  Current rows stay token-major. K and V may have independent page strides.
  Each MX page is internally contiguous and MX scale regions are contiguous.
- The planner can use request pages when `N * G >= 16384` and either the
  table has at most 4,096 entries or the CPU bound covers at most 32,768
  active logical pages. A dense request plan can also select this path
  directly. Sparse page marking depends on each layer's selected groups.
- For a bounded single packed request, the model can directly allocate in
  logical page order from a CPU length bound. Live lengths mask padding.
  Negative restore indices skip padded entries, while physical page zero is
  valid. A page containing both history and current tokens still needs restoration.
- Multi-request compaction has data-dependent output sizes; Union runs on the
  prefill path, whereas decode graph replay uses [standard GBSA](qwen4_exp_qsa_dispatch.md).

## Origin and differences

These Ascend-specific kernels let the existing BF16 Union operator consume
selected pages from a compressed cache. The model owns layout reuse and
dispatch. See the [Triton implementation](../qwen4_exp/union_cache.py),
[page planner](../../../models/qwen4_exp/union_layout.py) and [JIT analysis in PR #24381](https://github.com/vllm-project/vllm-ascend/pull/24381).

## Test cases

Run the planner unit tests and the single-device NPU tests from the repository
root. `test_qwen4_exp_union_cache.py` targets A5 MXFP4 and MXFP8.
`test_qwen4_exp_c8.py` requires A2/A3 INT8 sparse-attention hardware. The shared-prefix attention
comparison also requires the Ascend custom operators.

```bash
pytest -q tests/ut/models/qwen4_exp/test_unified_c8_framework.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_union_cache.py
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py
```

The reference constructs the expected BF16 pages directly and overlays
current tokens by logical position. The overlay test varies K scales by page,
token and 32-channel group, and V scales by page and channel. It checks exact page IDs and visible K/V,
including shared page zero, mixed pages, empty history and padded bounds.
The shared-prefix case also requires identical BF16 attention results for
the compact table and an independently constructed table of distinct pages.

The boundary tests exercise 65,536 logical tasks in sparse marking,
history restoration and scatter. They check that the final selected group,
history tile and current row are processed after padding.

## Sparse QSA reads for DSpine2

`gather_qsa_rows(attn, slots, valid)` reads verified target rows for the
Qwen4 DSpine2 worker. The worker passes contiguous physical INT32 or INT64
slots and a matching Boolean mask on the cache device. It excludes the
reserved block and positions past each selection count. Negative and
out-of-pool slots produce zeros even when marked valid.

K and V have matching strides and 128-token NHD or HND pages with 256
channels. Gaps between pages are supported. BF16 needs no scales. A2/A3
INT8 C8 uses FP32 K scales in HND order and FP32 V scales per head and
channel. The reader shares the Union C8 tile conversion and writes two new
BF16 tensors of shape `[*slots.shape, heads, 256]`. It preserves order and
duplicates and never writes the cache. It does not restore full pages or
overlay current tokens.

The wrapper returns `None` for unsupported strides or widths so the caller
can use eager indexing. Invalid scale geometry raises before launch. The
worker also uses eager reads without NPU Triton. Each program processes
eight slots for one head per iteration. The grid is capped by vector core
count. Layout, head count and quantization specialize the kernel. Slot
count, pool size and page strides are runtime inputs. The eager worker does
not capture graphs or register a separate warmup.

Run `pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_exp_c8.py -k sparse_qsa_gather`
on A2/A3. The test checks both layouts against a CPU FP32 reference,
including non-dense page strides, a partial tile, invalid slots and repeated
rows.
