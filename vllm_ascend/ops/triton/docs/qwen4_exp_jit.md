# Triton JIT specialization in Qwen4 Exp QSA

## How to interpret a new variant

For a fixed Ascend target and compiler, compare the launched kernel, argument
signature, `tl.constexpr` values, specialization attributes and launch options.
A worker can load an existing binary on its first use of a signature. Count a
compilation only when the compiler builds an artifact. Graph replay can execute
an already captured launch without entering the Python JIT dispatcher.

The kernels below use plain `@triton.jit` with fixed or default launch options.
Triton applies its default specialization rules. Tensor dtype affects the pointer
type, and an offset view can change the pointer alignment class. Runtime integers
can split by inferred type, equality to one or divisibility, depending on the
Triton-Ascend version. A `constexpr` stride specializes on its exact value.
Changing only grid size, token IDs, scale bytes or page IDs preserves the key.
For the repository's criteria, see the [JIT contribution guide](../../../../docs/source/developer_guide/contribution/triton_operators.md#jit-specialization-and-recompilation).

## Indexer and cache writes

The first three rows describe existing helpers also exercised by C8. The last
three cover FP8 indexer quantization and the fused MXFP8 cache write.
See [qsa.py](../qwen4_exp/qsa.py).

| Kernel | Compile-time choices and their purpose | What can vary |
| --- | --- | --- |
| `_pack_qsa_group_indices_kernel` | Top-k group count, compression ratio and output width define the group and tail lanes. | Rows, requests and strides are runtime integers. A top-k of 2048 and ratio 4 give 512 groups and 515 lanes. |
| `_store_qsa_rows_kernel` | Page size selects slot arithmetic. Row width and its power-of-two tile define the vector and mask. | K, V, scale and indexer rows can differ in width or dtype. Strides and row and block counts are runtime integers. |
| `_compress_qsa_groups_kernel` | Ring size, compression ratio, head width and tile define pooling. Position loading and fused norm/store select code paths. The fused path also specializes rotary geometry, cache strides, page size, slot capacity and norm epsilon. | Optional pointers, fused versus pooled execution, and allocation geometry can split variants. Row and request counts stay dynamic. |
| `_quantize_qsa_indexer_rows_kernel` | Each program reduces 128 channels. Head count and all three input strides fix the token/head address calculation. | For 1–2047 tokens, token count changes the grid. Query and compressed key views can have different heads or strides. |
| `_quantize_qsa_indexer_tile` | Same address constants, with 32 token/head rows per tile to amortize per-row work. | At 2048 tokens or more the wrapper selects this kernel. The tail mask uses runtime `tokens * heads`. |
| `_store_qsa_mxfp8_kv_kernel` | The single-head D256 path fixes 128 tokens per page and eight K scale bytes per row. Cache capacity bounds slot writes. Exact K/V page strides fold strided page addressing into the kernel. | Capacity and strides follow the allocated pool. Update count changes the grid. D192 and incompatible layouts use the generic stores. |

## GBSA input preparation

`_prepare_qsa_gbsa_rows_kernel` specializes on the group count and its
power-of-two tile for the selection scan, and on the local KV head count for
the unrolled stores. Rows, request count, table columns and strides are runtime
integers. `TABLE_BLOCK` rounds the physical table width up to a power of two
for the row-wise page copy. Live sequence lengths are tensor data.
See [gbsa_input_preparation.py](../qwen4_exp/gbsa_input_preparation.py).

| `REQUEST_LAYOUT` | `SAVED_ROW_LENGTHS` | Generated stores |
| --- | --- | --- |
| False | False | Expand the page table per query, emit offsets and write visible lengths. |
| True | False | Reuse request tables, offsets and lengths. Only write indices and counts. |
| True | True | Reuse tables and offsets and write the saved selection's visible lengths for one query per request. |

The wrapper rejects the fourth combination. These flags remove unused stores
and protect aliased request metadata. The same integer preparation serves BF16
and MXFP8 attention. CANN GBSA execution falls outside the Triton count.

## Union prefill

Page selection can switch kernels as a batch grows. For example, with 512
groups, 32 query rows reach the 16,384-element threshold for request-level
marking when the page budget permits it. A bounded single-request layout can
bypass both marking kernels and compaction. See [union_cache.py](../qwen4_exp/union_cache.py)
and [Union layout selection](../../../models/qwen4_exp/union_layout.py).

| Kernel | Compile-time choices and their purpose | What can vary |
| --- | --- | --- |
| `_mark_pages` | Group count and rounded tile width size the sparse lookup and mask. | Table dimensions, strides and pool size are runtime integers. |
| `_mark_request_pages` | A fixed 64-column tile bounds each scan. | Requests and active columns size the grid. Column count, strides and pool size are runtime integers. History and full-length scans share this kernel. |
| `_compact_pages` | A fixed 256-page tile bounds the scatter. | Pool size is dynamic. A restore-index pointer enables the extra history mapping store. An absent pointer removes it. |
| `_restore_mxfp8_pages` | Exact page stride addresses packed storage. D192 and D256 both use width 256 with separate dimension masks and 32 rows per tile. The device helper `_scale` decodes E8M0 inline. | A restore-index pointer selects indirect history lookup. `None` restores every selected page. An empty restore list skips the launch. Otherwise the grid has four programs per page to restore. |
| `_scatter_current` | Head dimension and rounded width define the current-row overlay mask. | Row and channel strides are runtime integers. The current row count sizes the grid. |

## Where to look for avoidable compilation

1. Compare packed GBSA launches across table widths. The wrapper passes
   `TABLE_BLOCK` even when `REQUEST_LAYOUT=True` eliminates the page copy.
   Widths of 1024 and 1025 therefore select distinct constants. If this occurs
   during serving, a fixed placeholder on the packed path can remove that
   difference. Runtime column and stride attributes may still differ.
2. Compare indexer strides and cache capacity between profiling, final pool
   allocation and serving. Exact specialization helps fold addressing for a
   stable layout. If only these values vary frequently, evaluate runtime
   strides or capacity and check masking, throughput and strided writes.
3. For variants differing only in runtime scalar attributes, evaluate
   `do_not_specialize` on the affected counts or
   `do_not_specialize_on_alignment` for divisibility alone. Check the generated
   memory accesses before relaxing pointer alignment. Retain distinct tile,
   optional-pointer and output-layout paths where they change the work.
   Consider warming the remaining observed variants after measuring first-use
   latency with the deployed compiler and cache configuration.

## Measuring compilation during P/D serving

Use an empty `TRITON_CACHE_DIR` shared by all workers in the run. Install a
`triton.knobs.compilation.listener` in each worker before model initialization.
Record the following fields on each completed compiler callback.

- Process, device group and phase. Switch from startup to serving only after
  all four backends and the proxy are ready. Switch again before replay.
- `src.fn.module`, `src.name`, `src.signature`, `src.constants`, `src.attrs`
  and `metadata["hash"]`. Restrict the module to the three files above.
- Tensor shapes and strides from the enclosing JIT launch's bound arguments.
  Read metadata only. Copying tensor contents to the host would synchronize
  the device and change scheduling.
- `cache_hit`. Count a build for each false value, including workers racing
  to build the same artifact. Count a disk load for each true value. Count a
  distinct variant once, in the phase that first sees its artifact hash.

In-memory hits and graph replays produce no compiler callback. A zero count
therefore describes compiler activity only. Restarting a worker, changing
the pool geometry or using another compiler can change these numbers.

## Cold-cache results on Ascend 950DT

Revision `76012e11c` ran with vLLM `65ada0c40`, Triton 3.6.0 and eight
workers. Prefill and decode each used TP2 and DP2. Both disabled prefix
caching. The target used MXFP8, draft layer 48 used BF16 and MTP proposed
three tokens. Manager blocks held 1,792 tokens and prefill chunks held up to
8,192 tokens.

Each pass sent 11 sequential prompts of lengths 1, 127, 128, 129, 2047,
2048, 8191, 8192, 8193, 16384 and 131072, then eight concurrent prompts
of lengths 127, 129, 2048, 8193, 16384, 16384, 8192 and 128. All 38
requests generated 32 tokens with greedy sampling and EOS ignored.

Each cell reports **new hashes / actual builds / disk hits** across workers.
The second pass recorded zero callbacks for every listed kernel.

| Kernel | Startup | First pass |
| --- | ---: | ---: |
| `_compact_pages` | 0 / 0 / 0 | 2 / 8 / 0 |
| `_compress_qsa_groups_kernel` | 8 / 22 / 6 | 1 / 2 / 12 |
| `_mark_pages` | 0 / 0 / 0 | 0 / 0 / 0 |
| `_mark_request_pages` | 0 / 0 / 0 | 1 / 4 / 0 |
| `_pack_qsa_group_indices_kernel` | 3 / 16 / 0 | 0 / 0 / 8 |
| `_prepare_qsa_gbsa_rows_kernel` | 4 / 20 / 4 | 0 / 0 / 8 |
| `_quantize_qsa_indexer_rows_kernel` | 2 / 8 / 0 | 0 / 0 / 8 |
| `_quantize_qsa_indexer_tile` | 2 / 8 / 0 | 0 / 0 / 0 |
| `_restore_mxfp8_pages` | 0 / 0 / 0 | 1 / 2 / 2 |
| `_scatter_current` | 0 / 0 / 0 | 1 / 2 / 2 |
| `_store_qsa_mxfp8_kv_kernel` | 2 / 8 / 0 | 0 / 0 / 0 |
| `_store_qsa_rows_kernel` | 8 / 48 / 4 | 2 / 4 / 12 |
| **Total** | **29 / 130 / 14** | **8 / 22 / 52** |

The largest source of duplicate work was building the same hashes in
multiple workers. Prepopulating a compatible cache before parallel startup
could reduce this cost. Five of the eight new serving hashes came from Union
page handling. A representative multi-chunk and multi-request warmup with
and without history would target those first-use costs.

- Indexer inputs included BF16 shapes `[256,H,128]` and `[8192,H,128]`,
  with H equal to 1 or 4 and strides `[128*H,128,1]`.
- The D256 store used page strides of 65,536 bytes in both pools. Capacities
  of 6,549,760 and 6,551,552 slots produced two variants. Making capacity
  dynamic is worth testing if deployments frequently resize the pool.
- GBSA preparation saw int32 rows of width 515 with stride 2,051, including
  batches of 1, 4, 64 and 256. Packed and unpacked paths and exact-one
  scalar specialization differed. TABLE_BLOCK stayed at 2,048 throughout.
  Changing that constant would not reduce the observed count.

This replay did not exercise every possible specialization. In particular,
there was no sparse marking callback or saved-length GBSA variant. Different
batch composition, D192 or another cache allocation can still trigger builds.
