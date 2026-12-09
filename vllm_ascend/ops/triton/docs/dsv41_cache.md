# DeepSeek V4.1 cache preparation

## Purpose and interfaces

These kernels prepare indices and packed cache records for the Ascend attention
operators. Logical token positions, physical cache slots and compressed row
indices are different coordinate systems; callers must not interchange them.

| Source / entry point | Inputs and outputs | Operation |
| --- | --- | --- |
| `packed_cache_slot_mapping.py`: `build_packed_cache_slot_mapping` | INT64 physical slots and positions, INT32 query boundaries; coordinate `[T,2]` and flat `[T]` output buffers | Convert physical slots to page/row coordinates. Ratio 2 writes only completed pairs. Mask negative slots, graph padding and skipped state updates to `-1`. |
| `build_window_indices.py`: `build_window_indices_triton` | Positions `[T]`; INT32 indices `[T,1,W]` and lengths `[T,1]` | Enumerate visible positions within each query's sliding window; unused entries are `-1`. Optional output buffers retain their addresses for graph replay. |
| `c2_ring_metadata.py`: `build_c2_ring_metadata` | Request boundaries, positions, block tables and ring controls | Derive compressor state addresses and request controls on device, avoiding per-request host synchronization. |
| `compressor/compressor_triton.py`: [pack_pcp_c2_rows](#pcp-c2-packing) | FP32 KV/gate projections and INT64/BOOL send controls; FP32 `[S,2D]` output | Pack selected C2 communication rows directly and zero invalid rows. |
| `compressor/compressor_triton.py`: [compressor_from_projected](#c2-pooling) | FP32 KV/gate projections and ring controls; token-aligned BF16 output | Pool C2 pairs, reading leading predecessors from gathered rows or the persistent ring. |
| `compressor/compressor_triton.py`: [write_pcp_ring_rows](#pcp-ring-writes) | Gathered FP32 KV/gate rows and request-relative offsets; persistent ring | Write canonical PCP request tails after local pooling reads complete. |
| `quantize_mxfp4_indexer.py`: `quantize_mxfp4_indexer` | BF16 query with final dimension 128; UINT8 packed data and scales | Quantize groups of 32 to FP4, packing two values per byte. Store power-of-two scales in E8M0. |
| `quantize_mxfp4_indexer.py`: `write_mxfp4_indexer_cache` | BF16 `[T,128]`, page/row slots `[T,2]`, strided UINT8 cache planes | Fuse quantization with cache writes. Invalid slots leave the cache unchanged. Preserve 64-bit address arithmetic for large physical page strides. |
| `fold_indexer_cache.py`: `fold_indexer_cache_rows` | K `[N,B,1,64]`, scales `[N,B,1,4]`, slots; folded `[N,B/8,1,544]` | Copy only updated rows into eight-row groups: 512 key bytes followed by 32 scale bytes. This is a layout conversion, with no requantization. |
| `prepare_indexer_indices.py`: `prepare_indexer_indices` | INT32 top-k `[T,K]`, positions and compression ratio; indices and optional lengths | Filter invisible compressed rows, sort surviving row indices chronologically and pad with `-1`. The FP32 bitwise sort keys preserve integer ordering without numeric conversion. |
| `spec_decode/dspark_swa_indices.py`: `build_dspark_swa_indices_triton` | Query boundaries and sequence lengths | Build DSpark's shared visible window for queries belonging to the same request; padded graph rows have zero valid length. |

## Current hardware usage

The table below describes current V4.1 call paths, not a claim that every kernel
supports every Ascend device. A hardware-neutral filename describes the cache
layout or operation; it does not enable a kernel on additional hardware.

| Source / entry point | Current call path |
| --- | --- |
| `packed_cache_slot_mapping.py` | A5 packed cache only, selected by the packed cache backend. A3 keeps its existing slot mapping path. |
| `build_window_indices.py` | A5 causal sliding-window indices through the packed cache backend. |
| `c2_ring_metadata.py` | A5 packed cache compressor metadata branch with device RoPE inputs. |
| `quantize_mxfp4_indexer.py` (query quantization and cache writes) | A5 MXFP4 packed indexer path. A3 uses its existing non-packed quantization path. |
| `fold_indexer_cache.py` | A5 folded packed indexer cache. |
| `prepare_indexer_indices.py` | Shared index preparation, including the A3 non-packed indexer path. |
| `spec_decode/dspark_swa_indices.py` | Shared DSpark logical-index fast path; selected by request and Triton/NPU conditions, with no A5-only gate. |
| `compressor/compressor_triton.py` | Shared compressor cache reads and updates, including A3. |

The packed cache backend is selected through `DSV41_PACKED_CACHE`, currently
provided by the A5 hardware profile. Shared call paths still require their
model and execution conditions; this table is not evidence of A3 runtime
validation or CI coverage.

## Execution and correctness

All inputs and outputs used by a launch must be on the same NPU. Cache producers
must complete before attention consumes their results. Graph callers retain the
input/output storage and update its contents before replay. Output padding is
part of the contract, because stale rows can otherwise overwrite a live cache.

The physical byte strides in cache writers and folding use 64-bit arithmetic.
Compression ratio and page size are compile-time layout parameters; token counts
and request lengths may change between steps.

## Compressor ring address regression

`compressor/compressor_triton.py` reads and updates ring pages with 64-bit
physical page offsets. Each FP32 page contains `32 * 2 * head_dim` elements;
with head dimension 512, page 65536 crosses INT32_MAX in element coordinates.

## C2 pooling

`DeepseekV41Compressor.pool_projected` calls `compressor_from_projected` to
softmax-pool complete token pairs into BF16 output, then applies RMSNorm.

- `kv` / `scores`: FP32 `[T,D]`; `out`: BF16 `[T,D]`, zeroed and written at
  completion-token rows. V4.1 uses `D=128` for the indexer and `D=512` for attention.
- `state_cache`: FP32 `[B,32,2D]`, storing KV followed by gate scores.
  INT32 `metadata[5,R]` holds start positions, used lengths, reserved output
  bases, input row bases and ring block IDs; `R` counts local segments.
- `prev_rows`: FP32 `[M,2D]`; `prev_row_indices`: INT64 `[R]`. Supply both or
  neither. Index `-1` reads the persistent ring; otherwise, read the gathered
  predecessor. Without gathered rows, pooling also updates ring tails.
- `max_query_len` bounds segment length; `num_cores` bounds launch parallelism.
  Inputs must be contiguous on the same NPU, with valid extents and
  rejection-corrected start positions. Inactive segments use block zero.

## PCP C2 packing

`AscendDSAV41PCPImpl._compress_local_c2` calls `pack_pcp_c2_rows` before
the existing PCP `all_gather`. For row `r`, let `i = send_indices[r]`.
The output is `[kv[i], scores[i]]` when `valid_mask[r]` is true and
`0 <= i < T`; otherwise the entire row is zero.

| Parameter | Direction | Type and shape |
| --- | --- | --- |
| `kv`, `scores` | Input | FP32 strided `[T,D]`, matching shapes, `D > 0` |
| `send_indices` | Input | Contiguous INT64 `[S]` |
| `valid_mask` | Input | Contiguous BOOL `[S]` |
| `packed_output` | Output | Caller-provided contiguous FP32 `[S,2D]` |

All tensors must be on the same NPU. Positive and zero projection strides
and storage offsets are supported; projection layouts may differ. Nonempty
output must not share storage with any nonempty input, even through disjoint
views. Only output is modified, and the same output object is returned.

A program handles one send row and one 128-column tile. It explicitly
converts Ascend BOOL loads to a predicate before masking both projection
loads. Negative and upper-bound indices produce zero rows without reading
projection data. Every output element is overwritten, including invalid
rows. `T=0` with `S>0` still launches to write zeros; `S=0` returns without
launching.

The caller allocates the send tensor per invocation with `kv.new_empty`;
the kernel fully initializes it. The existing allocating `all_gather`,
rank-major communication layout, cache-row gather/restore path and
pooling-before-ring-write order remain unchanged. This change adds no
persistent PCP row workspace. It replaces the former
`cat -> index_select -> copy -> masked_fill` sequence with one packing launch.

### Warmup and specialization

The PCP compressor-state metadata builder registers the shared
`_PACK_PCP_C2_ROWS_KERNEL` instance when PCP world size is greater than one.
`PackPCPC2RowsKernel` uses the same decorated launcher for runtime and
compile-only warmup. `TritonWarmupTensor` describes inputs without allocating
device storage, executing packing or running collectives.

The compile key includes `D` and the four projection strides. The default
warmup domain uses the model `head_dim` and contiguous `(D,1)` projections.
Another fixed layout can register `projection_strides`. `T` uses
`do_not_specialize`; `S` affects only the launch grid. Pointer types and the
128-element tile are fixed. Backend alignment classes, scalar types,
compiler options and target changes may still create specializations.
Graph replay retains captured addresses and compatible tensor metadata;
projection and control contents may change between replays.

### Packing validation

Tests compare valid rows bit-for-bit against independent CPU selection and
concatenation and require exact zeros for invalid rows. Coverage includes
empty inputs, duplicate/negative/out-of-range INT64 indices, tile tails,
projection strides and offsets, output guards, unchanged inputs, interface
validation and graph replay with changed projections and controls.

```bash
python -m pytest -q tests/ut/model_executor/warmup/test_jit_warmup_pack_pcp_c2_rows.py
python -m pytest -q tests/ut/attention/test_dsa_v41_cp.py
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_compressor_triton.py -k pack_pcp_c2_rows
VLLM_PCP_C2_CASES_JSON=/path/to/observed_cases.json python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_compressor_triton.py -k observed_model_cases
```

The observed-model-case test skips unless a nonempty case file is supplied.

### Collecting real model cases

The repository does not yet contain an observed-case fixture. Synthetic test
sizes must not be relabeled as observed shapes. Collect host tensor metadata
from the actual DeepSeek V4.1 PCP configuration before selecting the nightly
regression cases:

```bash
python tools/capture_pcp_c2_cases.py --output-dir /tmp/pcp-c2-capture -- \
    python -m vllm.entrypoints.cli.main serve MODEL [normal PCP server options]
```

Replace the model and server arguments with the original launch command, send
the validation workload, then shut down the server. The launcher adds a
temporary import hook to the server and its Python workers; it does not change
the installed operator source. Use a fresh output directory for each run.
Each `cases-<pid>.json` contains deduplicated `tokens`, `send_rows`, `width`,
`kv_stride` and `score_stride` values from actual packing calls. Only host
metadata is read. Capture performs host logging and must be disabled for
performance measurements. The launcher needs normal Python startup and
inherited `PYTHONPATH`; workers launched on other hosts need the same diagnostic
setup. It does not collect tensor contents, model scores or compiler events.

Run the existing observed-case test against a nonempty per-worker capture:

```bash
VLLM_PCP_C2_CASES_JSON=/tmp/pcp-c2-capture/cases-<pid>.json \
    python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_compressor_triton.py -k observed_model_cases
```

Replace `<pid>` with an actual filename. Record the model revision,
hardware, software versions, parallel settings and workload alongside the
selected cases. To complete normal nightly coverage, commit at least one
representative nonempty case as a repository fixture, load it by default from
the test, and remove the environment-dependent skip. An external case file is
useful for additional validation but does not establish default nightly coverage.

### Acceptance evidence

The serving results for this PR must describe packing alone. The send buffer
is still allocated per invocation and the existing `all_gather` is used.

| Check | Comparison and required report |
| --- | --- |
| Packing performance | At observed `T/S/D` and strides, measure the former `cat -> index_select -> copy -> masked_fill` path against `pack_pcp_c2_rows`. State whether allocation is timed, use matching conditions, warm up first and synchronize NPU timing. Report latency and variability; exclude collectives from the packing measurement. |
| Operator accuracy | Compare packed rows exactly with the CPU reference and require exact zeros for invalid rows. |
| Model accuracy | Evaluate baseline and packing-only revisions on the same dataset with the same model, quantization, parallelism and decoding settings. Report scores and commands. Successful requests and matching speculative acceptance statistics do not establish model accuracy. |
| Compilation | For this kernel, report actual new compilations separately for dummy runs, explicit warmup, graph capture and serving, under both cold and warm caches. Include the observed width, strides and pointer alignment classes. |

CPU mock tests establish registration and argument-binding behavior. A registered
compile key is not a measurement of backend compilation. Width and projection
strides are compile-time values, and offset views can change pointer alignment
classes even when strides match. Exercise the documented offset and strided
layouts separately, identify the layouts reachable in model serving, and explain
any remaining first-use compilations. State the compiler-event instrumentation
and distinguish cache hits, new variants and actual compiler invocations.

## PCP ring writes

After local pooling, `AscendDSAV41PCPImpl._compress_local_c2` calls
`write_pcp_ring_rows` on every PCP rank to update the replicated request rings.
It copies gathered FP32 `[M,2D]` rows into FP32 `ring_state[B,32,2D]`, using global
INT32 `ring_metadata[5,R]` and INT64 `[W]` arrays `source_row_indices`,
`request_indices` and request-relative `token_offsets`:
`ring_state[block,(start+offset)%32] = gathered_kv_scores[source]`.

Inputs must be contiguous on the same NPU, sources in bounds and active
destinations unique. Invalid requests/blocks, zero used lengths and empty writes
are skipped. Pooling must finish before ring writes; graph replay retains buffers
and compatible launch extents. `num_writes` / `num_requests` use
`do_not_specialize`; width, ring geometry and allocation bounds remain specialized.
