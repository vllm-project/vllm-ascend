# glm5_next_cann_keypool

## Description

- **Function**: Provides circular tail slot mapping, metadata, cache updates and index packing for the GLM-5.3-Flash pooled indexer. `Glm5NextKPoolIndexerBackend` and `AscendIndexerKPoolTailMetadataBuilder` in [indexer_kpool.py](../../../attention/indexer_kpool.py) call the wrappers in `vllm_ascend/ops/triton/glm5_next_cann_keypool.py`. The fused update shares one key/gate projection between pooling and the rollback cache.
- **Formula**: A request's circular tail slot is `block_id * C + p % C` when `block_id != 0` and `p >= 0`, otherwise -1. Here `C` is the ring capacity and `block_id` is column zero of that request's block table. With pool size `P`, logical block size `L`, position `p` and raw slot `s`, a completed pool has `(p + 1) % P == 0` and compressed slot `(s // L) * (L // P) + (s % L) // P`. A negative slot remains invalid. The visible tail starts at `a = ((p + 1) // P) * P` and contains `[a, ..., p]`, appended after `min(a, topk)` history columns.
- **FP8 extension**: With an FP8 cache, each pool stores E4M3FN (`float8_e4m3fn`) keys with `scale=max(abs(pooled))/448` (or 1 for a zero vector), and stores one FP32 descale per pool.
- **INT8 extension**: The backend quantizes each completed pooled key with an FP16 per-vector scale. The cache-write kernel stores INT8 keys and scales in the same transferable page. INT8 selection calls CANN `PoolKeyIndexer` with `quant_mode=2`.
- **Algorithm flow**:
    1. `build_tail_slot_mapping` reconstructs circular slots because the generic `CircularBufferSpec` does not provide framework slot mapping. `_tail_slot_mapping_kernel` uses one program per request, looping over fixed 256-token tiles, plus one program that serially fills padding with -1. `AscendIndexerKPoolTailMetadataBuilder` calls the wrapper for ordinary metadata and, when needed, PCP write metadata; target, graph-capture and drafting paths reuse it.
    2. `_build_keypool_metadata_kernel` has two modes, exposed by `build_keypool_metadata` and `build_tail_inputs`. They build compressed request boundaries/slots and raw-tail read/write addresses once per metadata build. The resulting buffers are reused across layers. Completed pools retain their compact output row even when their cache slot is evicted.
    3. For eligible BF16 decode on A2, A3, and A5 and FP8 decode on Ascend 950, the backend projects keys and gates together and calls `fused_keypool_and_write_caches`. Triton normalizes the new keys, pools them with the historical tail using APE-adjusted gate weights, and writes the pooled and raw tail caches. The CANN path calls `write_keypool_caches` after native KeyPool consumes the historical tail. Non-MTP reads the updated CANN state. MTP retains projected key/gate rows (which may live in one fused buffer and are written through their row strides) so rejected candidates can be overwritten after logical rollback.
    4. BF16 and FP8 use the shared `pool_key_indexer_nonempty` adapter to append one sentinel request and clamp empty pooled histories before CANN selection. The GLM backend quantizes FP8 queries after padding. INT8 calls the CANN operator directly and requires a build that supports empty completed-pool history.
    5. `_pack_indices_kernel` copies selected token IDs or expands selected pool IDs into token IDs, appends each query's causal tail and clears padded rows and alignment columns in one launch. It can write directly into the SFA output buffer.
- **Supported modes**: Inference in eager execution or fixed-shape NPU graph capture and replay. The backend enables eligible BF16 fusion on A2, A3, and A5. FP8 fusion is available on Ascend 950. A3 INT8 cache writes use CANN.

## Parameters

`R` is the padded request count, `T` the padded token count, `A` the actual token count, `D` the head dimension, `C` the tail ring capacity, `B` the compressed kernel block size and `W = retained_width or P`. Model values are `D=128`, `P=4` and `topk=2048`. All tensors are on the same NPU. Shape and stride scalars are Python integers, and normalization epsilon is a Python float.

### build_tail_slot_mapping

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `common.positions` | Input | Absolute token positions; storage covers the logical input prefix | int64 | Contiguous vector |
| `common.query_start_loc` | Input | Packed request boundaries, `[R+1]` | int32 | Contiguous vector |
| `common.block_table_tensor` | Input | `[R,M]`, `M>=1`; column zero owns each request's ring; zero is the null block | int32 | ND; row stride may include other columns or padding; column stride 1 |
| `common.num_reqs` | Attribute | `R`, including graph dummy requests | int | Nonnegative scalar |
| `common.num_actual_tokens` | Attribute | Actual token prefix before graph padding | int | Nonnegative scalar |
| `common.num_input_tokens` | Optional attribute | Logical input length; defaults to `positions.numel()` | int | Nonnegative scalar |
| `capacity` | Attribute | `C`, the logical ring capacity, not its physical page stride | int | Positive scalar |
| `output` | Output storage | Preallocated circular slot buffer; only the returned prefix is written | int64 | Contiguous vector |
| Return value | Output | View of `output[:T]`, with invalid positions/null requests and padding mapped to -1 | int64 | Contiguous vector |

For this wrapper, `T` is the minimum of available positions, the logical input length and output capacity; `A=min(common.num_actual_tokens,T)`. Counts and query boundaries must fit int32; positions and output addresses use int64. Input tensors and output storage must not overlap. The function does not read `common.slot_mapping`; it reconstructs actual-token circular slots and fills `[A:T]` with -1 independently of generic mapping. Inputs are read-only and output storage beyond `T` remains unchanged. All tensors share a device; production uses the NPU path. The existing CPU fallback supports host callers and does not establish NPU correctness.

The grid is always `R+1`, including an empty padding program when `A==T`. With zero requests, that one program still fills the padding range with -1. Each request's boundaries are normalized (negative means `A`) and clamped to `A`, keeping dummy requests from writing the padding range. Normalized boundaries must be nondecreasing, begin at zero and cover the actual prefix. Block IDs must be nonnegative; the extra `position >= 0` predicate maps a negative position to -1 and preserves the vector selection used in the measured Ascend implementation.

The 256-token tile is a fixed power of two for `tl.arange` and bounds the per-program vector size; long requests iterate over multiple tiles. It is not a tunable per-request split count.

### build_keypool_metadata

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `common` | Input | `num_reqs=R`, `num_actual_tokens=A`; `query_start_loc[R+1]`, `seq_lens[R]`, `positions[source]`, `slot_mapping[source]` | int attributes; int32 boundaries/lengths, int64 positions/slots | ND; input vector strides supported |
| `buffers` | Output storage | Preallocated fields listed below | Object containing NPU tensors | Contiguous ND |
| `tokens` | Attribute | `T`, including graph padding | int | Scalar |
| `source` | Attribute | Number of available source positions/slots | int | Scalar |
| `logical` | Attribute | `L`, raw tokens per logical cache block | int | Scalar |
| `ratio` | Attribute | `P`, raw tokens per completed pool | int | Scalar |
| Return tuple | Output | Views of `positions[T]`, `slot_mapping[T]`, `seq_lens[R]`, `raw_seq_lens[R]`, `query_start_loc[R+1]`, `cum_query_lens[R]`, `start_pos[R]`, `pool_tail[R]`, in that order | Dtypes below | Contiguous ND |

| Buffer field | Description | Data type | Minimum capacity |
| --- | --- | --- | --- |
| `positions`, `slot_mapping` | Absolute positions and compressed slots; missing positions become 0, invalid slots become -1 | int64 | `[T]` each |
| `seq_lens`, `raw_seq_lens` | Complete-pool counts and raw sequence lengths | int64, int32 respectively | `[R]` each |
| `query_start_loc`, `cum_query_lens` | Query boundaries with a leading zero, and exclusive ends without it | int32, int64 respectively | `[R+1]`, `[R]` |
| `start_pos`, `start_offsets`, `pool_tail` | Raw request start, start modulo `P`, and raw sequence length modulo `P` | int32, int32, int64 respectively | `[R]` each |
| `pooled_slot_mapping` | Sentinel at index 0, then compact completed-pool destinations, padded with -1 | int64 | `[1+min(T, T//P+R)]` |

### build_tail_inputs

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `common` | Input | The request attributes/boundaries/lengths above, plus `slot_mapping[A]` and `block_table_tensor[R, M]`; column 0 owns each request's tail block | int32 boundaries/lengths/table; int64 slots | ND; vector and table row strides supported; table columns contiguous |
| `pool` | Attribute | `P` | int | Scalar |
| `capacity` | Attribute | `C`, raw rows retained per request | int | Scalar |
| `page_rows` | Attribute | Physical rows per tail page, including padding | int | Scalar |
| `retained_width` | Attribute | 0 for non-MTP; number of retained query rows per request for MTP | int | Scalar |
| `buffers` | Output storage | `history[R,P]`, and `writes`, `state`, `retained`, each with at least `R*W` elements | int64 | Contiguous ND |
| Return object | Output | `history_indices[R,P]`, `write_indices[R,W]`, `state_indices[R,W]`, `retained_indices[R,W]` and `page_rows`; retained indices are `None` for non-MTP | int64 tensors; int attribute | Views into supplied buffers |

### write_keypool_caches

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `tail` | Input/output | Request-owned raw key/gate ring, `[Ntail,C,2D]` | FP32 | ND; padded page stride supported |
| `cache` | Input/output | Completed pooled keys, `[Ncache,B,1,D]` | BF16, FP8 E4M3FN or INT8 | ND; padded block stride supported |
| `key`, `gate` | Input | MTP retained key/gate projections; both `None` for non-MTP. Accepts either one fused `[R*W,2D]` FP32 buffer (key = columns `[0,D)`, gate = columns `[D,2D)`, both row stride `2D`) or a contiguous `[R*W,D]` layer-normed key with a gate view whose row stride is `2D` | FP32 or `None` | ND; key/gate row stride supported |
| `scale_cache` | Optional output | Managed per-pool descales, `[Ncache,B,1]`; absent for BF16 | FP32 for FP8; FP16 for INT8 | ND; padded block stride supported |
| `pooled` | Input | Completed-pool vectors, `[Q,D]`; already quantized for INT8 | BF16 or INT8 | ND; row stride supported |
| `pooled_scales` | Optional input | One FP16 scale per INT8 completed pooled row, `[Q]` | FP16 or `None` | ND, contiguous |
| `metadata` | Input | `pooled_slot_mapping[Q]`, the destination of each compact pooled row | int64 | Contiguous ND |
| `tail_metadata` | Input | `cann_inputs` from `build_tail_inputs` | Object | N/A |
| `state` | Input | Updated CANN state, `[1+2R,P,2D]`; read only for non-MTP | FP32 | Contiguous ND |
| Return value | Output | N/A; returns `None` and mutates `tail`/`cache` and, for quantized modes, `scale_cache` | N/A | N/A |

### fused_keypool_and_write_caches

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `token_kv` | Input | Current projections `[T,2D]` with K followed by gate | BF16 in GLM-5.3-Flash | Contiguous ND |
| `tail` | Input/output | Page-backed K/gate ring `[Ntail,C,2D]` | FP32 | Contiguous rows, optional page padding |
| `cache` | Input/output | Completed keys in `[Ncache,B,1,D]` | BF16 or FP8 E4M3FN | Contiguous rows, optional page padding |
| `scales` | Optional output | One descale per completed FP8 pool, with shape `[Ncache,B,1]`, `[Ncache,B,1,1]` or `[Ncache,B]`. Pass `None` for BF16. | FP32 or `None` | Contiguous rows, optional page padding |
| `metadata` | Input | `query_start_loc[R+1]`, `start_pos[R]`, and `slot_mapping[T]` for compressed destinations | int32 boundaries and positions, int64 slots | ND, vector strides supported |
| `tail_metadata` | Input | `cann_inputs` from `build_tail_inputs` | Object | N/A |
| `weight`, `bias` | Input | LayerNorm affine vectors `[D]` | FP32 | Contiguous ND |
| `ape` | Input | Gate position bias `[P,D]` | FP32 | Contiguous ND |
| `eps` | Attribute | LayerNorm epsilon | float | Scalar |
| `max_query` | Attribute | Graph-safe query bound per request | int | Scalar |
| Return value | Output | `None`. Writes valid destinations in place. | N/A | N/A |

For each completed pool, apply LayerNorm to current K rows and read the already normalized historical K rows from the tail. For each channel `d`, compute `a[i,d] = softmax_i(gate[i,d] + ape[i,d])` across the `P` rows. Round the weights to the projection dtype and store `sum_i(K[i,d] * a[i,d])`, rounded to that dtype before any FP8 quantization. Tail writes keep normalized K and the projected gate in FP32 storage. Ordinary decode writes current rows in the unfinished pool. Speculative decode writes the retained query rows. Invalid destinations and untouched rows keep their previous contents.

#### JIT specialization

The wrapper uses a two-dimensional grid over requests and work items within each request. Each item writes a tail row or a completed pool. The maximum pool count is `ceil(max_query / P)`, accounting for up to `P - 1` history rows before the query.

| Inputs | JIT treatment | Reason |
| --- | --- | --- |
| Request count, maximum pool count | Grid only | Select the number of independent work items |
| Token count, tail width, page extents and strides | Runtime, `do_not_specialize` | Bounds and addresses change with graph buckets and cache allocation |
| `HEAD_DIM`, `POOL_RATIO`, `BLOCK_CHANNELS`, `BLOCK_POOL_ROWS` | Compile time | Row layout, masks and power-of-two reduction tiles |
| `SPECULATIVE`, `FP8` | Compile time | Select branches with optional retained-index and scale pointers |
| Tensor dtype or pointer alignment class | Triton default | Select the applicable pointer signature and alignment attributes |

Changing tensor contents or grid extent alone can reuse the same kernel. Changing the projection or cache dtype, optional pointer mode, tile, pointer alignment class, backend target or compiler options can select another variant. Use the runtime wrapper to measure the variants that need warmup.

The wrapper sets `enable_fp_fusion=False` to retain the LayerNorm and pooling rounding behavior. Explicit warmup registration is N/A for this implementation.

### pack_keypool_indices

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `indices` | Input/output | Selected history IDs, `[T,I]`. Each entry is a token ID by default or a global pool ID when `pooled_indices=True`. | int32 | ND; padded row stride, contiguous columns |
| `metadata` | Input | `positions[T]`, `cum_query_lens[R]` | int64 | Contiguous ND |
| `topk` | Attribute | Maximum selected history tokens, a positive multiple of `P` | int | Scalar |
| `pool_size` | Attribute | `P` | int | Scalar |
| `output_buffer` | Optional output | Existing `[capacity,O]` SFA buffer. When omitted, token-ID mode writes into `indices` and pool-ID mode allocates a separate `[T,topk+P-1]` buffer. | int32 or `None` | ND; padded row stride, contiguous columns |
| `pooled_indices` | Keyword-only attribute | Defaults to `False`. The DCP indexer sets this to `True` after merging the selected pool IDs across ranks. Pool ID `g` expands to token IDs `g*P` through `g*P+P-1`. A negative pool ID yields `P` entries of `-1`. | bool | Scalar |
| Return value | Output | Logical token indices, `[T,1,topk+P-1]`; unused entries are -1 | int32 | View into the output buffer |

For example, with `pooled_indices=True`, `P=4` and `topk=8`, a query at position 18 with selected pool IDs `[3, -1]` produces `[12, 13, 14, 15, -1, -1, -1, -1, 16, 17, 18]`. The final three tokens belong to that query's incomplete pool. At position 19 the pool is complete, so the same selection has no tail and the last three entries are `-1`.

## Constraints

- Inference only. `P>1`, `D>0`, `L%P==0`; pooled metadata requires `0<=A<=source<=T`, and input storage must cover every actual token. The circular slot wrapper uses the separately bounded prefix described above. FP8 cache writes require matching FP32 scale storage and supported Ascend 950 hardware. The FP8 LI path does not support `OffloadingConnector` or `PreemptOffloadConnector`, including through `MultiConnector`.
- The indexer and FP32 tail share padded pages. FP8 reduces allocated cache memory only when the final shared page becomes smaller; a tail-dominated page can have the same physical size for BF16 and FP8 keys.
- BF16 is the default and supports eligible fused decode on A2, A3, and A5. INT8 uses the native KeyPool path on Ascend A3 and requires matching managed FP16 scale storage and a CANN `PoolKeyIndexer` build that accepts an empty completed-pool history without a dummy request.
- Queries are contiguous within each request and packed in request order. Normalize a negative query boundary to `A`, clamp boundaries to `A`, then require nondecreasing boundaries beginning at 0 and ending at `A`. Raw sequence lengths must cover the request's query length; actual positions are nonnegative and consistent with those lengths.
- Tail blocks are request-local. With `S=num_speculative_tokens`, `get_kpool_tail_ring_capacity` selects `C=P*next_power_of_2(ceil((P+S)/P))`: one power-of-two number of pools covering the open pool plus lookahead. Non-MTP uses `C=P`; for `P=4,S=3`, the ring capacity is 8, not 7. `0<retained_width<=C` when MTP is enabled. `page_rows>=C` and `page_rows*2D==tail.stride(0)` preserve shared page padding.
- Both cache writers require contiguous `tail` rows, `cache` tokens, vector columns, and scale rows within a page. Only tail page, compressed block, pooled-vector, and key/gate row strides may include padding. `cache` has exactly one KV head. Metadata output buffers must not overlap unrelated tensors.
- INT8 `scale_cache` must have shape `cache.shape[:-1]`, and `pooled_scales` must have one value per pooled row. Both must be supplied together; the FP16 scales use the managed cache page stride, so a P/D cache transfer carries keys and scales together. The kernel copies already quantized values and does not compute scales.
- Invalid tail/pooled destinations are skipped. Valid destinations must be unique within their respective write set; duplicate destinations can race. CANN state and projections must be ready before cache writes. Reads of historical tail rows must finish before any overwrite.
- Packing requires `R>0` for a nonempty launch. To cover the full history selection, the input needs `I>=topk` columns in token-ID mode or `I>=topk/P` columns in pool-ID mode. The output needs at least `T` rows and `topk+P-1` columns, including when the input is reused in place. Do not use partially overlapping input/output views. Raw positions and cache addresses use int64; final SFA token indices must fit int32.
- Packing clears all output columns for rows beyond the final query end, and clears alignment columns beyond `topk+P-1`. Output rows beyond `T` and unselected cache bytes remain untouched.
- Metadata handles padded requests, evicted slots and empty source vectors. A fully empty model forward is handled by the caller before index packing. Padding storage must still have the declared capacity.
- Graph replay requires stable shapes, strides, addresses and scalar attributes. Request lengths, positions, slots and page contents can change in the existing buffers. Metadata is refreshed in capture/replay; cache writes and packing use those refreshed values.
- Pooled metadata tiles adapt from 8 to 64 rows, targeting 32 programs; tail preparation uses 8-row tiles. Request inversion tiles are capped at 128 to bound unified-buffer storage. Runtime counts avoid specializing on every batch size; strides, pool dimensions and power-of-two vector widths still specialize compilation.

## Origin and Differences

- **Origin**: Developed for the CANN GLM-5.3-Flash pooled-indexer integration, with the same logical slot and tail contract as the existing GLM KPool path. The circular slot formula matches upstream vLLM's `_kpool_tail_slot_mapping_kernel` in `vllm/v1/attention/backends/mla/indexer.py`.
- **Differences**: Fuses boundary conversion, compact-slot construction, cache writes and output packing. Eligible BF16 and FP8 decode batches also fuse pooling with the cache writes. On the CANN path, the MTP tail key and gate are projected by one N-concatenated GEMM and written through their row strides. TopK scoring uses CANN. Tail state uses FP32. Completed keys use BF16, FP8 with FP32 descales, or INT8 with FP16 descales.
- **Circular mapping differences**: Ascend keeps a position nonnegativity predicate and normalizes/clamps each query boundary for graph dummy requests. It fills padding with -1 using a single program. The compared upstream kernel instead forces the last request end to the actual count and copies input padding in independent 256-token programs. The padding results agree when upstream input padding is -1; Ascend does not preserve arbitrary input padding values. The Ascend wrapper uses a caller-owned output buffer and reconstructs actual-token circular slots without relying on generic actual-token slot values.

## Warmup

No dedicated warmup registration is added for `build_tail_slot_mapping`. The
builder's graph-capture entry point reuses the public wrapper and its launch
configuration. This does not guarantee that every serving specialization is
warmed or that the mapping is included in the model graph.

## Test Cases

Integer/index results require exact equality (`rtol=0`, `atol=0`) against a CPU integer reference. The NPU tests cover ring wraparound, capacities 4/8/32, long int64 positions, null blocks, padding, and stable-buffer graph replay. Boundary cases also cover empty input, padding-only output, zero-length requests, a 256-token crossing, Ascend dummy requests, negative query boundaries, negative versus zero positions, strided block-table rows and output guards. Replay updates positions and block IDs independently in their existing buffers. The position offset changes the ring remainder at every tested capacity, detecting stale captured positions. The output is reset to non-padding sentinel values before calls and graph replays, verifying that padding is overwritten with -1 while output guards and inputs remain unchanged. Generic slot-mapping values are not used.

Run on an applicable Ascend device with the matching vLLM/Ascend environment:

```bash
python3 -m pytest -sv \
    tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_glm5next_cann_keypool.py
```

The same module includes BF16/FP8 cache-write and graph regressions. FP8 is restricted to hardware advertising `POOL_KEY_INDEXER_FP8`; circular integer mapping itself has no 950-only branch. CPU wrapper/reference tests are separate:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 -m pytest -sv \
    tests/ut/ops/test_cann_keypool_adapters.py
```

The nightly fused test runs BF16 cases on A2, A3, and A5 and FP8 cases on Ascend 950. It uses the GLM D128/R4 layout at 256K context and covers ordinary decode, B2/Q5 and Q8 speculative decode, and the B80/Q16 dispatch boundary. The reference uses FP32 PyTorch LayerNorm and softmax with the native BF16 rounding points, followed by E4M3FN quantization for FP8. The test computes error in FP64 on CPU. Graph replay changes query lengths, positions and destinations inside the existing buffers, including fully padded replays. Additional cases verify cache dtype and scale pairing on CPU and check that a pooled or tail destination of `2**32 + 1` is skipped.

Operator sweeps passed on Ascend 950 for BF16 and FP8 and on A3 for BF16 with fusion enabled in the test fixture. The A3 BF16 nightly cases and 64-bit destination regression passed on device. A2 on-device validation and full-model serving with the expanded dispatch are pending.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_glm5next_fused_keypool.py
```

At least 99% of checked numerical values must satisfy `abs(actual - reference) <= atol + rtol * abs(reference)`. The worst error must also stay within the listed limit. Tail gate copies, skipped slots, page padding and eager-versus-replay outputs use exact comparisons.

| Output | atol | rtol | Maximum absolute error |
| --- | --- | --- | --- |
| FP32 normalized tail K and FP8 descales | `2^-16` | `2^-10` | `0.01` |
| BF16 pooled K | `2^-6` | `2^-6` | `1` |
| Dequantized FP8 pooled K | `2^-6` | `0.125` | `2^-6 + 0.125 * max(abs(reference))` |

The FP8 relative tolerance uses the E4M3FN spacing at one. The absolute floor uses the BF16 criterion for the pooled values entering quantization.

The INT8 NPU tests compare complete managed pages byte-for-byte after valid, invalid and page-boundary writes, including untouched padding. They also compare CANN `PoolKeyIndexer` outputs from managed strided pages against contiguous key/scale tensors in eager and graph modes.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_glm5next_int8_kpool_cache.py
```

## Example

For `P=4`, `L=128`, `D=128`, a token at position 65539 completes a pool. Raw slot 135 maps to compressed slot 33. With `topk=2048`, position 65540 has a tail beginning at 65540, placed in column 2048; columns 2049 and 2050 are -1. This is logical token addressing, while compressed writes use physical cache slots.
