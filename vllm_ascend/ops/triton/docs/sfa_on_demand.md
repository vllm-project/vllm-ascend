# On-demand SFA DCP planning and KV transport

## Description

- **Function** — [AscendSFADCPSelectedContext](../../../attention/context_parallel/sfa_dcp_on_demand.py) calls four [planning and transport wrappers](../dcp/sfa_on_demand.py). `mark_hits_into_scratch` builds the Selected union, `count_and_scan` determines its size, `build_slots` compacts the addresses and `copy_kv` packs or scatters the payload.
- **Formula** — For a logical token `t` in request `q`, the compact slot is `128 * table[q, t // 128] + t % 128`. Each owner sends `R` rows. Within an owner, row-major field `i` starts at `row * sum(D) + sum(D[:i])`. Field-major field `i` starts at `R * sum(D[:i]) + row * D[i]`.
- **Algorithm flow** — When the first follower's on-demand metadata is available, the leader starts planning at TopK publication for both Selected-only and mixed batches. Each rank marks the union of Selected hits locally and excludes the pages covered by Full requests. For each owner, `count_and_scan` counts hits in 2048-row tiles and writes the cumulative count through each tile to `tile_ends`. The device asynchronously copies the INT32 `owner_totals` to the pinned `host_counts` buffer. In mixed batches, the first follower launches the Full HCCL AllGather once its KV is ready, before waiting for the counts. The largest count determines the Selected transfer size. `build_slots` uses the mask and `tile_ends` to map hits to local physical slots and compact destinations. HCCL gathers Selected rows. The caller restores whole Full pages and scatters Selected rows into the same ordinary paged cache. The original TopK order, multiplicity and compact page table stay unchanged.
- **Supported modes** — Eager prefill with a replicated indexer, PCP=1 and matching DCP and TP sizes of 2, 4 or 8 on Atlas A3 (Ascend910_9382 or Ascend910_9391). Eager attention in `PIECEWISE` mode can use on-demand KV. The caller retains the existing Full path in `FULL` mode, during stream capture and for unsupported configurations.

## Parameters

All tensors for each call must be on the same NPU and use ordinary ND or NCHW storage. The wrappers reject internal physical formats such as FRACTAL_NZ even when a view appears contiguous. They update caller-supplied output tensors in place and return `None`. Read-only inputs may share storage. For nonempty work, each output must have its own backing allocation, separate from the inputs and other outputs. The wrappers reject shared allocations even for views with different offsets.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `topk` | Input | Logical token IDs, `[T,K]` or `[T,1,K]`, `1 <= K <= 4096` | INT32 | ND or ordinary NCHW, unit column stride |
| `requests` | Input | Request ID per TopK row, `[T]` | INT32 | ND, contiguous |
| `visible` | Input | Causal prefix length per row, `[T]` | INT32 | ND, contiguous |
| `table` | Input | Compact page IDs, `[requests,columns]`, both dimensions positive | INT32 | ND, unit column stride |
| `block_size` | Attribute | 128 rows per page | int | N/A |
| `scratch` | Input/output | Binary membership for all compact slots and one trailing sentinel | INT32 | ND, flat, contiguous |
| `mask` | Input | Hit counts per owner, `[N,L]` with `L = 128 * P` | INT32 | ND, contiguous |
| `binary` | Optional attribute of count | Defaults to false. Set true only when every mask entry is 0 or 1. | bool | N/A |
| `tile_ends` | Output of count, input to slots | Inclusive counts through each tile, `[N,ceil(L/2048)]` | INT32 | ND, contiguous |
| `owner_totals` | Output | Number of positive rows per owner, `[N]` | INT32 | ND, contiguous |
| `ids` | Input | Physical page dictionary, `[P]` | INT32 or INT64 | ND, contiguous |
| `rank` | Attribute | Local owner, `0 <= rank < N` | int | N/A |
| `local` | Output | Physical send slots, `[R]` | INT64 | ND, contiguous |
| `dest` | Output | Compact destination slots, `[N * R]` | INT32 | ND, contiguous |
| `fields` | Input on pack, output on scatter | One or two tensors `[pages,128,1,D[i]]` with common dtype and page count | BF16, FP16, INT8 or UINT8 | ND or ordinary NCHW, unit feature stride |
| `slots` | Input | One physical slot per send row or one compact destination per receive row | INT64 on pack, INT32 on scatter | Contiguous, owner-major |
| `wire` | Output on pack, input on scatter | `[owners * R,1,sum(D)]`, interpreted using `field_major` | Same as fields | ND, contiguous |
| `pack` | Attribute | Gather into the wire when true, scatter into fields otherwise | bool | N/A |
| `field_major` | Attribute | Place all main rows of each owner before its RoPE rows | bool | N/A |
| `live` | Optional attribute | Valid send prefix, `0 <= live <= R`. Defaults to `R` on pack. Omit on scatter. | int | N/A |
| `owners` | Attribute | 1 on pack, the DCP group size (2, 4 or 8) on scatter | int | N/A |

## Constraints

- Every rank must have the same request order, TopK, valid hit union and compact page mapping, including when a KV connector is configured. The runtime does not reduce hit masks or counts across ranks. The upstream loader must handle failures consistently across ranks. Disable on-demand gathering if it cannot guarantee consistency.
- With `N` DCP ranks and `P` compact pages per rank, the hit mask has shape `[N, 128 * P]` and the scratch buffer contains `N * 128 * P + 1` entries. For a transfer of `R` rows per rank, the local slot vector contains `R` entries and the destination vector contains `N * R`. The output cache has `N * P` pages even when the Full transfer in a mixed batch covers only a subset of the pages.
- The marker accumulates hits in the existing mask. Its length excluding the sentinel must be a positive multiple of 128 and fit in signed INT32. A nonnegative token in a column below `visible` can be read even when the token value exceeds the causal prefix. The partner at column `visible` is read only for an odd prefix and a token below `visible`. Invalid requests, out-of-range tokens or pages, masked columns and tile padding hit the sentinel.
- The [Triton Language for Ascend (TLA) marker](../dcp/sfa_dcp_mark.py) handles `K` of 1024, 2048 or 4096 when available. With `C` vector cores, it requires `C <= T <= 4096`, at most `C` requests and at most 6144 table columns. It partitions interleaved rows into stripes for each request and builds a private logical bitmap per stripe in the unified buffer (UB). The merge combines stripes with bitwise OR and applies atomic MAX to binary page masks. This preserves existing hits even when several logical pages map to the same physical page.
- For `K = 2048` and `T >= 8 * C`, the marker samples every eighth row. The filter divides all rows evenly into contiguous ranges. Each program combines the sampled bitmaps from all stripes of its first request with bitwise OR and rebuilds this 32 KiB UB lookup whenever the request changes. Request rows can be uneven or interleaved. The filter keeps every unseen token and every token outside the first 262144 logical positions and sorts the retained IDs to the front of each row. A separate launch adds them to the private maps after all programs finish reading the sample.
- For `B` requests and `M` table columns, the marker allocates `B * floor(C / B)` private maps in device memory. Each uses `8192 * ceil(M / 2048) + 8` INT32 words, including space for invalid hits. Filtering additionally uses `T * K` residual words and `T` counts, all INT32. With 48 cores, 8 requests, 2056 columns and 2048 rows of 2048 candidates, these buffers total about 19.01 MiB.
- Other shapes and installations without TLA use the general marker. It preloads up to 8192 columns into UB and uses bounded direct lookups for wider rows. The kernel emits whole padded rows. Reordering windows spreads repeated hits across indexed additions. The three temporary INT32 vectors use at most 12 MiB below `2^22` padded entries and 48 MiB plus 16 KiB for larger batches. Clamping before a possible overflow and after the last batch preserves binary membership.
- The scan counts each positive row once. The planner passes `binary=True` to sum the marker's INT32 mask directly. Other callers default to testing `mask > 0`. One tile needs only a reduction. For longer inputs the NPU sums groups of `gcd(L, 2048)` rows, takes the INT32 cumulative sum and retains the end of each complete tile plus the final partial tile, if any. The last count is the owner total.
- The slots kernel uses the same tile boundaries. Empty tiles skip compaction and fully selected tiles use their original row order. Partial tiles sort relative positions in FP32. Integer page IDs and compact addresses retain their full precision. Only the final tile of each owner writes its `-1` suffix. The caller chooses `1 <= R <= L` to fit the largest total, including one padding row for an empty union.
- Each field has 1–1024 features. For 512+64 split caches, each owner sends all Main rows before all RoPE rows in each transfer, regardless of alignment. For aligned, dense Selected rows, the [TLA copy kernel](../dcp/sfa_dcp_payload.py) batches up to 64 rows per owner. It checks every slot and merges consecutive valid rows within the same page. The general Triton kernel handles strided rows and provides the same wire order when TLA is unavailable. Other layouts use the generic row-major path. All DCP ranks must run the same version. The caller passes packed FP8 as UINT8. The 656-byte C8 payload includes RoPE and scale bytes.
- In mixed batches, the same `F` compact page indices exclude Full pages from the Selected mask and determine their destinations on every owner. The batch caches the Full destinations independently of the Selected plan. It builds each layout only when a follower needs it. Native Full gathering is unchanged.
- For Full BF16 512+64 transfers with 8 owners and `1 <= F <= 80`, `KVTransfer` can use two `npu_scatter_nd_update_sk` calls when the operator is available. Each group of 16 adjacent rows has 8192 Main and 1024 RoPE features. A page at compact index `p` on owner `n` occupies eight groups starting at `8 * (n * P + p)`. Each owner's Main destinations end with `F` extra `-1` entries to skip its RoPE plane on the wire. The second scatter uses the unpadded destinations and a contiguous RoPE copy of at most 10 MiB. Other Full transfers in mixed batches use `copy_kv` with one destination per row.
- For Selected BF16 512+64 transfers with 8 owners, `KVTransfer` can use two `npu_scatter_nd_update_sk` calls when the operator is available, `14336 <= R <= 65536` and `R` is divisible by 8. Each owner's RoPE plane spans `R / 8` Main rows. The plan appends that many `-1` entries to each owner's destinations so the Main scatter can read the wire directly. The second scatter uses the original destinations and a contiguous copy of all RoPE planes. The padded INT32 indices use at most 2.25 MiB per plan and the temporary BF16 copy uses at most 64 MiB per layer.
- Both SK paths rely on unique, in-range destinations and `-1` padding. The [arch22 SK kernel](../../../../csrc/moe/scatter_nd_update_sk/op_kernel/arch22/scatter_nd_update_hp.h) skips negative INT32 indices and computes element offsets in 64 bits. Other Selected transfers use `copy_kv` for scatter.
- Scatter requires nonoverlapping output rows and pages. For a field of width `D` the row stride must be at least `D`. With multiple pages the page stride must be at least `127 * row_stride + D`. These strides count elements and allow padding between rows and pages. Pack only reads the fields and permits repeated source rows.
- The send and receive buffers must be disjoint from the slots and cache fields. Out-of-range slots, including `-1` padding, produce zero send rows and leave scatter targets untouched. Valid destinations must be unique. The caller clears the C8 output once before restoring any pages or rows because quantized attention can read unselected rows. Split-cache rows outside both transfers are unspecified.
- Cache offsets and owner bases use 64-bit addressing. The grid is bounded by the vector-core count. In the general copy kernel, power-of-two widths of at least 32 use 8- or 16-row tiles when the work per core and UB budget permit. Direct block copies require all slots to be consecutive within a page. Irregular tiles stage the wire side in UB. Per-owner tails, small workloads and other widths use single-row copies.
- Compilation is lazy in eager mode. The TLA marker specializes on candidate width, bitmap capacity, sampling step and whether it is processing residual rows. The general marker specializes on candidate tile size, chunks per row, page shift and UB table tile. The slot kernel specializes on page ID width. Field widths, direction, wire layout, owner count and row tile specialize the general copy kernel. The TLA copy kernel specializes on direction and uses a fixed batch size. Runtime dimensions and strides use `do_not_specialize`. Pointer alignment and storage types can still create variants. There is no graph warmup registration.

## Origin and Differences

- **Origin** — The [compact DCP mapping](../../../attention/context_parallel/sfa_dcp_utils.py) supplies the page dictionary. The marker uses the same bit-preserving UB lookup technique as [DSpark SWA](../dspark_swa_indices.py).
- **Differences** — The copy kernel handles both communication layouts at the original compact addresses. The transport preserves every payload bit using direct memory copies or integer views. Local choices between TLA and general Triton kernels preserve the collective shapes and field order.

## Test Cases

Run on a supported A3 with Triton. Single-card tests compare marker bits, cumulative tile counts, owner totals, slot indices and payload bytes exactly with CPU references. The scan, slot and scatter cases cover 2, 4 and 8 owners. Cases include repeated hits, invalid and aliased pages, partial pages of candidates, strided cache rows, signed page IDs, compact offsets above `2^24`, per-owner padding, a one-row empty union and a receive size above 65535 rows.

The single-card Full test checks BF16 and FP16 payload bits, including signed zeros, infinities and NaNs, and verifies that gaps between pages and owners stay untouched. It checks the two grouped SK writes for DCP8 BF16 and the Triton fallback for DCP4 BF16 and DCP8 FP16. The BF16 Selected test verifies two calls to the SK operator and checks that cache holes and guard rows at both ends of each output plane remain unchanged.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_sfa_dcp_on_demand.py
```

Run the distributed test with 2, 4 and 8 A3 cards. The test publishes the same TopK on all ranks and compares two followers with distinct KV against native Full gathering. Each long request has 262144 history tokens (2048 pages split evenly among the ranks) and 2048 candidates per query. The test checks uneven owner counts and compact destinations against a CPU reference. Mixed batches place a 1024-token Full request between two long requests sharing its prefix. The BF16 `mixed_68` case extends this shared prefix to 68 Full pages per owner with gaps between their compact destinations. In a separate BF16 case, all hits lie in a 2048-token shared Full prefix, leaving the Selected transfer with one padding row per owner.

The DCP8 BF16 cases `selected_sk` and `mixed_sk` use 56 query tokens per long request. The largest owner contributes 14392 Selected rows in `selected_sk` and 28672 in `mixed_sk` after excluding Full pages. Both cases verify one Selected SK call for Main (512 features) and one for RoPE (64 features) per follower during attention. The mixed DCP8 BF16 cases also verify two Full SK calls (8192 and 1024 features) before Selected restoration. All other cases use four query tokens per long request.

BF16 and FP16 each use one strided sender. The INT8 case builds each C8 row from 512 quantized values, 64 BF16 RoPE values and four positive FP32 dequantization scales. The test compares mode-3 SFA and INT8 QSFA against the Full path with `atol = rtol = 2^-6` for BF16 queries and `2^-9` for FP16 queries. Maximum absolute error is capped at 1 for BF16 and 0.1 for FP16. All C8 cases compare raw bytes and sample cleared rows. A3 QSFA requires INT8 KV, so FP8 coverage checks transport only, including signed zeros and NaN payloads.

```bash
for n in 2 4 8
do
  torchrun --standalone --nproc-per-node="$n" -m pytest --noconftest -sv \
    tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_sfa_dcp.py -k on_demand || exit 1
done
```

After the two accuracy iterations, the test reports the slowest rank's mean wall time over five consecutive followers for Full and for a reused Selected plan. Synchronization brackets each group of five. The measurement includes packing, HCCL and contiguous cache restoration. It excludes plan construction, model projections, SFA and validation. After both measurements, a CPU MAX reduction sends the slowest times to rank 0 for reporting. Report hardware, software versions and cold JIT costs separately when comparing runs.
