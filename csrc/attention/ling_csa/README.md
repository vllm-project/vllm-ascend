# Ling 3.3 compressed sparse attention on A3

The Ling indexer selects **uncompressed attention tokens** using pooled index
keys. Its contract differs from attention over a compressed KV bank. Each full
group represents four consecutive tokens. The final incomplete group always
survives. The main MLA calculation still uses the existing sparse attention
operator.

## Decode

`torch.ops._C_ascend.ling_csa_decode(q, weights, cache, table, visible, capacity)`
returns contiguous int32 token IDs of shape `[B * W, 2051]`. The scheduler
provides the same query width for every request in a call.

| Argument | Contract |
| --- | --- |
| q | Contiguous BF16 [B × W, 32, 128] after Ling's Hadamard rotation and E4M3 rounding |
| weights | Contiguous FP32 [B × W, 32] with both model scaling factors already applied |
| cache | BF16 [pages, P, 1, 128], P is 32 or 160. Padding between pages is supported |
| table | int32 [B, columns], inner stride 1. The request stride can include unused columns |
| visible | Contiguous int32 [B, W] containing one causal length per query |
| capacity | Maximum number of compressed groups, up to 262,144 |

For query row `r` and logical group `j`, the score is
`sum_h weights[r,h] * relu(dot(q[r,h], key[j]))`. Only the first
`floor(visible[r]/4)` groups compete for the 512 places. The selected groups
are sorted in increasing logical position, expanded, and followed by zero to
three tokens from the tail. Unused slots are -1. Rows with at most 512
complete groups use the dense prefix directly.

1. The Cube kernel in [ling_csa_qk.cpp](ling_csa_qk.cpp) reuses the request's
   query in L0A. It walks the page table in 128-column panels, applying the
   cache's physical page stride. It reads the bound from the live lengths on
   every graph replay. Invalid page IDs map to reserved page zero. Fixpipe
   applies ReLU to the FP32 dot products.
2. The Vector kernel in [ling_csa.cpp](ling_csa.cpp) broadcasts the signed
   per-head gates, adds the 32 FP32 products in head order, masks the last partial
   tile, and sorts (score, logical ID) pairs in runs of 512. The merge keeps
   earlier runs first on ties. The final sort by ID and expansion happen
   in local memory. Keep the Cube and Vector entry points in separate
   translation units so Ascend C generates the right core type for each.
3. [The binding](ling_csa_binding.cpp) uses the current NPU stream and
   allocates workspace per invocation. At most two requests and three rows per request run together.
   Later waves reuse the allocation in stream order. B is 1–32 and W is 1
   or 6. Supporting a batch size in the operator does not change the
   scheduler's request limit or the model's graph capture plan.

For `T = ceil(capacity / 512)`, the workspace uses
`4 * min(B, 2) * min(W, 3) * T * 512 * (32 + 2)` bytes. With W=6 and a 1M-token graph
it is bounded by 204 MiB, plus inputs, output and framework allocations.
Shorter live lengths reduce arithmetic and traffic while preserving graph
addresses. The original framework path remains available on unsupported
devices and layouts.

## Prefill

`torch.ops._C_ascend.ling_csa_pack(groups, positions, grouped)` takes contiguous
FP32 logical group IDs [rows, 512] and contiguous int64 zero-based positions.
It sorts the IDs and packs either 513 block slots or 2051 token slots per
row. The existing LightningIndexerV2 path selects one extra candidate for cutoff
checks. Mixed-request prefill keeps the existing per-request implementation.

### Device-only prefill

The A3 single-request path prepares rotary queries for FP32 Hadamard,
scales the gates and converts length metadata on device. The BF16 rounding
point and the two separate gate multiplications are significant. After
the matrix multiply, scaling and E4M3 rounding share a kernel.

The grouped single-request path uses [ling_csa_select](ling_csa_repair.cpp)
to combine cutoff validation, recomputation and packing in one Ascend C
launch. [The two AIV workers](ling_csa_select.h) each check eight queries
at a time. They write safe rows directly to the final int32 [rows, 513]
SFA buffer. A Cube and its two AIVs exchange completion flags before
reading the per-row mask for their own 16-row stripes. Only uncertain
rows use the Cube. Both paths share the same [ordered emitter](ling_csa_emit.h).
No dense [rows, 512] FP32 ID matrix is needed for this path. Stream handles
are obtained without draining the host queue before submitting OpCommand.

For token output and the small final tile fallback, the separate candidate
checker returns a fixed-size int32 mask, one entry per query.
`ling_csa_repair_` scans this mask on device and updates the selected group
IDs in place. Each Cube pairs flagged rows and streams panels of 512 keys
through a double buffer shared with its two Vector workers. The workers
use the decode score and tie order and merge each row locally. Unpaired
rows keep both workers in the synchronization protocol. Scratch is bounded
at 6 MiB even when every row ties. There is no host count or dynamic
nonzero. For final tiles of one to seven rows, a fixed-shape reference
pass preserves the small-M reduction order. Unsupported layouts retain a
device-only tiled reference pass. A single-request MLA page gather also
generates the identity page table.

### SFA input preparation

DSpark folds the graph padding mask into each row's causal length before
the index kernel. The zero-length rows produce only -1 IDs on every replay.
For DSpark verification with aligned, ordered 4-token groups, the
`_ling_csa_slots` device kernel stages a request's table locally, validates
indices, constructs physical slots, lengths and grouped local SFA IDs.
`ling_csa_gather` copies BF16 latent keys and rotary channels together to
17 contiguous 128-token pages per query. It handles strided component
storage and coalesces aligned runs of four. Padded slots read reserved
page zero. The subsequent native SFA uses block size four and the exact
per-row KV lengths for causal tails. Index-cache consumers and unsupported
layouts retain the original token-index gather.

## Validation

Build the A3 extension with the repository CMake target
`vllm_ascend_C` and its `vllm_ascend_kernels` dependency. Use a fresh build
directory when changing kernel entry points. Run the focused tests on A3
from the repository root.

```bash
python -m pytest -q tests/ut/models/bailing_moe_v3/test_indexer.py
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/{test_ling_csa_ascendc,test_ling_csa_fusion,test_bailing_csa_cache,test_bailing_csa_prefill}.py
```

The direct tests cover the two output layouts, non-contiguous page storage,
full and partial waves, stale table entries, graph replay with changed
lengths and pages, ties and the last group at 1M. The FP32 reference checks
the actual token IDs. The cutoff test puts groups 511 and 512 on opposite
sides of a sort tile boundary. A tree reduction can turn a residual into
zero when positive and negative gates cancel. Head-order accumulation
matches the A3 six-query reference tested with DSpark. Other framework
shapes may use a different reduction order. Compare selected IDs when
changing the tiling or the reduction.
