# GLM tree sparse index selection

## Description

[`fill_index_plan`, `stage_index_keys_` and `restore_topk_`](../spec_decode/tree/dsa_tree.py)
prepare independent causal inputs for the CANN FP8 lightning indexer (QLI).
One plan per cache group serves every index-refresh layer in a target step.
A tree of width `W` produces up to `W` separate queries. Prefills remain intact.

1. [AscendSpecTreeInputs.apply](../../../worker/v2/spec_decode/tree_utils/tree.py)
   derives visibility from the proposal parent table. Pack the root and
   visible nodes in increasing node order, with parents before children.
   Only complete prefix pages can be shared directly.
2. For prefix length `L`, copy its final `L % 128` keys followed by the path.
   Each query owns two scratch pages outside the scheduler's allocation.
   The plan copies the page table in blocks of up to 128 page IDs so the
   working tile stays bounded as contexts grow. One program per QLI
   sequence copies the contiguous tail in one masked
   block, loads path scales as a vector, and moves one 128-byte key per
   visible path node. A negative prefix skips this program. Only the two
   pages assigned to the current row are writable. The original MLA
   payload is never staged.
3. Run QLI on this view. Translate selected positions `i >= L` back to
   `L + path[i - L]` before storing the Top-2048 for subsequent IndexShare
   layers. Invalid rows retain the sentinel `-1`.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `rows` | Input | Owner, node, query end, original width | INT32 | `[N,4]` |
| `visibility` | Input | Non-root ancestor and self visibility | BOOL | `[B,W-1,W-1]` |
| `seq_lens`, `table` | Input | Packed lengths and physical page IDs | INT32 | `[B]`, `[B,P]` |
| `first_page` | Attribute | First private page | Integer | Scalar |
| `plan` | Input/Output | End offsets, lengths, QLI table, source slots, prefixes, paths | INT32 | `[N]`, `[N]`, `[N,P]`, `[N,128+W]`, `[N]`, `[N,W]` |
| `cache` | Input/Output | Per-layer key and scale buffers | FP8 E4M3, FP32 | `[blocks,128,1,128]`, `[blocks,128,1,1]` |
| `indices` | Input/Output | QLI positions translated to packed MLA slots | INT32 | `[tokens,1,2048]` |

## Constraints

Use 128-token pages and branch-local QLI lengths on Ascend 950.
`W` is the root-inclusive verification width, one of 4, 8, 16, 32 or 64.
`N` counts up to 512 QLI sequences, including zero-length padding. Each
sequence can use up to 127 history positions and 64 tree positions. Slot
zero is reserved. Source slots fit in signed INT32. The staging kernel uses
INT64 word offsets to address the FP8 cache.
Preserve plan addresses across ACL graph replay. Staging writes only private
pages. Restoration changes tree rows in place and preserves ordinary prefill rows.

## Origin and Differences

This implementation builds the visible set before Top-K to prevent a sibling
from displacing a valid key. The target keeps the standard packed MLA layout.
[Accepted-path commit](fused_tree_commit.md) moves the original records.

In a short context, the number of valid indices for a node is the prefix
length plus its path length. This can be smaller than the linear causal
length. Preserve the contiguous `-1` suffix when mapping slots back.

On the Ascend 950 GLM tree FP8 path, `TreeSFARows` reuses the query ends
and visible counts from QLI. It gathers rows of the **original MLA** block
table by request owner into a stable buffer refreshed before each replay.
Only the QSFA call consumes the resulting view. Do not pass the private
indexer table, compacted positions, or packed causal lengths to this call.
Each branch is a TND sequence of one query. Each ordinary prefill stays
one multi-query sequence, so a mixed step needs a single QSFA dispatch.
The model still writes the packed KV cache and commits the chosen path as
before. Other cache layouts retain the original tree padding trim.

## Test Cases

Compare plan tensors to the PyTorch reference. Verify staged records bitwise
and check sparse indices for short prefixes, cross-page siblings and graph replay.
Compare BF16 attention outputs with independent, unpadded branch sequences.
Replay the same graph after swapping page owners, padding inactive rows,
and changing path depths across the Top-2048 boundary.

```bash
pytest -sv tests/ut/attention/tree_attention/test_dsa_layout.py
pytest -sv tests/e2e/pull_request/one_card/model_runner_v2/test_glm_tree_kernels.py -k dsa
```

## Example

With 127 history keys and path `[0,2,15]`, the first scratch page contains
the history tail and root. The next page holds nodes 2 and 15. QLI offsets
127, 128 and 129 translate to MLA positions 127, 129 and 142.
The node has 130 valid slots, even though the last one points to position
142. A linear causal length of 143 would include 13 invalid slots.

### Exact short tree indices

The A5 C8 QLI V2 mask-mode-3 path emits consecutive indices and a trailing
`-1` suffix for requests **strictly below** K. At equality the kernel can
already reorder the set. Use `short_tree_topk_` only when the CPU upper
bound for **every packed request**, including unverified slots, is below
2048. A missing bound, an ineligible capture or one long request leaves
selection with QLI for the entire step.

Use one int32 `[tokens, 1, 2048]` output. A program for token `i` locates
its sequence using the cumulative ends, copies the conceptual linear
positions, and substitutes packed ancestors for the visible path. For
ordinary prefill rows, including chunks, the count is
`length - (end - i - 1)`. Emit `-1` for inactive rows. Up to 512 sequences
fit in a lookup. No query score is required in this case. The indexer
still projects and writes each layer's K and scales; a future long
context can read the history. Keep publishing to the normal IndexShare buffer.

Only the synchronous TP8/DP1/PP1 GLM tree FP8 configuration with at most
8 requests, no CP or LoRA, and FULL_DECODE_ONLY captures a second variant
per eligible bucket. Both variants consume the same current cache pages
and reuse the persistent output buffers. Only one variant runs per step.
The eager path allocates its own slot tensor, so it cannot change graph
pointers. Test both branches at 2047/2048, switching lengths and changing
tree paths. Measure capture memory and end-to-end time independently.

### Ordered FP8 tree attention

Short tree steps use the plugin's Ascend 950 MIX kernel with the per-node
TND view for both graph and eager verification. The scored Top-K path
continues to use SDK QSFA on the same view. Rebuild the custom operator
when installing the updated plugin.

Each vector core checks the history indices against their exact positions
using a vector XOR and OR reduction. The check excludes the last 16 slots
and rounds the remaining length down to a multiple of 64. Any mismatch,
including a branch slot from a wider tree, invalidates the shortcut.
A matching span uses a single padded copy for 32 consecutive 656-byte KV records within one
128-token page. The UB row stride is 672 bytes. The vector routine packs
the BF16 RoPE columns alongside FP8 dequantization with a 33-row NZ pitch.
The final tree slots, page crossings and permuted indices use ordinary
indexed loads. The two Cube products and softmax order are unchanged.

The replay test compares the plugin on the packed view, SDK on the
per-node view and the plugin on the per-node view bit for bit. It also
tests a permutation that leaves both ends of the first span untouched.
