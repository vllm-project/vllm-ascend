# MegaTree operators

## Description

MegaTree verifies a DFlash2 proposal on an Ascend NPU using Model Runner V2.
Each request has one root (slot 0) and a budget of `B` draft nodes (slots
1 through `B`). Draft-only arrays store slot `i` at offset `i - 1`. A parent
always precedes its children. This lets siblings share a position for RoPE
while retaining distinct KV entries and recurrent states.

The BF16 Qwen hybrid path supports eager execution and ACL graph replay.
Tree RecoverSSM requires synchronous scheduling. See the
[MegaTree configuration](../../../../docs/source/user_guide/configuration/additional_config.md#dflash2-megatree)
for model and attention backend requirements. The nightly tests target a
single Ascend NPU. Hardware coverage labels specify CI targets.

### DFlash2 tree construction

[`build_dflash2_tree`](../spec_decode/tree/mega_tree.py) scores each possible
edge. For level `d`, predecessor `p` and candidate `c`, the logit is
`unary[d,c] + dot(pred[p] * hidden[d], succ[c])`. The root supplies every
predecessor at the first level. Subsequent levels use the preceding candidate
row. The kernel rounds the weighted predecessor to BF16 before the batched
matrix multiplication. It applies FP32 log-softmax over **all 64** children
before retaining the top 32 or 64.

`build_tree_from_sorted_child_scores` accepts pre-ranked edges. It compares
the best remaining child of every expanded parent using the cumulative
log-probability, selects one node, then advances the parent's sibling cursor.
An equal score favors the earlier parent. Each new node inherits its parent's
visibility bits and sets its own bit. The operation fills the supplied layout
in place, including child and sibling links in reverse insertion order.

### Input preparation and masks

[`prepare_tree_decode_inputs`](../spec_decode/tree/input_prep.py) expands
request indices, assembles sampled and draft tokens, and selects the last
`num_logits` input rows per request. It preserves prompt tokens and zeros
unused sequence lengths. `prepare_tree_spec_pos_seq_lens` also handles mixed
batches. For a cached prefix of length `p`, slot `i` has KV position `p+i`
and RoPE position `p+depth[i]`. Prefill uses linear positions for both.

`fill_tree_attention_mask_triton` writes the FA3 mask in place. A zero byte
allows the cached prefix, root, ancestors and current node. A one byte blocks
unrelated branches and unused keys. With `causal=True`, the permitted keys
end at `p+i` for each query.

### GDN convolution and state indices

[`build_gdn_tree_state_and_conv_indices`](../spec_decode/tree/tree_conv.py)
walks the previous accepted path and the current parent links to construct
the convolution windows. The root starts at column `max(accepted - 1, 0)`.
Other nodes load their parent's column. A row with no tree uses consecutive
columns. `GDNTreePageBatch` and `GDNTreePagePointers` gather physical pages
for each cache group into private graph input buffers.

`tree_causal_conv1d_triton` applies a depthwise convolution over each
ancestor window, adds an optional bias and optionally applies SiLU. It
returns the activations and writes both committed history and per-node
columns into the convolution cache. A sibling's activation never enters
the current node's history.

### Tree QKV preparation

[`prepare_tree_qkv`](../mamba/gdn_tree_qkv.py) splits convolution output
into Q, K and V. Each Q or K vector becomes
`x * rsqrt(sum(x*x) + eps)`. The reduction runs in FP32 in blocks of 32
vectors and the result rounds to BF16. V is copied unchanged. The three
outputs are dense, and the input can have padding between token rows.

### Recurrent verification

[`npu_recurrent_gated_delta_rule_tree_triton`](../../gdn_tree_triton.py)
loads the state of the indicated parent for each live slot. With gate
`g` and update weight `beta`, it computes `A = exp(g) * parent_state`,
`u = beta * (v - A @ k)`, `H = A + outer(u, k)` and
`out = H @ (scale * q)`. Omitting the gate gives unit decay.
It writes `H` to the node's destination page. For trees with more than 16
slots including the root, indexed verification uses a fixed metadata stride
of `B + 1`. Token and output indices map each live slot to a packed row.
Zero-length rows perform no reads or writes to the state pages.

### RecoverSSM verification and commit

[`tree_recoverssm_verify`](../spec_decode/tree/recover_ssm.py) uses the same
recurrence. Each node records `[u, k, exp(g)]` in FP32 while its checkpoint
stays read-only. `build_tree_visit_order` produces a parent-first DFS order
and optional branch ranks. The first eight branch points per row can cache
a snapshot. Other jumps reconstruct the parent state from ancestor records.
For a truncated row the verifier skips any slot beyond its live width,
including slots encountered early in the DFS order.

`tree_recoverssm_commit` composes the root record and the matched child
records into the final accepted page of each live row. The trailing sampled
token becomes the next root. The current commit consumes `num_sampled`
records, including the root. In mixed batches the runner selects the
speculative requests from the sampler's paths and counts in the same order
as the replay records. Each layer keeps its own records until commit.
Serial layers share temporary snapshots and walk scratch within a runner.
Rebinding a page table or changing layer order refreshes the address tables.

### Acceptance and compaction

[`verify_tree_greedy`](../spec_decode/tree/tree_commit.py) follows the child
matching each target token until a mismatch, a leaf or the depth limit.
The target IDs may come from argmax or temperature sampling. A mismatch
emits a replacement token. Matching the full path emits a bonus token.

[`TreeCommitCoordinator.commit`](../../../worker/v2/tree_spec_manager.py)
compacts KV rows, query outputs and positions along the accepted path. The
fused kernel reads source rows before overwriting overlapping destinations.
`update_tree_acceptance_history_` stores accepted paths and counts by
request slot, clears counts for linear rows and skips padding IDs.

## Parameters

`R` counts requests, `S = B + 1` includes the root, `T` counts packed
tokens, `D = 15` is draft depth, `C = 64` is candidate count and `L` counts
GDN layers. `HK` and `HV` are local key and value head counts. `K` and `V`
are their respective dimensions. `P` counts physical pages, `W` is the
convolution width and `F` is the channel count. All device tensors in one
launch must reside on the same NPU.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| Candidate IDs, root IDs | Input | Token indices into the codebooks | Integer | `[R,D,C]`, `[R]` |
| Unary logits, projected hidden states | Input | Token and transition scoring | Floating point, BF16 | `[R,D,C]`, `[R,D,256]` |
| Predecessor and successor codebooks | Input | Dense vocabulary embeddings | BF16 | Contiguous `[vocab,256]` |
| Sorted log-probabilities and candidate slots | Input | Pre-ranked expansion entry point | FP32, integer | Contiguous `[R,D,C,32 or 64]` |
| TreeLayout | Output | Tokens, depths, parents, count, visibility and two link tables | Integer, boolean visibility | `[R,B]`, `[R]`, `[R,B,B]`, `[R,S]` |
| Request map, query starts, cumulative logits | Input | Request state slots and exclusive row offsets | INT64, INT32, INT32 | `[R]`, two `[R+1]` vectors |
| Computed counts, prefill lengths, sampled tokens | Input | Per-request state | INT32 | Request-slot vectors |
| Draft tokens, depths, prefill flags | Input | Rootless proposal and row kind | INT32, boolean flags | Two request-slot matrices and `[R]` |
| Positions, KV positions, lengths, input IDs | Output | Caller-owned graph buffers | INT64 positions, INT32 lengths and IDs | Token vectors and a padded request vector |
| Expanded indices, local positions, logits indices | Output | Maps from logits to requests and tokens | INT64, INT32, INT64 | One vector per output, length `total_num_logits` |
| Visibility, root KV positions, causal | Input/Attribute | Tree relationships, prefix lengths and mask mode | Boolean, integer, boolean | `[R,B,B]`, `[R]`, scalar |
| Attention mask | Output | Byte mask, 1 blocks attention | INT8 or boolean | `[R,1,Q,KV]` |
| Accepted counts, previous path, previous sampled counts | Input | History for the next root | Integer | `[R]`, `[R,D]` or padded, `[R]` |
| Initial columns, windows, prefix sources | Output/Input | State and convolution gathers | INT64, INT32, INT32 | `[R,S]`, `[R*S,W]`, `[R,W-1]` for full rows |
| Activations, weights, optional bias | Input | Depthwise convolution | BF16, FP16 or FP32 | `[T,F]`, `[F,W]`, `[F]` |
| Convolution state and page map | Input/Output, Input | History and physical pages | Activation dtype, integer | `[P,F,columns]` or `[P,columns,F]`, `[R,S]` |
| Mixed QKV, eps | Input/Attribute | Packed vectors and normalization epsilon | BF16, float | `[T,2*HK*K+HV*V]`, default `1e-6` |
| Q, K, V | Output/Input | Leading singleton removed for recurrence | BF16 | Q/K `[1,T,HK,K]`, V `[1,T,HV,V]` |
| Gate, beta, scale | Input/Attribute | Log-decay, update weight and query scale | FP32, floating point, float | `[T,HV]` per gate, scalar scale |
| Checkpoint and direct state pages | Input/Output | TP-local recurrent state | FP32 or BF16 | `[P,HV,V,K]`, dense within each page |
| Parent slots, order, branch ranks | Input | Local ancestry, traversal and optional snapshots | Integer | `[R,S]` each |
| Checkpoint roots, state pages, row mask | Input | Per-group physical page routing | INT32, boolean mask | `[R]`, `[R,S]`, `[R]` |
| Records, snapshots, walk scratch | Output/Input, scratch | Per-layer records and per-launch temporaries | FP32, FP32, INT32 | `[R,HV,S,V+K+1]`, `[R,8,HV,V,K]`, `[R,HV,V/BV,S]` |
| Commit address and stride tables | Input | Checkpoint, block stride, replay, pages, roots and masks | INT64 | Six `[L]` vectors |
| Target IDs, verifiable counts, active rows | Input | Limit the sibling search to verified children | Integer, boolean flags | Packed logits vector and two `[R]` vectors |
| Sampled tokens, path, count, last node | Output | Accepted branch and trailing target token | Integer | `[R,D+1]`, `[R,D]`, `[R]`, `[R]` |

## Constraints

- Use a budget from 1 through 128. Each live query row includes its root.
  Draft IDs are one-based, with `-1` ending child and sibling lists.
- The convolution width is 2 through 5. Window and prefix tables are
  contiguous. QKV rows have unit inner stride. `HV` must be divisible by `HK`.
- Direct verification consumes `[0, length_0, ...]` and INT32 initial and
  destination page indices. RecoverSSM uses cumulative query offsets.
  Padded rows have zero live tokens. Only active slots require valid indices.
- Supply both token and output maps for indexed verification. Supply both
  branch ranks and snapshot storage to enable snapshots. The scratch tile
  width `BV` is the largest power of two up to 64 that divides `V`.
- Keep captured buffers at stable addresses. Commit layers must agree on
  head geometry and inner strides. Each request owns disjoint writable
  pages and query intervals. A runner must finish verification before commit.

## Origin and Differences

The Ascend implementation adds best-first DFlash2 expansion, branch visibility
and path compaction to the V2 speculative decoding flow. The convolution
follows each node's ancestors. Normalization follows vLLM's FLA
`l2norm_fwd_kernel2`. The gated delta rule uses parent-indexed state, with
an optional record-based RecoverSSM implementation for deferred page writes.

## Test Cases

Run these single-card accuracy tests from the repository root on an Ascend
host with Triton enabled.

```bash
cd tests/e2e/nightly/single_node/ops/singlecard_ops/triton
pytest -sv test_mega_tree_ops.py test_tree_recoverssm_verify.py
```

To run one group, use the corresponding `-k` expression with
`test_mega_tree_ops.py`. For example, `pytest -sv test_mega_tree_ops.py -k prepare_tree_qkv`
checks QKV preparation against FLA.

| Operator group | Pytest filter | Independent comparison |
| --- | --- | --- |
| Input preparation and masks | `-k "mask_with_prefix or decode_inputs or mixed_prefill"` | Exact positions, masks, token IDs, logit indices, reordered requests and padding |
| DFlash2 construction | `-k "best_first or dflash2"` | CPU transition scores and heap expansion, including both top-k widths and ranked budgets 1 through 128 |
| GDN convolution and page indices | `-k "tree_conv or refresh_gdn_tree_pages"` | Ancestor windows, both cache layouts, widths 2 through 5 and page gathers |
| QKV preparation | `-k prepare_tree_qkv` | BF16 FLA output including zero, near-zero and partial tiles |
| Direct GDN verification | `-k gdn_verification_reads` | Explicit parent recurrence and destination pages |
| Indexed GDN verification | `-k indexed_gdn_verification` | Packed outputs and all state pages against a CPU recurrence for budgets 16 and 32, with truncated, full and zero-length rows |
| Acceptance and compaction | `-k "tree_path or accepted_path"` | Truncated siblings, inactive rows, accepted paths and snapshot-based KV and query moves |

`test_tree_recoverssm_verify.py` checks the FP64 host recurrence, untouched
checkpoints, ragged rows, branch snapshots and two-layer commit with and
without a preceding chunked prefill.

## Example

For a prefix of length 5, the root has two children at depth 1. The third
draft node descends from the first child. It may attend to its parent and
itself. Its sibling branch stays masked.

```python
import torch

from vllm_ascend.ops.triton.spec_decode.tree.input_prep import fill_tree_attention_mask_triton

visibility = torch.tensor(
    [[[1, 0, 0], [0, 1, 0], [1, 0, 1]]], dtype=torch.bool, device="npu"
)
roots = torch.tensor([5], dtype=torch.int32, device="npu")
mask = torch.empty((1, 1, 4, 128), dtype=torch.int8, device="npu")
fill_tree_attention_mask_triton(mask, visibility, roots)
assert mask[0, 0, 3, 5:9].cpu().tolist() == [0, 0, 1, 0]
```
