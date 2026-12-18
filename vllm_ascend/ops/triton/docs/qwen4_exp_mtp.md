# Qwen4Exp MTP row selection, embedding and sampling

## Description

On Ascend, the Qwen4Exp drafter runs attention on all rows to keep the KV cache
current. For a single indexed-attention layer, it can then select the last row
of each request before the MLP. One kernel gathers the residual, attention
output and optional injection weights. The embedding lookup and TP sampling
kernels avoid intermediate tensors at the input and output of the model.

## Parameters

| Wrapper | Inputs | Result |
| --- | --- | --- |
| `gather_mtp_step0_rows` | Hidden states [T, C*H], attention [T, H], optional injection [T, C], int32 or int64 indices [R] | Corresponding rows in request order with leading dimension R and unchanged dtypes |
| `vocab_parallel_embedding_lookup` | Integer token IDs, local weight [V, H], inclusive start and exclusive end of the original vocab shard | Embeddings with the input ID shape followed by H, zero for IDs outside the shard |
| `pack_local_argmax_pair` | Logits [R, V], local maximum indices [R], shard start | INT32 [R, 2] with ordered keys and global token IDs |
| `reduce_tp_argmax_pairs` | Rank-major INT32 pairs [TP*R, 2], TP size | INT64 token IDs [R] |

## Constraints

Each invocation reads tensors on a single device and writes new outputs. The
gather requires valid source indices in [0, T). Internal NPU layouts such as
FRACTAL_NZ can have contiguous logical strides. The wrapper converts these
inputs to ND before reading rows. A strided last dimension or
index vector uses PyTorch. The kernel specializes on feature widths, including
the optional injection width. The row count determines the launch grid.
The Qwen4 BF16 path uses H=2048 and C=4 on the tested A3 model.

The lookup requires a standard unquantized embedding with no added vocabulary.
The caller performs TP reduction. Sampling masks padded logits before local
argmax, gathers pairs in TP order, then resolves ties in favor of the first
rank. Sampling is restricted to compatible greedy draft configurations.

## Origin and Differences

The row gather replaces three independent row selections. The lookup combines
range checking, offset calculation and local embedding access. The argmax
reduction exchanges two integers per row per rank in place of full logits.
The PyTorch implementations provide CPU references.

## A3 Step 0 data movement

When the installed Triton Ascend package includes TLA, the A3 path can stage
one selected BF16 row per program in UB. It reads the source index once and
copies three contiguous slices of widths 8192, 2048 and 4. The injection
buffer reserves 32 bytes for DMA alignment but transfers only 8 bytes.
The specialization covers 1 to 4096 input rows and 1 to 64 output rows,
after internal layouts have been normalized. Other shapes, missing injection,
other devices and packages without TLA keep the existing dispatch.

## Test Cases

Run the A3 tests with `pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_mtp_step0.py`.
They check exact row selection for contiguous and strided indices, eager execution
and graph replay with each input in FRACTAL_NZ format, vocab shard boundaries
and argmax ties across two and four simulated ranks.

## Example

```python
from vllm_ascend.ops.triton.qwen4_exp.hc import gather_mtp_step0_rows

hidden, attention, injection = gather_mtp_step0_rows(hidden, attention, injection, last_token_indices)
```
