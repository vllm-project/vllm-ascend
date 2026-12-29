# Qwen4Exp vocabulary lookup and draft sampling

## Description

The embedding lookup combines range checks, shard offsets and local weight
access. For greedy drafts, each rank packs its best candidate and exchanges
two integers per row. The reduction resolves ties in tensor-parallel rank order.

## Parameters

| Wrapper | Inputs | Result |
| --- | --- | --- |
| `vocab_parallel_embedding_lookup` | Integer token IDs, local weights [V, H], original shard bounds | Embeddings with H appended to the ID shape and zeros outside the shard |
| `pack_local_argmax_pair` | Local logits [R, V], local maximum indices [R], shard start | INT32 keys and global token IDs [R, 2] |
| `reduce_tp_argmax_pairs` | Rank-major pairs [TP*R, 2], TP size | INT64 token IDs [R] |

## Constraints

The target uses the fused lookup and optional LM-head NZ conversion only
with MTP. The lookup requires a standard unquantized vocabulary without
added tokens and no LoRA. The caller
reduces embeddings across ranks and masks padded logits before local argmax.
Use vLLM's `greedy_argmax` to select each local candidate. Both selection and
pair packing treat NaNs as negative infinity, including on all-NaN shards.
Only eligible greedy draft paths use the reduction. Tensor dtypes and
compile-time tile sizes select JIT variants. Outputs use fresh storage.

## Origin and differences

The local lookup avoids intermediate tensors. Both this draft path and
upstream `LogitsProcessor.get_top_tokens` exchange eight bytes per row per
rank. Here the pair contains two INT32 values and the gather runs along
dimension zero. Compare local selection, packing, gather and reduction
together when measuring the difference. The wrappers provide CPU references.

## Tests

Run `pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_mtp_vocab.py`
on Ascend to compare the lookup with unfused NPU operations and check ties,
signed zeros and NaNs against full-vocabulary sampling on simulated TP2 and TP4.

Run `pytest -q tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_qwen4_mtp_argmax_tp.py`
on A3 to compare HCCL TP2 and TP4 results with full-vocabulary
`greedy_argmax` on every rank, including a shard containing only NaNs.

## Example

```python
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm_ascend.ops.triton.qwen4_exp.mtp_sampling import pack_local_argmax_pair

pairs = pack_local_argmax_pair(logits, greedy_argmax(logits), shard_start)
```
