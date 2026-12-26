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

Use the standard unquantized vocabulary without added tokens. The caller
reduces embeddings across ranks and masks padded logits before local argmax.
Use vLLM's `greedy_argmax` to select each local candidate. Both selection and
pair packing treat NaNs as negative infinity, including on all-NaN shards.
Only eligible greedy draft paths use the reduction. Tensor dtypes and
compile-time tile sizes select JIT variants. Outputs use fresh storage.

## Origin and differences

The local lookup avoids intermediate tensors. The candidate exchange replaces
the full-logit gather. The wrappers provide PyTorch references on CPU.

## Tests

Run `pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_qwen4_mtp_vocab.py`
on Ascend to compare the lookup with unfused NPU operations and check ties,
signed zeros and NaNs against full-vocabulary sampling on simulated TP2 and TP4.

## Example

```python
from vllm.v1.worker.gpu.sample.greedy_argmax import greedy_argmax
from vllm_ascend.ops.triton.qwen4_exp.mtp_sampling import pack_local_argmax_pair

pairs = pack_local_argmax_pair(logits, greedy_argmax(logits), shard_start)
```
