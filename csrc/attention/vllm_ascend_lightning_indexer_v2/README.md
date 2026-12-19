# VllmAscendLightningIndexerV2

This is the unquantized, paged SFA indexer for DCP on Atlas A2 and A3.
The five headers in `op_kernel/arch22` derive from the
[CANN LightningIndexerV2 general kernel at v9.2.2](https://github.com/hicann/ops-transformer/tree/2f48ccfb080441053459f6979d3ce87f808bbcf2/attention/lightning_indexer_v2/op_kernel/arch22).
They retain their original notices and the [CANN Open Software License Agreement 2.0](LICENSE).
The host interface and PyTorch binding are specific to vLLM Ascend.

## Interface

`torch.ops._C_ascend.npu_lightning_indexer_v2` receives these inputs in order.

| Input | Type and layout |
| --- | --- |
| `query` | BF16 or FP16, `[T, N, 128]`, with 1–64 replicated index heads |
| `key` | Same dtype, `[pages, block_size, 1, 128]`. Each page is contiguous, and the page stride may include a gap. The block size is a multiple of 16 up to 1024. |
| `weights` | FP32, `[T, N]` |
| `cu_seqlens_q` | INT32, `[B + 1]`, cumulative query offsets starting at zero |
| `seqused_k` | INT32, `[B]`, local key counts |
| `block_table` | INT32, one row per request mapping local pages to physical pages |
| `visible_lengths` | INT32, `[T]`, local causal prefix length per query with zero for padding |
| `topk` | Integer from 1 to 2048 |

The results are INT32 local indices and FP32 scores, both shaped `[T, 1, topk]`.
Invalid entries contain `-1` and `-inf`. The score for a key is the weighted sum
of ReLU-clamped query-key dot products across the index heads.

## DCP behavior

`build_local_lengths` applies the rank, world size and interleave once per
metadata build. For a request starting at global query position 3 with world
size 2 and interleave 2, the first four queries see global prefix lengths
`[4, 5, 6, 7]`. Rank 1 owns positions 2, 3, 6, 7 and therefore sees
`[2, 2, 2, 3]`. A triangular mask based on local sequence length alone would
give incorrect results.

The core scheduler reads the last query's visible length in each tile. The
vector core applies the exact prefix for each row before local Top-K. The
kernel reads the real K page stride and returns local IDs for
`distributed_topk`. It needs neither dequantization scales nor a QLI metadata
task. PCP prefill with a gathered block table retains the existing indexer path.

## Validation

Build vLLM Ascend with custom operators enabled. Run the replay test on an A2
or A3 device with the rebuilt extension and matching custom operator package.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_quant_lightning_indexer_v2.py -k unquantized
```
