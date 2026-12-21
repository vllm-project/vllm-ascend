# JIT warmup for paged MQA rows

## Description

[`register_paged_mqa_rows_warmup(runner)`](../paged_mqa_rows_warmup.py)
registers variants of `_paged_mqa_rows_kernel` for the DeepSeek V4.1
DeepSelect indexer on Ascend 950. The kernel prepares
[paged MQA rows](paged_mqa_rows.md) for prefill and decode.

With JIT warmup enabled, the [worker](../../../model_executor/warmup/kernel_warmup.py)
activates the model runner's registry after block-table allocation and
before graph capture. Warmup uses tensor descriptors to compile the
registered variants without running inference or allocating a full
per-token page table.

With `enable_jit_warmup=False` (the usual setting with `--enforce-eager`),
the worker skips registration and warmup. Triton compiles a variant on
first use if it is missing from the disk cache.

## Parameters

The helper takes the model runner as its only argument and returns
`None`. It reads the following values to build warmup keys.

| Source on the runner | Value | Purpose |
| --- | --- | --- |
| `vllm_config.scheduler_config.max_num_seqs` | Positive integer | Upper bound on requests per batch |
| `vllm_config.model_config.hf_text_config` | `index_topk` | TopK limit for output lengths |
| `attn_groups` | Indexer metadata builder and cache spec | A5 packed-cache eligibility, compression ratio and rows per page |
| `block_tables.input_block_tables[gid]` | 2D INT32 tensor | Page count from `shape[1]` and row stride from `stride(0)` |

## Constraints

Registration requires DeepSelect and an indexer that uses the A5 packed
cache. If attention groups are absent or empty, the helper returns early.
If an eligible group lacks an input block table, the helper logs a warning
and continues with the remaining groups.

Decode uses power-of-two request blocks from 1 through the next power of
two of `max_num_seqs`. Prefill uses a minimum block of 16. Token count,
request count and row offset are runtime scalars. For a fixed layout,
varying the chunk length does not add warmup keys.

The keys assume the standard aligned V4.1 inputs. Changes to dtype, pointer
alignment, page-table width or stride can require another compilation.
Triton stores its binaries separately from DeepGEMM and CANNBotDSL.

## Origin and Differences

The Ascend warmup adapter uses the existing Triton JIT registry and the
same [kernel](../paged_mqa_rows.py) as `build_mqa_rows`. The adapter
supplies compile-only descriptors. At runtime, `build_mqa_rows` launches
the kernel directly with the batch tensors.

## Test Cases

The unit tests cover the warmup switch, missing groups and tables, and
the keys derived from the index cache layout.

```bash
pytest -q tests/ut/model_executor/warmup/test_kernel_warmup.py -k paged_mqa_rows
```

The Ascend 950 single-card test checks outputs and verifies that runtime
launches reuse the prewarmed in-process keys across the 16-to-17 request
boundary.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_paged_mqa_rows.py -k warmup_covers_unseen_chunks
```

## Example

With `max_num_seqs=16` and one layout per ratio, warmup registers 13 keys.

| Mode | Request blocks | Variants per block | Keys |
| --- | --- | --- | ---: |
| Prefill | 16 | C1 producer with lengths, C1 split consumer without lengths, C2 paged prefill with lengths | 3 |
| Decode | 1, 2, 4, 8, 16 | C1 and C2, both with slots and lengths | 10 |

With warmup disabled, a prefill-only worker using this layout compiles
at most three variants on demand and skips all ten decode variants.
