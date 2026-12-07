# build_replay_swa_slots

## Description

PCP bounded replay gathers SWA KV rows into compact global token order before writing them. On the non-packed cache path this operator prepares the write addresses for every selected SWA builder in one launch. It reads one physical slot per token from the corresponding global cache group. A nonnegative slot maps to its page and row by integer division and remainder. Negative slots produce a flat address of -1 and the pair (-1, -1).

## Parameters

| Parameter | Contents | Type and shape |
| --- | --- | --- |
| global_slots | Compact global write slots, with independent group and token strides | int64 [cache groups, tokens] |
| group_specs | Contiguous rows containing the physical cache group index and positive storage page size | int32 [SWA builders, 2] |
| warmup | Compile the runtime kernel during replay state initialization | bool |
| coords | Allocated page and row addresses | int32 [SWA builders, tokens, 2] |
| flat | Allocated physical slots | int64 [SWA builders, tokens] |

## Constraints

The operation is local to a device and uses the scheduler-global write order. Repeated physical group indices and empty token batches are supported. The inputs are read-only. Each Triton program handles one SWA builder and up to 256 consecutive tokens. Padded tiles use masked loads and stores. The replay adapter uses this path only for compact PCP prefill with the ordinary SWA cache layout. Other cache planes retain their own addressing and compression rules.

## Origin and test cases

The address calculation follows the uncompressed path in AscendDSAV41MetadataBuilder._build_cache_slots. The standalone device comparison checks reordered groups, heterogeneous pages, invalid slots, 64-bit addresses, noncontiguous reads and tile tails.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_build_replay_swa_slots.py
```
