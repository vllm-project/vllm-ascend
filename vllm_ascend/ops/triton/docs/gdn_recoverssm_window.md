# GDN RecoverSSM for six-position windows on A3

## Description

The target verifies the anchor and up to five draft tokens. Verification reads
the checkpoint and records per-token state updates. After sampling, commit
applies the accepted prefix to each layer's target pages on the current stream.
The next draft can then run without a separate commit stream or a stream join.

## Parameters

The Qwen3.5 TP2 path has 8 local key heads and 32 local value heads of width
128. It accepts BF16 Q/K/V, FP32 state and replay records, and per-request
offsets and page indices. The stride between token rows may include padding.
The replay record holds 128 correction values, 128 normalized key values and
one decay value. Empty requests and null pages must leave persistent state intact.

## Constraints

The A3 build registers the two operators independently. Native verify needs
1–64 rows with a packed QKV token stride of 6144 elements. Native aligned
commit needs 2–64 rows and a contiguous layer address table. Both require
INT32 metadata and dense heads within each page. The wrappers check layouts
before dispatch. Other hardware retains the existing implementations.

## Algorithm

For each key head, stack normalized keys and scaled queries in X. Compute
the projection against the initial checkpoint and the Gram matrix of X.
Advance each value head using previous token corrections in causal order.
The native kernel fuses these steps. The Triton fallback uses pack, project
and solve with a shared scratch allocation and unrolls full windows.
For aligned commits the native kernel handles a group of layers in one
launch. The split fallback handles ordinary pages per layer and assigns
all writes for a boundary request to the grouped boundary launch.

## Origin and Differences

This specializes the existing GDN recurrence. It preserves the page layout,
supports strided QKV views and does not copy sequence lengths to the host.
Missing native operators and incompatible layouts fall back independently.

## Test Cases

Run `tests/e2e/nightly/single_node/ops/singlecard_ops/test_gdn_recoverssm_ascendc.py`
on A3 with and without the extension. It checks graph replay, padded batches,
partial windows, paged writes and dispatch against the reference implementation.
