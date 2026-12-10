# DSV4.1 PCP cache publication

## Description

`publish_gathered_rows` copies rank-major gathered packets directly into native
DSV4.1 paged caches. The PCP attention implementation calls this wrapper after
local Indexer K preparation, Long KV RoPE, byte packing and one AllGather.
It replaces the global restored tensor, three unpack clones and three scatter
launches. Projection, normalization, RoPE, quantization, packing and communication
are unchanged. This is the fused-publication implementation evaluated by the
author's PCP2/4 E2E experiments, not the separate fused-pack experiment.

For logical row `i`, the source is `packet[restore[i]]`. Long KV uses `kv_slots[i]`;
Indexer K and scale use `index_slots[i]`. Negative slots skip writes. Real cache
page and row strides are respected. C2 retains token-aligned placeholders.
The packed A5 ABI is excluded by the caller; this wrapper targets native A2/A3
caches, without changing non-PCP execution.

## Parameters and contract

| Parameter | Shape and dtype | Contract |
| --- | --- | --- |
| `packet` | `[gathered_rows, 2*D+I+2]`, UINT8 | Contiguous; BF16 KV bytes, INT8 K bytes, FP16 scale bytes |
| `restore` | `[N]`, INT64 | Contiguous rank-major source row indices |
| `kv_slots` | `[N,2]`, INT32/INT64 | Contiguous page/row coordinates for Long KV |
| `index_slots` | `[N,2]`, INT32/INT64 | Independent coordinates for K and scale |
| `caches` | Three `[pages,rows,1,width]` tensors | BF16 KV, INT8 K, FP16 scale; feature stride 1 |
| `programs` | Positive integer, default 128 | Persistent grid cap; same default as the evaluated kernel |

All tensors share one device. `I` is even. Inputs are unchanged; caches are
mutated in place. Cache planes may have page gaps and shared-pool offsets, but
active storage must not overlap other planes or inputs. Valid target coordinates
must be unique, as for the scatter reference. Empty restore maps do not launch.

The kernel uses the current stream and performs no host reads of device values.
KV is copied through BF16 storage loads; K and scale use same-size bitcasts,
without arithmetic. Source and slot offsets use INT64 and bounded masks.

## Accuracy and tests

Data movement requires exact byte equality, including signed zero and arbitrary
floating-point bit patterns. The reference is restore by `index_select`, followed
by exact byte copies into the three paged planes. Compare complete backing
buffers to check untouched pages and padding.

- CPU orchestration: `tests/ut/attention/test_dsa_v41_cp_local_cache.py` covers
  PCP4/8, C1/C2, empty ranks, replicated mixed rows and graph-padding slots.
  The NPU publication boundary is mocked; CPU tests do not validate codegen.
- Device test: `tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dsv41_pcp_cache_publish.py`
  covers N=0/1/17/4096, D/I=8/4 and 512/128, permuted restore indices,
  independent slot maps, negative slots, arbitrary bytes and page gaps.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dsv41_pcp_cache_publish.py
```

The author reported exact C1/C2 microbenchmark cache checks at PCP2/4 and E2E
measurements with the same kernel. Full model-quality evaluation is separate.
The device test above was added for CI and was not run on the CPU development host.

## Performance and compilation

The author-reported three-run E2E averages for 16K input, one output token and
concurrency 6 show mean TTFT reductions of 0.58% at PCP2xTP4 and 0.24% at
PCP4xTP2; total-token throughput increases are 0.58% and 0.08%, respectively.
These measure the full rank-local plus fused-publication pipeline against the
global-compute baseline, not the isolated contribution of this kernel.

D/I, vector block widths and tensor dtypes specialize the kernel. Row counts,
page counts and strides are runtime scalars; Triton may specialize on small
values and alignment classes. Different pool strides or graph-padding shapes
can therefore create additional variants. The implementation preserves the
tested kernel and direct launch wrapper; it adds no dedicated registry warmup.
Dummy execution may compile reachable variants, while uncovered variants compile
on first use. Warm up the representative workload before measuring E2E; explicit
registry integration and compile-count auditing remain separate work.
