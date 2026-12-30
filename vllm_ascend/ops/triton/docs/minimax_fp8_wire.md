# MiniMax-M3 FP8 prefill and compact transfer

## Description

The eligible Mooncake V2 producer keeps E4M3 main KV for prefill. After each
eligible layer runs, `pack_wire` quantizes new rows and missing historical
rows into a bounded buffer on a separate stream. The worker joins that stream
before publishing the batch. The consumer reads the existing D80 layout.
Each group of 16 values uses the compact cache's E2M1 codes and BF16 scale.
Rounding to E4M3 before packing can change codes and scales.

The [QK norm wrapper](minimax_qknorm_rope_cache.md) also fuses MXFP4
index quantization and cache writes for eligible long chunks.

## Parameters

| Parameter | Direction | Description | Type | Format |
| --- | --- | --- | --- | --- |
| k, v | Input | P cache planes with dense rows | E4M3 | [pages, 128, 1, 128] |
| dst | Output | Contiguous buffer of K/V pairs updated in place | uint8 | [slots, 2, 128, 1, 80] |
| plan | Input | Source, destination, first row and exclusive end | int32 | [count, 4] |

## Constraints

Use an A5 MiniMax-M3.1 60-layer BF16 target with FP8 KV, 128-token blocks,
one local KV head and eager prefill. Use one cache group and a
`MooncakeConnectorV2` pull producer, either directly or as the first child
of the pooled configuration below. Keep the consumer's wire option off.
Mooncake layerwise push is unsupported.

The scheduler supplies in-bounds, non-overlapping destination row ranges.
A full page can be shared while its physical ID and content hash match.
A missing page is regenerated from FP8. Pages remain pinned for in-flight
transfers. Partial final pages are private to their request.

## Origin and Differences

The compact path packs BF16 and reconstructs FP8 for Union prefill.
The native path reads original FP8 for prefill and uses the existing
`_fp4_codes` arithmetic for transfer. Only global layers 4 through 55
need compact transfer pages. Layer IDs are zero-based.

### Producer registration

The platform resolves the window before constructing either side of the
producer. For an eligible configuration it sets `kv_connector_module_path`
on the pull entry only. The model's [producer wrapper](../../../models/minimax_m3/fp8_wire_connector.py)
passes a shallow copy of the cache dictionary to native pull registration.
For layers 4 through 55, each slot contains a 10,240-byte K page followed
by a 10,240-byte V page. Both views have a 20,480-byte page stride.
Within each page the first 8,192 bytes hold codes and the last 2,048 bytes
hold scales. When Decode has the same layout, V2 can merge the pair and
then combine consecutive slots if the destination pages are also adjacent.
The runner and a sibling store keep the original FP8 tensors. The outer layers
and indexer keep their original bindings in both views.

Native registration derives addresses, byte lengths and strides from the
supplied tensors. Before publishing the handshake the wrapper assigns the
compact layers to group 1 and sets their page scales to one. Both page
tables cover 128 tokens per page, even when their capacities differ.
Group 0 carries the ordinary block IDs. Group 1 carries compact slot IDs
that the producer appends after pull has clipped the prompt. Only pull
completion releases an exported slot. An independent store completion
cannot release it. The consumer uses the existing group lookup and READ.

## Validation

Compare the packed bytes with the compact cache writer using the same
FP8-rounded inputs. Check both separate and interleaved K/V planes and
verify that rows outside the scheduled ranges remain unchanged.
The destination slot and plane select page `2 * slot + plane`. The number
of slots no longer specializes the kernel. Input page strides and tile
size remain compile-time constants.

Run the packing test on a 950DT device and the registration test on CPU.

```bash
pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_minimax_fp8_wire.py
pytest -q tests/ut/models/minimax_m3/test_fused_sparse_prepare.py -k wire_registration
```

## Example

Eligible eager pull producers size a shared window at startup. The target
is one chunk per sequence, using the smaller of the maximum prompt and
the batch token budget, rounded up to 128-token pages. The window includes
a null slot and always fits at least one maximum-length prompt. An average
budget of 4 GiB per pipeline stage limits the target beyond that minimum.
All stages use the same slot IDs. Each slot costs 20,480 bytes per local
compact layer. Only the 52 compact layers contribute to the budget.

With PP2, 128 sequences, 16,384 batched tokens and a maximum length of
133,120, the window holds 8,065 slots. Stages with 27 and 25 compact layers
reserve 4.15 and 3.85 GiB per worker respectively. The scheduler reserves
space for each prompt separately. A 128-token prompt and a 256-token
prompt need three slots in total, or two if they share the first page.
When the window fills, new requests wait for in-flight transfers to finish.

Set `minimax_fp8_wire_pages` in the producer's
`kv_transfer_config.kv_connector_extra_config` to override this policy.
Use zero for compact prefill or an integer greater than the maximum number
of pages in one request. Restart the producer after a change.

### Layerwise pool

For a pooled producer, configure `MultiConnector` with two built-in
`kv_producer` children in the following order.

1. Use `MooncakeConnectorV2` in pull mode. Put any override in this
   child's `kv_connector_extra_config`.
2. Use `AscendStoreConnector` with `use_layerwise` and `enable_lookup` set
   to true. This store reads and writes native producer pages. Keep decode
   lookup and decode cache saving disabled when the consumer contributes
   memory to the pool.

Before upgrading a compact producer, use a fresh pool or a separate
namespace, or explicitly keep zero pages until the pool can be migrated.
The store restores FP8 pages before attention. The compact transfer window
is local to the producer. A restored prefix on a new physical page still
needs packing, even if it was a complete hit in the external store.

For a direct performance run use V2 pull without a store. To validate a
pooled accuracy run, first send the same prompt twice through the proxy
with a fresh cache salt. Between the two requests, reset only the idle
producer's local prefix cache and preserve the external pool. Verify zero
local hits and positive external prefix hits on the producer for the second
request. Consumer external hits include ordinary PD transfers and cannot
establish a pool hit. Keep the probe outside the scored requests.
