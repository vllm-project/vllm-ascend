# Nonuniform pipeline partitions

Use the existing vLLM `VLLM_PP_LAYER_PARTITION` setting to select contiguous
unequal decoder ranges. For a 48-layer model with PP4:

```bash
export VLLM_PP_LAYER_PARTITION=12,13,13,10
# Alternative: 13,13,13,9
```

The counts must contain one nonnegative entry per stage and sum to the target
model layer count. This does not move embeddings/PLE, the final normalization,
the LM head, or the MTP runner away from their existing stages. It also does
not create extra MTP layers. Keep the same setting on all ranks of an instance.

## AscendStore ownership

AscendStore blockwise transfer uses physical layer IDs and registered descriptor
boundaries rather than splitting every cache group into equally sized pieces.
This matters for interleaved hybrid attention/state groups, PLE groups, variable
numbers of buffers per layer, draft tails, and partial blocks. Lookup, GET and
Decode writeback use the same producer-stage ownership.

For a PP1 consumer loading a PP producer's objects, set the existing connector
extra configuration keys `prefill_pp_size` and `prefill_pp_layer_partition` to
the producer's PP size and partition string. For example, PP4 with
`prefill_pp_layer_partition="12,13,13,10"`. These keys describe the producer,
not the consumer's local partition. Explicit peer hints are required when the
producer differs from the local instance.

Pool keys for PP layouts now include a versioned partition fingerprint. Existing
PP objects are intentionally not reused, including objects written using the
previous equal-slicing layout. Deploy matching versions and peer hints on
producers and consumers; expect cold pool misses after upgrading. PP1-only
namespaces are unchanged. This change does not alter tensor layouts or provide
an automatic partition tuner.

## Choosing a plan

For the tested 48-layer, three-GDN/one-QSA model, both example plans retain
three QSA layers on each stage. Only boundary GDN layers change stage. Hybrid
cache slots may grow: the uniform plan uses 3/3/3/3 slots, while the two example
plans use 3/4/4/3 and 4/4/4/3. Account for this padding and endpoint work when
measuring a plan; fewer decoder layers on the final stage do not guarantee a
speedup.

## Validation

CPU regression coverage includes:

- `tests/ut/distributed/ascend_store/test_pp_partition.py`: physical descriptor
  ownership, sparse groups, partial blocks, lookup expansion and draft tails.
- `tests/ut/models/test_qwen4_exp_pp_cache_layout.py`: model cache-layout
  regression coverage for nonuniform stage boundaries.
- `tests/ut/distributed/ascend_store/test_metadata.py`, `test_pool_worker.py` and
  `test_kv_transfer.py`, plus `tests/ut/models/test_qwen4_exp_cache_config.py`:
  related metadata, transfer and cache-group regressions.

Colocated graph-mode serving smoke tests validate model execution and projected
cache layout. They do not validate remote AscendStore replay; that requires a
separate producer/consumer round trip with the selected backend before enabling
this configuration in production.
