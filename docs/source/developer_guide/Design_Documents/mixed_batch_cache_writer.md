# Mixed-Batch Cache-Writer Ownership

In a mixed attention batch, a fused QKV/RoPE/cache operator may handle only a
compact token subset (for example the reused-prefix tokens), while the remaining
tokens stay owned by the attention backend or connector. If both paths write the
same KV rows, the cache receives duplicate updates; if the fused operator is
given the full mixed-token count, it writes slots that were never part of its
subset.

For the motivation and scope, see
[RFC #28413](https://github.com/vllm-project/vllm-ascend/issues/28413). Related
fused KV-write work to coordinate with: #27073, #26775, #26924, #27345 and
issue 21183. The operator-side compact-token contract is tracked separately and
should not be bundled with this engine-side ownership split.

## Contract

Every target KV row has exactly one cache writer:

- **Fused operator**: owns the compact token subset listed in
  `fused_token_indices`.
- **Attention backend**: owns every other token in `[0, num_tokens)`, recorded
  as `backend_token_indices`.

`vllm_ascend/attention/cache_writer.py` provides the typed contract:

- `CacheWriterOwnership.from_fused_indices(num_tokens, fused_token_indices,
  device)` validates the subset and builds both index tensors once per step, so
  the execution path needs no host synchronization.
- `validate_fused_token_subset` rejects out-of-range, duplicated or unsorted
  indices with a `ValueError`, which would otherwise cause duplicate or missed
  KV writes.
- `select_backend_cache_inputs` compacts `(key, value, slot_mapping)` to the
  rows owned by the backend.

`AscendMetadata.cache_writer_ownership` is optional. When it is `None` (the
default), the canonical `reshape_and_cache` writer writes the full batch exactly
as before. When it is set, `reshape_and_cache` checks that the ownership token
count matches `num_actual_tokens`, writes only `backend_token_indices`, and
skips the device write entirely when the fused operator owns all tokens. The
KV-written notification is still emitted for connectors.

The ownership tensors are built before capture/replay, so the selected rows keep
fixed addresses for graph replay. The fused operator and metadata-builder
integration are follow-up work; this change only defines the ownership split
and makes the canonical writer honor it.

## Testing

- `tests/ut/attention/test_cache_writer.py` covers subset validation, the
  fused/backend split, dtype preservation and the all-fused empty backend case.
- `tests/ut/attention/test_attention_v1.py` covers the backend write path:
  writing only backend-owned rows, skipping the device write when all tokens are
  fused, and rejecting a token-count mismatch.
