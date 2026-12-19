# prepare_dflash_inputs

## Description

- **Function**: Prepares context and query KV slots, draft tokens, and
  sampling metadata for DFlash and DSpark. It fills preallocated buffers
  and pads them for graph capture.
- **Implementation**:
    - `vllm_ascend/ops/triton/spec_decode/prepare_dflash_inputs.py` contains
      the 2-D Triton kernel and launcher `prepare_dflash_inputs_triton`.
    - The Ascend DFlash and DSpark workers bind the upstream entry point to
      the Ascend launcher. The adapter forwards the physical block stride
      supplied by vLLM.
- **Formula**:
    - Request context range:
      `ctx_start = query_start_loc[req]`,
      `ctx_end = query_start_loc[req + 1]`,
      `valid_ctx_end = ctx_end - num_rejected[req]`,
      `last_valid_pos = positions[valid_ctx_end - 1]`. The upstream sampling
      path retains at least one context token per request. For an unexpected
      fully rejected span, the optimized kernel defensively uses
      `positions[ctx_start] - 1` instead of reading the preceding request.
    - Context/query KV slot: the manager `block_size` determines the DCP
      virtual block (`block_size * cp_size`), rank ownership, and the
      rank-local position using vLLM's `cp_local_slot` interleave rules.
      The same manager size indexes the public block table:
      `block_index = min(local_position // block_size, block_table_stride - 1)`,
      `manager_block_id = block_table[req, block_index]`, and
      `slot = manager_block_id * block_stride + local_position % block_size`.
      For contiguous pages, `block_stride = block_size`.
      The slot is `PAD_SLOT_ID` when the rank does not own the position or
      `manager_block_id == 0`.
    - Query construction:
      `query_pos = last_valid_pos + 1 + query_offset`;
      query offset `0` uses the request bonus token, and subsequent offsets use
      `parallel_drafting_token_id`.
    - Bonus token:
      `last_sampled[req_state_idx]` when `num_sampled[req] > 0`, otherwise
      `next_prefill_tokens[req_state_idx]`.
    - Sampling mapping:
      the legacy DFlash path uses `sample_from_anchor=False`,
      `num_query_per_req = num_speculative_steps + 1`,
      and sample row `s` maps to query offset `s + 1`.
      With `sample_from_anchor=True`, sample row `s` maps to query offset
      `s`, so the anchor contributes the first sample.
- **Algorithm flow**:
  1. Use `num_reqs_override` if given, otherwise `input_batch.num_reqs`.
     Find the maximum scheduled context length among those requests.
  2. Read the Ascend VectorCore count and choose `workers_per_req` as the maximum of:
     - the target VectorCore parallelism per request;
     - the minimum workers needed to keep Context work within 256 elements per worker;
     - the minimum workers needed to keep Query work within 16 elements per worker;
     - the minimum workers needed to keep Sample work within 16 elements per worker.
  3. Launch a 2-D grid `(num_reqs, workers_per_req)`.
  4. Split each request's Context range across request-local workers with quotient/remainder balancing. Each worker processes one contiguous range and writes `context_positions` and `context_slot_mapping`.
  5. Independently split `num_query_per_req` across the same workers. Worker 0 owns query offset 0 and loads the bonus token; all other query rows use `parallel_drafting_token_id`.
  6. Independently split `num_speculative_steps` across the same workers and write `sample_indices`, `sample_pos`, and `sample_idx_mapping`.
  7. Worker 0 writes the per-request scalar outputs `query_start_loc`, `seq_lens`, `temperature`, and `seeds`.
  8. Flatten the complete launch grid and quotient/remainder-balance graph-safety padding for `query_start_loc`, `seq_lens`, sample buffers, and `query_slot_mapping`.
- **Supported modes**: Atlas A2, Atlas A3, and Ascend 950. The original
  kernel was validated on Atlas A3.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `input_buffers` | Output | Preallocated DFlash query buffers containing `input_ids`, `positions`, `query_start_loc`, and `seq_lens`, written in place | `InputBuffers` | N/A |
| `query_slot_mapping` | Output | Physical KV slot for each DFlash query token; graph padding uses `PAD_SLOT_ID` | int32 | dense tensor |
| `context_positions` | Output | Absolute target positions used for DFlash context KV precompute | int64 | dense tensor |
| `context_slot_mapping` | Output | Physical KV slot for each target context token | int32 | dense tensor |
| `sample_indices` | Output | Flattened query-row indices selected from DFlash hidden states for sampling | int64 | dense tensor |
| `sample_pos` | Output | Absolute position corresponding to each speculative sample | int64 | dense tensor |
| `sample_idx_mapping` | Output | Maps each speculative sample to its persistent request-state index; padded entries are `-1` | int64 or int32 | dense tensor |
| `temperature` | Output | Per-request-state sampling temperatures copied from `input_temperature` | float32 | dense tensor |
| `seeds` | Output | Per-request-state sampling seeds copied from `input_seeds` | int64 | dense tensor |
| `input_batch` | Input | Target-batch metadata; the launcher reads `num_reqs`, `num_scheduled_tokens`, `positions`, `query_start_loc`, and `idx_mapping` | `InputBatch` | N/A |
| `num_sampled` | Input | Number/state flag of sampled tokens per active request; selects `last_sampled` or `next_prefill_tokens` | int32 | dense tensor |
| `num_rejected` | Input | Number of rejected tokens at the end of each request's current target span | int32 | dense tensor |
| `last_sampled` | Input | Persistent last-sampled token ID per request-state slot | int64 | dense tensor |
| `next_prefill_tokens` | Input | Persistent next-prefill token ID per request-state slot, used when `num_sampled == 0` | int32 | dense tensor |
| `input_temperature` | Input | Source sampling temperature per request-state slot | float32 | dense tensor |
| `input_seeds` | Input | Source sampling seed per request-state slot | int64 | dense tensor |
| `block_table` | Input | Request-to-manager-block table, shape `[max_num_reqs, max_num_blocks]` | int32 | dense tensor |
| `block_size` | Input/Attribute | Manager block size used for DCP ownership, table lookup, and slot offsets | int | scalar |
| `block_stride` | Input/Attribute | Physical distance in slots between manager blocks, defaulting to `block_size` | int or None | scalar |
| `cp_rank` | Input/Attribute | DCP rank that owns local KV slots | int | scalar |
| `cp_size` | Input/Attribute | Number of DCP ranks used in block indexing and slot ownership | int | scalar |
| `cp_interleave` | Input/Attribute | Number of adjacent positions assigned to one DCP rank per round | int | scalar |
| `parallel_drafting_token_id` | Input/Attribute | Token ID written to non-anchor DFlash query positions | int | scalar |
| `num_query_per_req` | Input/Attribute | Number of DFlash query rows produced per request | int | scalar |
| `num_speculative_steps` | Input/Attribute | Number of speculative sample rows produced per request | int | scalar |
| `max_num_reqs` | Input/Attribute | Fixed graph-visible request capacity used for output padding | int | scalar |
| `max_num_tokens` | Input/Attribute | Fixed graph-visible token capacity used for query/output padding | int | scalar |
| `max_model_len` | Input/Attribute | Maximum model sequence length; query positions are clamped to `max_model_len - 1` | int | scalar |
| `sample_from_anchor` | Input/Attribute | Whether query offset 0 is sampled; the legacy DFlash integration uses `False` | bool | scalar |
| `num_reqs_override` | Input/Attribute | Number of requests to process. Defaults to `input_batch.num_reqs` when `None`. Otherwise, `0 < num_reqs_override <= input_batch.num_reqs`. | int or None | scalar |

## Constraints

- The operator is inference-only and requires Ascend NPU Triton execution.
- The optimized kernel implements the same rank-local DCP slot mapping as the upstream
  scalar implementation.
- Multimodal inputs (including M-RoPE positions) are not supported by this optimized path. It derives KV slots from scalar token positions; multimodal inputs require the target slot mapping and linear token indices (see [#9340](https://github.com/vllm-project/vllm-ascend/pull/9340)).
- `input_batch.num_reqs > 0` and `input_batch.num_reqs <= max_num_reqs`.
- `input_batch.query_start_loc` contains at least `num_reqs + 1` int32 entries, is non-decreasing, and delimits the flattened `input_batch.positions` tensor.
- `input_batch.positions` is int64. Every position used for KV lookup must resolve to a valid logical block; the implementation clamps the logical block index to `block_table_stride - 1`.
- `input_batch.idx_mapping` contains at least `num_reqs` request-state indices, and each active value must index a valid entry in the persistent request-state buffers.
- `input_batch.num_scheduled_tokens` contains one host-side scheduled-token count per request. Its maximum is used by the launcher to select Context parallelism and `BLOCK_SIZE`.
- `num_sampled` and `num_rejected` are int32 and contain at least `num_reqs` entries. The upstream DFlash path supplies `0 <= num_rejected[req] < ctx_len[req]`; when `num_sampled[req] == 0` during chunked prefill, `num_rejected[req] == 0`.
- `last_sampled`, `next_prefill_tokens`, `input_temperature`, and `input_seeds` contain at least `max_num_reqs` request-state entries.
- `block_table` is int32 with shape `[max_num_reqs, max_num_blocks]` and contains manager block IDs; its matching `block_size` must be positive.
- `query_slot_mapping` and `context_slot_mapping` are int32. Query/context positions and `sample_indices`/`sample_pos` are int64. Warmup uses int64 for `input_batch.idx_mapping` and `sample_idx_mapping`. Direct calls with int32 mappings use a different Triton signature.
- The legacy DFlash path uses `sample_from_anchor=False` and `num_query_per_req == num_speculative_steps + 1`.
- Normally `num_reqs * num_query_per_req <= max_num_tokens`. When `speculative_config.prefill_context_kv_only=True` allows `num_reqs * num_query_per_req > max_num_tokens`, the kernel and launcher enforce an overflow clamp with the following caller contract:
    - **Consumable outputs for context-only callers**: `context_positions[:num_target_tokens]` and `context_slot_mapping[:num_target_tokens]` are written in full and remain valid for context KV precompute.
    - **Truncated / non-consumable query and sampling outputs**:
        - Query writes to the three per-query row buffers (`input_buffers.input_ids`, `input_buffers.positions`, and `query_slot_mapping`) are masked with `query_idx < max_num_tokens`, so writes stop at `max_num_tokens` and logical rows `[max_num_tokens : num_reqs * num_query_per_req]` are omitted.
        - `input_buffers.query_start_loc` still records the unclamped logical request boundaries (`query_start_loc[num_reqs] == num_reqs * num_query_per_req > max_num_tokens`), and `input_buffers.seq_lens`, `sample_indices`, `sample_pos`, `sample_idx_mapping`, `temperature`, and `seeds` still reflect the unclamped logical schedule (so `sample_indices` may refer to omitted query rows `>= max_num_tokens`). Callers must not pass these truncated query or sampling outputs into draft forward/sampling execution; context-only callers consume only `context_positions` and `context_slot_mapping`.
    - Graph-safety padding for `query_slot_mapping` starts at `q_pad_start = min(num_reqs * num_query_per_req, max_num_tokens)` (emitting zero padding writes when saturated).
    - Host-side `input_buffers.is_padding` marks `[:min(num_reqs * num_query_per_req, max_num_tokens)]` as `False` and `[min(...):max_num_tokens]` as `True`.
- The launcher uses fixed vector widths of 256 for Context and 16 for Query/Sample. `workers_per_req` is increased when necessary so every request-local range fits these widths.
- After `workers_per_req` is selected, `BLOCK_SIZE = min(256, next_power_of_2(max(2, ceil(max_target_query_len / workers_per_req))))`.
- The operator writes graph-safety padding for fixed-capacity request, sample, and query-slot buffers and is compatible with graph replay/capture paths that consume those buffers.
- The operator performs integer indexing and direct data movement only; all tested outputs are required to be bit-exact.

## Upstream Compatibility

The worker adapter passes the upstream `block_stride` argument by keyword.
Each draft group supplies a manager block table and its matching
`block_size`.

## JIT warmup

With `kernel_config.enable_jit_warmup=True` (the default), the worker
registers this kernel after draft KV cache setup and before graph capture.
Only speculators that use DFlash input preparation participate, including
DFlash and DSpark. EAGLE and MTP skip this registration.

For each draft KV cache group, warmup uses the group's manager block size
and physical block stride, the draft's DCP size, local rank and interleave,
and the active sampling layout, including `sample_from_anchor` and
`num_query_per_req`. It covers all eight context tile widths
(`BLOCK_SIZE` from 2 through 256 in powers of two). The registry deduplicates
identical keys across groups. The launcher selects the tile width for
each batch, with a maximum of 256 context elements per worker.

The block table's row stride, `block_table.stride(0)`, is a separate
runtime argument marked `do_not_specialize`. Changing its value alone
does not require another variant. Changes to pointer dtypes, alignment
or other specialization inputs can still trigger compilation. With warmup
disabled, Triton compiles uncached variants on first use.

## Origin and Differences

- **Origin**: Optimized from the legacy DFlash `prepare_dflash_inputs` / `_prepare_dflash_inputs_kernel` behavior already adapted in vLLM-Ascend before the vLLM 0.29.0 upgrade.
- **Differences**:
    - NPU adaptation for performance: replaces the previous one-effective-program-per-request scalar execution with a VectorCore-aware 2-D launch.
    - Context, Query, and Sample domains are independently partitioned with quotient/remainder balancing.
    - Graph-padding work is distributed across the complete launch grid instead of being serialized by a single request/program.
    - `workers_per_req` is derived from the detected VectorCore count and the Context/Query/Sample vector-width requirements rather than a hard-coded device core count.
    - CP-aware rank ownership and slot lookup both use manager blocks.

## Test Cases

The CPU tests cover tile selection and warmup registration.

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest -q \
  tests/ut/ops/test_prepare_dflash_inputs_launch.py \
  tests/ut/model_executor/warmup/test_jit_warmup_dflash.py
```

The accuracy tests check the optimized Triton launcher directly and exercise the upstream entry point for DCP and null manager blocks.

The cases cover the captured DFlash inference shapes plus branch-specific cases:

- `num_reqs=8`, `target_positions.shape=[1626]`, `num_query_per_req=9`, `num_speculative_steps=8`, `max_num_reqs=64`, `max_num_tokens=8192`, `block_size=128`;
- `num_reqs=64`, `target_positions.shape=[576]`, `num_query_per_req=9`, `num_speculative_steps=8`, `max_num_reqs=64`, `max_num_tokens=8192`, `block_size=128`;
- the minimum-context compilation boundary;
- ragged request lengths and non-default KV block sizes;
- chunk-prefill with `num_sampled == 0`, validating that query offset 0 uses `next_prefill_tokens`;
- rejected-token handling, including `num_context = num_speculative_steps + 1` and a fully rejected context after another request;
- Query/Sample sizes crossing the 16-element vector boundary;
- query-position clamping at `max_model_len`;
- full-capacity execution with minimal graph padding.
- DCP ranks 0, 1, and 2; interleave sizes 1, 2, and 4; cross-block positions,
  non-owned positions, and null manager blocks.
- DCP with manager `block_size=384`, validating rank 5 ownership and
  matching manager-table lookup around position 2048. The worker entry
  point also checks a physical stride of 768 on vLLM main.
- query overflow clamping when `num_reqs * num_query_per_req > max_num_tokens`
  under `prefill_context_kv_only=True`, verifying guard sentinels beyond
  `max_num_tokens` stay untouched while context, request, sample, and
  sampling-state outputs remain bit-exact.

The test compares Context mapping, Query construction, Sample mapping, per-request sampling state, and all graph-padding regions against an independent Python reference. Since this operator performs integer indexing and direct state copies, the unified precision requirement is bit-exact (`rtol=0, atol=0`).

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_prepare_dflash_inputs.py
```

## Example

The example calls the Ascend launcher with a manager-granular block table:

```python
prepare_dflash_inputs_triton(
    input_buffers,
    query_slot_mapping,
    context_positions,
    context_slot_mapping,
    sample_indices,
    sample_pos,
    sample_idx_mapping,
    temperature,
    seeds,
    input_batch,
    num_sampled,
    num_rejected,
    last_sampled,
    next_prefill_tokens,
    input_temperature,
    input_seeds,
    block_table,
    block_size=128,
    cp_rank=0,
    cp_size=1,
    cp_interleave=1,
    parallel_drafting_token_id=151669,
    num_query_per_req=9,
    num_speculative_steps=8,
    max_num_reqs=64,
    max_num_tokens=8192,
    max_model_len=8192,
    sample_from_anchor=False,
)
```
