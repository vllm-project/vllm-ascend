# KDA RecoverSSM Verify and Commit

## Description

- **Function**: Verify speculative tokens for Kimi and GLM-5.3 Flash. Verify produces attention outputs and compact update records. Commit applies the accepted prefix to the checkpoint after rejection sampling.
- **Formula**: With normalized keys `k`, normalized queries `q / sqrt(D)`, sigmoid beta `b` and transformed gate `g`: `S' = S_prev * exp(g)`, `c = b * (v - S' @ k)`, `S = S' + c @ k.T`, `o = S @ q` (gate broadcasts over state columns).
- **Algorithm flow** — Cube projects each checkpoint onto the window's query and key vectors. Two Vector cores per Cube normalize inputs, build local dot products and solve the causal recurrence. Kimi stages projections through global workspace. GLM converts the probes to NZ in UB, copies them to L1, and sends the FP32 Cube results directly to the paired Vector cores. The Cube issues a completion event for each checkpoint tile before prefetching the next one. Alternating buffer slots and cross-core flags protect the paired transfers.
- **Supported products** — Ascend 950PR and 950DT. Other devices retain the existing verifier.

GLM uses SIMD to broadcast partial dot products and evaluate corrections in FP32. The existing inline Ascend C helpers handle normalization and dot products. Pure speculative batches write directly into the attention output. Mixed batches retain the model's scatter step.

For a prefix of length `a`, Commit multiplies the old state by the product of all accepted decays. Each correction contributes an outer product with its normalized key, scaled by the decays **after** that token. A reverse scan forms these weights once per head. The Vector kernel updates four rows at a time for a partial prefix. When all six tokens are accepted, it unrolls the entire prefix and updates one row at a time to reduce register pressure. Three state buffers and two sets of records let reads, computation and writeback overlap. Together these buffers use 210 KiB of UB. The existing commit plan selects ordinary requests and routes cache-block boundary snapshots through the Triton path.

## Parameters

`T`: tokens, `B`: requests, `C`: record capacity, `P`: checkpoint pages, `H`: heads, `D=128`, `W`: window. All tensors reside on the same worker NPU; layouts below describe the optimized path.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q`, `k`, `v`, `raw_g` | Input | Queries, keys, values, raw gate | BF16 | `[1,T,H,D]` |
| `raw_beta` | Input | Pre-sigmoid update weight | BF16 | `[1,T,H]`, contiguous or a GLM merged-projection view with unit head stride |
| `A_log`, `dt_bias` | Input | Gate scale and bias | FP32 | `[H]`, `H*D` elements; contiguous |
| `lower_bound` | Attribute | Bounded sigmoid gate; `None` selects negative softplus | float or None | Scalar |
| `checkpoint_state` | Input | Read-only recurrent state | FP32 | `[P,H,D,D]` |
| `correction_cache` | Output | Update corrections | FP32 | `[C,H,W,D]`, contiguous |
| `kg_cache` | Output | Original keys in the first D elements; the second half is untouched | BF16 | `[C,H,W,2*D]`, contiguous |
| `query_start_loc`, `state_indices` | Input | Token offsets and checkpoint pages | int32 | `[B+1]` contiguous, `[B]` strided |
| `spec_query_len` | Attribute | Verify window | int | Kimi `W=4,8`, GLM MTP5 `W=6` |
| `out` | Output | Optional output buffer; otherwise borrowed until the next Verify in this execution slot | BF16 | `[1,T,H,D]`, contiguous |
| `decay_cache`, `normalized_key_cache` | Output | Per-token decays and normalized keys | BF16 for Kimi, FP32 for GLM | `[C,H,W,D]`, contiguous |

### GLM Commit

The worker binds per-layer base addresses and page strides in `KDARecoverSSMCommitContext`. The context passes the following inputs to the ordinary state kernel.

| Parameter | Role | Type and layout |
| --- | --- | --- |
| Checkpoints | Read source pages and update destination pages | FP32 `[P,H,D,D]`, contiguous within each page |
| Corrections, decays, normalized keys | Read the accepted prefix per layer | FP32 `[C,H,6,D]`, contiguous |
| Source indices | Select checkpoint pages | int32 `[B]`, stride 1 or 6 |
| Commit lengths and final indices | Select accepted tokens and destination pages | int32 `[B]`, contiguous |

Zero-length requests and null pages leave state unchanged. Convolution history compaction stays in the existing commit plan.

## Constraints

- `1 <= B <= C`, `1 <= H <= 128`, `0 < T <= B*W`. Token offsets start at zero, end at `T`, and describe windows of at most `W`; active page indices are valid checkpoint pages. Null pages produce zero output and leave records untouched. With an even head count, both GLM heads assigned to a Cube share the same page. Both sides skip the cross-core signals for an empty pair because there is no projection to synchronize.
- Q/K/V are contiguous or views of packed QKV; head/dimension strides are `(D,1)`, also for `raw_g`. Checkpoint inner dimensions are contiguous; page stride is a multiple of `D`, with signed int32 row addressing.
- `W <= 8` bounds the 16-row projection tiles. Kimi reserves two persistent FP32 workspaces of shape `[2*cube_cores,2,16,D]`. GLM keeps both transfers on chip. Both paths reserve a reusable output buffer before profiling.
- ACL Graph uses warmed executors; capture misses and unsupported layouts use the existing verifier. The worker invokes these internal helpers outside standalone `torch.compile` tracing.
- Verify specializes on layout, record dtype, index/gate/beta strides and gate mode. Batch size, page count and token count are dynamic. GLM Commit specializes on page count, record capacity, head count, vector core count and source index stride. With `enable_jit_warmup`, each layout and production gate mode registers two packed QKV variants (index strides `1` and `W`) shared by all batches from `1` to `C`.

## Origin and Differences

- **Origin**: Existing Kimi RecoverSSM recurrence and the parallel Verify design in [PR #24470](https://github.com/vllm-project/vllm-ascend/pull/24470).
- **Differences**: The worker prepares layout-specific executors before capture. The GLM path retains FP32 decay and key records in both Verify and Commit.

## Test Cases

Independent FP64 recurrence, exact copied-data/write-boundary checks, and the [TileLang accuracy criteria](../../../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md#reference-accuracy-criteria). Ascend 950DT coverage includes Kimi W4/H96 and W8/H3, GLM W6/H64 with ragged windows, empty pages and boundary snapshots, and capture-miss fallback. Hardware validation on 950PR is pending.

```bash
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_kda_recoverssm.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/tilelang/test_kda_recoverssm.py tests/ut/ops/test_kimi_kda_recoverssm.py tests/ut/models/test_glm5next_kda_dispatch.py
```

## Example

[Kimi](../../kimi_kda.py) and [GLM](../../../models/glm5next/kda.py) pass prepared records, checkpoint state and speculative metadata to `kda_recoverssm_verify`. The [commit context](../../triton/kda/recoverssm.py) applies the accepted prefix.
