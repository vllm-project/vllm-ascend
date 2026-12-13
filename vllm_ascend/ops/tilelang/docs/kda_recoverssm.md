# KDA RecoverSSM Verify

## Description

- **Function**: Verify Kimi speculative tokens, returning attention output and writing Commit records without modifying checkpoints.
- **Formula**: With normalized keys `k`, normalized queries `q / sqrt(D)`, sigmoid beta `b` and transformed gate `g`: `S' = S_prev * exp(g)`, `c = b * (v - S' @ k)`, `S = S' + c @ k.T`, `o = S @ q` (gate broadcasts over state columns).
- **Algorithm flow**: `T.Kernel` distributes request/head pairs across AICs. Cube projects checkpoints; paired Vector cores normalize inputs and solve window corrections using `T.SimtVF` and inline Ascend C helpers. Projections stage through global workspace, not `T.dual_copy`.
- **Supported products**: 950PR&950DT Products; other paths retain the existing verifier.

## Parameters

`T`: tokens, `B`: requests, `C`: record capacity, `P`: checkpoint pages, `H`: heads, `D=128`, `W`: window. All tensors reside on the same worker NPU; layouts below describe the optimized path.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q`, `k`, `v`, `raw_g` | Input | Queries, keys, values, raw gate | BF16 | `[1,T,H,D]` |
| `raw_beta` | Input | Pre-sigmoid update weight | BF16 | `[1,T,H]`, contiguous |
| `A_log`, `dt_bias` | Input | Gate scale and bias | FP32 | `[H]`, `H*D` elements; contiguous |
| `lower_bound` | Attribute | Bounded sigmoid gate; `None` selects negative softplus | float or None | Scalar |
| `checkpoint_state` | Input | Read-only recurrent state | FP32 | `[P,H,D,D]` |
| `correction_cache` | Output | Update corrections | FP32 | `[C,H,W,D]`, contiguous |
| `kg_cache` | Output | Original keys and optional raw gate | BF16 | `[C,H,W,2*D]`, contiguous |
| `query_start_loc`, `state_indices` | Input | Token offsets and checkpoint pages | int32 | `[B+1]` contiguous, `[B]` strided |
| `spec_query_len` | Attribute | Verify window | int | `W=4` or `8` |
| `out` | Output | Optional output buffer; otherwise borrowed until the next Verify in this execution slot | BF16 | `[1,T,H,D]`, contiguous |
| `decay_cache`, `normalized_key_cache` | Output | Required for the optimized path; optional in the public ABI | BF16 | `[C,H,W,D]`, contiguous |
| `store_raw_gate` | Attribute | Write raw gate into the second half of `kg_cache`; otherwise leave it unchanged | bool | Default `True` |

## Constraints

- `1 <= B <= C`, `1 <= H <= 128`, `0 < T <= B*W`. Token offsets start at zero, end at `T`, and describe windows of at most `W`; active page indices are valid checkpoint pages. Null pages produce zero output and leave records untouched.
- Q/K/V are contiguous or views of packed QKV; head/dimension strides are `(D,1)`, also for `raw_g`. Checkpoint inner dimensions are contiguous; page stride is a multiple of `D`, with signed int32 row addressing.
- `W <= 8` bounds the 16-row projection tiles. Two persistent FP32 workspaces of shape `[2*cube_cores,2,16,D]` and the output buffer are reserved before profiling and reused across layers through the worker workspace manager.
- ACL Graph uses warmed executors; capture misses and unsupported layouts use the existing verifier. Standalone `torch.compile`/FakeTensor registration: N/A (internal Kimi helper).
- JIT keys cover batch, packed layout, index/gate strides and gate/record modes; checkpoint capacity and token count remain dynamic. Warmup registers batches `1..C`, index strides `1`/`W`, packed QKV and the production gate/record mode under the existing `enable_jit_warmup` setting.

## Origin and Differences

- **Origin**: Existing Kimi RecoverSSM recurrence and the parallel Verify design in [PR #24470](https://github.com/vllm-project/vllm-ascend/pull/24470).
- **Differences**: TileLang Cube/Vector execution with shared persistent scratch and startup compilation; the public Verify ABI is unchanged.

## Test Cases

Independent FP64 recurrence, exact copied-data/write-boundary checks, and the [TileLang accuracy criteria](../../../../docs/source/developer_guide/contribution/contributing_tilelang_operators.md#reference-accuracy-criteria). Validated on 950DT: W4/H96 and W8/H3 multilayer replay plus capture-miss fallback; 950PR hardware validation is pending.

```bash
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_kda_recoverssm.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/tilelang/test_kda_recoverssm.py
```

## Example

The [production Verify call](../../kimi_kda.py) passes prepared records, checkpoint state and speculative metadata to `kda_recoverssm_verify`.
