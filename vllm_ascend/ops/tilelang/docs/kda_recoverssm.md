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
| `raw_beta` | Input | Pre-sigmoid update weight | BF16 | `[1,T,H]`, unit head stride. TileLang reads non-overlapping rows directly using the token stride. The addressed span must fit in signed int32. |
| `A_log`, `dt_bias` | Input | Gate scale and bias | FP32 | `[H]`, `H*D` elements; contiguous |
| `lower_bound` | Attribute | Bounded sigmoid gate; `None` selects negative softplus | float or None | Scalar |
| `checkpoint_state` | Input | Read-only recurrent state | FP32 | `[P,H,D,D]` |
| `correction_cache` | Output | Update corrections | FP32 | `[C,H,W,D]`, contiguous |
| `kg_cache` | Output | Original keys in the first D elements; the second half is untouched | BF16 | `[C,H,W,2*D]`, contiguous |
| `query_start_loc`, `state_indices` | Input | Token offsets and checkpoint pages | int32 | `[B+1]` contiguous, `[B]` strided |
| `spec_query_len` | Attribute | Verify window including the target token | int | `2 <= W <= 8` |
| `out` | Output | Optional output buffer; otherwise borrowed until the next Verify in this execution slot | BF16 | `[1,T,H,D]`, contiguous |
| `decay_cache`, `normalized_key_cache` | Output | Per-token decay and normalized keys. Both buffers must use the same dtype. | BF16 or FP32 | `[C,H,W,D]`, contiguous |

## Constraints

- `1 <= B <= C`, `1 <= H <= 128`, `0 < T <= B*W`. Token offsets start at zero, end at `T`, and describe windows of at most `W`; active page indices are valid checkpoint pages. Null pages produce zero output and leave records untouched.
- Q/K/V are contiguous or views of packed QKV; head/dimension strides are `(D,1)`, also for `raw_g`. Checkpoint inner dimensions are contiguous; page stride is a multiple of `D`, with signed int32 row addressing.
- A window holds one target token and one to seven draft tokens. Each token uses one Q row and one K row in the 16-row projection tile. Other window sizes use the existing verifier.
- Two persistent FP32 workspaces of shape `[2*cube_cores,2,16,D]` and the output buffer are reserved before profiling and reused across layers through the worker workspace manager.
- ACL Graph uses warmed executors; capture misses and unsupported layouts use the existing verifier. Standalone `torch.compile`/FakeTensor registration: N/A (internal Kimi helper).
- Verify computes decay and normalized keys in FP32. It writes FP32 records directly and rounds only for BF16 buffers. Partial windows write only valid tokens.
- JIT keys cover packed layout, index/gate strides, gate mode and record dtype. Batch size, checkpoint capacity, token count and beta token stride are dynamic. With `enable_jit_warmup`, each layer registers two packed QKV variants (index strides `1` and `W`) for its allocated record dtype. Layers with matching layouts and keys share executors across batches from `1` to `C`.

## Origin and Differences

- **Origin**: Existing Kimi RecoverSSM recurrence and the parallel Verify design in [PR #24470](https://github.com/vllm-project/vllm-ascend/pull/24470).
- **Differences**: TileLang Cube/Vector execution with shared persistent scratch and startup compilation; the public Verify ABI is unchanged.

## Test Cases

The tests compare BF16 and FP32 records against an independent FP64 recurrence, check copied data and write boundaries, and apply the [operator accuracy criteria](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria). They cover multilayer graph replay for representative window sizes 2, 4 and 8, a near-unit decay that rounds to one in BF16, and capture-miss fallback.

```bash
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_kda_recoverssm.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/tilelang/test_kda_recoverssm.py
```

## Example

The [production Verify call](../../kimi_kda.py) passes prepared records, checkpoint state and speculative metadata to `kda_recoverssm_verify`.
