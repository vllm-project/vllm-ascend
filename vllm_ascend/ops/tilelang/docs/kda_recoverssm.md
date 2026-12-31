# KDA RecoverSSM Verify and Commit

## Description

- **Function**: Verify speculative tokens for Kimi and GLM-5.3-Flash. Verify returns attention output and records updates without modifying the recurrent checkpoint. GLM can also commit the accepted prefix with TileLang.
- **Formula**: With normalized keys `k`, normalized queries `q / sqrt(D)`, sigmoid beta `b` and transformed gate `g`: `S' = S_prev * exp(g)`, `c = b * (v - S' @ k)`, `S = S' + c @ k.T`, `o = S @ q` (gate broadcasts over state columns).
- **Algorithm flow**: For Kimi, `T.Kernel` distributes request/head pairs across AICs. Cube projects checkpoints; paired Vector cores normalize inputs and solve window corrections using `T.SimtVF` and inline Ascend C helpers. Projections stage through global workspace, not `T.dual_copy`.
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

### GLM Verify and Commit

The [GLM layer](../../../models/glm5next/kda.py) passes cache views and weights to the [KDA adapter](../../kda_recoverssm.py). The adapter prepares one Verify instance per layer and selects the implementation for each call. GLM uses the bounded sigmoid gate, FP32 decay and FP32 normalized keys. Standalone Verify consumes the post-convolution views above. For a pure speculative batch, [fused Verify](../kda/verify_kernel.py) also runs four-tap convolution, SiLU and gated RMSNorm. Cube sends projections directly from L0C to UB. Vector solves the corrections, rounds attention to BF16 and applies the sigmoid gate and norm.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| Packed QKV, convolution weights | Input | Pre-convolution values and four contiguous taps | BF16 | `[T,3HD]`, `[4,3HD]` |
| Convolution history | Input/Output | Per-page history and speculative rows | BF16 | `[P,W+2,3HD]` |
| Output gate, norm weight, epsilon | Input | Bias-free sigmoid-gated RMSNorm | BF16 tensors, float epsilon | `[T,H,D]`, `[D]`, scalar |
| Accepted lengths | Input | Count including the target token | INT32 or INT64 | `[B]` |
| Checkpoint | Input/Output | Commit advances each layer's state in place | FP32 | `[P,H,D,D]` |

For a live window of length `L`, Verify stores the last `L+2` unactivated rows. After sampling, [Commit](../kda/commit.py) compacts three rows from offset `A-1` and applies the first `A` records. A retained request must accept at least its target token (`1 <= A <= L`). Zero skips Commit and cannot restore overwritten history. Use zero only for empty rows, null pages or discarded state.

The [GLM metadata builder](../../../models/glm5next/recoverssm_metadata.py) prepares Commit once per layer group. The adapter registers eligible kernels independently of Verify. After KV allocation it binds the existing KDA context to the group's checkpoint and record tensors. When those tensors change, the builder replaces the binding. The sampler uses the same Commit callback in both cases.

TileLang uses the existing [acceptance plan](../gdn_recoverssm/commit.py) and [history compaction](../gdn_recoverssm/compact.py). Commit accepts INT32 and INT64 lengths, page IDs, offsets, request indices, block tables and computed lengths in any combination. The plan checks request and page IDs in INT64 before storing the validated destinations in INT32. It selects the page containing the last accepted token. One KDA state kernel reads each initial checkpoint once. When a prefix crosses into a different page, it recovers both the boundary and final states from that checkpoint. An exact page end needs only the final write. Unsupported layouts or a graph capture miss select the existing Commit path before any cache writes.

## Constraints

- `1 <= B <= C`, `0 < T <= B*W`. Token offsets start at zero and describe windows of at most `W`. For GLM, the last offset can be less than `T` during padded replay. The output tail stays untouched. Active page indices must be valid checkpoint pages. Null pages produce zero output and leave records untouched.
- Q/K/V are contiguous or views of packed QKV; head/dimension strides are `(D,1)`, also for `raw_g`. Checkpoint pages have contiguous inner dimensions and do not overlap. Kimi Verify requires the page stride to be divisible by `D` for signed INT32 row addressing. GLM Verify and Commit use the actual page stride in elements and INT64 offsets.
- A window holds one target token and one to seven draft tokens. Each token uses one Q row and one K row in the 16-row projection tile. Other window sizes use the existing verifier.

### Kimi Verify

- Kimi supports `1 <= H <= 128`.
- Two persistent FP32 workspaces of shape `[2*cube_cores,2,16,D]` and the output buffer are reserved before profiling and reused across layers through the worker workspace manager.
- ACL Graph uses warmed executors; capture misses and unsupported layouts use the existing verifier. Standalone `torch.compile`/FakeTensor registration: N/A (internal Kimi helper).
- Verify computes decay and normalized keys in FP32. It writes FP32 records directly and rounds only for BF16 buffers. Partial windows write only valid tokens.
- JIT keys cover packed layout, index/gate strides, gate mode and record dtype. Batch size, checkpoint capacity, token count and beta token stride are dynamic. With `enable_jit_warmup`, each layer registers two packed QKV variants (index strides `1` and `W`) for its allocated record dtype. Layers with matching layouts and keys share executors across batches from `1` to `C`.

### GLM execution

- History rows must have contiguous channels. The history page stride must cover at least `(W+2)*3HD` BF16 elements. Fused Verify uses INT64 page strides and offsets for both history and checkpoint tensors. Transposed channels, mixed batches and regular TP piecewise graph breaks use separate convolution and normalization.
- KV binding checks static layouts and registers standalone Verify plus fused Verify when history and weights permit. Refits refresh the weight views. The two FP32 scale vectors and three beta tiles require `round_up(H,16) * (8 + 10*W)` bytes within a 12 KiB staging budget.
- The KDA state kernel specializes on head count, Vector core count, record capacity, window and page ID dtype. Page count and per-layer strides stay dynamic. Boundary recovery borrows a spare DMA slot, keeping UB use at `192 + 3W` KiB.
- With `enable_jit_warmup`, Commit registers both uniform INT32 and uniform INT64 metadata. Eager execution compiles missing specializations on demand, including mixed dtypes and calls with warmup disabled. ACL Graph capture only uses cached kernels. A fused Verify miss still allows standalone Verify. Debug logs report fallback reasons once. Batch size and accepted lengths stay dynamic during graph replay. Decode rows classified as non-speculative retain the recurrent path.

## Origin and Differences

- **Origin**: Kimi RecoverSSM, the parallel Verify design in [PR #24470](https://github.com/vllm-project/vllm-ascend/pull/24470) and the [native KDA recurrence](../../triton/kda/recoverssm.py).
- **Differences**: Kimi uses shared projection scratch. GLM fuses convolution and gated RMSNorm when eligible, then recovers accepted prefixes and optional page snapshots across layers after sampling.

## Test Cases

The Kimi tests compare BF16 and FP32 records against an independent FP64 recurrence, check copied data and write boundaries, and apply the [operator accuracy criteria](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria). They cover multilayer graph replay for representative window sizes 2, 4 and 8, a near-unit decay that rounds to one in BF16, and capture-miss fallback.

The GLM CPU cases cover padded pages, large offsets, mixed metadata dtypes, capture misses before writes and eager execution after rebinding. The Ascend 950 test replays an MTP5 batch with varying lengths, compares fused output, boundary snapshots and final states with a CPU recurrence, checks untouched pages and reads the committed page on the next eager step.

```bash
pytest -q tests/e2e/pull_request/ops/tilelang/test_kda_recoverssm.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/tilelang/test_kda_recoverssm.py
```

## Example

The [Kimi Verify call](../../kimi_kda.py) passes prepared records, checkpoint state and speculative metadata to `kda_recoverssm_verify`.

For GLM with two draft tokens, `W=3`. If sampling accepts the target and one draft, Commit applies two records and keeps history rows 1 through 3 for the next step.
