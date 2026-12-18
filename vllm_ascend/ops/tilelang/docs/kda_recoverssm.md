# KDA RecoverSSM Verify and Commit

## Description

- **Function**: Verify speculative tokens for Kimi and GLM-5.3 Flash. Verify produces attention outputs and compact update records. Commit applies the accepted prefix to the checkpoint after rejection sampling.
- **Formula**: With normalized keys `k`, normalized queries `q / sqrt(D)`, sigmoid beta `b` and transformed gate `g`: `S' = S_prev * exp(g)`, `c = b * (v - S' @ k)`, `S = S' + c @ k.T`, `o = S @ q` (gate broadcasts over state columns).
- **Algorithm flow** — Cube projects each checkpoint onto the window's query and key vectors. Two Vector cores per Cube normalize inputs, build local dot products and solve the causal recurrence. Kimi stages projections through global workspace. GLM converts the probes to NZ in UB, copies them to L1, and uses `T.copy` with `sub_blockid=0` or `1` to send each head's FP32 result from L0C directly to the corresponding Vector core's UB. GLM reads each 128 by 128 checkpoint tile once per head with `NOTALLOC_KEEP` to limit cache pressure during the streaming read. The Cube issues a completion event for each checkpoint tile before prefetching the next one. Alternating buffer slots and cross-core flags protect the paired transfers.
- **Supported products** — Ascend 950PR and 950DT. Other devices retain the existing verifier.

Each Cube handles pairs of (request, head) tasks. Its two Vector cores each own one head and write disjoint output and record slices. GLM uses SIMD to broadcast partial dot products and evaluate corrections in FP32. Pure speculative batches write directly into the attention output. Mixed batches retain the model's scatter step.

Vector cores take turns processing one (layer, request, head) task per core in each wave. For a prefix of length `a`, Commit multiplies the old state by the product of all accepted decays. Each correction contributes an outer product with its normalized key, scaled by the decays **after** that token. A reverse scan forms these weights once per head. The Vector kernel updates four rows at a time for a partial prefix. When all six tokens are accepted, it unrolls the entire prefix and updates one row at a time to reduce register pressure. Three state buffers and two sets of records let reads, computation and writeback overlap. Together these buffers use 210 KiB of UB. The commit plan sets ordinary update lengths to zero for requests that cross a block boundary. Triton writes their boundary snapshots and final states.

## Parameters

`T`: tokens, `B`: requests, `C`: record capacity, `P`: checkpoint pages, `H`: heads, `D=128`, `W`: window. All tensors reside on the same worker NPU; layouts below describe the optimized path.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `q`, `k`, `v`, `raw_g` | Input | Queries, keys, values, raw gate | BF16 | `[1,T,H,D]` |
| `raw_beta` | Input | Pre-sigmoid update weight | BF16 | `[1,T,H]`, head stride 1, token stride H for Kimi or at least H for GLM |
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
| Source indices | Select checkpoint pages | int32 `[B]`, positive stride |
| Commit lengths and final indices | Select accepted tokens and destination pages | int32 `[B]`, contiguous |

Zero-length requests and null pages leave state unchanged. Convolution history compaction stays in the existing commit plan.

## Constraints

- `1 <= B <= C`, `1 <= H <= 128`, `0 < T <= B*W`. Token offsets start at zero, end at `T`, and describe windows of at most `W`; active page indices are valid checkpoint pages. Null pages produce zero output and leave records untouched. With an even head count, both GLM heads assigned to a Cube share the same page. Both sides skip the cross-core signals for an empty pair because there is no projection to synchronize.
- Q/K/V use the same token stride of at least `H*D`. They share head and dimension strides `(D,1)` with `raw_g`. Gate rows may have padding and must have a token stride of at least `H*D`. Source page indices require a positive stride. Checkpoint inner dimensions are contiguous; page stride is a multiple of `D`, with signed int32 row addressing.
- `W <= 8` bounds the 16-row projection tiles. Kimi reserves two persistent FP32 workspaces of shape `[2*cube_cores,2,16,D]`. GLM keeps both transfers on chip and alternates two 16 by 128 FP32 projection buffers per Vector core. Both paths reserve a reusable BF16 output buffer of `C*W*H*D` elements per workspace slot before profiling.
- The GLM `glm5next_kda_forward_with_output` CustomOp writes the supplied output. The returning variant produces a fresh tensor. The model owns the persistent records and checkpoints. The internal Verify and Commit calls introduce no new graph-visible arguments.

### Dispatch and warmup

The V2 worker prepares layers with RecoverSSM records before memory profiling. Preparation requires `HardwareCapability.SUPPORT_TILELANG` and the Ascend TileLang package. After KV allocation the worker binds each checkpoint layout and shares the compiled code across compatible layers. Rebinding clears the old Commit kernel even if the replacement layout is unsupported.

Verify fixes the head count, window, checkpoint row stride, Cube count and record dtype at binding. Its compile key selects the gate mode. Batch size, page count, token count, QKV and gate token strides, GLM beta token stride and source index stride are runtime values. Commit fixes the page count, record capacity, head count and Vector core count. The layer count, batch size and source index stride stay dynamic. Both kernels use the Ascend target, TVM FFI and explicit scheduling.

With `enable_jit_warmup`, each bound layout registers one Verify key for the configured gate mode. Contiguous Q/K/V and views of packed QKV share this key. GLM also registers one Commit key per layout. With warmup disabled an eager call can compile a missing kernel. During ACL Graph capture the operator declines a cache miss before launch. Replay reads updated offsets, indices and lengths at the captured addresses.

The Verify wrapper checks actual views before borrowing output storage or writing records. If the layout is unsupported or the executable is unavailable during capture, it passes the original arguments to Triton once. The [shared commit context](../../kda_recoverssm.py) prepares the plan and compacts convolution history once. Triton updates ordinary rows when TileLang declines and handles all boundary rows in align mode. A launch error propagates without retrying either write.

## Origin and Differences

- **Origin**: Existing Kimi RecoverSSM recurrence and the parallel Verify design in [PR #24470](https://github.com/vllm-project/vllm-ascend/pull/24470).
- **Differences**: The worker prepares layout-specific executors before capture. The GLM path retains FP32 decay and key records in both Verify and Commit.

### Inherited Ascend C helpers

Verify reuses the Kimi helpers for key packing, normalization, gate decay and the triangular Gram products. Only Kimi uses the inline correction solver. GLM uses `T.SimdVF` for the solve and Commit. The existing helpers keep the backward decay products and FP32 reductions in registers. On 950DT, an earlier W6/H64 trace at B8 recorded minimum Vector function durations of 45 cycles for packing, 299 for preprocessing and 234 for Gram products. These observations describe the existing implementation. They do not measure a speedup over a DSL rewrite.

Migrate each helper to TileLang once the DSL version preserves reduction order, rounding and record boundaries and matches the mixed-length graph timings. Compare both record dtypes against the FP64 recurrence and check the generated code for register spills. Track any reproducible lowering gap upstream before adding more inline code.

## Test Cases

Independent FP64 recurrence, exact copied-data/write-boundary checks, and the [TileLang accuracy criteria](../../../../docs/source/developer_guide/contribution/operator_quality_bar.md#reference-accuracy-criteria). Ascend 950DT coverage includes Kimi W4/H96 and W8/H3, GLM W6/H64 with ragged windows, empty pages and boundary snapshots, and capture-miss fallback. Hardware validation on 950PR is pending.

```bash
pytest -q tests/e2e/nightly/single_node/ops/tilelang/test_kda_recoverssm.py
TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest -q tests/ut/ops/tilelang/test_kda_recoverssm.py tests/ut/ops/test_kimi_kda_recoverssm.py tests/ut/models/test_glm5next_kda_dispatch.py
```

## Example

[GLM](../../../models/glm5next/kda.py) with 64 local heads and MTP5 passes a BF16 beta view with token stride 24896 in pure speculative decode. In a batch with prefill tokens, `index_select` gathers the speculative rows and the stride becomes 64. Both QKV layouts, both beta views, padded gate rows and source index strides 1, 3 and 6 reuse the same warmed Verify executable. Verify leaves the checkpoint unchanged. After sampling the [commit context](../../kda_recoverssm.py) writes only the accepted prefix, which the next Verify reads.

The [dispatch tests](../../../../tests/ut/ops/tilelang/test_kda_recoverssm.py) check that these views reuse the warmed executables. A broadcast beta or gate with token stride zero takes the fallback once. [Kimi](../../kimi_kda.py) retains its dense beta layout and BF16 records.
