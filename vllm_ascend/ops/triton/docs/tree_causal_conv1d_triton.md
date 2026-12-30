# tree_causal_conv1d_triton

## Description

- **Function**: [`tree_causal_conv1d_triton`](../spec_decode/tree/tree_conv.py) applies depthwise convolution to each node's ancestor window and updates the request's convolution cache in place.
- **Formula**: For token `t` and channel `c`, compute `y[t,c] = bias[c] + sum_j(window[t,j,c] * weight[c,j])` in FP32. Optional SiLU returns `y * sigmoid(y)`.
- **Algorithm flow**: Load every prefix source before any store. Write the anchored history, gather the specified history or activation at each tap, and save each live node's original activation after the history columns.
- **Supported modes**: Atlas A2, Atlas A3, and 950PR&950DT Products; eager and ACL graph verification with channel-first or column-first state pages.

## Parameters

`T` tokens span `R` rows with `F` channels and width `W`. A page has `C` columns including history and reserved node slots.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `x` | Input | Packed token activations | BF16, FP16 or FP32 | `[T,F]` |
| `weight` | Input | Per-channel tap coefficients | Floating point | `[F,W]` |
| `conv_state` | Input/Output | History and node columns on each of `P` pages | Same as `x` | `[P,F,C]` or `[P,C,F]` |
| `cache_indices` | Input | Request page table shared with recurrence, using column zero | INT32 or INT64 | `[R,slots]` with unit column stride |
| `query_start_loc` | Input | Exclusive packed token offsets | INT32 or INT64 | `[R+1]` |
| `window_rows` | Input | Anchored history column (negative) or packed activation row (non-negative) for each tap | INT32 | `[T,W]` or more rows |
| `prefix_src` | Input | Cache columns for the anchored history | INT32 | `[R,W-1]` or more rows |
| `bias` | Input | Optional channel offsets | Floating point or `None` | `[F]` |
| `activation` | Attribute | Apply SiLU after accumulation | bool | Scalar |
| `out` | Output | Convolved activations | Same as `x` | `[T,F]` |

## Constraints

- Use `2 <= W <= 5`, positive token and channel counts, and contiguous index tables on one NPU. Each live request needs its own writable page and at least `W-1+query_len` cache columns.
- Negative window entries select the anchored history columns (a source of `-(W-1)+c` names column `c`); non-negative entries select packed activations by row. The production index builder is the topology kernel behind `AscendTreeState` in `worker/v2/spec_decode/tree_utils/tree.py`.
- A root-only decode advances the committed history immediately. The next step reads the root from the final history column even when the sampler had no draft path to save.
- Keep captured page storage stable. A graph row with equal start and end offsets writes nothing. Unsupported layouts raise `ValueError`.

## Origin and Differences

- **Origin**: Adapts the GDN causal convolution update to branching draft paths, called from the tree branch of `vllm_ascend/attention/gdn.py`.
- **Differences**: The caller supplies each window explicitly, so an intervening sibling never enters the current node's history.

## Test Cases

Compare exact outputs with CPU sliding windows and explicit ancestor paths. Check writes to both cache layouts for widths 2 through 5 and budgets 1, 3, 16, 32 and 128. Resume from a selected history and verify two consecutive root-only steps.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_tree_causal_conv1d_triton.py
```

## Example

For a root with children 1 and 2, let node 3 descend from 1. With width 3 its taps read activations `[x0,x1,x3]`. Values `[2,3,5]` and weights `[1,-1,2]` give 9 before bias and activation.
