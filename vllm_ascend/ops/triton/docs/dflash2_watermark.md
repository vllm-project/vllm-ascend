# DFlash2 Philox candidate walk

## Description

Each program walks one draft request. At step t it reads the score row selected
by the previous candidate index (initially zero). For watermarked rows it
maximizes score / temperature + Gumbel(Philox(context, key A, token ID)).
Ties favor the lowest token ID. The upstream skip mask handles disabled,
greedy, incomplete and repeated contexts. Skipped rows use the ordinary
Ascend DFlash2 draw or greedy selection. Each pick advances the context.

## Parameters

| Parameter | Direction | Meaning | Type | Layout |
| --- | --- | --- | --- | --- |
| scores, candidate_ids | Input | Conditional scores and vocabulary IDs | FP32, integer | contiguous [R,S,K,K], [R,S,K] |
| contexts | In/out | Rolling history, negative IDs mark incomplete history | integer | [R,C], unit inner stride |
| key | Input | Draft watermark key split into two words | integer | scalar |
| expanded_idx_mapping, positions | Input | Request slots and zero-based sampling positions | integer | flat R times S |
| temperatures, seeds | Input | Request sampling parameters | FP32, int64 | per slot |
| enabled | Input | Per-row watermark flag | bool | [R] |
| draft_tokens, realized_scores | Output | Selected IDs and unscaled score rows | integer, FP32 | contiguous [R*S], [R,S,K] |
| prior_contexts | Input | Prior draft histories | integer | [R,S,C] |
| all_token_ids, prompt_lens, total_lens | Input | Token history and lengths | integer | [slots,history], [slots], [slots] |
| deduplicate, max_history, include_prompt | Attribute | Repeated-context policy | bool, optional int, bool | scalars |
| use_fp64 | Attribute | Disabled on NPU | bool | false |

## Constraints

R is batch capacity, S is draft length, K is candidate count and C is context
width. Use positive S, K and C. Request slots must be valid or -1 for padding.
Padding rows leave outputs and contexts untouched. Deduplication requires token
history and total lengths. The upstream wrapper allocates the scratch skip mask.
A3, A5, graph replay and end-to-end rejection sampling remain unverified.

## Origin and Differences

Adapted from [vLLM #68688](https://github.com/vllm-project/vllm/pull/68688).
Use FP32 division and the Ascend int32 random path on skipped rows.
The upstream wrapper already offsets positions. Reuse its Philox helpers
and context mask. Registration requires the upstream candidate walk.

## Test Cases

Run the mixed-row check on a single NPU with a vLLM revision containing #68688.
The test checks exact tokens, conditional scores, history and padding.
Random distribution and repeated-context checks remain pending.

## Example

~~~bash
pytest tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_dflash_candidate_sampler.py -k watermarked_walk
~~~
