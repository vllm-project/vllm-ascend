# Muse Glimmer 1.5 30B text-only accuracy on Ascend 950DT

## Recommended decode configuration

Use `FULL_DECODE_ONLY` for repeated text generation. Prefill stays eager.
The following configuration targets TP4 with up to eight concurrent sequences.

```bash
vllm serve meta-models/Muse-Glimmer-1.5-30B \
    --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa \
    --language-model-only --dtype bfloat16 --tensor-parallel-size 4 \
    --max-model-len 12288 --max-num-seqs 8 --max-num-batched-tokens 8192 \
    --gpu-memory-utilization 0.70 --enable-chunked-prefill --no-enable-prefix-caching \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8]}'
```

To compare against eager execution, replace the compilation option with
`--enforce-eager`. Check the worker log for `ACL graph replay is active`.

Offline TPOT measurements used three batches per shape, 128 output tokens
and greedy decoding on `cdf2b29d5`. Median per-request TPOT fell from
51.68–61.98 ms to 10.30–19.10 ms across 2,048 and 8,192 input tokens
at batch sizes 1, 4 and 8. The context and capture sizes below apply to
the separate accuracy runs.

## Accuracy summary

FULL_DECODE_ONLY preserved the AIME score in the matched historical comparison.
It gained one correct answer on GSM8K and lost three on GPQA Diamond and
thirteen on MMLU-Pro. These runs do not establish numerical or accuracy parity.

## Full datasets

The historical eager runs and the new graph runs used vLLM `d85892a6`
and vLLM-Ascend `96e218c8`. The comparison keeps the attention implementation
fixed. Changes in percentage points use unrounded scores. Gains and losses count
individual questions that switched between incorrect and correct.

| Dataset | Eager | FULL_DECODE_ONLY | Change (pp) | Gained / lost | Length stops, eager / graph |
|---|---:|---:|---:|---:|---:|
| GSM8K | 1,279/1,319 (96.97%) | 1,280/1,319 (97.04%) | +0.08 | 5 / 4 | 0 / 0 |
| GPQA Diamond | 160/198 (80.81%) | 157/198 (79.29%) | −1.52 | 5 / 8 | 10 / 12 |
| AIME 2026 | 28/30 (93.33%) | 28/30 (93.33%) | 0.00 | 0 / 0 | 1 / 1 |
| MMLU-Pro | 10,047/12,032 (83.50%) | 10,034/12,032 (83.39%) | −0.11 | 174 / 187 | 105 / 121 |

- Offline vLLM, BF16, TP4, greedy decoding, seed 42, fixed chat template date
  2026-12-19, prefix caching off, chunked prefill with 2,048 batched tokens.
- AIME used high reasoning, 131,072 context and 65,536 maximum output tokens.
  All 29 extracted answers agreed. Mean output was 7,368.93 tokens in eager
  and 7,524.43 in graph mode.
- Other tasks used low reasoning with 2,048 total tokens and a 1,536 output
  cap for GSM8K. One GPQA prompt exceeded the context in both runs. It stayed
  in the denominator. Length stops and missing answers counted as incorrect.
  Scoring used the last `####` answer in the final channel, with exact numeric
  or option matching. GPQA choices used a fixed shuffle.
- The scheduler allowed 32 sequences, or 64 for MMLU-Pro. Graph capture
  sizes were 1, 2, 3, 4, 7, 8, 12, 16, 20, 24, 28 and 32, plus 40, 48, 56
  and 64 for MMLU-Pro. Capturing every size from 1 to 32 on GPQA also yielded
  157/198. Four question outcomes changed in that control.

## Checks with the sliding-window fix

The following runs used the attention implementation at `cdf2b29d5`.
The historical eager files did not retain output token IDs. A fresh paired
run compared matching prompt hashes for 30 items per dataset, with a
131,072-token context and a 256-token generation cap. Early stops were
allowed. Missing suffix tokens counted as mismatches.

| Dataset | Exact output sequences | Matching token positions |
|---|---:|---:|
| GSM8K | 29/30 | 4,906/4,918 |
| GPQA Diamond | 21/30 | 6,508/7,541 |
| AIME 2026 | 15/30 | 6,139/7,680 |
| MMLU-Pro | 17/30 | 4,595/6,253 |
| Total | 82/120 | 22,148/26,392 |

These are capped sequence comparisons. They do not measure full-answer accuracy.

### Full controls on the updated attention path

- GPQA Diamond scored 157/198 in both fresh runs. Graph gained two and lost
  two. Of 197 prompts that fit, 131 had identical generated sequences.
  The two graph runs across revisions matched on all 197 generated sequences.
  The historical three-answer gap cannot be attributed to graph mode alone.
- AIME 2026 with graph replay scored 29/30 (96.67%). One response hit the
  output cap. Mean output was 8,386.53 tokens. Item 9 switched to correct.
  No full AIME eager rerun was made on this revision, so this difference
  cannot be credited to graph replay.

All nine evaluation processes and four audit scripts exited with code 0.
Each graph process logged active ACL graph replay. This confirms replay
occurred, without establishing that every step used a captured graph.
