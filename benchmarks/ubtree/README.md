# Qwen3.8-27B speculative decoding on Ascend 950DT

**Revision scope.** These measurements use the pre-merge [#23324](https://github.com/vllm-project/vllm-ascend/pull/23324)
snapshot [`1d023b47994c`](https://github.com/vllm-project/vllm-ascend/commit/1d023b47994c75fcc5cc7246729532f7f1bf4a04)
with vLLM `4cc0dd4cb95e`. Both DFlash2 configurations used that snapshot unchanged.
UBTree used the adaptation of that snapshot available at test time.
The merged implementation uses standard GDN state storage and rejects ReplaySSM.
See the [current UBTree recipe](../../docs/source/tutorials/models/Qwen3.8-27B.md#ubtree)
to serve this branch. The numbers below describe the earlier snapshot only.

## Output throughput

UBTree led at one client. Linear DFlash2 led at every tested concurrency from 2 through 16.
Throughput is in output tokens/s. Parentheses show the range of the three individual runs.
Both percentage columns use DFlash2 + Tree as the numerator.

| Clients | Linear DFlash2 | DFlash2 + Tree | UBTree | Tree vs. linear | Tree vs. UBTree |
|---:|---:|---:|---:|---:|---:|
| 1 | 207.1 (205.9–208.1) | 219.7 (213.7–229.8) | 226.8 (225.9–227.8) | +6.1% | -3.1% |
| 2 | 302.5 (300.3–305.8) | 274.0 (248.3–299.8) | 285.1 (282.1–289.9) | -9.4% | -3.9% |
| 4 | 431.9 (426.0–443.2) | 340.6 (309.7–369.1) | 360.2 (356.6–363.9) | -21.2% | -5.4% |
| 6 | 549.8 (534.7–558.8) | 339.2 (315.6–362.4) | 368.2 (360.4–373.4) | -38.3% | -7.9% |
| 8 | 646.4 (638.9–655.9) | 424.3 (381.6–450.0) | 428.1 (424.1–430.6) | -34.4% | -0.9% |
| 16 | 1024.8 (997.1–1045.0) | 648.0 (626.6–659.9) | 667.5 (658.0–679.2) | -36.8% | -2.9% |

At 16 clients, linear DFlash2, DFlash2 + Tree and UBTree averaged 4.86, 7.24 and 6.78
tokens per verification step, respectively. They verified 1.45, 4.39 and 4.69 draft
nodes per output token. Mean time per output token was 11.66, 18.34 and 17.28 ms.
See [results.csv](results.csv) for the full comparison and
[rounds.csv](rounds.csv) for all 54 measurement windows. For each method and
concurrency, divide the sum of `tokens` by the sum of `elapsed` (seconds).
The per-request inputs ranged from 78 to 163 tokens after chat templating,
with 3,546 input tokens in each 32-request window. Prefill and decode ran
on the same pair of NPUs.

## Run settings

- Two Ascend 950DT NPUs, TP=2, BF16, CANN 9.3.0.P253, V2 model runner, ReplaySSM,
  and `FULL_DECODE_ONLY` ACL graphs. Target graph replay was confirmed.
  Graph coverage per batch was not measured. The tree paths used FA3 custom masks.
- `Qwen/Qwen3.8-27B` served as `q38` with async scheduling and prefix caching disabled.
  Limits were 4,096 tokens per sequence, 16 sequences and 2,048 tokens per batch.
- All three configurations used `method=dflash`. Both DFlash2 configurations used the same
  `Qwen3.8-27B-DFlash2` weights. The UBTree run used `inclusionAI/Qwen3.8-27B-UBTree`.

| Configuration | num_speculative_tokens | Candidates per position | Tree budget excluding root | Max verification positions including root |
|---|---:|---:|---:|---:|
| Linear DFlash2 | 7 | — | — | 8 |
| DFlash2 + Tree | 15 | 64 | 31 | 32 |
| UBTree | 15 | 64 | 31 | 32 |

The linear path captured up to 128 decode tokens. Both tree paths captured up to 512
and used `--additional-config '{"tree_spec_config":{"budget":31},"weight_nz_mode":1}'`.
Only DFlash2 + Tree used `--kernel-config '{"enable_jit_warmup":false}'` to skip
startup JIT warmup after a synthetic linear warmup mask-size mismatch.
All three retained graph capture and the same real-request warmup.

## Repeat the workload

Use [benchmark.py](benchmark.py) with `aiohttp` and `prometheus-client` against a dedicated
local endpoint. Set `PORT` to its port, `GSM8K` to the original GSM8K test JSONL and
`RUN` to a fresh output directory per configuration. Keep raw client files private.
They contain prompts and generated tokens.

```bash
bench=(python benchmark.py --port "$PORT" --data "$GSM8K" --count 32 --warmup-tokens 32)
"${bench[@]}" --output-dir "$RUN/preheat" --max-tokens 64 --concurrencies 16
"${bench[@]}" --output-dir "$RUN/r1" --max-tokens 128 --concurrencies 1 2 4 6 8 16
"${bench[@]}" --output-dir "$RUN/r2" --max-tokens 128 --concurrencies 16 8 6 4 2 1
"${bench[@]}" --output-dir "$RUN/r3" --max-tokens 128 --concurrencies 6 1 8 2 16 4
```

Each run used the first 32 questions, greedy sampling, seed 42, xhigh thinking and
`ignore_eos=true`. Clients immediately replaced completed requests. Throughput divides
12,288 output tokens by the sum of the three wall times, including prefill and final
drain. Timing excludes preheat and one 32-token warmup per client at each point.
TTFT ends at the first stream event carrying token IDs. TPOT averages the first-to-last
token interval divided by 127 across requests. Acceptance length is 1 plus the number
of accepted draft tokens divided by the number of verification steps.
The final step may extend beyond the 128-token cutoff.

The configurations ran sequentially. DFlash2 + Tree was measured in a later session.
At eight clients it led UBTree in two of three runs but trailed by 0.9% in aggregate.
Three runs offer limited precision. Draft depth, verification width and scoring differ
across configurations, so the comparison cannot isolate selector or tree construction
cost. Fixed-length outputs may truncate reasoning and do not measure answer accuracy.
