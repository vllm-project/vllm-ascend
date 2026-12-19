# A3 W4A8 decode benchmark

Compare two weight layouts for DeepSeek-V4.1-Flash W4A8 on the same build.
`stock` leaves `enable_w4a8_weight_prepack` off. `panel` enables
[256-column weight panels](../../csrc/mc2/dispatch_ffn_combine_w4_a8/README.md)
at model load time. Both runs use the same GMM1 cache policy.

## Inputs

Use eight A3 NPUs on one node, matching vLLM and vLLM Ascend builds, and the
custom fused MC2 kernels from this revision. The benchmark assumes TP8, EP8,
DP1, 40 target MoE layers, 384 routed experts, top-6 routing, DSpark with
seven draft tokens, and CPU offload for Engram.

Set `MODEL` to the checkpoint directory, `OUT` to a fresh results directory,
and `POOL` to a UTF-8 JSONL file of distinct prompts. For example, one line is

```json
{"split":"measurement","wave":1,"index_in_wave":0,"prompt":"Hello","prompt_sha256":"185f8db32271fe25f561a6fc938b2e264306ec304eda518007d1764826381969"}
```

Index prompts from zero through the largest requested batch size minus one.
Hash the exact UTF-8 bytes of each prompt with SHA-256. Each batch of size
`C` uses the first `C` prompts as plain text. Leave room for the requested
output within the 8,192-token context.

## Run

Run from the repository root. Each layout starts a separate process on the
same devices. Omit `--execute` to check the inputs and print a plan.

```bash
set -e
export HCCL_BUFFSIZE=1024 HCCL_OP_EXPANSION_MODE=AIV OMP_NUM_THREADS=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_DISABLE_COMPILE_CACHE=1
for layout in stock panel; do
    python3 benchmarks/w4a8_decode/run.py \
        --model "$MODEL" --pool "$POOL" --out "$OUT/$layout" \
        --layout "$layout" --sizes 512 64 128 256 384 \
        --output-tokens 2048 --repeat 3 --execute
done
python3 benchmarks/w4a8_decode/compare.py "$OUT" > "$OUT/comparison.json"
```

By default the runner measures 128, 256, 384 and 512 requests with 1,536
output tokens per request. Both layouts must use the same sizes in the
same order. The runner captures full decode graphs for all five supported
sizes, disables JIT warmup and runs an untimed 32-token batch at each
selected size before timing. It uses greedy decoding and ignores EOS.

## Interpret the results

- Each timed run skips 100 consecutive stable cycles and measures 30 cycles
  with the same requests. Each cycle includes a full target graph of size
  `8C` and a full draft graph of size `7C`. If requests finish too early,
  increase `--output-tokens` for both layouts in a new results directory.
- `cycle_median_ms` takes the mean cycle time per rank, the median across
  ranks, then the median across runs. `wave_tokens_per_sec` includes prefill
  and the time until the last request finishes. These are offline metrics.
- A separate profiling run per size saves per-rank traces and expert counts
  under `profile/c<size>/`. Use the target graphs to isolate the fused
  operator from draft calls. AIC pipeline activity times can overlap.
- The comparison checks both manifests, the short probe and all output
  token IDs. It prints the report and exits with an error if outputs differ.
  Check variation within each layout, expert counts and draft acceptance
  before attributing timing differences to weight prepacking.
