# Grammar-as-a-Drafter (GaaD)

In structured outputs (JSON schema, regex, tool calls) many tokens are forced by
the grammar: keys, quotes, colons, brackets, and fixed indentation.
Grammar-as-a-Drafter (arXiv 2611.28349) puts those tokens into a request's
speculative draft row, after the model drafter's tokens, so one verify forward
commits a whole forced run. It requires no extra device memory and no custom
operator.

## Usage

GaaD is enabled when `additional_config` contains a `gaad` entry. It requires a
supported target-dependent autoregressive speculative decoding configuration
(`mtp`, `deepseek_mtp`, `eagle`, or `eagle3`); `num_speculative_tokens` is the
width of a structured request's draft row.

Online serving:

```bash
vllm serve Qwen/Qwen3.5-2B \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 8}' \
  --additional-config '{"gaad": {"draft_tokens": 3}}' \
  --structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}' \
  --no-enable-prefix-caching
```

Offline inference:

```python
from vllm import LLM

llm = LLM(
    model="Qwen/Qwen3.5-2B",
    speculative_config={"method": "mtp", "num_speculative_tokens": 8},
    additional_config={"gaad": {"draft_tokens": 3}},
    structured_outputs_config={"backend": "xgrammar", "disable_any_whitespace": True},
)
```

| `gaad` option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `draft_tokens` | `int` | `num_speculative_tokens` | How many slots of the row the model drafter fills. `draft_tokens=1` skips multi-step draft decode completely, and eager draft decode runs `draft_tokens - 1` steps; under merged `FULL` draft-decode graphs, all `num_speculative_tokens - 1` decode steps currently replay before trailing slots are masked. |
| `mode` | `"fast"` or `"lossless"` | `"fast"` | `"fast"` accepts grammar-forced drafts without verifying them. `"lossless"` verifies them like model drafts, so outputs match decoding without speculation. |

Omitting `gaad` disables the feature with no change to default behavior.

### Which requests GaaD plans

A request is planned by GaaD only when all of the following hold; other
requests in the same batch keep vLLM's default speculative draft handling:

- It uses structured output with the `xgrammar` backend and its grammar has
  finished compiling.
- It is not a prefill chunk and is not currently inside a reasoning block.
- It requests no logprobs and applies no sampling penalties (presence,
  frequency, or repetition penalty).

### Choosing a mode

`"fast"` is the default because the grammar's forced string is the only valid
continuation, so only its *tokenization* can differ from what the target model
would have sampled.

On a regex with fixed indentation, a model often emits single-space tokens while
the grammar's canonical tokenization uses multi-space tokens. `"lossless"`
verifies each forced token against the target model and therefore rejects
tokenization mismatches, whereas `"fast"` commits the canonical forced tokens
directly and emits 20-25% fewer tokens for the same structured text.

Effect on output content, measured on ground-truth structured extraction
(`--workload extract`, 50 prompts, greedy decoding):

| Configuration | Field accuracy (no speculation -> fast) | Text identical to no speculation |
| --- | --- | --- |
| Qwen3.5-2B, indented | 99.6% -> 99.6% | 50/50 |
| Qwen3.5-2B, compact | 99.4% -> 99.4% | 42/50 (same fields correct) |
| Qwen3.5-35B-A3B, indented | 100% -> 100% | 50/50 |
| Qwen3.5-35B-A3B, compact | 100% -> 100% | 50/50 |

For open-ended generation where the model invents field values, fast-mode text
can differ from non-speculative text because canonical forced tokenization
shifts subsequent token boundaries. Use `"mode": "lossless"` when token-for-token
reproducibility with non-speculative decoding is required.

## Requirements and Limitations

- **Model Runner V2 and synchronous scheduling**: GaaD plans draft rows from the
  grammar state committed by the previous step, so enabling `gaad` turns async
  scheduling off with a warning.
- **Supported speculative methods**: Target-dependent AR speculators (`mtp`,
  `deepseek_mtp`, `eagle`, `eagle3`). Other methods (`dflash`, `dspark`,
  `ngram`, `suffix`, `draft_model`, etc.) and custom speculative methods fail
  fast during configuration validation.
- **Structured-output backend**: `xgrammar`.
- **Dynamic speculative decoding**: `num_speculative_tokens_per_batch_size` is
  rejected during configuration validation; use `gaad.draft_tokens` to cap
  model-drafter proposals while keeping a uniform verify row width.
- **Draft decode ACLGraph step specialization**: Setting `draft_tokens=1`
  skips multi-step draft decode completely in all modes, and eager draft decode
  runs `draft_tokens - 1` steps. Under `FULL` / `FULL_DECODE_ONLY` /
  `FULL_AND_PIECEWISE` graph modes with `1 < draft_tokens < num_speculative_tokens`,
  the merged draft-decode ACLGraph currently still replays all
  `num_speculative_tokens - 1` steps before upstream `sample_tokens` masks
  slots `[draft_tokens:]` to `-1` (per-step-count draft decode ACLGraph
  capture is tracked separately).
- **Mixed batches**: A batch that mixes GaaD rows (`num_speculative_tokens`
  wide) with plain requests (`draft_tokens` wide) is non-uniform and falls back
  from the FULL decode graph on those steps.
- **LM-head optimization**: Skipping LM-head computation for grammar-forced
  slots is not yet implemented.
- **Hardware support**: Validated on Atlas A2.
- **Atlas 300I DUO**: Currently unsupported; enabling `additional_config.gaad`
  on Atlas 300I DUO fails fast during configuration validation.

## Performance and Validation

Use `benchmarks/scripts/benchmark_gaad_structured_output.py` with
`--workload character` (LMSYS compressed-FSM character regex, 50 prompts,
`max_tokens=256`, greedy decoding, `disable_any_whitespace=True`, prefix caching
disabled) to compare wall-time speedup, acceptance length, validity, and
token-level identity on your target hardware. Report wall-time speedup
(baseline wall time divided by GaaD wall time) rather than tokens/s, because
fast mode emits fewer tokens for identical structured text.

On Qwen3.5-2B (`--workload character`, baseline MTP `num_speculative_tokens=3`
vs. GaaD `row=8`, `draft_tokens=3`):

- Acceptance length per step (output tokens committed per target forward pass)
  increases from `2.14` (MTP alone) to `5.25` (GaaD `fast`), with `50/50`
  outputs satisfying the regex (`128/128` at concurrency 16).
- GaaD `lossless` produces `50/50` outputs token-identical to non-speculative
  greedy decoding.
- For regexes containing bounded repeats such as `{1,16}`, host-side `xgrammar`
  bitmask filling dominates per-step overhead across structured-output
  speculative runs; `--workload character_unbounded` replaces `{1,16}` with `+`
  to isolate device-side speedup.

## Reproducing Benchmarks

Run one configuration per process and compare wall times measured back-to-back
on the same hardware:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export VLLM_WORKER_MULTIPROC_METHOD=spawn
B=benchmarks/scripts/benchmark_gaad_structured_output.py

# Baseline: MTP alone, 3 draft tokens
python $B --model Qwen/Qwen3.5-2B --workload character --k 3 --out mtp_k3.json

# GaaD fast mode: 8-wide verify rows, 3 model-drafter steps
python $B --model Qwen/Qwen3.5-2B --workload character --k 8 \
    --gaad-draft-tokens 3 --out gaad_fast.json

# GaaD lossless mode vs non-speculative reference
python $B --model Qwen/Qwen3.5-2B --workload character --k 8 \
    --gaad-draft-tokens 3 --gaad-mode lossless --out gaad_lossless.json
python $B --model Qwen/Qwen3.5-2B --workload character --k 0 --out nospec.json

# Compare wall-time speedup, output token counts, and token-level identity
python $B --compare mtp_k3.json gaad_fast.json
python $B --compare nospec.json gaad_lossless.json
```

For ground-truth field extraction accuracy (`--workload extract` or
`extract_compact`):

```bash
python $B --model Qwen/Qwen3.5-2B --workload extract --k 0 --out ex_nospec.json
python $B --model Qwen/Qwen3.5-2B --workload extract --k 8 \
    --gaad-draft-tokens 3 --out ex_fast.json
python $B --compare ex_nospec.json ex_fast.json
```

Verification tips:

- Confirm GaaD is active by checking the engine log for:
  `GaaD on: mode=..., row width ..., model drafter fills ... slots.`
- CPU unit tests:
  `TORCH_DEVICE_BACKEND_AUTOLOAD=0 pytest tests/ut/spec_decode/test_gaad.py tests/ut/patch/platform/test_patch_gaad.py`
- NPU end-to-end test:
  `tests/e2e/pull_request/one_card/spec_decode/test_gaad_structured_output.py`
