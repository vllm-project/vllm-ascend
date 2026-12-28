# Huginn-0125

## Introduction

Huginn-0125 reuses four transformer blocks for 32 passes. Two prelude and
two coda blocks bring the effective depth to 132. The model shares the core
weights across passes. Each attention step needs its own paged KV cache.

## Supported features

This guide covers BF16 autoregressive text generation with Model Runner V2
on one Ascend 910B3. The adapter requires unquantized weights and tensor and
pipeline parallel sizes of one. Keep prefix caching disabled with the default random
initialization to prevent different requests from sharing a sampled state.
LoopMax is available as an opt-in for greedy decoding and sampling.

## Environment preparation

Use a matching vLLM and vLLM Ascend installation. Set `MODEL` to a local
[Huginn-0125](https://huggingface.co/tomg-group-umd/huginn-0125) checkpoint
directory containing the tokenizer, configuration, and all four safetensors
shards. The adapter registers the model and config
locally. No remote code or separate Huginn plugin is needed.

A2 builds with custom kernels enabled compile and install
`libhuginn_c220.so` automatically. The released BF16 architecture on an
Ascend 910B3 uses the fused operators when the runtime reports the expected
L2 cache offset. Look for `Enabled Huginn C220` in the worker log. Other
devices, missing libraries, incompatible dimensions or unverified offsets
use the standard model operations. Other chip families have not been
validated. No Ascriptor installation or kernel paths are needed at runtime.

## Deployment

```bash
vllm serve "$MODEL" --served-model-name huginn-0125 \
  --host 127.0.0.1 --dtype bfloat16 --enforce-eager \
  --no-enable-prefix-caching --max-model-len 256 \
  --max-num-batched-tokens 256 --max-num-seqs 2 \
  --kv-cache-memory-bytes 2147483648
```

For full decode ACLGraph capture at batch sizes one and two, replace
`--enforce-eager` with these options. Prefill stays eager.

```bash
--compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2]}' \
--additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}'
```

## Per-generation recurrence depth

Set `num_steps` once per generation. It applies to the full prompt, every
prefill chunk and every generated token. The checkpoint default is 32.
For example, two requests can use different depths on the same engine.

```python
from vllm import SamplingParams

params = [
    SamplingParams(temperature=0, max_tokens=32, extra_args={"num_steps": depth})
    for depth in (8, 16)
]
outputs = llm.generate(["The capital of France is", "What is 2 + 2?"], params)
```

For the completions and chat completions endpoints, use `vllm_xargs`.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"huginn-0125","prompt":"The capital of France is","max_tokens":8,"vllm_xargs":{"num_steps":16}}'
```

The server accepts integers from 1 through `huginn_max_steps`. The limit
defaults to `mean_recurrence`. To allow up to 64 steps and keep the default
at 32, add `--hf-overrides '{"huginn_max_steps":64}'` at startup. To change
both, use `--hf-overrides '{"mean_recurrence":16,"huginn_max_steps":64}'`.
The maximum determines KV allocation for all requests. Raising it from
32 to 64 increases the number of cache layers from 132 to 260, so allow
roughly twice the KV memory for the same token capacity.

### Decode graphs by depth

With the `FULL_DECODE_ONLY` configuration above, the worker captures a
separate ACLGraph for each configured batch size at 8, 16, 32 and 64
steps up to the server limit. It always includes `mean_recurrence`.
For the default checkpoint and batch sizes one and two, this creates
six graphs. They share weights and KV pages. Additional graphs increase
startup work and graph memory.

Choose the extra depths with `--hf-overrides '{"huginn_graph_steps":[4,12]}'`.
This captures 4, 12 and the default 32 steps. Use an empty list for
default-depth capture only. Each specified depth must be an integer from
1 through the server limit.

Decode batches with one captured depth use the matching graph. By default,
prefill, mixed depths and uncaptured depths use eager execution. A mixed batch
runs to its largest depth and saves each request's hidden states at its
chosen step before the coda. Group similar depths for better throughput.
With deterministic initialization, prefix cache keys include the depth
and the caller's cache salt.

### Prefill graph replay

Use `FULL` ACLGraph mode to capture the prefill model forward, including
attention, alongside the compact decode graphs. Ascend updates attention
sequence lengths and KV block tables for each replay. For example:

```bash
vllm serve "$MODEL" --served-model-name huginn-0125 \
  --host 127.0.0.1 --dtype bfloat16 --no-enable-prefix-caching \
  --max-model-len 4096 --max-num-batched-tokens 3072 --max-num-seqs 2 \
  --kv-cache-memory-bytes 21474836480 --no-async-scheduling \
  --hf-overrides '{"huginn_graph_steps":[]}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL","prefill_cudagraph_capture_token_sizes":[128,256,384,512,1024,3072],"max_prefill_cudagraph_capture_tokens":3072,"decode_cudagraph_capture_request_sizes":[1,2]}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}'
```

Choose prefill capture sizes based on the expected prompt lengths and chunk sizes.
Additional capture sizes increase startup time and graph memory. The optional
`FULL_AND_PIECEWISE` mode with `VLLM_USE_BREAKABLE_CUDAGRAPH=1` captures prefill
operations between eager attention breakpoints.
Native Huginn prefill graphs require an exact token count to preserve the
stochastic initialization and arithmetic. Other shapes run eagerly.
LoopMax uses the smallest compatible graph and falls back to eager if
the padding would add more than one sixteenth of the actual token count.

Prefill replay currently captures the checkpoint's default recurrence depth.
Prefill batches requiring other depths or continuous-compute latent state run
eagerly. Decode graph variants remain available at their configured depths.

LoopMax supports both prefill graph modes when AscendC batch-invariant
verification is enabled with `VLLM_BATCH_INVARIANT=1`. Its proposal and
full-depth target verification graphs are captured separately. The existing
LoopMax cache and scheduling restrictions apply.

## Continuous compute

Huginn can initialize each decode token from the previous token's normalized
hidden state immediately before the coda. The prompt uses the checkpoint's
normal initialization, including during chunked prefill. The last prompt
token supplies the first carried state. Each generation starts fresh.
The recurrence depth still controls how many passes run per token.

Continuous compute is off by default. Enable it per request in Python.

```python
from vllm import SamplingParams

params = SamplingParams(
    temperature=0,
    max_tokens=32,
    extra_args={"continuous_compute": True, "num_steps": 8},
)
outputs = llm.generate(["The capital of France is"], params)
```

Both completion endpoints accept booleans or the integers 0 and 1 in
`vllm_xargs`. Omit `num_steps` to use the server default.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"huginn-0125","prompt":"The capital of France is","max_tokens":16,"vllm_xargs":{"continuous_compute":true,"num_steps":8}}'
```

Requests with and without continuous compute can share a decode graph at
the same depth. Each active continuous request keeps one private BF16
vector (10,560 bytes for Huginn-0125). The worker also uses a shared
batch buffer and temporary space for longer prefill chunks. The paged
KV cache remains active within the request. Continuous requests skip
prefix cache reads because cached KVs do not contain the carried state.
On preemption, the scheduler recomputes the prompt and replays generated
tokens one at a time. Random prompt initialization can change the state
after recomputation.

For deterministic verification, use `--hf-overrides '{"huginn_init_scale":0}'`
and run the following probe with batch sizes one and two enabled. It
compares with the original checkpoint at 2, 8, 16 and 32 steps. Add
`"huginn_graph_steps":[2,8,16]` to the same overrides to capture the
two-step case as well.

```bash
python tests/e2e/models/huginn_continuous_probe.py
```

## LoopMax speculative decoding

LoopMax uses a trained drafter with Huginn's shared weights, a shallow
eight-step target pass to extend proposals, and the native 32-step target
to verify them. This configuration supports BF16 eager execution and proposal
ACLGraph replay on one Ascend 910B3. Keep
asynchronous scheduling, prefix caching, and
continuous compute disabled on the LoopMax engine. Each request uses 32
recurrence steps. Requests with sampling options the drafter cannot handle
use regular generation on the same engine.

With AscendC [batch-invariant kernels](../../user_guide/feature_guide/batch_invariance.md)
installed, use batch-invariant verification and decode-only ACLGraphs for
the optimised configuration. Multi-request LoopMax requires these kernels.

```bash
VLLM_BATCH_INVARIANT=1 vllm serve "$MODEL" --served-model-name huginn-0125 \
  --dtype bfloat16 --generation-config vllm \
  --max-num-seqs 1 --no-async-scheduling --no-enable-prefix-caching \
  --max-model-len 4096 --max-num-batched-tokens 1024 --block-size 128 \
  --kv-cache-memory-bytes 16106127360 \
  --speculative-config '{"method":"loopmax","model":"haiquanlu/Huginn-0125-LoopMax"}' \
  --compilation-config '{"mode":3,"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1],"max_decode_cudagraph_capture_tokens":32}' \
  --additional-config '{"ascend_compilation_config":{"enable_npugraph_ex":false}}'
```

The worker logs 'LoopMax uses batched target verification' when AscendC
batch-invariant verification is active. It replays proposal graphs sized
by the number of KV pages. For concurrent requests, raise `--max-num-seqs`,
set `decode_cudagraph_capture_request_sizes` to the intended batch sizes,
and allow 32 target rows per request in
`max_decode_cudagraph_capture_tokens` for the default draft window. For a
[wider draft window](../../user_guide/feature_guide/speculative_decoding.md#loopmax), allow
`num_speculative_tokens + 1` target rows per request. Size the KV cache for the
active requests. The drafter and shallow check use C220 kernels when the device
and library checks pass.

The drafter model can be a local checkpoint directory. Use `temperature=0`
for greedy requests or a positive temperature for sampling, such as
`temperature=1` with `top_p=0.7`. The target sampler applies the request's
sampling filters with either draft method. To sample the drafts as well,
set `"draft_sample_method": "probabilistic"` in `--speculative-config`.
LoopMax retains the distributions used to sample draft tokens for rejection
sampling and extends a sampled proposal after the shallow check accepts its
whole first block.
For a greedy parity comparison, run plain Huginn with the same arithmetic
and `--hf-overrides '{"huginn_latent_seed":0}'`.
Different BF16 execution shapes can select different tokens when two
logits are close, including under matched batch-invariant settings.

Eager execution uses `--enforce-eager` in place of the graph options. With
native BF16 arithmetic, LoopMax verifies each checked token with the
single-token target path. This can be slower than standalone generation.

## Functional verification

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"huginn-0125","messages":[{"role":"user","content":"What is 2 + 2?"}],"temperature":0,"max_tokens":16}'
```

## Accuracy evaluation

For reproducible greedy comparisons, add `--hf-overrides '{"huginn_init_scale":0}'`
to the native Huginn command under [Deployment](#deployment).
Use the same input IDs and set `num_steps=32` and `init_scale=0` in the
reference model. Temperature zero alone leaves the initial state random.
Zero initialization selects the standard operators. Fused reductions and
split projections change floating-point rounding, which can change a greedy
token when logits are close.

Run the regression probe from the repository root against the deterministic
server. It checks eight reference tokens per prompt, individually and in a
batch, then checks chat generation, concurrent requests at different depths
and rejection of invalid depths.

```bash
python tests/e2e/models/huginn_parity_probe.py
```

For a deterministic server using the default decode graph depths and batch
sizes one and two, add `--graph-log server.log` to the probe command. It
checks replay at 8, 16 and 32 steps and compares paired and single outputs.

To check the accelerated path separately, use default initialization with
ACLGraph decode, set `--max-model-len 1024`, `--max-num-batched-tokens 2048`
and `--kv-cache-memory-bytes 3221225472`, and save the server log. The probe
checks that the log reports C220 activation and verifies a 64-token greedy
continuation for a 512-token repeated prompt.

```bash
python tests/e2e/models/huginn_parity_probe.py --accelerated-log server.log
```

## Performance

The accelerated path retains the original weights for prefill. Recurrent
QKV and gate/up projections and all MLP down projections use extra packed
copies during single-token decode. The adapter caches the FP32 embedding
projection across the 32 recurrent steps within each forward pass. Budget
about 3.55 GiB of extra weight memory. Mask-free attention is restricted
to single-token decode-only graphs with 128-token pages.

The checkpoint allows 4096 positions. The example limits requests to 256
tokens to bound KV memory. BF16 keys and values require
`2 × 132 × 55 × 96 × 2 = 2,787,840` bytes per token before block rounding.
Increase the cache budget when increasing context length or concurrency.

For one full-length request on a 910B3, set `--max-model-len 4096` and
`--kv-cache-memory-bytes 12884901888`. Keep the 256-token batch budget
for chunked prefill. With these settings, the server handled 4092 prompt
tokens followed by four generated tokens.
