# NOVA-KV 2-bit KV cache

NOVA-KV compresses historical keys and values in the target model's full-attention
layers. It is experimental and disabled by default. It follows the
[NOVA-KV paper](https://arxiv.org/abs/2608.04074) with four-dimensional vector
quantization for both K and V. Calibration changes no model weights.

## Supported configuration

Use a dense Qwen3.5 text backbone (`qwen3_5_text`) on Ascend 950, BF16 activations,
equal K/V head size 256 and one to six query heads per KV head. Use a block
size divisible by 128. Compressed inference requires Model Runner V2,
synchronous scheduling, PP1 and native Ascend TileLang for decode. The limits
are 262,144 context tokens, 8,192 scheduled tokens per step and 32 requests.
These are implementation bounds. The usable batch depends on available memory.

Prefill and mixed batches run eagerly. Use eager execution or
`FULL_DECODE_ONLY` for decode. Prefix caching reuses compressed pages.
Experimental Qwen MTP verification uses per-query causal limits and requires
uniform verification batches in graph mode. The draft and recurrent states
retain their native formats.

KV transfer, context parallelism, FlashComm sequence parallelism, NZ KV layout,
cross-layer KV sharing, sliding windows, ALiBi, attention sinks and logits soft
caps are unsupported. Do not combine this mode with other KV quantizers.

## Capture and calibrate

Start a BF16 capture server. Use a fresh, access-controlled directory for
each model and calibration run. Capture requires eager execution, DP1, PP1,
unreplicated KV heads, no prefix caching and no speculative decoding.

```bash
vllm serve /models/Qwen3.5 \
  --tensor-parallel-size 2 --dtype bfloat16 \
  --no-enable-prefix-caching --enforce-eager \
  --additional-config '{"nova_kv":{"capture_path":"/data/nova-capture","sample_tokens":131072}}'
```

Send representative requests, including long prefixes from outside the
evaluation set. Capture saves a paired K/V reservoir and FP64 query, key and
attention-output statistics per full-attention layer and TP rank. Statistics
cover all observed tokens. The reservoir bounds the number used for clustering.
Capture synchronizes activations to the host and writes snapshots to disk.
It is intended for offline use. Treat these snapshots as sensitive data.

Stop capture before fitting. Run the following from the repository root
with vLLM Ascend installed. Use `--device npu:0` to run clustering on an NPU.

```bash
python examples/nova_kv/calibrate.py --capture /data/nova-capture \
  --output /data/nova-artifacts --device cpu --iterations 25
```

For balanced long-context calibration, capture each trajectory separately
with the same reservoir size. Pass all directories after one `--capture` flag.
For example, 32 captures of at least 4,096 tokens each with `sample_tokens`
set to 4,096 yield 131,072 sampled vectors per head. The fitter pools the
full moments by token count. Keep the model and TP layout fixed.

The fitter centers K and derives its transform from the query second moment
and centered key covariance. V uses the eigenbasis of the attention output
second moment. Each side is RMS-normalized and clustered independently in
four-dimensional groups. The fitter stores the resulting centers directly
in FP16. Encoding and reconstruction use the same centers. The inference
path rounds the mean and transforms through BF16.

Each layer needs a matching `layer_NN.pt` v2 artifact. Regenerate scalar-value
or asymmetric artifacts before serving. The sample reconstruction errors
in `calibration_metrics.json` are a calibration sanity check. Evaluate task
quality separately on held-out requests.

## Serve with compressed history

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve /models/Qwen3.5 \
  --tensor-parallel-size 2 --dtype bfloat16 --kv-cache-dtype auto \
  --max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 8192 \
  --block-size 128 --enable-prefix-caching --no-async-scheduling \
  --enable-chunked-prefill --enforce-eager \
  --additional-config '{"nova_kv":{"artifact_path":"/data/nova-artifacts"}}'
```

Set exactly one of the two paths. Omitting `nova_kv` preserves native attention.

| Option | Default | Meaning |
| --- | --- | --- |
| `capture_path` | unset | Destination for offline BF16 statistics and samples |
| `artifact_path` | unset | Directory containing matching v2 K/V codebooks |
| `sample_tokens` | 131072 | Reservoir size per layer and rank, at least 256 |
| `codec_batch_size` | 256 | Positive chunk size for the reference encoder |
| `sink_tokens`, `recent_tokens` | 0 | Only zero is supported |
| `bf16_layers` | `[]` | Only the empty list is supported |

## Storage and execution

Each side stores 64 one-byte indices per D256 head and token, one index for
each group of four components. Two BF16 RMS values and a reserved zero BF16
field add six bytes. The total is 134 bytes compared with 1,024 bytes for BF16.
This 7.64× ratio describes the packet only. Codebooks, projection buffers,
page padding, recurrent states, draft cache and temporary memory affect
actual device capacity.

All retained target full-attention tokens use compressed pages, including
the first and most recent tokens. There is no request-owned BF16 window.
Decode writes the current packet before attending to it. TileLang reconstructs
K/V tiles on chip and skips empty attention tiles. Negative write slots denote
padding. MTP verification exposes only the causal prefix to each query.

Prefill may consume the current input chunk directly in BF16. The history is
read from compressed pages. The general FIA path gathers history in tiles
and uses a temporary dense K/V buffer for one request and layer. Short chunks
can instead merge history and current-chunk attention using log-sum-exp.
Profile peak prefill memory at the intended context length before raising
concurrency.
