# NOVA-KV 2-bit KV cache

NOVA-KV compresses historical keys and values in the target model's full-attention
layers. It is experimental and disabled by default. It follows the
[NOVA-KV paper](https://arxiv.org/abs/2608.04074) with four-dimensional vector
quantization for both K and V. Calibration changes no model weights.

## Supported configuration

Use a dense Qwen3.5 text backbone (`qwen3_5_text`) on Ascend 950, BF16 activations,
equal K/V head size 256 and one to six query heads per KV head. Use a block
size divisible by 128. Compressed inference requires Model Runner V2,
PP1, Triton and Ascend TileLang. The worker plans decode workspace from
the scheduler, graph buckets and MTP width. Actual capacity depends on
model limits and available memory. Profile the intended configuration.

Prefill and mixed batches run eagerly. Use eager execution or
`FULL_DECODE_ONLY` for decode. Prefix caching reuses compressed pages.
The target model's recurrent layers retain their native formats.
Both synchronous and asynchronous scheduling are supported. On supported
tensor-parallel Qwen models, enable FlashComm1 with the existing Ascend
option `--additional-config '{"enable_flashcomm1":true}'`.

KV transfer, context parallelism, NZ KV layout, layer dtype overrides,
cross-layer KV sharing, sliding windows, ALiBi, attention sinks and logits soft
caps are unsupported. Do not combine this mode with other KV quantizers.

## Prepare offline artifacts

Calibrate the exact model checkpoint offline. The serving plugin consumes
precomputed artifacts. It does not collect activations or train codebooks.
Use trusted PyTorch files named `layer_NN.pt`, with the zero-based model
layer index padded to at least two digits, for every target full-attention
layer. For example, the fourth model layer uses `layer_03.pt`.

Each file is a dictionary with `format_version=2`, `vvq_variant="paper_vq_us"`,
`codebook_format="float16"` and `center_precision="direct_fp16"`. The tensors
must be finite, in global KV head order before tensor-parallel sharding.
Here `H` is the number of KV heads and `D` is 256.

| Tensor | Shape | Use |
| --- | --- | --- |
| `key_mean` | `[H, D]` | Center keys |
| `key_transform`, `key_inverse` | `[H, D, D]` | Transform and reconstruct keys |
| `value_transform` | `[H, D, D]` | Orthogonal value transform |
| `codebooks`, `value_codebooks` | `[H, D/4, 256, 4]` | Independent FP16 K and V centers |

The loader rounds the floating-point mean and transforms through BF16.
Encoding and reconstruction use the same FP16 centers. Regenerate legacy
scalar-value or asymmetric artifacts before serving.

## Serve with compressed history

```bash
vllm serve /models/Qwen3.5 \
  --tensor-parallel-size 2 --dtype bfloat16 --kv-cache-dtype nova_kv_2bit \
  --max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 8192 \
  --block-size 128 --enable-prefix-caching --async-scheduling \
  --enable-chunked-prefill --enforce-eager
```

Use `--kv-cache-dtype nova_kv_2bit` or `LLM(kv_cache_dtype="nova_kv_2bit", ...)`
to select the NOVA-KV GQA backend for the target layers. Place the v2 files
and `artifact_manifest.json` in `<local-model>/nova_kv/` on every worker.
Remove legacy NOVA-KV additional configuration from launch scripts.
The loader checks the model configuration and per-layer digests. Legacy BF16
v2 artifacts without a manifest trigger a warning and still undergo per-layer
validation.

For ModelSlim INT8 `W8A8` or `W8A8_DYNAMIC` weights use `--quantization ascend`
and BF16 activations. Calibrate each checkpoint independently. The manifest
must match the weight methods, recipe SHA-256 and sampled shard fingerprint.
This fingerprint detects accidental mix-ups and is not a full integrity check.
Checkpoints requiring a second quantizer on the same KV cache are unsupported.
Use native KV with the same weights for quality comparisons.

## Qwen multi-token prediction

For a checkpoint with one Qwen MTP module, add the following argument to
the serve command. The shared Ascend metadata builder limits verification
to 16 positions per request, including the original query.

```bash
--speculative-config '{"method":"mtp","num_speculative_tokens":3,"enable_adaptive_verification":false}'
```

The MTP head uses its own native BF16 cache. The target keeps its full
attention history in compressed pages. The worker writes the candidate
packets once and limits each verification query to its own causal prefix.
With three draft tokens, a uniform batch of two requests needs eight
verification rows. Graph capture uses fixed-width verification. Mixed
batches use the actual per-request boundaries and device sequence lengths.
Other speculative methods and adaptive verification are unsupported.

## Storage and execution

Each side stores 64 one-byte indices per D256 head and token, one index for
each group of four components. Two BF16 RMS values and a reserved zero BF16
field add six bytes. The total is 134 bytes compared with 1,024 bytes for BF16.
This 7.64× ratio describes the packet only. Codebooks, projection buffers,
page padding and recurrent states affect actual device capacity.

The manager page can contain multiple kernel blocks. Padding is distributed
evenly so that each kernel block has the same physical stride.

All retained target full-attention tokens use compressed pages, including
the first and most recent tokens. There is no request-owned BF16 window.
Decode writes the current packet before attending to it. TileLang reconstructs
K/V tiles on chip and skips empty attention tiles. Negative write slots denote
padding and do not write to the cache.

Prefill consumes the current input chunk directly in BF16. Encoding,
query processing and reads of compressed history use tiles of up to 8,192
tokens. Each query tile can see all earlier keys in the current chunk. The implementation
combines the historical and current contributions by log-sum-exp, including
the key mean correction. Short chunks can use fused decode for the prefix.
The current K/V packet is written synchronously on the attention stream.
All supported weight formats use the same prefill kernels after producing
BF16 activations. The worker prepares the codebooks and decode scratch
before profiling, then binds the physical page layout for graph warmup.

Profile peak memory at the intended context length and concurrency.
