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
retain their native formats. With TP2 and MTP, the plugin splits tensor-parallel
all-gathers into chunks of at most 256 KiB per rank to avoid a large-message
HCCL connection timeout observed during profiling on Ascend 950. The chunks
preserve element order and precision. Extra collective calls and temporary
buffers can increase latency and peak memory.

KV transfer, context parallelism, FlashComm sequence parallelism, NZ KV layout,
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
  --block-size 128 --enable-prefix-caching --no-async-scheduling \
  --enable-chunked-prefill --enforce-eager
```

Use `--kv-cache-dtype nova_kv_2bit` or `LLM(kv_cache_dtype="nova_kv_2bit", ...)`
to enable compression on the native Ascend GQA backend. Place the v2 files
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

## Storage and execution

Each side stores 64 one-byte indices per D256 head and token, one index for
each group of four components. Two BF16 RMS values and a reserved zero BF16
field add six bytes. The total is 134 bytes compared with 1,024 bytes for BF16.
This 7.64× ratio describes the packet only. Codebooks, projection buffers,
page padding, recurrent states, draft cache and temporary memory affect
actual device capacity.

When the MTP draft needs smaller kernel blocks, NOVA-KV splits each manager
page into the corresponding number of kernel blocks and distributes padding
evenly. The BF16 draft can increase physical padding in a shared pool.

All retained target full-attention tokens use compressed pages, including
the first and most recent tokens. There is no request-owned BF16 window.
Decode writes the current packet before attending to it. TileLang reconstructs
K/V tiles on chip and skips empty attention tiles. Negative write slots denote
padding. MTP verification exposes only the causal prefix to each query.

Prefill may consume the current input chunk directly in BF16. The history is
read from compressed pages in tiles of up to 8,192 tokens. The implementation
combines the historical and current contributions by log-sum-exp, including
the key mean correction. Short chunks can use fused decode for the prefix.
For single-request eager prefill of at least 512 tokens, the runner can
overlap compression with attention if the history ends at a 128-token
boundary and speculative decoding is disabled. It keeps temporary copies
of the current layer's inputs while writing the compressed pages. The
runner waits for completion before another layer reuses the staging space
and before the step returns. Mixed batches, graph replay and speculative
verification use synchronous writes. All weight formats use the same
prefill kernels after producing BF16 activations.

Single-token GQA with six query heads per KV head can use pipelined decode
when batch size times local KV head count is at most 32 and the block table
is contiguous. This path packs a copy of the FP16 centers during warmup
(256 KiB per full-attention layer per local KV head). It uses the same
on-disk codebooks and compressed pages. The different floating-point
rounding and reduction order may change generated tokens. Speculative
decoding and batch-invariant mode use the generic implementation.

Profile peak memory at the intended context length and concurrency.
