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
to select the backend. By default, put the v2 files under `nova_kv/` in the
local model directory. Every worker must see the same files.

To use a separate directory, append the following option to the command above.

```bash
--additional-config '{"nova_kv":{"artifact_path":"/data/nova-artifacts"}}'
```

The explicit directory takes precedence. An invalid path stops startup.
With `artifact_manifest.json`, use a local model directory. The runtime
checks its `config.json` and each layer file against the SHA-256 digests. A matching
configuration alone cannot establish that the weights are identical.
Legacy v2 directories without a manifest emit a warning and retain the
per-layer format and tensor checks. For these artifacts, a remote model ID
requires an explicit local artifact directory.

The path alone no longer enables compression. Add the dtype to existing
launch scripts and remove calibration, window and encoder tuning options.
`auto` and `bfloat16` without NOVA-KV options preserve native attention.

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
read from compressed pages. The general FIA path gathers history in tiles
and uses a temporary dense K/V buffer for one request and layer. Short chunks
can instead merge history and current-chunk attention using log-sum-exp.
Profile peak prefill memory at the intended context length before raising
concurrency.
