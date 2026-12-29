# NOVA-KV 2-bit KV cache

## Feature Introduction

NOVA-KV compresses historical keys and values in the target model's full-attention
layers. It is experimental and disabled by default. It follows the
[NOVA-KV paper](https://arxiv.org/abs/2608.04074) with four-dimensional vector
quantization for both K and V. Calibration changes no model weights.

Use this experimental feature in a build of vLLM Ascend that includes
the `nova_kv_2bit` cache dtype and Model Runner V2.

### Working Principle

```text
Offline calibration -> FP32 transforms and FP16 centers
                                |
                       per-layer K/V encoding
                                |
                    packed pages in a shared pool
                                |
                compressed history + current queries
```

Each side stores 64 one-byte indices per D256 head and token, one index for
each group of four components. The K and V RMS values occupy two bytes each
in BF16. The total is 132 bytes compared with 1,024 bytes for BF16.
This 7.76× ratio describes the packet only. Codebooks, projection buffers,
page padding and recurrent states affect actual device capacity.

The backend selects the block-outermost `BLNHC` layout automatically. Leave
`VLLM_KV_CACHE_LAYOUT` unset. Each 128-token slice of a manager block holds
the compressed pages of all target attention layers and, when enabled, a
native BF16 draft page. Recurrent layers use separate block IDs in the same
pool. If a mixed block falls just short of fitting another recurrent state,
the planner can pad the target pages by up to one 128-token target page
across the block. The BF16 draft page keeps its native size.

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

### Usage Scenarios

Use NOVA-KV when long prompts or concurrent requests are limited by the
KV memory budget. Prefix caching can reuse the packed history. With Qwen
MTP enabled, a native BF16 draft layer consumes additional memory.

### Constraints and Limitations

Use a dense Qwen3.5 text backbone (`qwen3_5_text`) on Ascend 950, BF16 activations,
equal K/V head size 256 and one to six query heads per KV head. Use a block
size divisible by 128. Compressed inference requires Model Runner V2,
PP1 and Ascend TileLang with SIMD support. The worker plans decode workspace from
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

## Feature Usage

### Environment Preparation

Calibrate the exact checkpoint offline with ModelSlim's `nova_kv` processor
and `ascendv1_saver`. On every worker, use the original model weights and
configuration together with the files from the same calibration run.

```text
<local-model>/
├── quant_model_description.json  # Registered copy for ModelSlim weights only
└── optional/
    └── nova_kv/
        ├── artifact_manifest.json
        └── nova_kv.safetensors
```

For BF16 weights, install the two files directly under `optional/nova_kv/`.
For ModelSlim weights, also install the exported `quant_model_description.json`
at the model root. Preserve other optional assets such as QuaRot matrices.
The following excerpt shows the required paths relative to the model root.

```json
{
  "optional": {
    "nova_kv": {
      "manifest": "optional/nova_kv/artifact_manifest.json",
      "tensors": "optional/nova_kv/nova_kv.safetensors"
    }
  }
}
```

The loader requires these exact paths. If your checkpoint still uses the
old top-level `nova_kv/` directory, export the files again with the matching
ModelSlim release. Keep offline audit records outside the deployment.

The tensor file contains six finite tensors per target full-attention layer.
Keys follow `layers.{index}.self_attn.nova_kv.{field}`, with an unpadded
zero-based layer index, for example `layers.3.self_attn.nova_kv.key_mean`.
Here `H` is the global KV head count before tensor-parallel slicing and
`D` is 256.

| Field | Shape | File and device dtype |
| --- | --- | --- |
| `key_mean` | `[H, D]` | FP32 |
| `key_transform`, `key_inverse` | `[H, D, D]` | FP32 |
| `value_transform` | `[H, D, D]` | FP32 |
| `key_codebooks`, `value_codebooks` | `[H, D/4, 256, 4]` | FP16 |

The deployment manifest contains exactly four top-level fields.

| Field | Value |
| --- | --- |
| `layout_id` | `gqa_dual` |
| `model_config_sha256` | SHA-256 of the model's `config.json` |
| `weight_identity` | Sampled checkpoint fingerprint and, for quantized weights, the ModelSlim recipe identity |
| `tensor_sha256` | SHA-256 of the entire `nova_kv.safetensors` file |

The loader derives the full-attention layer IDs from the model configuration
and checks the tensor names against the Safetensors header. Keep calibration
settings and sampling statistics in the offline calibration records.
Export means and matrices directly from the original solutions to FP32.
The loader preserves those values and shares the FP16 centers between
encoding and reconstruction. Activations and cache RMS values remain BF16.

All tensor-parallel ranks use the same pair of files. Each rank selects
the parameters for its local KV heads. When the tensor-parallel size is
a multiple of the KV head count and exceeds it, ranks that share a KV
head load the same parameters. Single-token decode can use a pipelined
kernel for three or six query heads per local KV head. The worker selects
the execution path from local head counts, batch shape and device resources.

Startup rejects legacy `layer_*.pt` files and manifests with additional fields.
Export the pair into a clean directory from verified source parameters or
recalibrate the checkpoint. Expanding BF16 values cannot recover the original
precision.

### Usage Example

```bash
vllm serve /models/Qwen3.5 \
  --tensor-parallel-size 2 --dtype bfloat16 --kv-cache-dtype nova_kv_2bit \
  --max-model-len 131072 --max-num-seqs 2 --max-num-batched-tokens 8192 \
  --block-size 128 --enable-prefix-caching --async-scheduling \
  --enable-chunked-prefill --enforce-eager
```

Use `--kv-cache-dtype nova_kv_2bit` or `LLM(kv_cache_dtype="nova_kv_2bit", ...)`
to select the NOVA-KV GQA backend for the target layers. Remove legacy NOVA-KV
additional configuration from launch scripts. The loader checks the full
SHA-256 digests of `config.json` and `nova_kv.safetensors`, the global layer
and tensor names, and the sampled weight identity. For BF16 safetensors,
`weight_identity.sampled_weights_sha256` covers the following data in filename
order. Hash each shard's UTF-8 filename, its byte size as a little-endian
64-bit integer and up to 64 KiB from each distinct offset `0`, `size // 2`
and `max(0, size - 65536)` in ascending order with SHA-256.

For ModelSlim INT8 `W8A8` or `W8A8_DYNAMIC` weights use `--quantization ascend`
and BF16 activations. Calibrate each checkpoint independently. The manifest
must include `methods` and `recipe_sha256` alongside `sampled_weights_sha256`
in `weight_identity`. The recipe digest covers all bytes of the exported
`quant_model_description.json`, including the new registration. Editing or
reformatting the exported JSON causes a weight identity mismatch.
The sampled weight fingerprint detects accidental checkpoint mix-ups.
Checkpoints requiring a second quantizer on the same KV cache are unsupported.
Use native KV with the same weights for quality comparisons.

#### Qwen multi-token prediction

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
verification rows. Graph capture uses fixed-width verification. Verification queries share the request's
block table. In eager mixed batches, consecutive decode requests with the
same width run together using device sequence lengths. With MTP disabled,
a single uncached prompt token stays on the BF16 prefill path.
Other speculative methods and adaptive verification are unsupported.

### Verifying the Feature

Check the startup log for `NOVA-KV validated and loaded`, the `BLNHC` layout
and `NPU KV cache size`.
Send a short prompt, a prompt longer than the prefill budget, and a repeat
of the long prompt. Verify the answers and prefix hits. A checkpoint or
tensor file digest mismatch should fail before the first request.

To compare startup capacity, use the same checkpoint, parallelism, memory
budget, context length, prefix caching and MTP settings in both runs. Divide
the NOVA-KV token count in the `NPU KV cache size` log by the corresponding
BF16 KV count. Verify usable concurrency with representative requests.

## Configuration Parameters

| Option | Setting | Effect |
| --- | --- | --- |
| `--kv-cache-dtype` | `nova_kv_2bit` | Enable compressed target full attention. Omit it to use the default cache. |
| `--dtype` | `bfloat16` | Use BF16 activations, including the current prefill chunk. |
| `--block-size` | `128` | Use 128-token kernel pages. The manager may group several pages per block. |
| `--enable-prefix-caching` | Optional | Reuse eligible packed prefix pages. |
| `--speculative-config` | Optional Qwen MTP | Keep one native BF16 draft layer and use fixed-width verification. |

Profile peak memory at the intended context length and concurrency.
