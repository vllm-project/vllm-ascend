# Compressed KV cache offload with KVTC

## Feature Introduction

KV Cache Transform Coding (KVTC) keeps reusable prefixes in host memory. The Ascend connector gathers complete cache blocks, removes the rotary embedding from keys and projects keys and values onto separately calibrated principal components. It can also quantize groups of projected features. On a hit, the worker transfers the stored representation back, reconstructs the cache and reapplies the rotary embedding at the corresponding token positions.

### Usage Scenarios

- Use raw mode to collect calibration data or establish a lossless reference for the connector.
- Use PCA alone to reduce the number of BF16 coefficients transferred per block.
- Use PCA with grouped quantization to keep more components within a target byte budget. Evaluate the quality of restored prefixes with your own prompts before deployment.

The largest benefit is usually on repeated long prefixes that have left the NPU cache. A cold request still needs prefill. A prefix already resident on the NPU does not need a CPU restore.

### Constraints and Limitations

- Use Ascend 910B (A2) with the V2 runner, the Ascend custom operators and batched DMA support. Build this revision from source using the [installation guide](../../getting_started/installation.md).
- Use a BF16 model and KV cache with one uniform full-attention group, unpadded pages and contiguous K and V components. The current kernels require 1 to 255 local KV heads and a head size divisible by 16 between 16 and 128.
- Compression requires full-head, one-dimensional NeoX RoPE. Hybrid attention, MLA and partial rotary embeddings are outside the supported configuration.
- Tensor parallelism (TP) is supported. Set pipeline, prefill context and decode context parallelism to one for every group.
- Use prefix caching, eager offload and the CPU backend. Configure a byte budget. The connector derives the block counts and rejects `num_cpu_blocks`.
- PCA and quantization are lossy. Use the same model revision, RoPE configuration and TP layout for calibration and serving.

## Feature Usage

### Usage Example

The following example uses a local Qwen3-30B-A3B-Instruct model on two 910B devices and a 32,768-token context. The 16 GiB server-wide host cache budget gives each rank 8 GiB. Adjust the paths, memory budget and visible devices for your system. Run the commands from the same directory in a Bash shell.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
MODEL=/models/Qwen3-30B-A3B-Instruct
COMMON=("$MODEL" --tensor-parallel-size 2 --dtype bfloat16 --block-size 128
        --enable-prefix-caching --enforce-eager --max-model-len 32768
        --max-num-batched-tokens 4096 --max-num-seqs 16)
```

#### 1. Collect raw samples

Skip to step 3 if you already have a compatible checkpoint. Use an empty, access-controlled directory for the dump. KV tensors can contain sensitive prompt information. Collection copies live tensors to the CPU before writing them asynchronously and can use substantial RAM and disk space.

```bash
umask 077
mkdir -p kvtc-data
vllm serve "${COMMON[@]}" --kv-transfer-config '{
  "kv_connector": "AscendKVTCOffloadConnector",
  "kv_connector_module_path": "vllm_ascend.kvtc.kvtc_offload_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": 17179869184,
    "kcr": 0, "vcr": 0,
    "kvtc_dump": true,
    "kvtc_dump_dir": "./kvtc-data/samples"
  }
}'
```

Send representative requests to the server and let them finish. Check for files such as `samples/tp_0_pp_0/<request-hash>-K-layer_0.bin` and the corresponding V files for every layer and TP rank. Shut down the server cleanly to drain pending writes. Check both ranks for complete files and any write errors before starting calibration.

The calibrator ignores sequences shorter than 1,000 tokens and excludes the first 4 and last 128 tokens of eligible sequences. Sampling balances each dataset across the populated length buckets of 1,000–7,999 and 8,000 or more tokens. With strict sampling, choose sample counts divisible by the number of populated dataset and length pairs. Collect enough usable tokens in each pair for its share of each sample count. Use separate evaluation prompts.

#### 2. Fit the checkpoint

```bash
python -m vllm_ascend.kvtc.kvtc_calibrate \
  -i ./kvtc-data/samples -m "$MODEL" \
  -o ./kvtc-data/qwen-tp2.pt --log-dir ./kvtc-data/logs \
  -N 32768 --niter 4 -q 10000 \
  --dp-sample-tokens 32768 --compression-ratios 8 16 32 \
  --quant-device cpu
```

Choose the SVD rank (`-q`) to fit the sample matrix and cover the required feature widths. The example uses 12,288 original features per rank. Each worker needs its own mean and basis for keys and values. The `v3-worker-quant` file also contains the group assignments for each requested ratio. Make it readable at the same path on every worker.

To generate new assignments from an existing basis, replace `-N 32768 --niter 4 -q 10000` with `--reuse-pca ./kvtc-data/qwen-tp2.pt`, retain the sample input and specify a new output file. Use `--quant-device npu` to accelerate projection and quantization error calculation during schema selection.

#### 3. Serve with compressed CPU offload

```bash
vllm serve "${COMMON[@]}" --kv-transfer-config '{
  "kv_connector": "AscendKVTCOffloadConnector",
  "kv_connector_module_path": "vllm_ascend.kvtc.kvtc_offload_connector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "cpu_bytes_to_use": 17179869184,
    "svd_path": "./kvtc-data/qwen-tp2.pt",
    "kcr": 16, "vcr": 16,
    "kvtc_quantization": true,
    "uncompressed_ratio": 0.125,
    "sink_blocks": 1, "window_blocks": 1,
    "kvtc_batch_blocks": 32
  }
}'
```

Set `kvtc_quantization` to `false` for PCA alone. To test raw offload, use the collection configuration with `kvtc_dump` disabled. Omit the transfer configuration to disable KVTC entirely.

### Verifying the Feature

1. Check for `[KVTC] scheduler initialized` and the expected worker capacity on each rank. In the compressed example, look for `mode=pca+quant batch_blocks=32 load_slots=2` and nonzero raw and compressed block counts.
2. Submit a long prompt, let the store finish and repeat it with a different suffix. Use a shared prefix with complete 128-token blocks. A short tail or the final token may be recomputed.
3. For an isolated offline test, call `llm.reset_prefix_cache(reset_connector=False)` between requests to evict the NPU prefix while retaining CPU entries. Wait for in-flight work to drain and retry if the call returns false. Use `reset_connector=True` to start a cold trial.
4. Verify CPU-to-NPU transfers on both ranks using worker transfer counts or a device trace. A fast repeat alone can be an NPU hit. Compare generated answers on the restored prefix against a raw reference.

## Configuration Parameters

Pass these options in `kv_connector_extra_config` under `--kv-transfer-config`. Use JSON booleans.

| Option | Type | Default | Meaning |
| --- | --- | --- | --- |
| `cpu_bytes_to_use` | Integer | 8589934592 | Server-wide CPU payload budget in bytes, divided by world size. |
| `cpu_bytes_to_use_per_rank` | Integer | Unset | Positive per-rank byte budget that overrides the division. |
| `kv_offload_backend` | String | `cpu` | Only the CPU backend is supported. |
| `lazy_offload` | Boolean | `false` | Keep disabled so the scheduler has token positions for RoPE. |
| `kcr`, `vcr` | Numbers | 20 each | Key and value compression targets. Set both to zero for raw mode or both to at least one for compression. Quantized targets must be integers present in the checkpoint. |
| `svd_path` | String | Unset | Required checkpoint path when compression is enabled. |
| `kvtc_quantization` | Boolean | `false` | Use calibrated grouped quantization after projection. |
| `uncompressed_ratio` | Number | 0.2 | Fraction of raw block capacity reserved for uncompressed data, from 0 to 1. Raw mode uses the whole budget. |
| `sink_blocks` | Integer | 1 | Nonnegative number of initial blocks kept raw. |
| `window_blocks` | Integer | 0 | Nonnegative number of trailing blocks kept raw when scheduling stores. |
| `kvtc_batch_blocks` | Integer | 32 | Positive number of blocks per transform batch. Larger batches require more staging memory. |
| `kvtc_dump` | Boolean | `false` | Capture finished requests for calibration. Disable during measurement and serving. |
| `kvtc_dump_dir` | String | `./kvtc_dump` | Root directory for per-worker snapshots. |

## Tuning Suggestions

A raw BF16 block occupies `2 × layers × tokens_per_block × local_KV_heads × head_size × 2` bytes per rank. In the example this is 6 MiB. Allow additional host memory for runtime allocations, metadata and calibration. The pool also requires a null slot. Reserve room for raw blocks whenever either protection setting is positive.

In quantized mode the target includes the integer payload and its scales and offsets. The actual transfer also includes protected raw blocks, which can occur at chunk boundaries. Measure bytes transferred and time to first token for full and partial CPU hits separately. Check answer quality and time per output token before increasing compression.

## FAQs

### Why is there no matching schema?

Check both ratios and all `tp_<rank>_pp_0` entries under `keys` and `values`. The example checkpoint contains 8, 16 and 32. The connector's default target of 20 would require another schema.

### Why did the worker select the native codec?

The optional Triton implementation requires an eligible A2 layout and a successful comparison with the native implementation at startup. Other layouts use grouped CANN operations with the same CPU format. Check the startup warning if the comparison failed.

### How do I migrate an older configuration?

Remove `kvtc_fast_codec`, `kvtc_dequant_graph`, `kvtc_check_status` and `kvtc_overlap_load`. Use `kvtc_quantization` to select the representation. The worker manages overlapped loads automatically.
