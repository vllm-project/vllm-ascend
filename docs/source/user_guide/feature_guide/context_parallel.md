# Context Parallel { #context-parallel-guide }

## Feature Introduction { #overview }

Context parallelism (CP) distributes a long request across Ascend NPUs. Use **prefill context parallelism (PCP)** to reduce time to first token or **decode context parallelism (DCP)** to reduce key-value (KV) cache duplication. Supported models can use both.

### Working Principle

During prefill, workers process the prompt and build the KV cache. During decode, they use the cache to generate tokens. The diagram shows two workers (ranks 0 and 1) processing a prompt in each mode.

```text
Prompt order     [ A ] [ B ] [ C ] [ D ]

PCP = 2          Rank 0 processes A and D
                 Rank 1 processes B and C

DCP = 2          Rank 0 stores KV for about half the token positions
                 Rank 1 stores KV for the remaining positions
```

- **PCP** pairs early and late chunks to balance attention work. Later tokens attend to more preceding tokens. With PCP alone, each worker retains the full sequence for its local attention heads.
- **DCP** splits the cache along the sequence. Workers compute attention over their local KV entries and combine the results.

See the [Ascend design](../../developer_guide/Design_Documents/context_parallel.md) for the worker layout and communication steps.

### Usage Scenarios { #supported-scenarios }

Choose an example based on your workload and model. All three use tensor parallelism (`TP=2`) on one host.

| Goal | Example model | PCP | DCP | NPUs |
| --- | --- | --- | --- | --- |
| [Reduce prefill time](#standalone-pcp) | Qwen3-8B | 2 | 1 | 4 |
| [Reduce KV duplication](#standalone-dcp-pcp1) | DeepSeek-V2-Lite | 1 | 2 | 2 |
| [Reduce both prefill time and KV duplication](#combining-pcp-and-dcp) | DeepSeek-V2-Lite | 2 | 4 | 4 |

With one worker per NPU, the total device count is `DP × PP × TP × PCP`, where DP is the number of data parallel replicas and PP is the number of pipeline stages. DCP reuses these devices.

### Constraints and Limitations { #constraints }

Check [Supported Models](../support_matrix/supported_models.md) for your model and hardware. Set `--prefill-context-parallel-size` or `--decode-context-parallel-size` above `1` to enable the corresponding mode. Both default to `1` (disabled).

#### Prefill Context Parallel { #prefill-context-parallel }

- Use eager execution or a [supported graph mode](#pcp-compatibility). The `FULL` graph mode is unsupported.
- PCP does not support encoder-decoder models or LoRA.
- For Kimi Delta Attention (KDA), the head count must be divisible by `TP × PCP`.
- For Qwen3.8-Flash-Next, keep `DCP=1`. Both the GDN key and value head counts must be divisible by `TP × PCP`.

#### Decode Context Parallel { #decode-context-parallel }

DCP supports multi-head latent attention (MLA) and sparse flash attention (SFA). For hybrid models, check [DCP compatibility](#dcp-compatibility).

Keep `DCP=1` for grouped-query attention (GQA), multi-query attention (MQA), and DeepSeek sparse attention (DSA) in DeepSeek-V4 and V4.1.

##### DCP group sizes { #valid-dcp-group-sizes }

<a id="combined-pcp-and-dcp"></a>

For `DCP>1`, choose a group size based on the attention backend.

| Backend | Standalone DCP (`PCP=1`) | PCP and DCP in the same engine (`PCP>1`) |
| --- | --- | --- |
| MLA | Any divisor of TP greater than 1 | `PCP` or `PCP × TP` |
| SFA | `TP` | `PCP` or `PCP × TP` |

For example, with `TP=2` and `PCP=2`, choose `DCP=2` to split the cache between pairs of workers or `DCP=4` to split it across all four.

## Feature Usage { #usage }

### Environment Preparation

[Install vLLM Ascend](../../getting_started/installation.md#installation-hardware-software-stack) and [select the NPUs](../configuration/device_selection.md) for your example. You can replace the model ID with a local checkpoint path.

### Usage Example

Run one command at a time. The examples use eager execution and log worker names to `cp.log`. For longer requests, increase `--max-model-len` to cover both input and output tokens.

<a id="prefill-context-parallel_1"></a>

#### Standalone PCP

Use four NPUs to split the Qwen3-8B prompt across two TP groups.

```bash
vllm serve Qwen/Qwen3-8B \
    --host 127.0.0.1 --port 8000 --served-model-name cp-demo \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 \
    --prefill-context-parallel-size 2 \
    --max-model-len 2048 --enforce-eager 2>&1 | tee cp.log
```

<a id="decode-context-parallel_1"></a>

#### Standalone DCP { #standalone-dcp-pcp1 }

Use two NPUs to split the DeepSeek-V2-Lite KV cache within one TP group.

```bash
vllm serve deepseek-ai/DeepSeek-V2-Lite \
    --host 127.0.0.1 --port 8000 --served-model-name cp-demo \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 \
    --decode-context-parallel-size 2 \
    --max-model-len 2048 --enforce-eager 2>&1 | tee cp.log
```

#### Combined PCP and DCP { #combining-pcp-and-dcp }

Use four NPUs for both prefill and KV cache sharding.

```bash
vllm serve deepseek-ai/DeepSeek-V2-Lite \
    --host 127.0.0.1 --port 8000 --served-model-name cp-demo \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 \
    --prefill-context-parallel-size 2 \
    --decode-context-parallel-size 4 \
    --max-model-len 2048 --enforce-eager 2>&1 | tee cp.log
```

### Verifying the Feature

1. After the server starts, open another terminal in the same directory and check the worker ranks.

    ```bash
    grep -oE 'Worker(_[[:alnum:]]+)+' cp.log | sort -u
    ```

    Look for these labels across the worker names.

    | Example | Expected rank labels |
    | --- | --- |
    | Standalone PCP | `_PCP0` and `_PCP1` |
    | Standalone DCP | `_DCP0` and `_DCP1` |
    | Combined, `DCP=4` | Both PCP labels and `_DCP0` through `_DCP3` |

2. Send a request to confirm that the server generates tokens.

    ```bash
    curl -sS -w '\nHTTP %{http_code}\n' http://127.0.0.1:8000/v1/completions \
        -H 'Content-Type: application/json' \
        -d '{"model":"cp-demo","prompt":"The capital of France is","max_tokens":16,"temperature":0}'
    ```

    Expect `HTTP 200` and generated text in `choices[0].text`.

### Advanced Usage

Both PCP and DCP support eager execution, chunked prefill, and prefix caching on the backends listed below. For hybrid models, use the model-specific row.

In both tables, **P/D connector** identifies the Mooncake connector for prefill/decode disaggregation. See [KV-cache transfer](#kv-cache-transfer) for connector names and setup.

#### PCP compatibility

PCP also supports sequence parallelism and non-layerwise [KV pooling](#kv-cache-transfer) with `AscendStoreConnector`.

For rows marked **Multiple**, choose a mode supported by your model from `PIECEWISE`, `FULL_AND_PIECEWISE`, and `FULL_DECODE_ONLY`.

| Attention backend | Graph modes | Speculative decoding | [P/D connector](#kv-cache-transfer) |
| --- | --- | --- | --- |
| MLA | Multiple | MTP | V1, V2 |
| GQA | Multiple | Eagle3 | V1, V2 |
| SFA | Multiple | MTP, DSpark | V1, V2 |
| DSA (DeepSeek-V4) | Multiple | MTP, DSpark | Hybrid, V2 |
| DSA (DeepSeek-V4.1) | Multiple | DSpark | Hybrid, V2 |
| KDA + SFA/KPool (GLM-5.3-Flash) | `FULL_DECODE_ONLY` | MTP | V2 |
| KDA + MLA (Kimi-K3) | `FULL_DECODE_ONLY` | DSpark | V2 |
| KDA + SFA (Kimi-K3.1-Pro) | `FULL_DECODE_ONLY` | DSpark | V2 |
| GDN + QSA + PLE (Qwen3.8-Flash-Next) | `FULL_DECODE_ONLY` | MTP | V2 |

[Model layer-wise adaptive parallel optimization](../configuration/additional_config.md) (MLAPO) is supported for MLA and SFA. It is unverified for the KDA models above and does not apply to the other rows.

#### DCP compatibility

For standalone DCP, check [Supported Models](../support_matrix/supported_models.md) for the graph modes and speculative decoding methods available for your model. When combining PCP and DCP, also apply the [PCP graph restrictions](#pcp-compatibility).

| Attention backend | Graph modes | Speculative decoding | [P/D connector](#kv-cache-transfer) | [PCP + DCP](#combined-pcp-and-dcp) |
| --- | --- | --- | --- | --- |
| MLA | Model-specific | Model-specific | V1, V2 | Supported |
| SFA | Model-specific | Model-specific | V1, V2 | Supported |
| KDA + MLA (Kimi-K3) | `FULL_DECODE_ONLY` | DSpark | V2 | Unverified |
| KDA + SFA (Kimi-K3.1-Pro) | `FULL_DECODE_ONLY` | DSpark | V2 | Supported |

**Unverified** means the combination has no recorded system validation.

#### Speculative decoding { #speculative-decoding }

Use a fixed draft length. PCP does not support adaptive verification. With DCP, omit `num_speculative_tokens_per_batch_size`. A GQA draft can run with `DCP=1` while the target uses DCP.

For DFlash and DFlash2, disable expert parallel load balancing when `TP=1` and `DP=1`. See [Speculative Decoding](speculative_decoding.md) for method-specific settings.

##### Eagle3 with GQA

This four-NPU example adds a [matching Eagle3 draft](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.eagle3) to the standalone PCP example.

```bash
vllm serve Qwen/Qwen3-8B \
    --host 127.0.0.1 --port 8000 --served-model-name cp-demo \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 --prefill-context-parallel-size 2 \
    --enable-chunked-prefill \
    --speculative-config '{"method":"eagle3","model":"RedHatAI/Qwen3-8B-speculator.eagle3","draft_tensor_parallel_size":2,"num_speculative_tokens":3}' \
    --max-model-len 2048 --enforce-eager 2>&1 | tee cp.log
```

##### MTP with MLA

Use a checkpoint with trained multi-token prediction (MTP) weights. This example runs GLM-4.7-Flash on four Ascend A3 NPUs with MLAPO disabled.

```bash
vllm serve zai-org/GLM-4.7-Flash \
    --host 127.0.0.1 --port 8000 --served-model-name cp-demo \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 --prefill-context-parallel-size 2 \
    --enable-chunked-prefill \
    --speculative-config '{"method":"mtp","num_speculative_tokens":3}' \
    --additional-config '{"enable_mlapo":false}' \
    --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 8 \
    --enforce-eager 2>&1 | tee cp.log
```

#### KV-cache transfer

**P/D disaggregation.** Enable PCP only on the prefill engine (`kv_producer`). On the decode engine (`kv_consumer`), keep `PCP=1` and optionally enable DCP. See the [Mooncake deployment guide](../../tutorials/features/pd_disaggregation_mooncake_single_node.md).

| Connector | Can combine PCP with [pipeline parallelism](pipeline_parallel.md)? |
| --- | --- |
| V1 (`MooncakeConnectorV1`) | No |
| V2 (`MooncakeConnectorV2`) | Yes, on supported models |
| Hybrid (`MooncakeHybridConnector`) | No. Also requires `DCP=1`. |

**KV pooling.** Choose the configuration for your connector.

- [Mooncake block-key layerwise pooling](mooncake_layerwise_adaptation_and_optimization.md#decode-context-parallelism-dcp) supports PCP or DCP separately. Match TP, PP, PCP, DCP, and pipeline layer partitions across instances. With DCP, leave `--prefix-match-unit` unset.
- [KVPP](kvpp.md) requires `DCP=1`. For Mooncake layerwise pooling with PCP, set `backend="mooncake"`, `use_layerwise=true`, and `load_async=false`.

**DCP interleave size.** For P/D disaggregation or KV pooling, leave both interleave options unset. vLLM Ascend matches the interleave size to the final KV block size. If you set it manually, use that same size, as in the [GLM-5.2 example](../../tutorials/models/GLM5.2.md#52-1m-context-configuration).

Kimi K3.1 with FP8 KV cache and Mooncake pull also accepts a smaller interleave size that divides the final block size and is a positive multiple of the kernel block size.

??? example "Run standalone DCP with a Mooncake pool (four NPUs)"

    Start the [Mooncake store](kv_cache_pool_ascend_store.md#scenario-1-mooncake-backend) and export `MOONCAKE_CONFIG_PATH` in both serving terminals. On Ascend A3 with HCCS and FabricMem, also set `ACL_OP_INIT_MODE=1` and `ASCEND_ENABLE_USE_FABRIC_MEM=1` in both environments.

    Assign each server a separate pair of NPUs and a port.

    | Terminal | Run before starting the server |
    | --- | --- |
    | First | `export ASCEND_RT_VISIBLE_DEVICES=0,1 PORT=8000` |
    | Second | `export ASCEND_RT_VISIBLE_DEVICES=2,3 PORT=8001` |

    Run this command in both terminals.

    ```bash
    export PYTHONHASHSEED=0
    KV_CONFIG=$(cat <<EOF
    {
      "kv_connector": "AscendStoreConnector",
      "kv_role": "kv_both",
      "kv_connector_extra_config": {
        "backend": "mooncake", "lookup_rpc_port": "$PORT", "use_layerwise": false
      }
    }
    EOF
    )
    vllm serve deepseek-ai/DeepSeek-V2-Lite \
        --host 127.0.0.1 --port "$PORT" --served-model-name cp-demo \
        --tensor-parallel-size 2 --decode-context-parallel-size 2 \
        --block-size 128 --enable-prefix-caching \
        --kv-transfer-config "$KV_CONFIG" \
        --max-model-len 2048 --enforce-eager
    ```

    Once both servers are ready, use a third terminal to populate the pool on port `8000`. Send the same prompt to port `8001` and compare its external cache hits before and after the request.

    ```bash
    payload=$(python -c 'import json, uuid; print(json.dumps({"model":"cp-demo", "prompt":str(uuid.uuid4()) + " Shared context for this example. " * 128, "max_tokens":8}))')
    curl -fsS http://127.0.0.1:8000/v1/completions \
        -H 'Content-Type: application/json' -d "$payload"
    curl -fsS http://127.0.0.1:8001/metrics | grep '^vllm:external_prefix_cache_hits_total'
    curl -fsS -w '\n' http://127.0.0.1:8001/v1/completions \
        -H 'Content-Type: application/json' -d "$payload"
    curl -fsS http://127.0.0.1:8001/metrics | grep '^vllm:external_prefix_cache_hits_total'
    ```

    Both requests should return text. An increase in the counter confirms that the second server reused KV blocks from the pool.

## Configuration Parameters

Pass CLI options directly to `vllm serve`. Set Ascend-specific keys with [`--additional-config`](../configuration/additional_config.md), for example `--additional-config '{"enable_pcp_o_proj_weight_sharding":false}'`.

### PCP settings

| Parameter | Type | Default | Required | Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--prefill-context-parallel-size` (`-pcp`) | int | `1` | To enable PCP | Positive integer | Set above `1` to split prompt processing across workers. |
| `enable_pcp_embedding_lmhead_weight_sharding` | bool | `true` | No | `true`, `false` | Splits embedding and LM head weights across TP and PCP workers on all supported backends. Incompatible with batch-sharded sampling. |
| `enable_pcp_o_proj_weight_sharding` | bool | `true` | No | `true`, `false` | Shards supported SFA and DSA output projection weights. |
| `multistream_dsv4_dsa_overlap` | bool | `true` | No | `true`, `false` | Overlaps query projection with KV cache preparation during DeepSeek-V4 prefill. |

### DCP settings

| Parameter | Type | Default | Required | Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--decode-context-parallel-size` (`-dcp`) | int | `1` | To enable DCP | See [group sizes](#valid-dcp-group-sizes) | Set above `1` to split the KV cache across workers. |
| `--cp-kv-cache-interleave-size` | int | Unset | No | Backend-dependent | Consecutive tokens assigned to each worker. For dense MLA without KV transfer, use a positive divisor of the block size (usually `1`). SFA and [KV transfer](#kv-cache-transfer) normally require the block size. |
| `--dcp-comm-backend` | str | Model default or `ag_rs` | No | `ag_rs`, `a2a` | Selects the upstream communication backend. Native Ascend MLA and SFA use a fused all-to-all merge. |
| `--dcp-q-replicate` / `--no-dcp-q-replicate` | bool | Model default or off | No | on, off | Replicates query projection weights to avoid gathering queries. Requires standalone DCP, a supported dense MLA model, and LoRA disabled. |

The legacy `--dcp-kv-cache-interleave-size` overrides `--cp-kv-cache-interleave-size` when set above `1` with DCP and KV transfer. Omit the legacy option in new configurations.

For SFA diagnostics, set `sfa_dcp_force_tmajor_restore` to `true` in `--additional-config` to restore gathered queries to token-major order. The default is `false`.

### Shared settings

| Parameter | Type | Default | Required | Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--tensor-parallel-size` (`-tp`) | int | `1` | For standalone DCP | Positive integer supported by the model | Workers per TP group. Standalone DCP requires at least two. |
| `--block-size` | int | Backend default | No | Positive size supported by the backend | Number of tokens in a physical KV cache block. |

In the Python `LLM` API, set `prefill_context_parallel_size`, `decode_context_parallel_size`, and `tensor_parallel_size` for PCP, DCP, and TP respectively.

With `--data-parallel-multi-port-external-lb`, allocate `TP × PP × PCP` devices per local DP rank. If you use `--device-ids`, list the devices for every local rank in assignment order.

## FAQs

### Why does startup reject my DCP size?

Check the [DCP group sizes](#valid-dcp-group-sizes) for your backend. With `TP=4` and `PCP=1`, MLA accepts `DCP=2` or `4`. SFA requires `--decode-context-parallel-size 4`.

### Why does KV transfer report an interleave mismatch?

Remove `--cp-kv-cache-interleave-size` and `--dcp-kv-cache-interleave-size`, then restart the server. For example, if the error reports `interleave=64, block_size=128`, automatic selection uses `128`.
