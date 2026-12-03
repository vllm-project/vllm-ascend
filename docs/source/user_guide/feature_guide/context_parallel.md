# Context Parallel { #context-parallel-guide }

## Feature Introduction { #overview }

Context Parallel (CP) lets several Ascend NPUs share the work and memory needed for a long request. During **prefill**, the model processes the prompt and builds a key-value (KV) cache. During **decode**, it uses that cache to generate tokens.

| Feature | Prefill Context Parallel (PCP) | Decode Context Parallel (DCP) |
| --- | --- | --- |
| When to use it | Long prompts delay the first token. | Duplicate KV entries limit how many requests fit in memory. |
| How it works | Workers process different parts of the prompt. | Each worker stores KV entries for part of the sequence. |
| Expected benefit | Lower time to first token (TTFT) | Less KV memory per worker and potentially higher decode throughput |
| Extra NPUs | Required if other parallel settings stay fixed | None |
| Enable | Set `--prefill-context-parallel-size` above `1`. | Set `--decode-context-parallel-size` above `1`. |

Both sizes default to `1` (disabled).

### Working Principle

Each worker in the examples runs on one NPU. Its number within a group is called its *rank*. The diagram shows how each mode handles an 8,000-token prompt split into four equal chunks.

```text
Prompt order     [ A ] [ B ] [ C ] [ D ]

PCP = 2          Rank 0 processes A and D
                 Rank 1 processes B and C

DCP = 2          Rank 0 stores KV for about 4,000 token positions
                 Rank 1 stores KV for the remaining positions
```

1. **Prefill.** Later tokens attend to more preceding tokens. PCP pairs early and late chunks to balance the work.
2. **Decode.** DCP distributes the cached tokens across workers. Each worker computes attention over its local share. The workers combine the results to generate the next token.

With PCP alone, each rank keeps the full sequence for its local attention heads. On supported models, decode requests are distributed across PCP ranks. Each request is handled by one rank per step. With PCP and DCP together, ranks work on the same decode requests and each uses its share of the cache.

See the [vLLM deployment guide](https://docs.vllm.ai/en/latest/serving/context_parallel_deployment/) and the [Ascend design](../../developer_guide/Design_Documents/context_parallel.md) for details.

### Usage Scenarios { #supported-scenarios }

Tensor parallelism (TP) splits model weights across workers. All three examples use `TP=2` on one host. If you have two NPUs, start with the standalone DCP example after [preparing the environment](#environment-preparation).

| Goal | Example model | PCP | DCP | NPUs |
| --- | --- | --- | --- | --- |
| [Reduce prefill time](#standalone-pcp) | Qwen3-8B | 2 | 1 | 4 |
| [Reduce KV duplication](#standalone-dcp-pcp1) | DeepSeek-V2-Lite | 1 | 2 | 2 |
| [Combine PCP and DCP](#combining-pcp-and-dcp) | DeepSeek-V2-Lite | 2 | 4 | 4 |

For larger deployments, the total worker count is `DP × PP × TP × PCP`, where DP is the number of data parallel replicas and PP is the number of pipeline stages. DCP reuses TP workers, PCP workers, or both.

### Constraints and Limitations { #constraints }

Check [Supported Models](../support_matrix/supported_models.md) for your model and device before choosing the group sizes.
See [Advanced Usage](#advanced-usage) for speculative decoding and separate prefill and decode engines.

#### Prefill Context Parallel { #prefill-context-parallel }

- PCP supports prefix caching, chunked prefill, and sequence parallelism on the [listed attention backends](#pcp-compatibility).
- Encoder-decoder models and LoRA are unsupported.
- Use eager execution or a supported graph mode (`PIECEWISE`, `FULL_AND_PIECEWISE`, or `FULL_DECODE_ONLY`). PCP does not support `FULL`. For GLM-5.3-Flash and Kimi-K3.1-Pro with Kimi Delta Attention (KDA), the documented graph mode is `FULL_DECODE_ONLY`.

#### Decode Context Parallel { #decode-context-parallel }

DCP supports multi-head latent attention (MLA) and sparse flash attention (SFA). Both allow eager and graph execution, prefix caching, chunked prefill, and PCP.

!!! warning "Keep DCP=1 for GQA and MQA targets"

    vLLM Ascend removed DCP support for grouped-query attention (GQA) and multi-query attention (MQA) targets. See [RFC #21305](https://github.com/vllm-project/vllm-ascend/issues/21305).

##### Valid DCP group sizes

When `DCP > 1`, use the column that matches your PCP setting.

| Target | Standalone DCP (`PCP=1`) | Combined PCP and DCP (`PCP > 1`) |
| --- | --- | --- |
| MLA | DCP must divide TP evenly. | `DCP = PCP` or `DCP = PCP × TP` |
| SFA | `DCP = TP` | `DCP = PCP` or `DCP = PCP × TP` |

For DeepSeek sparse attention (DSA) in DeepSeek-V4 and V4.1, keep `DCP=1`. Their documented PCP configurations replicate the cache.

## Feature Usage { #usage }

### Environment Preparation

1. Follow the [installation guide](../../getting_started/installation.md#installation-hardware-software-stack) and [Quick Start](../../getting_started/quick_start.md) to prepare a Linux host. Use the model IDs below or replace them with local checkpoint paths.
2. Check the installed packages and [select enough free NPUs](../configuration/device_selection.md) for your example.

    ```bash
    python -m pip show vllm vllm-ascend
    npu-smi info
    ```

3. Open two Bash terminals in the same directory. Start one server in the first terminal. Use the second to [verify the result](#verifying-the-feature).

### Usage Example

Choose one command. For a quick check, the examples use eager execution (`--enforce-eager`) and cap the combined prompt and output length at 2,048 tokens. Increase `--max-model-len` for longer requests. See [Configuration Parameters](#configuration-parameters) for the CP settings and their defaults.

Each command uses the multiprocessing executor (`mp`) so you can check worker names in `cp.log`. Stop the server before trying another example. Each launch overwrites the log.

<a id="prefill-context-parallel_1"></a>

#### Standalone PCP

Use four NPUs. Two TP groups process different parts of the prompt on Qwen3-8B (GQA). DCP defaults to `1`.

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

Use two NPUs. The two TP workers share the KV cache for DeepSeek-V2-Lite (MLA). PCP defaults to `1`.

```bash
vllm serve deepseek-ai/DeepSeek-V2-Lite \
    --host 127.0.0.1 --port 8000 --served-model-name cp-demo \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 \
    --decode-context-parallel-size 2 \
    --max-model-len 2048 --enforce-eager 2>&1 | tee cp.log
```

#### Combined PCP and DCP { #combining-pcp-and-dcp }

Use four NPUs. Two TP groups split prefill work. All four workers share the KV cache. To share the cache within pairs instead, change DCP to `2`.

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

1. Wait for `Application startup complete`. In the second terminal, check the worker names in the startup log.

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

    Expect `HTTP 200` and generated text in `choices[0].text`. The rank labels confirm the parallel layout. The response confirms that inference works.

### Advanced Usage

#### PCP compatibility

Use this table when adding speculative decoding or separating prefill and decode (P/D) across engines. The MLAPO column shows support for [model layer-wise adaptive parallel optimization](../configuration/additional_config.md). The connector names are explained under [KV-cache transfer](#kv-cache-transfer).

| Attention backend | MLAPO | Draft methods | P/D connectors |
| --- | --- | --- | --- |
| MLA | Supported | MTP | V1, V2 |
| GQA | Not applicable | Eagle3 | V1, V2 |
| SFA | Supported | MTP, DSpark | V1, V2 |
| DeepSeek-V4 DSA | Not applicable | MTP, DSpark | Hybrid, V2 |
| DeepSeek-V4.1 DSA | Not applicable | DSpark | Hybrid, V2 |
| KDA + SFA/KPool (GLM-5.3-Flash) | Unverified | MTP | V2 |
| KDA + SFA (Kimi-K3.1-Pro) | Unverified | DSpark | V2 |

#### PCP with speculative decoding { #speculative-decoding }

A draft model proposes tokens and the target model verifies them. Configure PCP only on the target. Each PCP rank runs a copy of the draft with logical `PCP=1`. With PCP alone, the rank handling a decode request also verifies its draft tokens. A GQA draft paired with a DCP target keeps its usual TP layout and runs with `DCP=1`.

Use a fixed draft length. PCP does not support adaptive verification. Dynamic draft lengths are unverified with PCP, and DCP rejects `num_speculative_tokens_per_batch_size`.

For other methods, see [Speculative Decoding](speculative_decoding.md). DFlash and DFlash2 also replicate the draft. For these two methods, keep expert parallel load balancing (EPLB) disabled when `TP=1` and `DP=1`. DFlash2 combines the target model's vocabulary scores across PCP and TP before selecting the top candidates.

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

Multi-token prediction (MTP) requires a checkpoint with trained MTP weights. This example runs GLM-4.7-Flash on four Ascend A3 NPUs. It uses the model's default BF16 precision and disables MLAPO.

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

For either method, you can replace `--enforce-eager` with `--compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}'` if the model supports that graph mode.

#### KV-cache transfer

**P/D disaggregation.** Enable PCP only on the prefill engine (`kv_producer`). Keep `PCP=1` on the decode engine (`kv_consumer`). Follow the [Mooncake deployment guide](../../tutorials/features/pd_disaggregation_mooncake_single_node.md) and choose a connector from the [compatibility table](#pcp-compatibility).

- **V1** (`MooncakeConnectorV1`) cannot combine PCP with PP.
- **V2** (`MooncakeConnectorV2`) supports PCP with PP on [supported models](pipeline_parallel.md).
- **Hybrid** (`MooncakeHybridConnector`) cannot combine PCP with PP and requires `DCP=1`.

**KV pooling.** PCP supports non-layerwise pooling on all listed backends with `AscendStoreConnector`. Additional restrictions apply to the following configurations.

- [Mooncake block-key layerwise pooling](mooncake_layerwise_adaptation_and_optimization.md#decode-context-parallelism-dcp) supports PCP or DCP separately. Match TP, PP, PCP, DCP, and PP layer partitions on both sides. For DCP, leave `--prefix-match-unit` unset. Every cache group must scale its block size with DCP, and the smallest block size must divide all others. This excludes unscaled sliding-window, recurrent/align-state, and circular-buffer groups. Hybrid DCP is experimental.
- [KVPP](kvpp.md) requires `DCP=1`. For Mooncake layerwise pooling with PCP, set `backend="mooncake"`, `use_layerwise=true`, and `load_async=false`.

**DCP interleave size.** This controls how many consecutive KV tokens go to one rank before switching to the next. For P/D or pooling, omit `--cp-kv-cache-interleave-size` and `--dcp-kv-cache-interleave-size` so vLLM Ascend uses the final KV block size. This also applies when combining PCP and DCP.

For manual configuration, set `--cp-kv-cache-interleave-size` to the final block size. For example, the [GLM-5.2 deployment](../../tutorials/models/GLM5.2.md#52-1m-context-configuration) uses `TP=8, PCP=1, DCP=8` with `--block-size 128 --cp-kv-cache-interleave-size 128`. Kimi K3.1 with FP8 KV cache and Mooncake pull also accepts a smaller value that divides the final block size and is a positive multiple of the kernel block size.

??? example "Run standalone DCP with a Mooncake pool (four NPUs)"

    1. Complete the [Mooncake setup](kv_cache_pool_ascend_store.md#scenario-1-mooncake-backend). Start the store and export `MOONCAKE_CONFIG_PATH` in both serving terminals.

        On Ascend A3 with HCCS and FabricMem support, also run these commands in both terminals before starting the servers.

        ```bash
        export ACL_OP_INIT_MODE=1
        export ASCEND_ENABLE_USE_FABRIC_MEM=1
        ```

    2. Use the following settings in the first terminal.

        ```bash
        export ASCEND_RT_VISIBLE_DEVICES=0,1
        PORT=8000
        ```

    3. In the second terminal, select two other NPUs. Adjust the device IDs for your host.

        ```bash
        export ASCEND_RT_VISIBLE_DEVICES=2,3
        PORT=8001
        ```

    4. Run the same command in both terminals. Both instances can read and write the pool. The port number also gives each instance a distinct local lookup socket.

        ```bash
        export PYTHONHASHSEED=0
        KV_CONFIG=$(cat <<EOF
        {
          "kv_connector": "AscendStoreConnector",
          "kv_role": "kv_both",
          "kv_connector_extra_config": {
            "backend": "mooncake",
            "lookup_rpc_port": "$PORT",
            "use_layerwise": false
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

    5. Wait for both servers to start. In a third terminal, send a long prompt to port `8000` and allow the connector to store the KV blocks.

        ```bash
        payload=$(python -c 'import json; print(json.dumps({"model":"cp-demo", "prompt":"Shared context for this example. " * 128, "max_tokens":8}))')
        curl -fsS http://127.0.0.1:8000/v1/completions \
            -H 'Content-Type: application/json' -d "$payload"
        ```

    6. Check external hits on port `8001`, repeat the request there, and check again.

        ```bash
        curl -fsS http://127.0.0.1:8001/metrics | grep '^vllm:external_prefix_cache_hits_total'
        curl -fsS -w '\n' http://127.0.0.1:8001/v1/completions \
            -H 'Content-Type: application/json' -d "$payload"
        curl -fsS http://127.0.0.1:8001/metrics | grep '^vllm:external_prefix_cache_hits_total'
        ```

        Both requests should return text. An increase in the counter confirms reuse from the shared pool. Use a fresh prefix for each comparison so the second instance cannot serve it from its local cache.

## Configuration Parameters

Use the [PCP settings](#pcp-settings), the [DCP settings](#dcp-settings), or both. [Shared settings](#shared-settings) apply to either mode.

Pass options that start with `--` directly to `vllm serve`. Pass Ascend keys through [`--additional-config`](../configuration/additional_config.md), for example `--additional-config '{"enable_pcp_o_proj_weight_sharding":false}'`.

### PCP settings

| Parameter | Type | Default | Required | Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--prefill-context-parallel-size` (`-pcp`) | int | `1` | To enable PCP | Positive integer | Set above `1` to split prompt processing across workers. |
| `enable_pcp_embedding_lmhead_weight_sharding` | bool | `true` | No | `true`, `false` | Splits embedding and LM head weights across TP and PCP workers on all supported backends. Incompatible with batch-sharded sampling. |
| `enable_pcp_o_proj_weight_sharding` | bool | `true` | No | `true`, `false` | Splits SFA `o_proj` or DSA `wo_a` and `wo_b` weights. Unsupported weight methods or partitions disable sharding with a warning. Other backends ignore this setting. |
| `multistream_dsv4_dsa_overlap` | bool | `true` | No | `true`, `false` | During DeepSeek-V4 prefill, workers with queries can project them while preparing the KV cache. |

### DCP settings

| Parameter | Type | Default | Required | Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--decode-context-parallel-size` (`-dcp`) | int | `1` | To enable DCP | `1` or a [valid group size](#valid-dcp-group-sizes) | Set above `1` to distribute cached token positions across workers. |
| `--cp-kv-cache-interleave-size` | int | Unset | No | Positive divisor of the block size | Number of consecutive tokens assigned to one rank before switching to the next. Dense MLA without KV transfer normally uses `1`. SFA and [KV transfer](#kv-cache-transfer) normally use the block size. |
| `--dcp-kv-cache-interleave-size` | int | `1` | No | Positive divisor of the block size | Legacy option. With DCP and KV transfer, values above `1` override `--cp-kv-cache-interleave-size`. |
| `--dcp-comm-backend` | str | Model default or `ag_rs` | No | `ag_rs`, `a2a` | Selects the upstream communication backend. Native Ascend MLA and SFA use a fused all-to-all merge. |
| `--dcp-q-replicate` / `--no-dcp-q-replicate` | bool | Model default or off | No | on, off | Replicates query projection weights to avoid gathering queries. Requires standalone DCP, a supported dense MLA model, and LoRA disabled. |
| `sfa_dcp_force_tmajor_restore` | bool | `false` | No | `true`, `false` | Diagnostic option for SFA. Forces gathered queries into token-major layout. |

### Shared settings

| Parameter | Type | Default | Required | Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--tensor-parallel-size` (`-tp`) | int | `1` | For standalone DCP | Positive integer supported by the model | Workers per TP group. Standalone DCP requires at least two. |
| `--block-size` | int | Backend default | No | Positive size supported by the backend | Number of tokens in a physical KV cache block. |

In the Python `LLM` API, set `prefill_context_parallel_size`, `decode_context_parallel_size`, and `tensor_parallel_size` for PCP, DCP, and TP respectively.

With `--data-parallel-multi-port-external-lb`, allocate `TP × PP × PCP` devices per local DP rank. If you use `--device-ids`, list the devices for every local rank in assignment order.

## FAQs

For general setup issues, see the [public FAQ](../../faqs.md).

### Why does startup reject my DCP size?

With `TP=4` and `PCP=1`, `DCP=2` is valid for MLA. On an SFA model, the same settings produce this startup error.

```text
Assertion failed, DCP for SFA with replicated indexer is only supported when
dcp_size(2) is pcp_size(1) or tp_size(4) * pcp_size(1) (4).
```

For standalone SFA, set DCP equal to TP. In this example, use `--decode-context-parallel-size 4`. To disable DCP, set it to `1`. For other configurations, check [Valid DCP group sizes](#valid-dcp-group-sizes).

### Why does KV transfer report an interleave mismatch?

In the [Mooncake pool example](#kv-cache-transfer), adding `--cp-kv-cache-interleave-size 64` with `--block-size 128` produces this startup error.

```text
Value error, DCP with P/D disaggregation or KV pooling requires the interleave size
to match the KV cache block size. Got interleave=64, block_size=128.
```

Remove `--cp-kv-cache-interleave-size` and the legacy `--dcp-kv-cache-interleave-size`, then restart the server. vLLM Ascend selects the final block size automatically. If you need an explicit value, use `--cp-kv-cache-interleave-size 128` in this example and leave the legacy flag unset.
