# Pipeline Parallelism

Pipeline Parallelism (PP) partitions a model's Transformer hidden layers into
consecutive pipeline stages. Each stage is executed by one Tensor Parallelism (TP)
group, or by one worker when the TP size is `1`, and sends intermediate
activations to the next stage. For example, `--pipeline-parallel-size 2`
divides the hidden layers between two pipeline stages.

Input tokens → PP stage 0 (earlier hidden layers) → intermediate activations →
PP stage 1 (later hidden layers, final norm, LM head, and sampling) → output
tokens.

This guide uses the following terms:

| Term | Meaning |
| --- | --- |
| PP stage | A logical partition containing a consecutive range of model layers. |
| PP rank | A worker's stage index within its PP communication group. Workers with the same stage index and different TP ranks jointly execute one stage. |
| TP group | The workers that apply TP together within one PP stage. |
| Node | A physical server. One node can contain multiple PP stages or TP groups. |

!!! note

    Not every model implementation supports PP. Before deployment, check the
    **Pipeline Parallel** column in [Supported Models](../support_matrix/supported_models.md).

For a first deployment, begin with **Quick Start**. Before production, review
**Configure Layer Partitioning** and the compatibility limitations. Use the
advanced scenarios and performance analysis when the deployment needs
additional features or tuning.

## Quick Start

The following examples show the minimum options for starting a basic PP
deployment. Review the topology, compatibility, and performance sections
before using the configuration in production.

### Before You Begin

Verify the following before starting the service:

- The visible NPU count satisfies the selected TP/PP/DP topology.
- All nodes use the same vLLM, vLLM Ascend, model weights, and Python environment.
- All nodes can access the same model path or equivalent local copies.
- For an MP deployment, every node can reach the head node's master address
  and port.
- HCCL and, for a Ray deployment, the Ray resource view are healthy.

For multi-node PP, we recommend a low-latency host network with a link speed
**greater than 50 Gbit/s** on each node. Slower links can still work, but
delays in exchanging tensor metadata over Gloo can stall the next pipeline
stage even when the NPU interconnect is fast.

On each node, set `GLOO_SOCKET_IFNAME` to the local high-speed interface
before starting vLLM or Ray.

??? tip "Check the network interface and link speed"

    For container deployments, the following steps assume host networking.

    1. In the vLLM runtime environment, find the network interface
        (`Iface`) for the peer node's IPv4 subnet.

        ```bash
        route -n
        ```

    2. For a physical interface, skip to step 3. For a VLAN, run the
        following command on the host with sufficient privileges.
        The third column lists the VLAN's parent interface.

        ```bash
        cat /proc/net/vlan/config
        ```

    3. On the host, replace `<physical_interface>` with the physical
        interface name (the parent for a VLAN) and check its link speed and state.

        ```bash
        cat /sys/class/net/<physical_interface>/{speed,operstate}
        ```

        An active 200 Gbit/s link shows `200000` (Mbit/s) and `up`.

    Set `GLOO_SOCKET_IFNAME` to the interface identified in step 1,
    even if it is a VLAN.

### Single-Node Deployment

The following example demonstrates the minimum PP syntax on two NPUs. Use this
topology only when layer partitioning is required:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1

vllm serve /path/to/model \
    --tensor-parallel-size 1 \
    --pipeline-parallel-size 2 \
    --trust-remote-code
```

Increase `--tensor-parallel-size` when each stage should use a TP group. For
example, `TP4 PP2` requires eight visible NPUs.

### Two-Node Deployment with Multiprocessing

The multiprocessing (MP) backend can start a PP deployment across two nodes
without a Ray cluster. The following example uses two 8-NPU nodes, keeps TP
inside each node, and places one PP stage on each node. Replace
`<HEAD_NODE_IP>` with an address that the worker node can reach and
`<MASTER_PORT>` with an unused TCP port. Use the same values on both nodes.

On the head node, use node rank `0`:

```bash
vllm serve /path/to/model \
    --distributed-executor-backend mp \
    --tensor-parallel-size 8 \
    --pipeline-parallel-size 2 \
    --nnodes 2 \
    --node-rank 0 \
    --master-addr <HEAD_NODE_IP> \
    --master-port <MASTER_PORT> \
    --trust-remote-code
```

On the worker node, use node rank `1` and add `--headless`:

```bash
vllm serve /path/to/model \
    --distributed-executor-backend mp \
    --tensor-parallel-size 8 \
    --pipeline-parallel-size 2 \
    --nnodes 2 \
    --node-rank 1 \
    --master-addr <HEAD_NODE_IP> \
    --master-port <MASTER_PORT> \
    --headless \
    --trust-remote-code
```

Only the head node starts the API server. Both nodes must use identical model,
TP, PP, `--nnodes`, `--master-addr`, and `--master-port` values. Assign each
node a unique `--node-rank` from `0` to `--nnodes - 1`, and set the required
HCCL and communication environment variables before running either command.

### Multi-Node Deployment with Ray

After starting the Ray cluster, run `vllm serve` on the head node. For two
8-NPU nodes, keep TP inside each node and use PP between the nodes:

```bash
vllm serve /path/to/model \
    --distributed-executor-backend ray \
    --tensor-parallel-size 8 \
    --pipeline-parallel-size 2 \
    --trust-remote-code
```

Start Ray only after setting the required communication environment variables
on every node. The complete cluster setup is documented in
[Ray Distributed](../../tutorials/features/ray.md).

## When to Use PP

PP is useful in the following situations:

- A model does not fit in one TP group and must be divided further by layer.
- A multi-node deployment should keep high-frequency TP collectives inside each
  node while sending activations between nodes through PP.
- A Prefill node in a P/D-disaggregated deployment needs more devices for model
  capacity or long-context prefill.

PP also introduces activation transfers between stages and pipeline bubbles. Use a TP-only deployment as the baseline when the model fits in one node, then add PP when model capacity or the network topology requires it.

| Deployment goal | Recommended starting point |
| --- | --- |
| The model fits in one node | Start with TP only and benchmark before adding PP. |
| The model spans multiple nodes | Use TP within a node and PP across nodes. |
| Multiple serving replicas are required | Build one TP/PP replica first, then add DP only on a supported model, operator, and network topology. |

## Model Support for PP

A model can run with `--pipeline-parallel-size > 1` only when its implementation exposes the `SupportsPP` interface (the upstream marker in `vllm.model_executor.models.interfaces`). The interface declares that the model implementation can:

- Split its Transformer decoder layers into per-stage `[start_layer, end_layer)` ranges.
- Skip layers that fall outside its own range.
- Send and receive the intermediate activations exchanged at stage boundaries.

Models without this marker reject PP at startup, so checking support is mechanical: inspect the model class (or one of its parents) for `SupportsPP`, or check the **Pipeline Parallel** column in [Supported Models](../support_matrix/supported_models.md) for the validated per-model status on Ascend.

Model families with `SupportsPP` implementations on Ascend:

| Model family | Variants with `SupportsPP` implementations |
| --- | --- |
| DeepSeek-V4 | Text, multimodal, and MTP-drafter variants (Ascend implementation) |
| DeepSeek-V4.1 | Text and multimodal variants (Ascend implementation) |
| GLM-5.2 | Text variant (Ascend implementation) |
| MiniMax-M3 | Sparse text and multimodal variants (Ascend implementation) |
| Qwen3.6 | Dense text and MoE variants (upstream implementation) |
| Kimi K3 | Text and multimodal variants (upstream implementation with an Ascend adapter) |

All other models use their upstream implementation, and when that
implementation inherits `SupportsPP`, PP behaves the same way on Ascend.
Note that speculative-decoding drafters are never partitioned across PP
stages even when they carry the `SupportsPP` marker; they run on the last
stage as described in [PP with Speculative Decoding](#pp-with-speculative-decoding).

## Configure Layer Partitioning

Layer partitioning determines which range of target-model hidden layers each PP
stage executes. If the target model has `N` hidden layers and the PP size is
`P`, the stage selected by PP rank `i` uses a half-open interval:

```text
PP rank i: [start_layer_i, end_layer_i)
```

Only the target model's Transformer hidden layers participate in this
partitioning.

### Automatic Partitioning

By default, vLLM distributes hidden layers as evenly as possible. When the layer
count is not divisible by the PP size, vLLM assigns the remaining layers
starting from the second-to-last stage and proceeding toward lower PP ranks.
This avoids adding more hidden layers to the last stage, which normally also
runs the final norm, LM head, logits, and sampling. With more than two stages,
small remainders are placed on middle stages to reduce pressure on the input
and output stages.

For a target model with 61 hidden layers:

```text
PP2: [31, 30]
PP rank 0: [0, 31)
PP rank 1: [31, 61)

PP4: [15, 15, 16, 15]
PP rank 0: [0, 15)
PP rank 1: [15, 30)
PP rank 2: [30, 46)
PP rank 3: [46, 61)
```

Use automatic partitioning first. Customize it only when measurements show a
stage-level memory or latency imbalance.

### Custom Partitioning

Set `VLLM_PP_LAYER_PARTITION` to the number of target hidden layers executed by
each PP stage, in PP-rank order:

```bash
export VLLM_PP_LAYER_PARTITION="32,29"

vllm serve /path/to/61-layer-model \
    --tensor-parallel-size 8 \
    --pipeline-parallel-size 2 \
    --trust-remote-code
```

In this example:

```text
PP rank 0: [0, 32)
PP rank 1: [32, 61)
```

The partition must satisfy all of the following rules:

- Use one positive integer per PP rank, separated by commas.
- The number of entries must equal `--pipeline-parallel-size`.
- The sum must equal the target model's hidden-layer count.
- Do not include embeddings, the final norm, the LM head, or draft-model layers.
- Use the same value for every worker in one service instance.
- On Ray clusters, set the value on every node before starting Ray.
- Restart the service after changing the value.

An invalid entry count or layer sum causes startup to fail.

### Tune Stage Balance

Stage balance is workload-dependent. The last stage often needs extra memory
and compute for the final norm, LM head, logits, sampling, and possibly a local
speculative-decoding drafter.

Use the following tuning loop:

1. Start with automatic partitioning.
2. Record peak memory and step latency for the workers in every PP stage under
   a representative workload.
3. If the last stage is the bottleneck, move one target hidden layer at a time
   from the last stage to a preceding stage with a lower PP rank, for example
   from `[31,30]` to `[32,29]`.
4. Repeat the accuracy and performance test after every change.

Moving too many layers can merely transfer the bottleneck to another stage, so
do not select a partition using memory capacity alone.

## Advanced Scenarios

### PP with Speculative Decoding {: #pp-with-speculative-decoding}

`VLLM_PP_LAYER_PARTITION` partitions only the target model. Draft-model layers
are not included in its layer sum, and their weight naming and layer layout
depend on the specific speculative-decoding implementation. On both model
runners the drafter is loaded on the last PP stage rather than partitioned
across PP stages. Therefore, the last stage can contain:

- Its target-model hidden layers.
- The target model's output-side modules.
- The local drafter and its supporting modules.

If the last rank is constrained by memory or latency, reduce its target hidden
layers with a custom partition. `draft_tensor_parallel_size` controls only the
draft model's TP size; it does not define a draft-model PP partition.

The following matrix lists the features that can be stacked with PP. Support
describes each individual feature combination with PP and remains subject to
the model and hardware requirements in the relevant feature guide.

| Feature stacked with PP | Support |
| --- | --- |
| Graph mode (ACL graph) | Supported with `FULL_DECODE_ONLY` and `PIECEWISE`; `FULL_DECODE_ONLY` is validated with MTP stacks. |
| MTP | Supported. |
| EAGLE3 | Supported only for MiniMax-M3 sparse models; the upstream restriction is lifted for these architectures. |
| DFlash | Not supported. |
| DFly | Experimental for HY4 Flash on Ascend 950. Enable iHC and asynchronous scheduling. Disable sequence-parallel MoE. Use eager execution except for the dedicated PP2 Decode configuration below. |
| DSpark | Supported only for DeepSeek-V4 and GLM-5.2 MoE-DSA models. The drafter taps intermediate target layers, and the tapped hidden states are relayed across PP stages. |
| PCP (Prefill Context Parallel) | Supported. |
| DCP (Decode Context Parallel) | Supported; use `MooncakeConnectorV2` for KV transfer. |
| LayerSplit (KVPP) | Supported with eager or `PIECEWISE` execution; full graph modes cannot be combined with KVPP. An intermittent output-mismatch issue in the e2e test is under investigation. See the [KVPP guide](kvpp.md). |
| KV offloading (Sparse KV Cache Offload) | Supported with the layerwise connector. |
| Prefix caching | Supported. |
| Pooling | Supported. |
| KV Cache Pool | Supported. |
| LM head TP | Supported. |
| MLAPO | Supported. |
| Multimodal inputs (mm) | Supported. |
| Multistream MoE | Supported. |
| Shared Expert DP | Supported. |
| Quantization | Supported for all quantization methods available for the model and hardware, including W4A4, W4A8, and W8A8. |
| Weight NZ | Supported. |
| P/D disaggregation | Use `PP1` on the Decode node. Experimental HY4 Flash PP Decode requires compatible KV cache groups and `MooncakeConnectorV2` in pull mode. |
| Async scheduling | Supported. |
| Sequence parallelism | Supported. |

Notes for speculative decoding with PP:

- HY4 Flash DFly reads the target's KV pages and Top-K indices on the last
  stage. Keep every layer listed in `dfly_target_kv_layers` and
  `dfly_target_index_layer` on that stage. For example, with 42 target layers
  and the earliest source at zero-based index 25, `25,17` is valid and
  `26,16` leaves a required layer on the first stage. Use matching TP sizes
  for the target and draft. A dedicated KV producer must run without DFly.
- DSpark drafts from taps on intermediate target layers
  (`dspark_target_layer_ids`). Taps that fall on an earlier PP stage are
  relayed to the drafter on the last stage automatically. When customizing
  `VLLM_PP_LAYER_PARTITION`, keep the tap list inside the target model so the
  drafter's input width stays valid.

Speculative-decoding support varies by model, method, and model runner. See
[Speculative Decoding](speculative_decoding.md) and the relevant model tutorial
before enabling it with PP.

For a standalone four-card HY4 Flash FP8 deployment with automatic KV sizing:

```bash
vllm serve tencent/Hy4-flash-FP8 \
    --tensor-parallel-size 2 --pipeline-parallel-size 2 \
    --enable-expert-parallel --enforce-eager --async-scheduling --dtype bfloat16 \
    --kv-cache-dtype fp8 --block-size 64 --max-model-len 2048 \
    --max-num-seqs 2 --max-num-batched-tokens 256 \
    --engram-config '{"cpu_offload":true}' \
    --additional-config '{"enable_fused_mc2":0,"enable_mlapo":false,"enable_flashcomm1":false}' \
    --speculative-config '{"method":"dfly","num_speculative_tokens":5}'
```

#### HY4 Flash PP2 Decode graphs

On Ascend 950, a dedicated HY4 Flash Decode worker can experimentally use
`FULL_DECODE_ONLY` with `MooncakeConnectorV2` in pull mode. Use a ModelSlim
W4A8 checkpoint (`W4A8_MXFP`, group size 32), BF16 compute, FP8 KV cache and
iHC. Choose one to five draft tokens and disable sequence-parallel MoE.
Run the Prefill worker in eager mode without DFly.

Check the KV cache groups before using different PP sizes for Prefill and
Decode. For each request, layers that share a Decode cache spec and Prefill
DCP size must use the same Prefill block table. A PP1 Prefill worker and a
PP2 Decode worker can violate this requirement and fail during KV transfer.

Use these options on the Decode worker with a separate `kv_consumer`
configuration. Set `decode.pp_size` to `2` on both sides of the connector.
Omit `--enforce-eager` on the Decode worker.

```bash
--tensor-parallel-size 1 --data-parallel-size 1 --pipeline-parallel-size 2 \
--async-scheduling --quantization ascend --dtype bfloat16 --kv-cache-dtype fp8 \
--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}' \
--speculative-config '{"method":"dfly","num_speculative_tokens":5}'
```

### PP in P/D-Disaggregated Serving

PP is commonly enabled on the Prefill node, while the Decode node remains
`PP1`. When using `MooncakeConnectorV1`, both the Prefill and Decode
configurations must describe the actual Prefill topology.

| Setting | Prefill node | Decode node |
| --- | --- | --- |
| `--pipeline-parallel-size` | Actual Prefill PP size, for example `2`. | Currently `1`. |
| `prefill.pp_size` | Actual Prefill PP size. | The same Prefill PP size. |
| `prefill.pp_layer_partition` | Custom Prefill partition, if used. | The same custom Prefill partition. |
| `decode.pp_size` | `1` | `1` |
| `VLLM_PP_LAYER_PARTITION` | Set when the Prefill node uses a custom partition. | Do not copy the Prefill value to a `PP1` Decode process. |

For a 61-layer Prefill model using `TP8 PP2` and the custom partition
`[32,29]`, include the following topology in `kv_connector_extra_config` on
both sides:

```json
{
  "prefill": {
    "dp_size": 1,
    "tp_size": 8,
    "pp_size": 2,
    "pp_layer_partition": "32,29"
  },
  "decode": {
    "dp_size": 1,
    "tp_size": 1,
    "pp_size": 1
  }
}
```

The Prefill process must also export:

```bash
export VLLM_PP_LAYER_PARTITION="32,29"
```

If automatic partitioning is used, omit `pp_layer_partition` on both sides.
The current Mooncake connector requires the Prefill TP size to be greater than
or equal to the Decode TP size and to be an integer multiple of it.

For complete P/D startup commands, see
[PD Disaggregation with Mooncake](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md).

## Performance Characteristics: PP Compared with TP

PP and TP distribute model execution in different ways, so neither strategy is
universally faster. TP partitions supported operations within Transformer
layers. TP workers participate in every layer and use collective communication
to combine partial results, while components that are not partitioned can
remain replicated. PP assigns consecutive layers to different stages and
transfers intermediate tensors between adjacent stages. In a hybrid topology,
TP communication remains inside each PP stage, while PP communication connects
the stages.

The primary performance advantage of PP over a large cross-node TP group is
**communication locality**, rather than faster computation within an individual
layer.

| Aspect | Tensor Parallelism | Pipeline Parallelism | Performance implication |
| --- | --- | --- | --- |
| Model partition | Every TP rank participates in every layer and holds either a shard or a replica of each component. | Each PP stage executes only its assigned layers; TP can additionally shard those layers. | PP can extend model capacity without creating a very large TP group. |
| Communication | Collective operations can occur inside many Transformer layers. | Intermediate tensors are transferred between adjacent PP stages. | Keeping TP inside each node usually reduces the frequency of cross-node communication. |
| Single-request latency | All TP workers contribute to the same layer concurrently. | A request traverses the PP stages in sequence. | TP usually favors latency-sensitive, low-concurrency workloads when the TP interconnect is fast. |
| Steady-state throughput | A large TP group can lose efficiency to collective latency and smaller per-rank matrix operations. | Concurrent scheduler batches formed from independent requests or Prefill chunks can keep different stages occupied. | PP can improve throughput when the pipeline has enough work and the stages are balanced. |
| Memory | Weights are sharded within each layer; some tensors can remain replicated. | Weights and KV cache are divided by layer, while edge stages also hold input-side or output-side modules. | Both reduce per-rank memory, but equal parallel sizes do not guarantee equal peak memory. |
| Scaling constraints | The usable TP size can be limited by attention heads, KV heads, hidden dimensions, expert routing, or supported kernels. | The model must support PP and have partitionable layers. | PP is useful when increasing TP is invalid or no longer efficient. |
| Main bottleneck | A slow collective delays every rank in the TP group. | The slowest stage and its boundary transfer limit the pipeline. | TP depends on collective efficiency; PP depends on stage balance and activation-transfer efficiency. |

### Pipeline Bubbles and Workload Effects

PP introduces idle time while work enters and leaves the pipeline, and whenever
one stage takes longer than the others. This idle time is commonly called a
pipeline bubble. Equal layer counts do not guarantee equal stage latency: the
first and last stages can also execute embeddings, the final norm, LM head,
logits processing, sampling, or a speculative-decoding drafter.

| Workload characteristic | Expected behavior |
| --- | --- |
| One request or low-concurrency Decode | There is little independent work to occupy multiple stages. Stage traversal and communication commonly increase latency relative to an efficient node-local TP baseline. Against a TP group that spans nodes, measure both configurations because cross-node collective latency can reverse the result. |
| High concurrency with continuous batching | Concurrent scheduler batches can occupy different stages, reducing the relative pipeline bubble and improving throughput. |
| Long-context Prefill | More computation per chunk can amortize PP communication, and PP can provide the memory capacity required by long contexts. |
| Variable prompt lengths | Batch and chunk durations vary, so a fixed-length benchmark can hide stage imbalance. |
| Unbalanced layer partition | The slowest stage makes the other stages wait and limits steady-state throughput. |

PP is therefore more likely to outperform cross-node TP when TP can remain
inside each node, the stages can be balanced by measured latency and memory,
and the workload provides enough concurrent requests or Prefill chunks to keep
the pipeline occupied. TP remains the preferred baseline when the model fits in
one node, low-concurrency latency is the primary objective, or the stages cannot
be balanced.

## Compatibility and Limitations

- Xlite graph mode is not compatible with PP.
- Sparse KV Cache Offload supports PP with the layerwise connector.
- `MooncakeConnectorV1` currently requires the Decode-side PP size to be `1`.
- For cross-node MoE deployments over RoCE, PP and DP cannot currently be
  enabled together because the `MoeDistributeDispatch` communication path does
  not support this combined topology.
- Feature combinations remain model-specific. Check the relevant feature guide
  before production deployment.

## Troubleshooting

| Symptom | Checks and actions |
| --- | --- |
| Startup reports insufficient resources | Confirm that visible NPUs satisfy the selected DP/PP/TP topology and that Ray sees every expected NPU. |
| Startup rejects `VLLM_PP_LAYER_PARTITION` | Check that the entry count equals the PP size and that the sum equals the target hidden-layer count. |
| One PP rank runs out of memory | Check whether it is the last stage or hosts a local drafter. Measure all ranks, then move one target layer at a time. |
| The first request hangs | Retry with smaller sequence and batch limits. Use `--enforce-eager` to determine whether graph capture is involved, and verify inter-rank communication. |
| An MP worker cannot join the head node | Verify that both nodes use the same master address, `--master-port`, node count, model, and parallel sizes; that each `--node-rank` is unique; and that the master port is reachable. The worker command must include `--headless`. |
| A Ray deployment hangs or misses ranks | Verify identical environments, model paths, communication variables, and Ray resources on every node. |
| A cross-node RoCE MoE deployment fails or hangs after enabling PP and DP | Keep either the PP size or the DP size at `1`; the current `MoeDistributeDispatch` path does not support this combined topology. |
| P/D handshake times out | Compare the P/D connector topology, `prefill.pp_size`, optional `prefill.pp_layer_partition`, and the available `kv_port` range. |

## Related Documentation

- [Supported Models](../support_matrix/supported_models.md)
- [Ray Distributed](../../tutorials/features/ray.md)
- [Speculative Decoding](speculative_decoding.md)
- [PD Disaggregation with Mooncake](../../tutorials/features/pd_disaggregation_mooncake_multi_node.md)
- [Performance Benchmark](../../developer_guide/performance_and_debug/performance_benchmark.md)
- [Service Profiling Guide](../../developer_guide/performance_and_debug/service_profiling_guide.md)
