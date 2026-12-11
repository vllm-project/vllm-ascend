# HY4 Flash on Ascend

HY4 Flash supports text and vision-language serving with Model Runner V2,
BF16 execution, FP8 or ModelSlim weights and FP8 KV on Ascend 950DT. DFly, prefix caching
and Mooncake PD separation are supported. Dedicated Prefill also supports
TP2/PP2 in eager mode; match its topology at both connector endpoints.

## Dependencies and launch

This branch uses upstream vLLM `9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27` and the Ascend plugin.
Install vLLM from that revision directly, then install the plugin.

Use Python 3.12 and the native dependencies pinned by this revision's
[requirements.txt](https://github.com/vllm-project/vllm-ascend/blob/main/requirements.txt) and A5 image. The aligned main
requires torch 2.13.0, torch-npu 2.13.0.post1 and triton-ascend 3.6.0.post2.
CANN/HIXL and CANN transformer custom operators are external dependencies.
Register torch-npu before probing Triton or loading RoPE kernels.

For one service handling both prefill and decode, pass the checkpoint as the
first launcher argument. Subsequent arguments are passed directly to vLLM.

```bash
bash examples/hy4flash/start_hy4flash.sh /path/to/HY4-Flash --port 8100
```

Set `HY4_MODEL_PATH` to supply the checkpoint when the positional argument is omitted.
The launcher resolves its torch-npu entry point relative to the script. See the
[PD launch examples](https://github.com/vllm-project/vllm-ascend/blob/28c4bb4c50ff3a51b12b4dbbb2f50d50172ee075/examples/hy4flash/pd_118/README.md) for separate
Prefill and Decode services. Update model, source and CANN paths for your host.
Mooncake's `kv_connector_extra_config.ascend_local_comm_res_path` must point
to that host's per-device transport descriptors. Start the PD proxy separately.

For native CPU Engram lookup, compile `engram_row_lookup_cpu.cpp` with
`g++ -O3 -std=c++17 -shared -fPIC -fvisibility=hidden` and install the resulting
`engram_row_lookup_cpu.so` beside its source before starting workers.
Platform wheels can include a prebuilt library. Source-only wheels include the
C++ source for compilation on the deployment host. An absent library retains host gather. CPU offload and DP shared tables
remain controlled by `--engram-config`.

### ModelSlim checkpoints

For `W4A8_MXFP` checkpoints with group size 32, pass `--quantization ascend`
to both Prefill and Decode. Keep `--dtype bfloat16` and `--kv-cache-dtype fp8`.
The checkpoint must include `quant_model_description.json` and its safetensors
shards. Each layer follows that description: routed experts can use packed
MXFP4 weights while shared experts and selected projections use MXFP8 weights.
Layers marked `FLOAT`, including the unquantized DFly layers, remain unquantized.

A dedicated Prefill server with `kv_role="kv_producer"` can also load a
`W4A4_MXFP4` checkpoint with group size 32. Set the Prefill model path to
that checkpoint and keep Decode on `W4A8_MXFP`. Use `--quantization ascend`
and the same FP8 KV settings on both servers. Standalone and Decode servers
do not support `W4A4_MXFP4`.

These weight formats reuse the existing Ascend ModelSlim linear and MoE methods.
The KV cache retains HY4's native packed FP8 C8 layout and Mooncake transfer
contract. DFly loads the checkpoint's quantization description before mapping
its layer names, so a model-wide W4 recipe does not quantize `FLOAT` draft layers.

## Upstream integration

The text model uses the vLLM HY4 Flash checkpoint mapper and shard loader.
IndexPool stores the FP32 value and gate projections in the two halves of
`key_projection.weight`. Prefill reads the halves separately and Decode
passes the packed weight to its pooling kernel. The language model packs
Engram weights after the outermost loading session validates all shards,
including when a VL checkpoint interleaves text and vision weights.

The Ascend worker supplies the aligned backing allocation for the packed KV
cache. vLLM builds the per-layer views from the cache descriptors. Ascend
checks the contiguous page layout required by C8 kernels and Mooncake.
`prefill.py` prepares eager prompt batches. HY4 Prefill uses the standard vLLM
sampler, including for greedy requests. `attention_ops.py` owns the layer
operators for both PD roles. The Prefill layer selects `PrefillAttentionOps`
when it is constructed.

### DFly execution

Use `--speculative-config '{"method":"dfly","num_speculative_tokens":5}'`
to enable the checkpoint's embedded draft. The Ascend speculator uses
upstream query preparation and draft sampling for accepted rows, positions
and padding. Ascend supplies the packed C8 KV and IndexPool bindings and
keeps the draft's temporary query KV separate from the target cache.

Under fine-grained LM head TP, draft logits pass through the shared Ascend
sampling mixin. The group uses the DP request bound to select a common graph
bucket, including masked idle ranks. A request bound outside the capture
sizes takes the eager path on all ranks in the group.

The MRV2 DFly speculator and ACLGraph manager live under
`vllm_ascend/worker/v2/spec_decode/dfly/`. The draft layers and weight mapping
live in `vllm_ascend/models/hy_v4_flash/dfly.py`.

## Mixed serving

The single-service launcher starts one scheduler and uses local KV for both
phases. A new prompt can share a batch with requests that are already generating
tokens. With the launcher's `FULL_DECODE_ONLY` setting, a batch containing
prefill uses eager attention. A decode-only batch can replay a captured graph
when its shape and attention layers satisfy the graph guards. Short-context
replay checks the limits of every participating sparse layer.

To exercise both phases through the same endpoint, start a streaming completion
with a multi-token output, then submit a different prompt while it is generating.
Check that both responses finish and inspect the scheduler trace to verify
that a prefill and a decode ran in the same iteration.

## Optimization controls

| Additional-config key | Default | Supported path |
| --- | --- | --- |
| `hy4flash_dfly_dp_graph` | `false` | TP1/DP draft graph with DFly and `FULL_DECODE_ONLY`, including fine-grained LM head TP. |

Paged IndexPool selection and compact C8 sparse/sliding-window attention are
selected automatically for supported PD Decode batches. Draft graph capture
requires graph mode.

The CANN Decode paths target TP1/DP4, PCP1 and DFly 5 with six verification
slots. Sparse attention uses 32 local heads and 2,048 candidates.
Sliding attention uses 64 local heads and a 512-token window. The paged
IndexPool path uses 64-token cache blocks, 16 heads, a pooling ratio of 4,
and a history budget of 511. Paged IndexPool selection uses per-rank batches
of two, four or eight requests. Other batch sizes use per-request IndexPool
selection. Compact C8 attention processes larger batches in tiles of up to
eight requests, including a partial final tile.

IndexPool pages are derived from the packed KV cache. Decode refreshes them
when a request acquires pages through prefix caching or KV transfer and
writes newly completed groups to both layouts. Short queries retain all
visible history. Compact attention keeps valid rows together and supplies
device lengths and the learned sink to CANN. Empty rows produce zero output.

## Validation

Run `tests/ut/models/test_hy_v4_flash*.py` with the paired runtime. Kernel
preparation tests use `TRITON_INTERPRET=1`. Run the hardware regression
`tests/e2e/nightly/single_node/ops/singlecard_ops/test_hy4_decode_c8.py` on an
available NPU. Component checks do not establish full-model accuracy or speed.

Use AISBench for real-model validation and retain its original result files.
Use the official chat prompt/template for AIME and GPQA. For pure Prefill,
set output length to one and retain raw TTFT. For pure Decode, warm the prefix
through P, retain the P-to-D route, then measure steady-state ITL at the
requested concurrency. Pin P and D to the same revision and record graph
replay and the optimized operator paths actually executed.

## KV handoff contract

The HY4 cache adapter supplies a model-neutral `KVHandoffDescriptor` through
`cache_config.kv_handoff`. It declares prompt-tail retention and each group's
layer ownership, page geometry and required history. Page publication and
address mapping use the common Mooncake V2 full-table/sliding-suffix protocol.
The producer publishes the versioned `kv_handoff` descriptor with the required
logical page ranges for that prompt. The consumer checks the complete contract
before admitting remote KV. An absent or incompatible descriptor, a missing
required page or a prompt-length mismatch uses local computation instead.
Sliding-window tables contain the retained suffix, including any boundary-page
placeholders. Its logical start is inferred from the prompt length and table
length, as for other models using the common connector.

Both PD endpoints must use this contract. Older producers that publish only
`hy4_cache_layout` are not accepted for remote restore. Deploy matching P and D
versions together; the earlier absolute-table descriptor is incompatible.
PP producers keep the full descriptor before projecting cache groups onto
workers. Mooncake's scheduler validates the generic contract without importing
the HY4 model. Its worker uses the existing shared page-mapping implementation.
