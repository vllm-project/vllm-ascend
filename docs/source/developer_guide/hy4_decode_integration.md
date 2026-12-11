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
When the host requires explicit communication resources, each rank's launcher
must export `ASCEND_LOCAL_COMM_RES` with the contents of its physical device's
JSON descriptor before starting vLLM. For example, a Decode rank on physical
card 4 loads `4.json`, even when its process uses logical device 0. The public
connector does not load `kv_connector_extra_config.ascend_local_comm_res_path`.
Start the PD proxy separately.

For native CPU Engram lookup, compile `vllm_ascend/ops/cpu/engram_row_lookup_cpu.cpp` with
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

The attention backend supplies the packed KV allocation and view callbacks;
the Ascend worker supplies aligned backing storage. The backend reuses vLLM's
allocator and checks the contiguous page layout required by C8 kernels and
Mooncake. These callbacks preserve page strides, storage offsets and aliases.
HY4 uses the common runner for prompt tokens, positions, sequence lengths,
logits indices, block tables, slot mappings and padding. Prefill uses the
standard vLLM sampler, including for greedy requests. `attention_ops.py` owns the layer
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

### Model input preparation

HY4 uses the existing `ModelState` hooks for model-specific inputs. The
`prepare_inputs()` hook prepares lookback history, RoPE/Engram hashes and
mapped Engram rows. Eager text Prefill reuses the embedding's rank-local
lookup through that hook. `prepare_inputs_embeds()` handles multimodal
embeddings and the existing Decode embedding preparation.

Batch construction follows the common Ascend runner. On the supported
Ascend 950 DFly path, HY4 opts into its existing global device-length policy:
the runner skips both the speculative token-count D2H producer and the CPU
wait. Rejection-corrected positions, execution lengths, IndexPool selection,
C8 attention and draft preparation remain on device. The CPU metadata keeps
the shared runner's optimistic length upper bound, including for short/long
graph selection. No per-batch policy or separate request-history cache is added.

HY4 no longer calls generic FIA or registers host-length graph updates.
CATLASS and compact C8 attention retain their existing selection and kernels;
the remaining unsupported-shape and eager paths use the existing FP32
attention fallback with device tensors, packed-row masks and sink handling.
The previously captured PD configuration had no FIA update tasks in either
its short or long graphs. That capture evidence is not an accuracy or
performance result for this revision. Full-model validation remains pending.

Attention metadata and graph selection run before the model input hooks.
The backend callbacks above preserve the packed page contract while reusing
the common vLLM allocator.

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

## Automatic optimization selection

DFly captures its draft graph by default when full graphs are enabled and the
draft is not forced eager. DP graph capture requires a local TP1 draft and
compatible target vocabulary collectives, including fine-grained LM head TP.
Unsupported parallel layouts retain eager drafting. Use the standard compilation
and speculative eager settings to control graph execution.

With Engram `cpu_offload=true`, dedicated Decode workers on Ascend 950 with
Triton and FULL graphs automatically map supported BF16 tables read-only.
Private and DP-shared tables use the same policy. TP1 can gather four mapped
BF16 tables in one launch. Other table types and execution modes retain the
existing lookup paths.

CATLASS is the default sparse C8 attention backend for supported Ascend 950
inputs. Install `ascend-catlass==2.3.0` in the serving environment. Prefill requires
BF16 queries with 32 local heads, head dimension 576, at least 2,048 query rows,
and a full-history proof with pooling ratio 4 and history budget 511. Decode
requires the same query dtype and head geometry with 2,048 candidates. Both
paths read 64/128-token paged KV directly. Unsupported inputs retain CANN;
dependency and kernel failures propagate. Prefill checks the dependency at
initialization. Decode preserves per-query causal visibility, learned sinks,
invalid-index masks and zero-length graph-padding requests. Compilation cache
misses are serialized across local workers; graph replay and cache hits do not
take that lock. These paths change neither weights nor the KV-transfer format.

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

## PD cache transfer

HY4 uses the unmodified common `MooncakeConnectorV2` pull implementation and
upstream scheduler. The connector's standard sliding-window handling leaves
the final prompt token for Decode to recompute. Prefill publishes its retained
window suffix through the common page-table protocol. No HY4 handoff descriptor,
tail-retention override or model-specific prefix-hit scheduler is installed.

Both endpoints must agree on the packed KV layout and page geometry. Use
matching plugin versions; the common connector does not validate a HY4-specific
layout signature. Existing public hybrid-prefix admission rules apply.

Communication resource discovery also follows the common implementation. If
explicit per-device resources are required, configure `ASCEND_LOCAL_COMM_RES`
in the rank launch environment before initializing the transfer engine. This
PR does not load `ascend_local_comm_res_path` inside the connector.
