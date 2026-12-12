# HY4-Flash DFly runtime

## Introduction

This is the DFly-only split of [HY4 adaptation #24524](https://github.com/vllm-project/vllm-ascend/pull/24524).
It supplies an Ascend draft runtime for the embedded HY4-Flash draft, using the
upstream vLLM DFly configuration, input preparation, sampling and decoder classes.
The target language model, Engram, sparse indexer and target attention backend are
owned by the separate
[minimal model adapter #25711](https://github.com/vllm-project/vllm-ascend/pull/25711),
which exposes its existing BF16 cache-only storage and sparse Top-K selections to
this runtime.

!!! warning

    Install both this runtime and #25711 including its DFly target-interface
    follow-up. W4A8/W4A4 short generation has been verified on 950DT with TP4+EP4,
    BF16 KV and eager execution. This does not qualify full model accuracy,
    performance, native C8 KV, PD or ACLGraph.

## Supported features and requirements

| Area | Implementation | Validation for this split |
| --- | --- | --- |
| Draft configuration | Upstream HY4 policy; embedded ModelSlim namespace adapter | CPU tests and ModelSlim short-generation smoke |
| Target history | Read target paged KV and sparse Top-K; temporary causal draft KV | CPU reference and BF16 KV smoke |
| Draft quantization | Native FP8 and per-tensor ModelSlim exclusions | ModelSlim W4A8/W4A4 smoke passed; native FP8 pending |
| Draft graph | Private ACLGraph pool; padded/idle DP participation | CPU control-flow tests; NPU pending |
| Packed FP8 KV | 512 FP8 latent bytes, 64 BF16 rotary values, four FP32 scales | CPU codec tests; native CANN path pending |
| Hardware | 950PR/950DT native C8 and MXFP8 paths; tensor reference otherwise | 950DT TP4+EP4, BF16 KV/eager smoke only |
| EP / FlashComm / multimodal | Target model and deployment dependent | EP4 smoke passed; FlashComm not enabled; image/video disabled |

The Ascend target attention objects expose `layer_name`, `kv_cache`,
`cache_width`, `kv_storage_width`, `indexer` and `topk_snapshot`. The speculator
allocates snapshots on the configured target index layers. Target forward must
publish those selections before proposing draft tokens. Physical cache pages and
Top-K row numbering must follow the target forward's metadata. A target model
without that contract is rejected rather than treated as an equivalent backend.

Only 512 latent and 64 rotary dimensions are accepted. The practical context
length and batch capacity must be established with the target model and real
weights; upstream configuration limits are not a hardware capacity result.

### Optional direct reads from packed C8 pages

With the native target adapter in
[#25730](https://github.com/vllm-project/vllm-ascend/pull/25730) and its compact
mirror allocator/writer, Ascend 950 can avoid gathering draft history from
locally produced FP8 KV. This ports the paged C8 optimization from
[#53](https://github.com/LostFox11/vllm-ascend/pull/53) at `e23f9723`.
No new configuration switch is required. Memory planning reserves a compact
mirror for each reused target layer plus at most eight scratch pages per layer.
Draft batches larger than eight are tiled instead of switching algorithms.

The target maintains the mirror with its existing C8 packer. Draft queries
write only reserved scratch pages; one batched QSFA reads the historical and
temporary partitions, whose max/sum statistics are merged with the sink once.
Rebuild the Ascend extension to include the paired QSFA statistics DMA event
fix. The new operator numerical tests and real-weight performance validation
remain pending for this port; source-PR measurements do not qualify this split.

**PD uses the existing gathered path:** remote KV writes bypass the target
writer that maintains this mirror. KV transfer, HiSparse, KVPP, incompatible
layouts, missing target capability and insufficient cache memory leave the
existing path in use. The minimal BF16 target adapter does not allocate a mirror.

## Environment and deployment

Use the vLLM revision in `vllm_ascend/vllm_version.py` and the installation steps
in the [HY4 model tutorial](HY4-Flash.md). The split was prepared against Ascend
main `429f33b55cbabb1c87ba1d03bc26598fd564cf90`, paired with vLLM
`9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`; no dependency versions or setup
files are changed. Operator bodies originate from #24524 revision
`a006d90aaf4895c44d41609d31c1710e2959164a`.

With both PRs installed, the following is the tested colocated ModelSlim
configuration (replace the checkpoint path):

```bash
vllm serve /models/Hy4-Flash \
    --served-model-name hy4-flash \
    --tensor-parallel-size 4 --enable-expert-parallel \
    --quantization ascend --dtype bfloat16 --kv-cache-dtype bfloat16 \
    --enforce-eager --max-model-len 4096 \
    --max-num-seqs 4 --max-num-batched-tokens 512 \
    --gpu-memory-utilization 0.85 --seed 1024 --trust-remote-code \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --additional-config '{"enable_fused_mc2":0,"multistream_overlap_shared_expert":false}' \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --speculative-config '{"method":"dfly","num_speculative_tokens":5,"enforce_eager":true}'
```

The minimal target retains BF16 KV and eager execution. Native FP8 checkpoint
execution, packed FP8 KV and the graph configuration require separate validation.
The target tutorial supplies the checkpoint and Engram storage requirements. No new environment variables or additional-config
keys are introduced. Draft graph eligibility follows the existing compilation
and speculative eager settings; `speculative_config.enforce_eager` disables the
draft graph without changing the target model's compilation settings.

## Verification and pending gates

CPU tests under `tests/ut/models/test_hy_v4_flash_draft_attention.py`,
`tests/ut/models/test_hy_v4_flash_dfly_quantization.py` and
`tests/ut/spec_decode/test_hy_v4_flash_dfly_dp_graph.py` cover causal draft-row
replacement, target cache immutability, config isolation, DP graph eligibility,
metadata compatibility, padding and shared-head synchronization.
`tests/ut/spec_decode/test_hy_v4_flash_dfly_kernels.py` additionally requires an
installed Triton interpreter and `TRITON_INTERPRET=1`.

NPU operator cases are in
`tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hy_v4_flash_dfly.py`.
Their execution, native C8 KV, complete GPQA/AIME and matched AISBench ITL/TPOT
comparisons remain pending. Results from the parent PR must not be assigned to
this split.

The integration branch `codex/hy4-minimal-dfly-validate-1211` at
`3136e5d6916f6360f730688d7b422778cd2ec45a` combines #25711 at `e9ae21e6`,
this runtime at `4063671b`, and the small target-interface follow-up. It passed
native AISBench short-generation smoke on physical cards 4–7 of a 950DT server,
with TP4+EP4, BF16 KV, eager, C1, temperature 0, no_think and max output 64.
Both `hy4flash_w4a8c8_ceilx_engram_rtg16_out` and
`hy4flash_w4a4c8_prefill_ceilx_engram_rtg16_out` completed 2/2 requests, with
zero failures or truncations. Both returned a normal Chinese capability statement
and `156` for 12×13, and each recorded 50 draft and 15 accepted tokens. These
counts establish DFly participation, not an acceptance-rate or throughput
benchmark. Native outputs and logs were downloaded and SHA-256 verified.
