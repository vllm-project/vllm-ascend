# HY4-Flash DFly runtime

## Introduction

This is the DFly-only split of [HY4 adaptation #24524](https://github.com/vllm-project/vllm-ascend/pull/24524).
It supplies an Ascend draft runtime for the embedded HY4-Flash draft, using the
upstream vLLM DFly configuration, input preparation, sampling and decoder classes.
The target language model, Engram, sparse indexer and target attention backend are
owned by a separate target-model adaptation. The existing
[minimal model split #25711](https://github.com/vllm-project/vllm-ascend/pull/25711)
does not yet provide all of those interfaces.

!!! warning

    This split is a draft integration. Main alone does not yet supply the Ascend
    target cache/Top-K interface required by this runtime. The complete interface
    currently exists in #24524 and must be ported in the separate target adapter
    before deployment; #25711 alone is insufficient. CPU unit tests do not establish model
    accuracy, NPU operator compatibility or performance.

## Supported features and requirements

| Area | Implementation | Validation for this split |
| --- | --- | --- |
| Draft configuration | Upstream HY4 policy; embedded ModelSlim namespace adapter | CPU tests |
| Target history | Read target paged KV and sparse Top-K; temporary causal draft KV | CPU reference tests |
| Draft quantization | Native FP8 and per-tensor ModelSlim exclusions | CPU metadata tests; real weights pending |
| Draft graph | Private ACLGraph pool; padded/idle DP participation | CPU control-flow tests; NPU pending |
| Packed FP8 KV | 512 FP8 latent bytes, 64 BF16 rotary values, four FP32 scales | CPU codec tests; native CANN path pending |
| Hardware | 950PR/950DT native C8 and MXFP8 paths; tensor reference otherwise | No hardware qualification in this split |
| EP / FlashComm / multimodal | Target model and deployment dependent | Not established by this split |

The Ascend target attention objects expose `layer_name`, `kv_cache`,
`cache_width`, `kv_storage_width`, `indexer` and `topk_snapshot`. The speculator
allocates snapshots on the configured target index layers. Target forward must
publish those selections before proposing draft tokens. Physical cache pages and
Top-K row numbering must follow the target forward's metadata. A target model
without that contract is rejected rather than treated as an equivalent backend.

Only 512 latent and 64 rotary dimensions are accepted. The practical context
length and batch capacity must be established with the target model and real
weights; upstream configuration limits are not a hardware capacity result.

## Environment and deployment

Use the vLLM revision in `vllm_ascend/vllm_version.py` and the installation steps
in the [HY4 model tutorial](HY4-Flash.md). The split was prepared against Ascend
main `429f33b55cbabb1c87ba1d03bc26598fd564cf90`, paired with vLLM
`9d86a6a39254f81fc16a0d45b6c1c4c6162f9d27`; no dependency versions or setup
files are changed. Operator bodies originate from #24524 revision
`a006d90aaf4895c44d41609d31c1710e2959164a`.

After the target adapter is available, enable the embedded draft with the existing
option on the Decode or colocated service:

```bash
vllm serve /models/Hy4-Flash \
    --served-model-name hy4-flash \
    --trust-remote-code \
    --kv-cache-dtype fp8 \
    --speculative-config '{"method":"dfly","num_speculative_tokens":5}'
```

This is the DFly portion of a launch command. The target tutorial supplies
parallelism, Engram, quantization, communication and memory settings. ModelSlim
checkpoints also require `--quantization ascend`. FP8 checkpoints use their
native quantization metadata. No new environment variables or additional-config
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
Their execution, real-weight generation, complete GPQA/AIME and matched AISBench
ITL/TPOT comparisons remain pending. Results from the parent PR or a different
revision must not be assigned to this split.
