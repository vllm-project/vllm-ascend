# Supported Features

The feature support principle of vLLM Ascend is: **aligned with vLLM**. We are also actively collaborating with the community to accelerate support.

Tool calling: [vLLM documentation](https://docs.vllm.ai/en/latest/features/tool_calling/). See the [Tool Calling guide](../feature_guide/tool_calling.md) for Ascend launch flags, supported parsers, and model tutorials.

You can check the [support status of vLLM V1 Engine][v1_user_guide]. Below is the feature support status of vLLM Ascend:

| Feature                       |      Status    | Next Step                                                                  |
|-------------------------------|----------------|----------------------------------------------------------------------------|
| Chunked Prefill               | 🟢 Functional    | Functional, see detailed note: [Chunked Prefill][cp]                     |
| Automatic Prefix Caching      | 🟢 Functional    | Functional, see detailed note: [vllm-ascend#732][apc]                    |
| LoRA                          | 🔵 Experimental  | Functional, see detailed note: [LoRA][LoRA]                              |
| Speculative decoding          | 🟢 Functional    | Basic support                                                            |
| Pooling                       | 🔵 Experimental  | CI needed to adapt to more models.                                       |
| Encoder-Decoder               | 🟡 Planned       | vLLM should support this feature first.                                  |
| Multi Modality                | 🟢 Functional    | [Multi Modality][multimodal], optimizing and adapting more models        |
| LogProbs                      | 🟢 Functional    | CI needed                                                                |
| Prompt LogProbs               | 🟢 Functional    | CI needed                                                                |
| Async output                  | 🟢 Functional    | CI needed                                                                |
| Beam search                   | 🔵 Experimental  | CI needed                                                                |
| Guided Decoding               | 🟢 Functional    | [vllm-ascend#177][guided_decoding]                                       |
| Tensor Parallelism               | 🟢 Functional    | Functional, including TP >4 with graph mode; see [Graph Mode][graph_mode]. |
| Pipeline Parallelism             | 🟢 Functional    | See [Pipeline Parallel][pipeline_parallel].                              |
| Expert Parallelism            | 🟢 Functional    | Supports asynchronous EPLB with the Ascend STAIR policy as the default; see [EPLB][eplb]. |
| Data Parallelism                 | 🟢 Functional    | Data Parallel support for Qwen3 MoE.                                     |
| Prefill Decode Disaggregation | 🟢 Functional    | Functional, xPyD is supported.                                           |
| Quantization                  | 🟢 Functional    | W8A8, W4A8, and W4A4/MXFP4 are available for validated model and hardware combinations. |
| Graph Mode                    | 🟢 Functional    | Functional, see detailed note: [Graph Mode][graph_mode]                  |
| Sleep Mode                    | 🟢 Functional    | Functional, see detailed note: [Sleep Mode][sleep_mode]                  |
| Runtime Guard                 | 🔵 Experimental  | Detect / report / dump_kv; see [Runtime Guard][runtime_guard].           |
| Context Parallelism              | 🟢 Functional    | Functional, see detailed note: [Context Parallel][context_parallel]      |
| KVPP                          | 🔵 Experimental  | Non-hybrid MLA/SFA models with eager or PIECEWISE execution; see [KVPP][kvpp] for supported combinations. |
| Fine-grained TP               | 🔵 Experimental  | Functional, see detailed note: [Fine-grained TP][finegrained_tp] |
| CPU Binding                   | 🟢 Functional    | Functional, see detailed note: [CPU Binding][cpu_binding] |
| KV Pool                       | 🔵 Experimental  | Functional, see detailed note: [KV Pool][kv_pool] |

- 🟢 Functional: Fully operational, with ongoing optimizations.
- 🔵 Experimental: Experimental support, interfaces and functions may change.
- 🚧 WIP: Under active development, will be supported soon.
- 🟡 Planned: Scheduled for future implementation (some may have open PRs/RFCs).
- 🔴 NO plan/Deprecated: No plan or deprecated by vLLM.

[v1_user_guide]: https://docs.vllm.ai/en/latest/usage/v1_guide/
[multimodal]: https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen-VL-Dense.html
[guided_decoding]: https://github.com/vllm-project/vllm-ascend/issues/177
[LoRA]: https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/lora.html
[graph_mode]: https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/graph_mode.html
[apc]: https://github.com/vllm-project/vllm-ascend/issues/732
[cp]: https://docs.vllm.ai/en/stable/configuration/optimization/
[1P1D]: https://github.com/vllm-project/vllm-ascend/pull/950
[context_parallel]: https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/context_parallel.html
[sleep_mode]: https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/sleep_mode.html
[runtime_guard]: ../feature_guide/runtime_guard.md
[eplb]: https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/expert_parallelism_load_balancer.html
[pipeline_parallel]: ../feature_guide/pipeline_parallel.md
[kvpp]: ../feature_guide/kvpp.md
[finegrained_tp]: ../feature_guide/Fine_grained_TP.md
[cpu_binding]: ../feature_guide/cpu_binding.md
[kv_pool]: ../feature_guide/kv_cache_pool_ascend_store.md
