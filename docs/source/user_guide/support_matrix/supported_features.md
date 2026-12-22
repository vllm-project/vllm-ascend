# Supported Features

The feature support principle of vLLM Ascend is: **aligned with vLLM**. We are also actively collaborating with the community to accelerate support.

## Tool Calling

Tool calling uses the vLLM tool parsers on Ascend NPUs. Add both `--enable-auto-tool-choice` and the model-specific `--tool-call-parser` to the `vllm serve` command. For Prefill-Decode disaggregation, add both flags to the Prefill and Decode commands. See the [vLLM documentation](https://docs.vllm.ai/en/latest/features/tool_calling/) for request examples and additional parser options.

```bash
vllm serve <model_path> \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```

`--enable-auto-tool-choice` lets the model select a tool when the request contains `tools`. `--tool-call-parser` converts the generated tool-call text into OpenAI-compatible `tool_calls` entries. The serving process parses tool calls; it does not execute the functions.

| Model | `--tool-call-parser` | Tutorial |
| --- | --- | --- |
| DeepSeek-V4-Flash / DeepSeek-V4-Pro | `deepseek_v4` | [DeepSeek-V4-Flash](../../tutorials/models/DeepSeek-V4-Flash.md), [DeepSeek-V4-Pro](../../tutorials/models/DeepSeek-V4-Pro.md) |
| DeepSeek-V4.1-Flash | `deepseek_v41` | [DeepSeek-V4.1-Flash](../../tutorials/models/DeepSeek-V4.1-Flash.md) |
| Dots3 Note | `dots` | [Dots3 Note](../../tutorials/models/Dots3-Note.md) |
| Gemma4 | `gemma4` | [Gemma4](../../tutorials/models/Gemma4.md) |
| GLM5.2 / GLM5.3-Flash | `glm47` | [GLM5.2](../../tutorials/models/GLM5.2.md), [GLM5.3-Flash](../../tutorials/models/GLM5.3-Flash.md) |
| HY4-Flash / Hy4 / Hy4-preview | `hy_v4` | [HY4-Flash](../../tutorials/models/HY4-Flash.md), [Hy4](../../tutorials/models/Hy4.md), [Hy4-preview](../../tutorials/models/Hy4-preview.md) |
| Kimi-K3 / Kimi-K3.1-Pro | `kimi_k3` | [Kimi-K3](../../tutorials/models/Kimi-K3.md), [Kimi-K3.1-Pro](../../tutorials/models/Kimi-K3.1-Pro.md) |
| MiniMax-M3 / MiniMax-M3.1-Flash | `minimax_m3` | [MiniMax-M3](../../tutorials/models/MiniMax-M3.md), [MiniMax-M3.1-Flash](../../tutorials/models/MiniMax-M3.1-Flash.md) |
| Muse Glimmer | `muse_glimmer` | [Muse Glimmer](../../tutorials/models/MuseGlimmer.md) |
| Qwen3-Dense | `hermes` | [Qwen3-Dense](../../tutorials/models/Qwen3-Dense.md) |
| Qwen3.5-Dense | `qwen3_coder` | [Qwen3.5-Dense](../../tutorials/models/Qwen3.5-Dense.md) |
| Qwen3.5-27B / Qwen3.6-27B | `qwen3_coder` | [Qwen3.5-27B & Qwen3.6-27B](../../tutorials/models/Qwen3.5-27B-Qwen3.6-27B.md) |
| Qwen3.5-397B-A17B | `qwen3_coder` | [Qwen3.5-397B-A17B](../../tutorials/models/Qwen3.5-397B-A17B.md) |
| Qwen3.6-35B-A3B | `qwen3_xml` | [Qwen3.6-35B-A3B](../../tutorials/models/Qwen3.6-35B-A3B.md) |
| Qwen3.8-27B | `qwen3_coder` | [Qwen3.8-27B](../../tutorials/models/Qwen3.8-27B.md) |
| Qwen3.8-2.4T-A95B | `qwen3_coder` | [Qwen3.8-2.4T-A95B](../../tutorials/models/Qwen3.8-2.4T-A95B.md) |
| Qwen3.8-Flash-Next | `qwen3_xml` | [Qwen3.8-Flash-Next](../../tutorials/models/Qwen3.8-Flash-Next.md) |
| Qwen3-VL-30B-A3B-Instruct | `hermes` | [Qwen3-VL-30B-A3B-Instruct](../../tutorials/models/Qwen3-VL-30B-A3B-Instruct.md) |
| Qwen3-VL Dense | `hermes` | [Qwen-VL-Dense](../../tutorials/models/Qwen-VL-Dense.md) |
| Qwen4-35B-A3B | `qwen4` | [Qwen4-35B-A3B](../../tutorials/models/Qwen4-35B-A3B.md) |
| Step-5-Preview | `step5` | [Step-5-Preview](../../tutorials/models/Step-5-Preview.md) |

Gemma4 also requires `--chat-template examples/tool_chat_template_gemma4.jinja` from the vLLM source tree. Models that pair a reasoning parser with tool calling, such as Hy4 (`hy_v4`) and Muse Glimmer (`muse_glimmer`), configure both flags as shown in their tutorials.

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
