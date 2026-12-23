# Tool Calling

## Feature Introduction

Tool calling lets the model select a client-defined function and return its arguments through the OpenAI-compatible chat completions API. On vLLM Ascend, tool calling uses the vLLM tool parsers to convert generated tool-call text into structured `tool_calls` entries, so no separate parser service is needed. The feature is aligned with vLLM and available in current vLLM Ascend releases.

### Working Principle

1. The server is started with `vllm serve` and server-side flags including `--enable-auto-tool-choice` and the model-specific `--tool-call-parser`.
2. When a chat completion request contains `tools`, the model may choose a tool and generate tool-call text.
3. The configured parser converts the generated text into OpenAI-compatible `tool_calls` entries. The serving process parses tool calls; it does not execute the functions, and the client executes them.

### Usage Scenarios

| Scenario | Configuration |
| --- | --- |
| Standard serving | Add `--enable-auto-tool-choice` and the model-specific `--tool-call-parser` to the `vllm serve` command. |
| Prefill-Decode disaggregation | Add both tool-calling flags to the Prefill and Decode commands. |
| Model with a paired reasoning parser | Also add the matching `--reasoning-parser`, as shown in the model tutorial. |

### Constraints and Limitations

| Category | Description |
| --- | --- |
| Hardware | Ascend NPUs supported by vLLM Ascend. |
| Deployment Scenario | Supports co-located and Prefill-Decode disaggregated serving. For disaggregated serving, add the flags to both Prefill and Decode commands. |
| Engine | vLLM Ascend. |
| Model | Verified models and their parsers are listed in the parser mapping table below. Other models follow vLLM parser support. |
| Feature Mutual Exclusion | Can be used with reasoning parsers. Gemma4 also requires the tool chat template described below. |
| Software Dependencies | Gemma4 requires the Gemma4 tool chat template from the matching vLLM release, downloaded to a local path. |
| Other Limitations | The serving process parses tool calls but does not execute the functions. |

## Feature Usage

### Environment Preparation

- A deployed model service, as described in the model tutorial. See [Supported Models](../support_matrix/supported_models.md) and the [Feature Guide](index.md) for the wider support matrix and configuration options.
- For Gemma4, the Gemma4 tool chat template from vLLM downloaded to a local path inside the serving environment (for example, `${HOME}/.cache/tool_chat_template_gemma4.jinja` after entering the container; see the Gemma4 command below).

### Usage Example

Add both `--enable-auto-tool-choice` and the model-specific `--tool-call-parser` to the `vllm serve` command. The following example serves the Qwen3-8B checkpoint from [Qwen3-Dense](../../tutorials/models/Qwen3-Dense.md):

```bash
vllm serve Qwen/Qwen3-8B \
  --served-model-name qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

For Prefill-Decode disaggregation, add both flags to the Prefill and Decode commands.

Key parameter description:

| Parameter | Description |
| --- | --- |
| `--enable-auto-tool-choice` | Lets the model select a tool when the request contains `tools`. |
| `--tool-call-parser` | Converts the generated tool-call text into OpenAI-compatible `tool_calls` entries. The value is model-specific; select it from the mapping table below. |
| `--chat-template` | Chat template used by the model. Gemma4 requires the Gemma4 tool chat template from vLLM downloaded to a local path. |
| `--reasoning-parser` | Splits reasoning content from the final answer. Models that pair a reasoning parser with tool calling, such as Hy4 (`hy_v4`) and Muse Glimmer (`muse_glimmer`), configure both flags as shown in their tutorials. |

Supported models and parsers:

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

Parser availability depends on the vLLM version bundled with vLLM Ascend. For example, vLLM v0.22.1 does not register the `dots` parser used by [Dots3 Note](../../tutorials/models/Dots3-Note.md), and vLLM v0.23.0 does not register the `hy_v4` tool or reasoning parsers used by [Hy4-preview](../../tutorials/models/Hy4-preview.md) and the related Hy4 models. Use a vLLM build that provides the parser before passing these flags; vLLM v0.35.0 provides both `dots` and `hy_v4`.

Gemma4 requires the Gemma4 tool chat template from vLLM. Downloading it to an absolute path inside the serving environment is a portable choice, because the launch command then works from any working directory, including wheel installations. Run the template download inside the serving environment (for example, after entering the container, where `${HOME}` is `/root` and the prebuilt image mounts the host user cache at `/root/.cache`), then pass the template to the command. The following example uses the `google/gemma-4-31B-it` checkpoint and the four-NPU deployment settings from the [Gemma4 tutorial](../../tutorials/models/Gemma4.md); substitute a local model path if you downloaded the weights:

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3

mkdir -p "${HOME}/.cache"
curl -fsSL -o "${HOME}/.cache/tool_chat_template_gemma4.jinja" \
  https://raw.githubusercontent.com/vllm-project/vllm/{{ vllm_version }}/examples/tool_chat_template_gemma4.jinja

vllm serve google/gemma-4-31B-it \
  --served-model-name gemma4 \
  --trust-remote-code \
  --enable-auto-tool-choice \
  --tool-call-parser gemma4 \
  --chat-template "${HOME}/.cache/tool_chat_template_gemma4.jinja" \
  --tensor-parallel-size 4 \
  --max-model-len 32768 \
  --enforce-eager
```

### Verifying the Feature

After the service starts, send a chat completion request that contains a tool definition. The request below uses `"model": "qwen3"` to select the Qwen3 example above; if you started the Gemma4 example, change it to `"model": "gemma4"`:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }],
    "tool_choice": "auto"
  }'
```

Expected result: the response returns HTTP 200. Because `tool_choice` is `auto`, the model decides whether to call the tool, so it can return a normal assistant message with `choices[0].finish_reason` set to `stop` and no `tool_calls`. When it selects the tool, `choices[0].message.tool_calls` contains an entry for `get_weather` and `choices[0].finish_reason` is `tool_calls`; `choices[0].message.tool_calls[0].function.arguments` is a JSON-encoded string such as `'{"city": "Paris"}'`, not a JSON object. The exact content depends on the model and the request.

## Configuration Parameters

| Parameter | Type | Default Value | Required | Value Range | Description |
| --- | --- | --- | --- | --- | --- |
| `--enable-auto-tool-choice` | flag | off | Yes | on/off | Lets the model select a tool when the request contains `tools`. |
| `--tool-call-parser` | str | none | Yes | Parser name from the mapping table above | Converts generated tool-call text into OpenAI-compatible `tool_calls` entries. |
| `--chat-template` | str | model default | For Gemma4 | Path to a chat template file | Chat template applied by the server. Gemma4 requires the Gemma4 tool chat template from vLLM downloaded to a local path. |
| `--reasoning-parser` | str | none | No | Matching reasoning parser name | Splits reasoning content from the final answer. Required for models that pair reasoning output with tool calling, as shown in their tutorials. |

For additional parser options and request examples, see the [vLLM tool calling documentation](https://docs.vllm.ai/en/latest/features/tool_calling/).
