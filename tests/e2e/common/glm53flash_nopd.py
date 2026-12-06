# SPDX-License-Identifier: Apache-2.0
"""Real-checkpoint validation and read-only probes for colocated Flash serving."""

import json
import math


def check_completion(result, output_tokens, logprobs=False):
    assert "error" not in result, result
    assert result["usage"]["completion_tokens"] == output_tokens
    assert len(result["choices"]) == 1
    choice = result["choices"][0]
    assert choice["finish_reason"] == "length"
    if logprobs:
        logs = choice["logprobs"]
        assert len(logs["tokens"]) == len(logs["token_logprobs"]) == output_tokens
        assert all(math.isfinite(value) for value in logs["token_logprobs"])


class FlashWorker:
    """Inspect actual workers without replacing model or transport methods."""

    def flash_nopd_inspect(self):
        import torch
        from vllm.distributed import get_dp_group, get_ep_group, get_pcp_group, get_tp_group

        layers = [m for m in self.model_runner.model.modules() if type(m).__name__ == "Glm5NextLinearAttention"]
        result = {
            "quant_methods": sorted(
                {
                    type(getattr(m.quant_method, "quant_method", m.quant_method)).__name__
                    for m in self.model_runner.model.modules()
                    if hasattr(m, "quant_method")
                }
            ),
            "kv_transfer_config": None if self.vllm_config.kv_transfer_config is None else "enabled",
            "kv_dtype": self.vllm_config.cache_config.cache_dtype,
            "tp": get_tp_group().world_size,
            "pcp": get_pcp_group().world_size,
            "dp": get_dp_group().world_size,
            "ep": get_ep_group().world_size,
            "dp_rank": get_dp_group().rank_in_group,
            "pcp_rank": get_pcp_group().rank_in_group,
            "kda_heads": [layer.local_num_heads for layer in layers],
            "replayssm": all(layer.use_recoverssm for layer in layers),
            "mtp_tokens": self.vllm_config.speculative_config.num_speculative_tokens,
            "has_speculator": self.model_runner.speculator is not None,
            "prefix_caching": self.vllm_config.cache_config.enable_prefix_caching,
            "graph_mode": self.vllm_config.compilation_config.cudagraph_mode.name,
        }
        # collective_rpc runs on every DP engine, but HTTP returns only the
        # first engine. Gather matching PCP ranks to expose both DP engines.
        group = get_dp_group()
        results = [None] * group.world_size
        torch.distributed.all_gather_object(results, result, group=group.cpu_group)
        return results


def check_checkpoint(model):
    """Fail before starting workers if this runner lacks the real cached crop."""
    required = ("config.json", "quant_model_description.json", "model.safetensors.index.json", "tokenizer.json")
    for name in required:
        assert (model / name).is_file(), f"Missing real Flash checkpoint file: {model / name}; sync the A5 model cache"
    config = json.loads((model / "config.json").read_text())["text_config"]
    expected = {
        "num_hidden_layers": 9,
        "num_nextn_predict_layers": 1,
        "hidden_size": 4096,
        "n_routed_experts": 288,
        "vocab_size": 154880,
    }
    for key, value in expected.items():
        assert config[key] == value, f"Unexpected real Flash crop {key}: {config[key]}"
    assert config["linear_attn_config"]["kda_layers"] == [0, 1, 2, 4, 5, 6, 8]
    assert config["linear_attn_config"]["full_attn_layers"] == [3, 7]
    quant = json.loads((model / "quant_model_description.json").read_text())
    assert "W8A8_MXFP8" in quant.values(), "Expected the real MXFP8 checkpoint"
    index = json.loads((model / "model.safetensors.index.json").read_text())
    assert index["weight_map"] and index["metadata"]["total_size"] > 0
    for shard in set(index["weight_map"].values()):
        path = model / shard
        assert path.is_file() and path.stat().st_size > 0, f"Missing or empty checkpoint shard: {path}"


def serve_args(model_name, mtp_tokens, eager):
    args = [
        "--served-model-name",
        model_name,
        "--load-format",
        "safetensors",
        "--worker-extension-cls",
        "tests.e2e.common.glm53flash_nopd.FlashWorker",
        "--dtype",
        "bfloat16",
        "--quantization",
        "ascend",
        "--kv-cache-dtype",
        "fp8",
        "--attention-config.indexer_kv_dtype",
        "fp8",
        "--tensor-parallel-size",
        "1",
        "--prefill-context-parallel-size",
        "2",
        "--data-parallel-size",
        "2",
        "--enable-expert-parallel",
        "--max-model-len",
        "2048",
        "--max-num-seqs",
        "4",
        "--max-num-batched-tokens",
        "512",
        "--block-size",
        "128",
        "--num-gpu-blocks-override",
        "64",
        "--gpu-memory-utilization",
        "0.8",
        "--seed",
        "1024",
        "--generation-config",
        "vllm",
        "--limit-mm-per-prompt",
        json.dumps({"image": 0, "video": 0}),
        "--enable-chunked-prefill",
        "--use-replayssm",
        "--enable-prefix-caching" if not eager else "--no-enable-prefix-caching",
        "--mamba-cache-mode",
        "align" if not eager else "none",
        "--speculative-config",
        json.dumps({"method": "deepseek_mtp", "num_speculative_tokens": mtp_tokens, "enforce_eager": eager}),
        "--additional-config",
        json.dumps(
            {
                "enable_cpu_binding": False,
                "enable_fused_mc2": 0,
            }
        ),
    ]
    if eager:
        args.append("--enforce-eager")
    else:
        args += [
            "--compilation-config",
            json.dumps({"cudagraph_mode": "FULL_DECODE_ONLY", "cudagraph_capture_sizes": [4, 8, 16]}),
        ]
    return args
