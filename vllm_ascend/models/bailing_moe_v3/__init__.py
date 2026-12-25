# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Deferred registration for Bailing V3 workers. Keep imports device independent."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig

_TARGET_ARCHITECTURES = {"BailingMoeV3ForCausalLM", "BailingMoeV3VLForConditionalGeneration"}
DSPARK_GRAPH_QUERY_LEN = 6  # One sampled token and five drafts.
# Logical context bound. The CSA indexer rounds up to its own cache page size.
DSPARK_GRAPH_SEQ_LENS = (1_048_576,)


def use_ling_dspark_graph(config: "VllmConfig") -> bool:
    """Target verification graph support is independent of the draft execution mode."""
    target = getattr(config, "model_config", None)
    spec = getattr(config, "speculative_config", None)
    if getattr(target, "architecture", None) not in _TARGET_ARCHITECTURES or spec is None:
        return False
    compilation = config.compilation_config
    return (
        config.use_v2_model_runner
        and not target.enforce_eager
        and spec.method == "dspark"
        and spec.draft_model_config is not None
        and "LingV3ForCausalLMDSparkMLA" in (spec.draft_model_config.architectures or ())
        and spec.num_speculative_tokens + 1 == DSPARK_GRAPH_QUERY_LEN
        and config.scheduler_config.max_num_seqs == 16
        and target.max_model_len == 1_048_576
        and compilation.cudagraph_mode.name == "FULL_DECODE_ONLY"
        and bool(compilation.cudagraph_capture_sizes)
        and (
            spec.enforce_eager
            or set(
                range(
                    DSPARK_GRAPH_QUERY_LEN,
                    config.scheduler_config.max_num_seqs * DSPARK_GRAPH_QUERY_LEN + 1,
                    DSPARK_GRAPH_QUERY_LEN,
                )
            ).issubset(compilation.cudagraph_capture_sizes)
        )
    )


def use_ling_dspark_dual_graph(config: "VllmConfig") -> bool:
    """Require exact target and draft graphs when the Ling draft also uses graphs."""
    return use_ling_dspark_graph(config) and not config.speculative_config.enforce_eager


def use_zero_draft_kda(vllm_config: "VllmConfig") -> bool:
    """Ling V3 retains all K+1 recurrent state columns even for a single query."""
    target = getattr(vllm_config, "model_config", None)
    return getattr(target, "architecture", None) in _TARGET_ARCHITECTURES and vllm_config.use_v2_model_runner


def register_bailing_ops(vllm_config: "VllmConfig", registry: dict) -> None:
    """Load FLA and Bailing classes only when a target or draft uses them."""
    architectures = _TARGET_ARCHITECTURES | {"BailingMoeV3MTPModel"}
    speculative_config = getattr(vllm_config, "speculative_config", None)
    for model_config in (
        getattr(vllm_config, "model_config", None),
        getattr(speculative_config, "draft_model_config", None),
    ):
        architecture = getattr(model_config, "architecture", None)
        if architecture is not None:
            if architecture not in architectures:
                continue
        else:
            hf_config = getattr(model_config, "hf_config", None)
            configs = (
                hf_config,
                getattr(model_config, "hf_text_config", None),
                getattr(hf_config, "text_config", None),
            )
            if not any(architectures.intersection(getattr(config, "architectures", None) or []) for config in configs):
                continue
        try:
            from vllm_ascend.models.bailing_moe_v3.kda import AscendBailingMoeV3KimiDeltaAttention
        except ModuleNotFoundError as exc:
            if exc.name != "vllm.model_executor.models.bailing_moe_v3":
                raise
            raise RuntimeError(
                "Ling V3 on Ascend requires a vLLM build containing vllm.model_executor.models.bailing_moe_v3."
            ) from exc
        registry["BailingMoeV3KimiDeltaAttention"] = AscendBailingMoeV3KimiDeltaAttention
        return
