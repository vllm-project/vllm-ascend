# SPDX-License-Identifier: Apache-2.0
from copy import copy
from importlib.util import find_spec
from typing import TYPE_CHECKING

import torch
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.v1.worker.gpu.spec_decode.dmtp.config import DMTP_BLOCK_SIZE, DMTPSpeculatorConfig
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import get_eagle3_aux_layers_from_config

from vllm_ascend.device.hardware_profile import FlashAttentionNpu3Model, get_current_hardware_profile
from vllm_ascend.models import QWEN4_DMTP_ARCHITECTURE, is_dmtp_draft

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig


QWEN4_TEXT_TYPES = ("qwen4_exp_text", "qwen4_moe_text")


class AscendDMTPSpeculatorConfig(DMTPSpeculatorConfig):
    """Keep the checkpoint's bidirectional block intact for shorter verification prefixes."""

    # The base runner constructs the speculator before the NPU runner can
    # replace it. Select the Ascend implementation on the first construction.
    speculator_class = "vllm_ascend.worker.v2.spec_decode.dmtp.speculator.AscendDMTPSpeculator"
    supported_options = DMTPSpeculatorConfig.supported_options | {"speculator_options"}

    @property
    def sample_from_anchor(self) -> bool:
        # Both layouts have A and T1. Qwen4's selector offset is applied only
        # after the forward pass, not by the DFlash sample-index kernel.
        return False

    @property
    def num_query_tokens(self) -> int:
        # Also drives draft KV lookahead, grouped convolution and graph capture.
        return DMTP_BLOCK_SIZE

    @classmethod
    def adapt_draft_model_config(cls, spec: "SpeculativeConfig") -> None:
        hf = spec.draft_model_config.hf_config
        layout = getattr(hf, "dflash_config", None) or {}
        if "DFlash2DraftModel" in (hf.architectures or ()) and layout.get("use_hc") and layout.get("mtp_t1_residual"):
            # The public Qwen4 export shares its architecture name with DFlash2.
            hf.architectures = [QWEN4_DMTP_ARCHITECTURE]
        super().adapt_draft_model_config(spec)
        hf = spec.draft_model_config.hf_config
        if QWEN4_DMTP_ARCHITECTURE in hf.architectures:
            hf.aux_hidden_state = "hc_mix"
            # Text positions agree along all three axes. The draft uses the
            # same partial NeoX rotation for its context and query keys.
            hf.rope_parameters.pop("mrope_section", None)
            hf.rope_parameters.pop("mrope_interleaved", None)

    @classmethod
    def apply_options(cls, spec: "SpeculativeConfig") -> None:
        draft = spec.draft_model_config
        if draft is None:
            raise ValueError("DMTP requires a separate draft checkpoint.")
        target = spec.target_model_config
        qwen4 = QWEN4_DMTP_ARCHITECTURE in draft.architectures
        if qwen4 != (target.hf_text_config.model_type in QWEN4_TEXT_TYPES):
            raise ValueError("Qwen4 DMTP requires a matching Qwen4 HC draft and target.")
        options = getattr(spec, "speculator_options", None) or {}
        if (
            options.keys() - {"allow_quantized_target"}
            or type(options.get("allow_quantized_target", False)) is not bool
        ):
            raise ValueError("DMTP speculator_options accepts only a boolean allow_quantized_target.")
        if draft.quantization:
            raise ValueError("DMTP requires an unquantized draft.")
        if target.quantization and (
            not options.get("allow_quantized_target") or target.quantization != "ascend" or qwen4
        ):
            raise ValueError("Quantized DMTP requires a Qwen3-family Ascend target and allow_quantized_target=true.")

        layout = draft.hf_config.dflash_config
        if layout.get("block_size") != DMTP_BLOCK_SIZE:
            raise ValueError(f"vLLM DMTP requires a block_size of {DMTP_BLOCK_SIZE}.")
        # Qwen4 counts the anchor in its export, while Qwen3 counts only proposals.
        capacity = layout.get("total_proposal_token_count", DMTP_BLOCK_SIZE - 1 + int(qwen4))
        if type(capacity) is not int or capacity - int(qwen4) != DMTP_BLOCK_SIZE - 1:
            raise ValueError("DMTP total_proposal_token_count is inconsistent with the block size.")
        capacity -= int(qwen4)
        if not 1 <= spec.num_speculative_tokens <= capacity:
            raise ValueError(f"DMTP requires 1 <= num_speculative_tokens <= {capacity} for this checkpoint.")
        if qwen4:
            _validate_qwen4_layout(spec, layout)
            return
        if "input_layout" in layout and layout["input_layout"] != ["A", "T1"] + ["MASK"] * (capacity - 1):
            raise ValueError("DMTP input_layout must contain A, T1 and the draft masks.")
        # Ask #71185 to validate the complete block and shared embeddings.
        # Only the verifier prefix and target weight format differ on Ascend.
        full = copy(spec)
        full.num_speculative_tokens = capacity
        full.target_model_config = copy(target)
        full.target_model_config.quantization = None
        super().apply_options(full)


def _validate_qwen4_layout(spec: "SpeculativeConfig", layout: dict) -> None:
    if spec.draft_sample_method != "greedy" or spec.enable_adaptive_verification:
        raise ValueError("Qwen4 DMTP requires greedy drafting without adaptive verification.")
    if getattr(spec.target_model_config.hf_text_config, "mtp_use_dedicated_embeddings", False):
        raise ValueError("Qwen4 DMTP requires shared target embeddings.")
    expected = {
        "mtp_t1_residual": True,
        "known_prefix_tokens": 2,
        "mtp_t1_input_slot": 1,
        "mtp_proposal_token_count": 1,
        "dflash_proposal_token_count": 6,
        "use_hc": True,
        "hc_count": 4,
        "hc_method": "gated_residual_simple",
        "hc_final_method": "gated_residual_simple",
        "hc_per_branch_norm": True,
        "hc_prev_mix": False,
        "use_final_hc_mixer": True,
        "has_final_layernorm": False,
        "use_attn_output_gate": True,
        "is_causal": False,
        "clip_attn_output": None,
        "rope_is_neox_style": True,
        "target_hidden_source": "post_next_hc_mix",
        "mtp_t1_residual_type": "frozen_t1_lowrank_rmsnorm",
        "mtp_t1_residual_norm_zero_centered_gamma": False,
        "mtp_drop_anchor": False,
        "sample_from_anchor": True,
        "scored_query_slots": list(range(1, 7)),
        "mask_mode": "consecutive",
    }
    for field, value in expected.items():
        if layout.get(field) != value:
            raise ValueError(f"Qwen4 DMTP requires dflash_config.{field}={value!r}.")


def _validate_dmtp_model_pair(spec: "SpeculativeConfig", max_model_len: int) -> None:
    target = spec.target_model_config
    draft = spec.draft_model_config
    cfg = target.hf_text_config
    hf = draft.hf_config
    if cfg.model_type not in ("qwen3_5_text", *QWEN4_TEXT_TYPES) or getattr(cfg, "mtp_num_hidden_layers", 0) != 1:
        raise ValueError("DMTP on Ascend requires a Qwen3.5-family dense or Qwen4 target with one native MTP layer.")
    if cfg.model_type in QWEN4_TEXT_TYPES:
        if getattr(cfg, "hc_count", None) != 4:
            raise ValueError("Qwen4 DMTP requires a target with four HC streams.")
        taps = get_eagle3_aux_layers_from_config(spec)
        if not taps or 0 in taps:
            raise ValueError("Qwen4 DMTP requires explicit decoder layer outputs.")
        layout = hf.dflash_config
        gamma = layout.get("zero_centered_gamma") or {}
        if not isinstance(gamma, dict) or not all(
            gamma.get(name) is True for name in ("block_norms", "hidden_norm", "hc_norm")
        ):
            raise ValueError("Qwen4 DMTP requires zero_centered_gamma for the attention, context and HC norms.")
        for key in ("hc_lowrank", "mtp_t1_residual_rank"):
            if type(layout.get(key)) is not int or layout[key] < 1:
                raise ValueError(f"Qwen4 DMTP requires a positive integer for {key}.")
        for key in ("mtp_t1_residual_eps", "clip_mlp_output"):
            if type(layout.get(key)) not in (int, float) or not (0 < layout[key] < float("inf")):
                raise ValueError(f"Qwen4 DMTP requires a positive finite value for {key}.")
        if layout.get("fc_in_features") != len(taps) * cfg.hidden_size:
            raise ValueError("Qwen4 DMTP context projection width must match the decoder taps.")
        mask = layout.get("mask_token_id")
        if type(mask) is not int or not 0 <= mask < cfg.vocab_size - 6:
            raise ValueError("Qwen4 DMTP needs six consecutive mask ids after the T1 slot.")
    layout = hf.dflash_config
    fc_input_width = getattr(hf, "target_hidden_size", None) or layout.get("target_hidden_size", hf.hidden_size)
    if cfg.hidden_size != hf.hidden_size or cfg.hidden_size != fc_input_width:
        raise ValueError("DMTP target, draft embeddings and context projection must agree on the target hidden size.")
    if cfg.vocab_size != hf.vocab_size:
        raise ValueError("DMTP target and draft must share a vocabulary.")
    depth = getattr(hf, "num_target_layers", None) or layout.get("num_target_layers", cfg.num_hidden_layers)
    if depth != cfg.num_hidden_layers or layout.get("native_hidden_layer", -1) not in (-1, cfg.num_hidden_layers - 1):
        raise ValueError("DMTP draft must match the target depth and use its final hidden state for native MTP.")
    rank = layout.get("mtp_t1_residual_rank", layout.get("mtp_prefix_rank"))
    if type(rank) is not int or rank < 1:
        raise ValueError("DMTP mtp_prefix_rank must be a positive integer.")
    # DFlash IDs name decoder layers; explicit Eagle capture slots can also
    # include the input embedding (slot zero). Eagle slots take precedence.
    layers = layout.get("target_layer_ids")
    if layers and not getattr(hf, "eagle_aux_hidden_state_layer_ids", None):
        last_layer = cfg.num_hidden_layers - 1
    else:
        layers = get_eagle3_aux_layers_from_config(spec)
        last_layer = cfg.num_hidden_layers
    if layers is None:
        # The Qwen target defaults to three taps. Without explicit taps, the
        # DFlash context projection is sized using the number of draft layers.
        if hf.num_hidden_layers != 3:
            raise ValueError("Specify target layers for the DMTP draft context projection.")
    elif (
        not isinstance(layers, (list, tuple))
        or any(type(layer) is not int or not 0 <= layer <= last_layer for layer in layers)
        or sorted(set(layers)) != list(layers)
    ):
        raise ValueError("DMTP target capture layers must be in range, unique and increasing.")
    # vLLM can extend cache-only RoPE to cover the target's positions without
    # changing the draft checkpoint's original max_model_len.
    text_config = getattr(draft, "hf_text_config", hf)
    position_limit = getattr(text_config, "max_position_embeddings", None) or draft.max_model_len
    if max_model_len > position_limit:
        raise ValueError(f"DMTP requires --max-model-len <= the draft position limit ({position_limit}).")
    # The upstream DFlash decoder applies shorter windows per layer and
    # treats null or full-context windows as unrestricted attention.
    windows = layout.get("draft_layer_context_windows")
    if windows is not None and (
        not isinstance(windows, (list, tuple))
        or len(windows) != hf.num_hidden_layers
        or any(w is not None and (type(w) is not int or w <= 0) for w in windows)
    ):
        raise ValueError("DMTP draft_layer_context_windows needs one positive integer or null per draft layer.")
    if target.dtype != torch.bfloat16 or draft.dtype != torch.bfloat16:
        raise ValueError("DMTP currently requires BF16 target and draft compute dtypes.")


def validate_dmtp_engine_config(config: "VllmConfig") -> None:
    spec = config.speculative_config
    if getattr(spec, "custom_method", None) != "dmtp":
        if is_dmtp_draft(spec):
            raise ValueError("Use method='dmtp' with a DMTP draft checkpoint.")
        return
    # The upstream DMTP config validates the proposal layout, shared target
    # embeddings, greedy drafting, adaptive verification and quantization.
    if spec.rejection_sample_method != "standard" or spec.num_speculative_tokens_per_batch_size is not None:
        raise ValueError("DMTP on Ascend requires standard verification and a fixed draft length.")
    _validate_dmtp_model_pair(spec, config.model_config.max_model_len)
    qwen4 = spec.target_model_config.hf_text_config.model_type in QWEN4_TEXT_TYPES
    if qwen4:
        # Qwen4's native predictor uses QSA, not the dense Qwen FA3 backend.
        # Its replay shares the target's fixed-width decode metadata.
        if not config.model_config.enforce_eager and (
            config.compilation_config.mode != CompilationMode.NONE
            or config.compilation_config.cudagraph_mode != CUDAGraphMode.FULL_DECODE_ONLY
        ):
            raise ValueError("Qwen4 DMTP requires --enforce-eager or FULL_DECODE_ONLY with compilation mode NONE.")
        mm = config.model_config.multimodal_config
        if mm is not None and not mm.language_model_only:
            raise ValueError("Qwen4 DMTP requires --language-model-only for text rotary positions.")
    elif not config.model_config.enforce_eager:
        if find_spec("flash_attn_npu_3") is None:
            raise ValueError("DMTP without --enforce-eager requires flash_attn_npu_3 for batched native MTP attention.")
        if FlashAttentionNpu3Model.QWEN not in get_current_hardware_profile().flash_attn_npu_3_models:
            raise ValueError("DMTP without --enforce-eager requires hardware supported by the Qwen FA3 backend.")
    if config.cache_config.cache_dtype not in ("auto", "bfloat16") or spec.kv_cache_dtype not in (
        None,
        "auto",
        "bfloat16",
    ):
        raise ValueError("DMTP currently requires a BF16 KV cache.")
    parallel = config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.data_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or spec.draft_parallel_config.tensor_parallel_size != parallel.tensor_parallel_size
    ):
        raise ValueError("DMTP requires matching target and draft TP sizes and PP/DP/PCP/DCP of 1.")
    if getattr(parallel, "enable_batch_sharded_sampling", False):
        raise ValueError("DMTP does not support batch-sharded sampling.")
    if config.kv_transfer_config is not None or config.lora_config is not None:
        raise ValueError("DMTP does not support KV transfer or LoRA.")
