import math
from dataclasses import replace
from typing import Any, Literal, get_args

import vllm.config.speculative as speculative_config
from transformers import DeepseekV2Config, PretrainedConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig
from vllm.transformers_utils.configs.speculators import SpeculatorsConfig

from vllm_ascend.utils import is_deepseek_v41, vllm_version_is

_orig_post_init = SpeculativeConfig.__post_init__
_orig_hf_config_override = SpeculativeConfig.hf_config_override


# Transformers 5.14 inherited a hidden_size % num_heads check from Llama in
# DeepseekV2Config. K3 MLA has independent projection/head dimensions (e.g.
# hidden_size=7168, num_heads=96), so that MHA constraint does not apply.
# strict stores unbound validators; patch that entry, not all config validation.
if hasattr(DeepseekV2Config, "__class_validators__"):
    _orig_validate_architecture = DeepseekV2Config.validate_architecture

    def _validate_dspark_architecture(config):
        if config.model_type != "k3_dspark":
            _orig_validate_architecture(config)

    DeepseekV2Config.__class_validators__ = [
        _validate_dspark_architecture if validator is _orig_validate_architecture else validator
        for validator in DeepseekV2Config.__class_validators__
    ]


# Identify the deployed z-lab/Kimi-K2.5-DFlash checkpoint independently of its
# local directory name. Other DFlash checkpoints may require the new YaRN math.
_KIMI_DFLASH_CONFIG = (
    ("model_type", "qwen3"),
    ("hidden_size", 7168),
    ("vocab_size", 163840),
    ("num_target_layers", 61),
)
_KIMI_DFLASH_TARGET_LAYER_IDS = (1, 12, 24, 35, 47, 58)
_KIMI_DFLASH_YARN_PARAMS = (
    ("rope_type", "yarn"),
    ("factor", 64.0),
    ("mscale", 1.0),
    ("mscale_all_dim", 1.0),
    ("original_max_position_embeddings", 4096),
)


def _normalize_kimi_dflash_rope(hf_config: PretrainedConfig) -> None:
    """Preserve this legacy Kimi draft's vLLM 0.29 YaRN amplitude.

    vLLM #56446 starts honoring mscale/mscale_all_dim for plain YaRN. For
    this checkpoint their ratio is 1, instead of the old 1 + 0.1 * log(64),
    which reduces draft acceptance. Make the old amplitude explicit only for
    the known config; an explicit attention_factor always takes precedence.
    This compatibility shim can go away once the checkpoint specifies it.
    """
    if "DFlashDraftModel" not in (getattr(hf_config, "architectures", None) or ()):
        return
    if any(getattr(hf_config, key, None) != value for key, value in _KIMI_DFLASH_CONFIG):
        return
    dflash_config = getattr(hf_config, "dflash_config", None) or {}
    if tuple(dflash_config.get("target_layer_ids") or ()) != _KIMI_DFLASH_TARGET_LAYER_IDS:
        return

    # Transformers 5 stores the old rope_scaling field in rope_parameters.
    # Copy before updating so a shared source dict is not modified in place.
    rope_field = "rope_parameters"
    rope_params = getattr(hf_config, rope_field, None)
    if rope_params is None:
        rope_field = "rope_scaling"
        rope_params = getattr(hf_config, rope_field, None)
    if not isinstance(rope_params, dict) or rope_params.get("attention_factor") is not None:
        return
    if any(rope_params.get(key) != value for key, value in _KIMI_DFLASH_YARN_PARAMS):
        return

    legacy_attention_factor = 1.0 + 0.1 * math.log(rope_params["factor"])
    setattr(hf_config, rope_field, {**rope_params, "attention_factor": legacy_attention_factor})


def _normalize_legacy_qwen3_dspark_config(
    hf_config: PretrainedConfig,
    transformers_mtp_overrides: dict[str, Any] | None = None,
) -> PretrainedConfig:
    if transformers_mtp_overrides is not None:
        # The Transformers MTP draft is built from the target config: upstream
        # applies the overrides and none of the checkpoint rewrites below apply.
        return _orig_hf_config_override(  # type: ignore[call-arg]
            hf_config, transformers_mtp_overrides
        )
    # #63205 renames this legacy architecture before returning to our hook.
    legacy_qwen3_dspark = hf_config.model_type == "qwen3" and "DSparkDraftModel" in (hf_config.architectures or ())
    hf_config = _orig_hf_config_override(hf_config)
    _normalize_kimi_dflash_rope(hf_config)
    # Plain glm5_next MTP remapping is handled natively by upstream
    # SpeculativeConfig.hf_config_override since v0.32.0; the VL
    # glm5_next_text wrapper is not.
    if hf_config.model_type == "glm5_next_text":
        n_predict = getattr(hf_config, "num_nextn_predict_layers", None)
        hf_config.model_type = "glm5_next_mtp"
        hf_config.update(
            {
                "n_predict": n_predict,
                "architectures": ["Glm5NextMTPModel"],
            }
        )
    if legacy_qwen3_dspark:
        dflash_config = hf_config.dflash_config
        hf_config.update(
            {
                "architectures": ["Qwen3DSparkModel"],
                "mask_token_id": dflash_config["mask_token_id"],
                "target_layer_ids": dflash_config["target_layer_ids"],
            }
        )
    return hf_config


def _normalize_deepseek_dspark_draft(draft_model_config) -> None:
    """Restore the DSpark draft architecture after VL config conversion.

    DeepSeek-V4-Vision uses the same checkpoint for the target and DSpark
    drafter.  vLLM first rewrites that checkpoint to ``DSparkDraftModel``, but
    rebuilding ``model_arch_config`` with multimodal detection can restore the
    top-level ``*ForConditionalGeneration`` architecture.  The drafter would
    then instantiate a second full VL target and register duplicate attention
    layer names.  Update both config representations without re-running the
    multimodal architecture conversion.
    """
    hf_config = getattr(draft_model_config, "hf_config", None)
    text_config = getattr(hf_config, "text_config", None)
    draft_text_config = text_config if text_config is not None else hf_config
    root_model_type = getattr(hf_config, "model_type", None)
    is_deepseek_v41_model = is_deepseek_v41(hf_config)
    if (
        hf_config is None
        or (root_model_type != "deepseek_v4" and not is_deepseek_v41_model)
        or getattr(draft_text_config, "dspark_target_layer_ids", None) is None
    ):
        return

    architecture = "DeepseekV41DSparkModel" if is_deepseek_v41_model else "DSparkDraftModel"
    if is_deepseek_v41_model:
        # The DeepSeek V4.1 target and draft experts intentionally have different
        # widths.  SpeculativeConfig owns a private config copy, so adapting
        # these fields cannot alter the target model.
        draft_experts_per_token = getattr(draft_text_config, "dspark_num_experts_per_tok", None)
        draft_updates = {
            "n_routed_experts": draft_text_config.dspark_n_routed_experts,
            "n_mtp_layers": getattr(draft_text_config, "num_nextn_predict_layers", 3),
        }
        if draft_experts_per_token is not None:
            draft_updates["num_experts_per_tok"] = draft_experts_per_token
        draft_text_config.update(draft_updates)
    normalized_model_type = "deepseek_v41" if is_deepseek_v41_model else str(root_model_type)
    hf_config.update(
        {
            "architectures": [architecture],
            "model_type": normalized_model_type,
        }
    )
    arch_updates = dict(
        architectures=[architecture],
        model_type=normalized_model_type,
        is_mm_prefix_lm=False,
    )
    if is_deepseek_v41_model:
        arch_updates.update(
            num_experts=draft_text_config.n_routed_experts,
            text_model_type=getattr(draft_text_config, "model_type", None),
        )
        if draft_experts_per_token is not None:
            arch_updates["num_experts_per_token"] = draft_experts_per_token
    draft_model_config.model_arch_config = replace(
        draft_model_config.model_arch_config,
        **arch_updates,
    )
    architectures = draft_model_config.model_arch_config.architectures
    model_info, architecture = draft_model_config.registry.inspect_model_cls(
        architectures,
        draft_model_config,
    )
    draft_model_config._model_info = model_info
    draft_model_config._architecture = architecture


def _dspark_post_init(self):
    _orig_post_init(self)
    if self.use_dspark():
        draft_model_config = getattr(self, "draft_model_config", None)
        draft_hf_config = getattr(draft_model_config, "hf_config", None)
        _normalize_deepseek_dspark_draft(draft_model_config)
        # deepseek v4 dspark
        if getattr(draft_hf_config, "ptd_token_id", None) is None:  # type: ignore
            draft_hf_config.ptd_token_id = getattr(draft_hf_config, "dspark_noise_token_id", None)  # type: ignore
        # gqa backend dspark
        if getattr(draft_hf_config, "ptd_token_id", None) is None:  # type: ignore
            draft_hf_config.ptd_token_id = getattr(draft_hf_config, "mask_token_id", None)  # type: ignore
        _normalize_glm_mla_dspark(self)


def _normalize_glm_mla_dspark(self):
    """Restore MLA architecture erased by the pinned Speculators DSpark converter.

    Remove this narrow compatibility shim when upstream Speculators conversion
    preserves Glm5DSparkForCausalLM and its MLA architecture metadata.
    """
    draft = getattr(self, "draft_model_config", None)
    config = getattr(draft, "hf_config", None)
    if draft is None or not isinstance(config, SpeculatorsConfig):
        return
    source, _ = SpeculatorsConfig.get_config_dict(draft.model, revision=getattr(draft, "revision", None))
    if "Glm5DSparkForCausalLM" not in (source.get("architectures") or ()):
        return
    mla_fields = ("q_lora_rank", "kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    if any(not isinstance(getattr(config, name, None), int) or getattr(config, name) <= 0 for name in mla_fields):
        raise ValueError("Glm5DSparkForCausalLM requires dense MLA projection dimensions; cannot use GQA weights.")
    config.architectures = ["Glm5DSparkForCausalLM"]
    self.update_arch_()
    draft.model_arch_config = replace(draft.model_arch_config, is_deepseek_mla=True)


SpeculativeConfig.hf_config_override = staticmethod(_normalize_legacy_qwen3_dspark_config)
SpeculativeConfig.__post_init__ = _dspark_post_init

if "glm5_next_mtp" not in get_args(speculative_config.MTPModelTypes):
    speculative_config.MTPModelTypes = Literal[(*get_args(speculative_config.MTPModelTypes), "glm5_next_mtp")]


_QWEN4_EXP_SPECULATIVE_METHOD_ERROR = (
    "Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers"
)
_QWEN4_EXP_DSPARK_AUX_SOURCES = ("block_input", "hc_mix")
_QWEN4_EXP_PATCH_MARK = "_ascend_qwen4_exp_speculative_patch"


def _supports_native_qwen4_exp_hc_mix() -> bool:
    """Return True when upstream Qwen4Exp supports native 'hc_mix' aux capture."""
    try:
        from vllm.models.qwen4_exp.common import hyperconnection as qwen4_hc
    except ImportError:
        return False
    resolver = getattr(qwen4_hc, "resolve_aux_hidden_state_source", None)
    sources = getattr(qwen4_hc, "_AUX_HIDDEN_STATE_SOURCES", ())
    return callable(resolver) and (not sources or "hc_mix" in sources)


def _normalize_qwen4_dflash2_aux_source(draft_hf_config) -> None:
    aux_source = getattr(draft_hf_config, "aux_hidden_state", None)
    artifact = getattr(draft_hf_config, "specforge_artifact", None)
    is_sglang = isinstance(artifact, dict) and artifact.get("format") == "sglang"
    if aux_source == "block_input" or (aux_source in (None, "") and is_sglang):
        draft_hf_config.aux_hidden_state = "hc_mix"


def _install_qwen4_exp_speculative_patch() -> None:
    """Relax the Qwen4Exp draft gate exactly once.

    The installed wrapper resolves the upstream callable through its closure
    instead of a module global, so re-executing this module cannot turn the
    wrapper into its own upstream (RecursionError). The attribute mark makes
    repeated installs a no-op.
    """

    current = Qwen4ExpForConditionalGenerationConfig.verify_and_update_config
    if getattr(current, _QWEN4_EXP_PATCH_MARK, False):
        return

    def _ascend_qwen4_exp_verify_and_update_config(vllm_config, _upstream=current) -> None:
        spec_config = getattr(vllm_config, "speculative_config", None)
        draft_model_config = getattr(spec_config, "draft_model_config", None)
        draft_architectures = getattr(draft_model_config, "architectures", None) or ()
        is_dflash2 = getattr(spec_config, "method", None) == "dflash" and "DFlash2DraftModel" in draft_architectures
        # Remove this exception with the local block-input hooks once
        # https://github.com/vllm-project/vllm/pull/72364 reaches both pins.
        draft_hf_config = getattr(draft_model_config, "hf_config", None)
        aux_source = getattr(draft_hf_config, "aux_hidden_state", None)
        parallel_config = getattr(vllm_config, "parallel_config", None)
        is_dspark_method = getattr(spec_config, "method", None) == "dspark"
        is_dspark = (
            is_dspark_method
            and "Qwen3DSparkModel" in draft_architectures
            and aux_source in _QWEN4_EXP_DSPARK_AUX_SOURCES
            and getattr(parallel_config, "pipeline_parallel_size", 1) == 1
        )
        if (
            is_dspark
            and draft_hf_config is not None
            and aux_source == "block_input"
            and _supports_native_qwen4_exp_hc_mix()
        ):
            # Normalize legacy DSpark 'block_input' alias to upstream's 'hc_mix'
            # before model construction invokes resolve_aux_hidden_state_source().
            draft_hf_config.aux_hidden_state = "hc_mix"
        if (
            is_dflash2
            and draft_hf_config is not None
            and (getattr(parallel_config, "pipeline_parallel_size", 1) == 1 or _supports_native_qwen4_exp_hc_mix())
        ):
            _normalize_qwen4_dflash2_aux_source(draft_hf_config)
        if not (is_dflash2 or is_dspark):
            _upstream(vllm_config)
            if is_dspark_method:
                # Newer upstream releases allow 'dspark' broadly on OOT platforms;
                # keep Ascend Qwen4Exp DSpark gated to the supported Qwen3DSparkModel,
                # PP=1, and block_input/hc_mix combination.
                raise NotImplementedError(
                    "Qwen4Exp DSpark speculative decoding on Ascend currently supports "
                    "only Qwen3DSparkModel with aux_hidden_state in ('block_input', 'hc_mix') "
                    "and pipeline_parallel_size == 1"
                )
            return

        try:
            _upstream(vllm_config)
        except NotImplementedError as exc:
            # This is the final check in the pinned upstream implementation. Match
            # its full message so newer or unrelated validation failures still fail.
            if str(exc) != _QWEN4_EXP_SPECULATIVE_METHOD_ERROR:
                raise

    setattr(_ascend_qwen4_exp_verify_and_update_config, _QWEN4_EXP_PATCH_MARK, True)
    Qwen4ExpForConditionalGenerationConfig.verify_and_update_config = staticmethod(
        _ascend_qwen4_exp_verify_and_update_config
    )


if vllm_version_is("0.35.0"):
    _install_qwen4_exp_speculative_patch()
