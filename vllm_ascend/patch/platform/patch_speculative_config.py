import copy
import json
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, get_args

import vllm.config.speculative as speculative_config
from safetensors import SafetensorError, safe_open
from transformers import DeepseekV2Config, PretrainedConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig
from vllm.transformers_utils.configs.speculators import SpeculatorsConfig

from vllm_ascend.models.glm54.config import GLM54_TARGET_TYPES, get_glm54_mtp_config
from vllm_ascend.utils import is_deepseek_v41, vllm_version_is

_SAFE_WEIGHTS_INDEX_NAME = "model.safetensors.index.json"
_QWEN3_5_MTP_WEIGHT_PREFIX = "mtp."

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
    # Remove this branch once all supported vLLM versions build text-only GLM Loop MTP
    # drafts with physical layer IDs and matching quantization exclusions (vLLM #77220).
    if hf_config.model_type in GLM54_TARGET_TYPES:
        return get_glm54_mtp_config(hf_config)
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


def _checkpoint_has_qwen3_5_mtp_weights(model_path: str | os.PathLike[str] | None) -> bool | None:
    """Inspect a local safetensors checkpoint for ``mtp.*`` keys without loading tensor data.

    Returns ``True`` when an ``mtp.*`` tensor exists, ``False`` when metadata
    was inspected cleanly and contains no ``mtp.*`` tensors, or ``None`` when
    the checkpoint is remote, non-safetensors, empty, or unreadable so
    validation defers to the normal loader.
    """
    if not model_path or not isinstance(model_path, (str, os.PathLike)):
        return None

    checkpoint_dir = Path(model_path)
    if not checkpoint_dir.is_dir():
        return None

    index_path = checkpoint_dir / _SAFE_WEIGHTS_INDEX_NAME
    if index_path.is_file():
        try:
            with index_path.open(encoding="utf-8") as index_file:
                index = json.load(index_file)
        except (OSError, ValueError):
            return None
        if not isinstance(index, dict):
            return None
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            return None
        return any(name.startswith(_QWEN3_5_MTP_WEIGHT_PREFIX) for name in weight_map)

    try:
        weight_files = sorted(checkpoint_dir.glob("*.safetensors"))
        if not weight_files:
            return None

        saw_tensor = False
        for weight_file in weight_files:
            with safe_open(str(weight_file), framework="pt", device="cpu") as weights:
                tensor_names = weights.keys()
                if tensor_names:
                    saw_tensor = True
                if any(name.startswith(_QWEN3_5_MTP_WEIGHT_PREFIX) for name in tensor_names):
                    return True
    except (OSError, SafetensorError):
        return None
    return False if saw_tensor else None


def _validate_qwen3_5_mtp_checkpoint(speculative_config: SpeculativeConfig) -> None:
    """Fail fast when a local Qwen3.5 MTP checkpoint lacks ``mtp.*`` tensors."""
    method = getattr(speculative_config, "method", None)
    # Upstream vLLM normalizes method="qwen3_5_mtp" to "mtp" inside
    # SpeculativeConfig.__post_init__ (v0.36.0 and main); match both so both
    # normalized configs and older callers are covered.
    if method not in ("mtp", "qwen3_5_mtp"):
        return

    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    if draft_model_config is None:
        return
    draft_hf_config = getattr(draft_model_config, "hf_config", None)
    if getattr(draft_hf_config, "model_type", None) != "qwen3_5_mtp" and method != "qwen3_5_mtp":
        return
    # Dummy loading skips checkpoint tensors on disk.
    # SpeculativeConfig keeps draft_load_config separate from draft_model_config
    # (ModelConfig has no load_format field). Target-level vllm_config.load_config
    # is created after create_speculative_config(), so it is not available here.
    draft_load_config = getattr(speculative_config, "draft_load_config", None)
    if getattr(draft_load_config, "load_format", None) == "dummy":
        return

    # TODO(vllm-ascend#15201): Remove this preflight once upstream vLLM
    # validates local Qwen3.5 MTP checkpoint weights during SpeculativeConfig
    # initialization across all supported versions (v0.36.0 fails late in
    # default_loader.py; main only checks inside Qwen3_5MTP.load_weights after
    # target weights are already loaded).
    model_path = getattr(draft_model_config, "model", None)
    if _checkpoint_has_qwen3_5_mtp_weights(model_path) is False:
        raise ValueError(
            "Qwen3.5 MTP speculative decoding was requested, but the local "
            f"checkpoint {model_path!r} does not contain any 'mtp.*' tensors. "
            "SFT exports often save only the language-model backbone and drop "
            "the pretrained MTP head. Disable speculative decoding, "
            "or export/merge the original MTP tensors before serving."
        )


def _speculative_config_post_init(self):
    _orig_post_init(self)
    _validate_qwen3_5_mtp_checkpoint(self)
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
SpeculativeConfig.__post_init__ = _speculative_config_post_init

if "glm5_next_mtp" not in get_args(speculative_config.MTPModelTypes):
    speculative_config.MTPModelTypes = Literal[(*get_args(speculative_config.MTPModelTypes), "glm5_next_mtp")]


_QWEN4_EXP_SPECULATIVE_METHOD_ERROR = (
    "Qwen4Exp speculative decoding supports only its native MTP checkpoint and linear n-gram proposers"
)
_QWEN4_EXP_PATCH_MARK = "_ascend_qwen4_exp_speculative_patch"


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
        if not is_dflash2:
            _upstream(vllm_config)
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


_DRAFT_AUX_HIDDEN_STATE_OVERRIDE_KEY = "aux_hidden_state"
_SELECT_DRAFT_HF_OVERRIDES_PATCH_MARK = "_ascend_select_draft_hf_overrides_patch"


def _install_draft_aux_hidden_state_forwarding() -> None:
    """Forward ``aux_hidden_state`` to the draft on v0.36.0.

    v0.36.0's ``_select_draft_hf_overrides`` keeps only RoPE keys, so a DFlash2
    checkpoint that selects its aux tap through ``--hf-overrides`` never sees
    the value. Pinned main forwards the key as part of vllm-project/vllm#72364;
    mirror only that forwarding here and leave every other key upstream-owned.
    """

    current = SpeculativeConfig._select_draft_hf_overrides
    if getattr(current, _SELECT_DRAFT_HF_OVERRIDES_PATCH_MARK, False):
        return

    def _ascend_select_draft_hf_overrides(overrides, _upstream=current):
        selected = _upstream(overrides)
        value = overrides.get(_DRAFT_AUX_HIDDEN_STATE_OVERRIDE_KEY)
        if value is not None:
            selected[_DRAFT_AUX_HIDDEN_STATE_OVERRIDE_KEY] = copy.deepcopy(value)
        return selected

    setattr(_ascend_select_draft_hf_overrides, _SELECT_DRAFT_HF_OVERRIDES_PATCH_MARK, True)
    SpeculativeConfig._select_draft_hf_overrides = staticmethod(_ascend_select_draft_hf_overrides)


if vllm_version_is("0.36.0"):
    _install_qwen4_exp_speculative_patch()
    _install_draft_aux_hidden_state_forwarding()
