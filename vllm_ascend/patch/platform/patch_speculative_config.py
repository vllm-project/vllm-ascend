import copy
import math
from dataclasses import replace
from typing import Any

from pydantic.dataclasses import dataclass as pydantic_dataclass
from pydantic.dataclasses import rebuild_dataclass
from transformers import DeepseekV2Config, PretrainedConfig
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.models.config import Qwen4ExpForConditionalGenerationConfig
from vllm.transformers_utils.configs.speculators import SpeculatorsConfig

from vllm_ascend.models.glm54.config import GLM54_TARGET_TYPES, get_glm54_mtp_config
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


def _ascend_hf_config_override(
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


def _validate_suffix_cascade_config(self) -> None:
    """Validate suffix -> draft-model cascade fields (backport of vllm#76995)."""
    from vllm.v1.worker.gpu.spec_decode.speculator_config import DraftModelSpeculatorConfig

    min_match = getattr(self, "suffix_cascade_min_match", 0)
    min_valid = getattr(self, "suffix_cascade_min_valid", 4)
    neural_tokens = getattr(self, "suffix_cascade_neural_tokens", None)

    if min_match < 0:
        raise ValueError(f"suffix_cascade_min_match must be >= 0, got {min_match}.")
    if min_valid < 1:
        raise ValueError(f"suffix_cascade_min_valid must be >= 1, got {min_valid}.")
    if min_match == 0:
        if neural_tokens is not None:
            raise ValueError("suffix_cascade_neural_tokens requires suffix_cascade_min_match > 0.")
        return

    config_cls = type(self.speculator_config)
    if not issubclass(config_cls, DraftModelSpeculatorConfig):
        raise ValueError(
            "suffix_cascade_min_match > 0 requires a draft-model speculative method "
            f"(e.g. 'dflash', 'eagle', 'eagle3', 'mtp', 'draft_model'), got method={self.method!r}."
        )
    if getattr(self, "draft_early_exit", False):
        raise ValueError("suffix_cascade_min_match > 0 is not supported with draft_early_exit.")
    if self.suffix_decoding_max_tree_depth < 1:
        raise ValueError(f"suffix_decoding_max_tree_depth must be >= 1, got {self.suffix_decoding_max_tree_depth}.")
    if min_match > self.suffix_decoding_max_tree_depth:
        raise ValueError(
            f"suffix_cascade_min_match ({min_match}) must be <= "
            f"suffix_decoding_max_tree_depth ({self.suffix_decoding_max_tree_depth})."
        )
    if self.num_speculative_tokens is not None and min_valid > self.num_speculative_tokens:
        raise ValueError(
            f"suffix_cascade_min_valid ({min_valid}) must be <= num_speculative_tokens ({self.num_speculative_tokens})."
        )
    if not (0 <= self.suffix_decoding_corpus_tokens < (1 << 31)):
        raise ValueError(
            f"suffix_decoding_corpus_tokens must be in [0, 2^31), got {self.suffix_decoding_corpus_tokens}."
        )
    if self.suffix_decoding_max_cached_requests < 0:
        raise ValueError(
            f"suffix_decoding_max_cached_requests must be >= 0, got {self.suffix_decoding_max_cached_requests}."
        )

    if neural_tokens is None and self.num_speculative_tokens is not None:
        draft_cfg = getattr(self, "draft_model_config", None)
        hf_cfg = getattr(draft_cfg, "hf_config", None)
        dflash_cfg = getattr(hf_cfg, "dflash_config", None)
        if isinstance(dflash_cfg, dict):
            block_size = dflash_cfg.get("block_size")
            if isinstance(block_size, int) and block_size > 1 and self.num_speculative_tokens > block_size - 1:
                self.suffix_cascade_neural_tokens = block_size - 1
                neural_tokens = self.suffix_cascade_neural_tokens

    if neural_tokens is not None:
        if neural_tokens < 1 or (
            self.num_speculative_tokens is not None and neural_tokens > self.num_speculative_tokens
        ):
            raise ValueError(
                f"suffix_cascade_neural_tokens ({neural_tokens}) must be in [1, {self.num_speculative_tokens}]."
            )


def _dspark_post_init(self):
    _orig_post_init(self)
    if self.use_dspark():
        _normalize_deepseek_dspark_draft(getattr(self, "draft_model_config", None))
        _normalize_glm_mla_dspark(self)
    if _INSTALL_SUFFIX_CASCADE_SHIM:
        _validate_suffix_cascade_config(self)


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


SpeculativeConfig.hf_config_override = staticmethod(_ascend_hf_config_override)
SpeculativeConfig.__post_init__ = _dspark_post_init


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


_INSTALL_SUFFIX_CASCADE_SHIM = "suffix_cascade_min_match" not in getattr(SpeculativeConfig, "__dataclass_fields__", {})


def _install_suffix_cascade_config_shim() -> None:
    """Backport vllm#76995 config fields & hooks on pre-#76995 vLLM builds.

    Automatically skipped once upstream SpeculativeConfig defines
    ``suffix_cascade_min_match``.
    """
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.suffix.config import SuffixSpeculatorConfig

    SpeculativeConfig.__annotations__["suffix_cascade_min_match"] = int
    SpeculativeConfig.suffix_cascade_min_match = 0  # type: ignore[attr-defined]
    SpeculativeConfig.__annotations__["suffix_cascade_min_valid"] = int
    SpeculativeConfig.suffix_cascade_min_valid = 4  # type: ignore[attr-defined]
    SpeculativeConfig.__annotations__["suffix_cascade_neural_tokens"] = int | None
    SpeculativeConfig.suffix_cascade_neural_tokens = None  # type: ignore[attr-defined]
    pydantic_dataclass(SpeculativeConfig)
    rebuild_dataclass(SpeculativeConfig, force=True)

    orig_compile_factors = SpeculativeConfig.compile_factors

    def _compile_factors_with_suffix_cascade(self):
        factors = orig_compile_factors(self)
        for key in (
            "suffix_cascade_min_match",
            "suffix_cascade_min_valid",
            "suffix_cascade_neural_tokens",
        ):
            factors.pop(key, None)
        return factors

    SpeculativeConfig.compile_factors = _compile_factors_with_suffix_cascade  # type: ignore[method-assign]

    orig_speculator_config = SpeculativeConfig.speculator_config.fget

    @property  # type: ignore[misc]
    def _speculator_config_with_suffix_cascade(self):
        cfg = orig_speculator_config(self)
        if getattr(self, "suffix_cascade_min_match", 0) > 0:
            cfg.prefer_dense_token_history = True
        return cfg

    SpeculativeConfig.speculator_config = _speculator_config_with_suffix_cascade  # type: ignore[assignment]

    @property  # type: ignore[misc]
    def _dflash_num_query_tokens(self) -> int:
        k = self.num_speculative_tokens
        if (
            getattr(self.spec_config, "suffix_cascade_min_match", 0) > 0
            and getattr(self.spec_config, "suffix_cascade_neural_tokens", None) is not None
        ):
            k = self.spec_config.suffix_cascade_neural_tokens
        return k + (0 if self.sample_from_anchor else 1)

    @property  # type: ignore[misc]
    def _dflash_num_lookahead_tokens(self) -> int:
        if not self.num_scheduled_spec_tokens:
            return 0
        return max(self.num_speculative_tokens, self.num_query_tokens)

    def _dflash_max_num_draft_seqs(self, max_num_batched_tokens: int) -> int | None:
        num_queries = self.num_query_tokens if self.num_scheduled_spec_tokens else 0
        return max_num_batched_tokens // num_queries if num_queries else None

    DFlashSpeculatorConfig.num_query_tokens = _dflash_num_query_tokens  # type: ignore[assignment]
    DFlashSpeculatorConfig.num_lookahead_tokens = _dflash_num_lookahead_tokens  # type: ignore[assignment]
    DFlashSpeculatorConfig.max_num_draft_seqs = _dflash_max_num_draft_seqs  # type: ignore[method-assign]

    orig_suffix_configure = SuffixSpeculatorConfig.configure

    @classmethod  # type: ignore[misc]
    def _suffix_configure_with_cascade_hint(cls, spec):
        if spec.model is not None and spec.model != cls.base_method:
            raise ValueError(
                "method='suffix' does not accept a draft model directly. "
                "To cascade GPU suffix decoding ahead of a draft model, set method to the "
                "draft-model method (e.g. 'dflash', 'eagle3', 'mtp', 'draft_model') "
                "together with `model` and `suffix_cascade_min_match > 0`."
            )
        return orig_suffix_configure.__func__(cls, spec)

    SuffixSpeculatorConfig.configure = _suffix_configure_with_cascade_hint  # type: ignore[method-assign]


if _INSTALL_SUFFIX_CASCADE_SHIM:
    _install_suffix_cascade_config_shim()


if vllm_version_is("0.36.0"):
    _install_qwen4_exp_speculative_patch()
    _install_draft_aux_hidden_state_forwarding()
