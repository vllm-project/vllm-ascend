# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from copy import copy, deepcopy
from typing import TYPE_CHECKING, Any

from vllm.distributed.utils import get_pp_indices
from vllm.models.hy_v4_flash.dfly_config import HYV4FlashDFlySpeculatorConfig
from vllm.transformers_utils.configs.hy_v4 import HYV4Config

from vllm_ascend.ops.triton.hy_v4_flash.attention_geometry import BATCH_VERIFY_MAX_QUERIES
from vllm_ascend.utils import vllm_version_is

if TYPE_CHECKING:
    from transformers import PreTrainedConfig

FUSE012 = "fuse012"

_MISSING = object()

DFLY_CHECKPOINT_PREFIX = "model.dfly_layers."

_FUSE012_DRAFT_FIELDS = (
    ("dfly_target_kv_layers", "target_kv_layers"),
    ("dfly_target_index_layer", "target_index_layer"),
    ("dfly_num_hidden_layers", "num_hidden_layers"),
    ("dfly_mtp_fusion", "mtp_fusion"),
    ("dfly_intermediate_size", "dfly_intermediate_size"),
    ("dfly_mask_token_id", "mask_token_id"),
    ("dfly_target_index_topk", "target_index_topk"),
    ("dfly_context_local_window", "context_local_window"),
    ("dfly_attn_post_proj_norm", "attn_post_proj_norm"),
    ("dfly_rms_norm_eps", "rms_norm_eps"),
    ("dfly_enable_lm_head_fp32", "enable_lm_head_fp32"),
    ("dfly_block_size", "dfly_block_size"),
    ("dfly_logit_correction_num_slots", "dfly_logit_correction_num_slots"),
    ("dfly_logit_correction_rank", "dfly_logit_correction_rank"),
    ("dfly_logit_correction_intermediate_size", "dfly_logit_correction_intermediate_size"),
    ("dfly_sample_from_anchor", "dfly_sample_from_anchor"),
    ("dfly_enable_confidence_head", "dfly_enable_confidence_head"),
    ("dfly_confidence_head_with_lc", "dfly_confidence_head_with_lc"),
    ("dfly_enable_hidden_correction", "enable_hidden_correction"),
    ("dfly_enable_ihc", "enable_ihc"),
    ("dfly_enable_logit_correction", "enable_logit_correction"),
)

_FUSE012_POSITIVE_FIELDS = {
    "dfly_num_hidden_layers",
    "dfly_intermediate_size",
    "dfly_block_size",
    "dfly_logit_correction_num_slots",
    "dfly_logit_correction_rank",
    "dfly_logit_correction_intermediate_size",
}


def extra_target_ignored_prefixes(config: "PreTrainedConfig") -> tuple[str, ...]:
    """Return declared auxiliary modules consumed by the embedded draft loader."""
    layers = getattr(config, "dfly_num_hidden_layers", 0)
    if type(layers) is int and layers > 0 and getattr(config, "dfly_enable_logit_correction", False) is True:
        return (f"{DFLY_CHECKPOINT_PREFIX}logit_correction.",)
    return ()


def _resolve_mtp_fusion(target: "PreTrainedConfig") -> Any:
    fusion = getattr(target, "dfly_mtp_fusion", _MISSING)
    if fusion is not _MISSING:
        return fusion
    return FUSE012 if getattr(target, "dfly_use_mtp_fuse012", False) is True else "slot0"


def _uses_fuse012(target: "PreTrainedConfig") -> bool:
    return _resolve_mtp_fusion(target) == FUSE012


def _positive_int(config: "PreTrainedConfig", field: str) -> int:
    value = getattr(config, field, None)
    if type(value) is not int or value < 1:
        raise ValueError(f"HY4.1 DFly requires a positive {field}")
    return value


def _required_field(config: "PreTrainedConfig", field: str) -> Any:
    try:
        return getattr(config, field)
    except AttributeError:
        raise ValueError(f"HY4.1 DFly requires {field}") from None


def _validate_fuse012_target(target: "PreTrainedConfig") -> dict[str, Any]:
    text = target.get_text_config()
    if text.model_type != "hy_v4_flash":
        raise ValueError("HY4.1 DFly requires a HY4 Flash target")
    fields = {}
    for source, _ in _FUSE012_DRAFT_FIELDS:
        if source == "dfly_mtp_fusion" and not hasattr(target, source):
            fields[source] = _resolve_mtp_fusion(target)
        elif source in _FUSE012_POSITIVE_FIELDS:
            fields[source] = _positive_int(target, source)
        else:
            fields[source] = _required_field(target, source)
    for field, expected in (
        ("dfly_use_mtp_fuse012", True),
        ("dfly_sample_from_anchor", True),
        ("dfly_attn_causal", True),
        ("dfly_enable_ihc", False),
        ("dfly_has_own_lm_head", False),
        ("dfly_enable_logit_correction", True),
        ("dfly_enable_hidden_correction", False),
    ):
        value = fields[field] if field in fields else getattr(target, field, None)
        if value is not expected:
            raise ValueError(f"HY4.1 DFly requires {field}={expected}")
    mask = fields["dfly_mask_token_id"]
    if type(mask) is not int or not 0 <= mask < text.vocab_size:
        raise ValueError("HY4.1 DFly mask token is outside the vocabulary")
    if _required_field(target, "dfly_mlp_type") != "dense" or fields["dfly_target_index_topk"] != text.index_topk:
        raise ValueError("HY4.1 DFly requires dense FFNs and the target index top-k")
    window = fields["dfly_context_local_window"]
    if window is not None and (type(window) is not int or window < 0):
        raise ValueError("HY4.1 DFly requires a nonnegative dfly_context_local_window or None")
    norm = fields["dfly_attn_post_proj_norm"]
    if norm is not None and type(norm) is not bool:
        raise ValueError("HY4.1 DFly requires a boolean dfly_attn_post_proj_norm or None")
    return fields


def _derive_fuse012_draft_config(target: "PreTrainedConfig") -> HYV4Config:
    fields = _validate_fuse012_target(target)
    text = target.get_text_config()
    draft = deepcopy(text)
    for source, destination in _FUSE012_DRAFT_FIELDS:
        setattr(draft, destination, deepcopy(fields[source]))
    draft.sample_from_anchor = fields["dfly_sample_from_anchor"]
    draft.intermediate_size = draft.dfly_intermediate_size
    draft.target_num_hidden_layers = text.num_hidden_layers
    draft.target_hidden_size = text.hidden_size
    draft.rope_parameters = AscendFlashDFlyConfig.target_rope_parameters(text, draft)
    draft.hidden_correction_intermediate_size = None
    draft.engram_layer_ids = None
    draft.routed_expert_hidden_size = None
    draft.n_routed_experts = draft.n_shared_experts = draft.num_experts = 0
    draft.num_nextn_predict_layers = draft.n_predict = 0
    draft.mlp_layer_types = ["dense"] * draft.num_hidden_layers
    draft.layer_types = ["indexed_attention"] * draft.num_hidden_layers
    draft.indexer_types = ["full"] * draft.num_hidden_layers
    draft.architectures = ["HYV4DFlyModel"]
    if not vllm_version_is("0.36.0"):
        # Main's DFly config validation reads unprefixed logit-correction fields.
        draft.logit_correction_num_slots = draft.dfly_logit_correction_num_slots
        draft.logit_correction_rank = draft.dfly_logit_correction_rank
        draft.logit_correction_intermediate_size = draft.dfly_logit_correction_intermediate_size
    values = draft.to_dict()
    values["model_type"] = "hy_v4_dfly"
    return HYV4Config.from_dict(values)


class AscendFlashDFlyConfig(HYV4FlashDFlySpeculatorConfig):
    """Resolve the embedded HY4 Flash draft using the Ascend runtime."""

    speculator_class = "vllm_ascend.worker.v2.spec_decode.dfly.speculator.AscendFlashDFlySpeculator"

    @classmethod
    def verify_target_parallel_config(cls, spec) -> None:
        super().verify_target_parallel_config(spec)
        pp_size = spec.target_parallel_config.pipeline_parallel_size
        if pp_size == 1:
            return

        # The drafter reads the target's local Top-K snapshots and KV pages.
        # Neither is sent with the hidden states across PP boundaries.
        num_layers = spec.target_model_config.hf_text_config.num_hidden_layers
        start, end = get_pp_indices(num_layers, pp_size - 1, pp_size)
        draft = spec.draft_model_config.hf_config
        indices = draft.target_index_layer
        if indices is None:
            raise ValueError("HY4 DFly requires target_index_layer to check the last PP stage")
        # Upstream expands a shared index only after parallel validation.
        sources = set(draft.target_kv_layers)
        sources.update([indices] if isinstance(indices, int) else indices)
        missing = sorted(sources.difference(range(start, end)))
        if missing:
            raise ValueError(
                f"HY4 DFly runs on the last PP stage [{start}, {end}) "
                "and requires local access to the KV cache and Top-K indices. "
                f"Off-stage layers: {missing}"
            )

    @classmethod
    def derive_draft_hf_config(cls, hf_config, *, target_config, model_path=None):
        if not hf_config.model_type.startswith("dummy_") and _uses_fuse012(target_config):
            return _derive_fuse012_draft_config(target_config)
        if vllm_version_is("0.36.0"):
            return super().derive_draft_hf_config(hf_config, target_config=target_config)
        return super().derive_draft_hf_config(hf_config, target_config=target_config, model_path=model_path)

    @classmethod
    def apply_options(cls, spec) -> None:
        if spec.kv_cache_dtype not in (None, "auto", "bfloat16", "fp8"):
            raise ValueError("HY4 DFly on Ascend supports auto, bfloat16 or fp8 KV cache")
        if spec.kv_cache_dtype == "fp8":
            # Upstream only recognizes CUDA's FP8 layout. Validate as inherited
            # here and check the explicit dtype against the target in the worker.
            spec = copy(spec)
            spec.kv_cache_dtype = None
        super().apply_options(spec)

    @classmethod
    def adapt_draft_model_config(cls, spec):
        target, draft = spec.target_model_config, spec.draft_model_config
        if _uses_fuse012(target.hf_config):
            config = draft.hf_text_config
            if target.quantization != "ascend":
                raise ValueError("HY4.1 fuse012 DFly requires a ModelSlim checkpoint with a BF16 draft")
            if config.dfly_logit_correction_intermediate_size % spec.target_parallel_config.tensor_parallel_size:
                raise ValueError("HY4.1 DFly correction width must be divisible by TP")
        elif getattr(target.hf_config, "dfly_has_own_lm_head", False) or getattr(
            draft.hf_text_config, "has_own_lm_head", False
        ):
            raise ValueError("HY4.1 DFly requires dfly_has_own_lm_head=False")
        if target.quantization != "ascend":
            return super().adapt_draft_model_config(spec)
        if draft.quantization not in (None, "ascend") or spec.quantization not in (None, "ascend"):
            raise ValueError("HY4 DFly must use the target ModelSlim checkpoint")

        # The Ascend loader resolves the quantization of each embedded tensor
        # from ModelSlim. Run the upstream shape, topology and RoPE checks on
        # local copies without entering its CUDA quantizer validation.
        validation = copy(spec)
        validation.target_model_config = copy(target)
        validation.draft_model_config = copy(draft)
        validation.target_model_config.quantization = None
        validation.draft_model_config.quantization = None
        validation.quantization = None
        super().adapt_draft_model_config(validation)
        draft.model_weights = target.model_weights
        draft.quantization = "ascend"

    @classmethod
    def resolve_num_speculative_tokens(cls, spec) -> None:
        target = spec.target_model_config.hf_config
        if _uses_fuse012(target):
            limit = min(
                _positive_int(target, "dfly_block_size"),
                _positive_int(target, "dfly_logit_correction_num_slots"),
                BATCH_VERIFY_MAX_QUERIES - 1,
            )
            if spec.num_speculative_tokens is None:
                spec.num_speculative_tokens = limit
            super().resolve_num_speculative_tokens(spec)
            if spec.num_speculative_tokens > limit:
                raise ValueError(f"HY4.1 DFly supports at most {limit} proposals from the anchor")
        else:
            super().resolve_num_speculative_tokens(spec)
