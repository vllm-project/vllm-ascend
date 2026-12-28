# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check target and draft compatibility before packing DeepSeek-V4.1 weights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from vllm import envs
from vllm.config.compilation import CUDAGraphMode

from .shape import (
    DRAFT_EXPERTS,
    DRAFT_TOPK,
    HC_MULT,
    HIDDEN,
    INTERMEDIATE,
    LAYERS,
    MAX_LENGTH,
    MX_GROUP_SIZE,
    PROPOSALS,
    QUANT_MODE_W4A4,
    QUANT_MODE_W4A8,
    SWIGLU_LIMIT,
    TARGET_EXPERTS,
    TARGET_TOPK,
    TP_SIZE,
    VOCAB,
    decode_shape,
)
from .shape import DecodeShape as DecodeShape
from .shape import active_shape as active_shape

_INVALID_QUANT_MODE = object()
_SUPPORTED_QUANT_MODES = (QUANT_MODE_W4A4, QUANT_MODE_W4A8)


def _normalize_quant_mode(raw: Any) -> str | object | None:
    if not raw:
        return None
    mode = str(raw).upper()
    if mode in ("MXFP4", "FP4"):
        return QUANT_MODE_W4A4
    return mode if mode in _SUPPORTED_QUANT_MODES else _INVALID_QUANT_MODE


def quant_mode(config: Any, quant: Any) -> str | None:
    description = getattr(quant, "quant_description", None) or {}
    hf = getattr(config, "quantization_config", None) or {}
    desc_mode = _normalize_quant_mode(description.get("model_quant_type"))
    hf_mode = _normalize_quant_mode(hf.get("model_quant_type"))
    algo_mode = _normalize_quant_mode(hf.get("moe_quant_algo"))
    if _INVALID_QUANT_MODE in (desc_mode, hf_mode, algo_mode) or (desc_mode and hf_mode and desc_mode != hf_mode):
        return None
    mode = desc_mode or hf_mode or algo_mode or QUANT_MODE_W4A8
    assert isinstance(mode, str)
    group_size = description.get("group_size", hf.get("group_size", MX_GROUP_SIZE))
    if group_size != MX_GROUP_SIZE or quant is None:
        return None
    if quant.get_name() == "ascend":
        return mode if isinstance(desc_mode, str) else None
    if quant.get_name() != "deepseek_v4_fp8" or getattr(quant, "expert_dtype", None) != "fp4":
        return None
    block_size = tuple(quant.weight_block_size or (MX_GROUP_SIZE, MX_GROUP_SIZE))
    return mode if block_size == (MX_GROUP_SIZE, MX_GROUP_SIZE) else None


def kernels() -> Any:
    from .ops import kernels as package

    return package


def _check_kernel_wheel_abi() -> tuple[bool, str]:
    try:
        kernels().verify_runtime_contract(min_abi="1.0")
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        return False, f"upgrade dsv41_kernels to a compatible ABI 1.0 build ({exc})"
    return True, ""


def _tp8(parallel: Any) -> bool:
    return (
        parallel is not None
        and parallel.tensor_parallel_size == TP_SIZE
        and parallel.pipeline_parallel_size == parallel.data_parallel_size == 1
        and parallel.decode_context_parallel_size == parallel.prefill_context_parallel_size == 1
        and not (parallel.enable_expert_parallel or parallel.enable_eplb or parallel.use_sequence_parallel_moe)
        and not parallel.eplb_config.num_redundant_experts
        and not getattr(parallel, "use_ubatching", False)
    )


def _mxfp4(config: Any, quant: Any, experts: int, topk: int) -> bool:
    # The quantizer can report its FP4 default before the model context is installed.
    return (
        quant_mode(config, quant) is not None
        and getattr(config, "expert_dtype", "fp4") == "fp4"
        and getattr(config, "hidden_size", None) == HIDDEN
        and getattr(config, "moe_intermediate_size", None) == INTERMEDIATE
        and getattr(config, "n_shared_experts", None) == 1
        and (getattr(config, "n_routed_experts", None), getattr(config, "num_experts_per_tok", None)) == (experts, topk)
        and getattr(config, "scoring_func", None) == "sqrtsoftplus"
        and getattr(config, "norm_topk_prob", None) is True
        and getattr(config, "swiglu_limit", SWIGLU_LIMIT) == SWIGLU_LIMIT
    )


def _check_runtime_constraints(vllm_config: Any, ascend: Any, *, draft: bool) -> str | None:
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
    from vllm_ascend.utils import is_deepseek_v41

    spec = vllm_config.speculative_config
    model = vllm_config.model_config
    finegrained_tp = ascend.finegrained_tp_config
    steps = getattr(spec, "num_speculative_tokens", None)
    graph_mode = vllm_config.compilation_config.cudagraph_mode
    hf = getattr(model, "hf_text_config", None) or model.hf_config

    if vllm_config.scheduler_config.max_num_seqs != 1:
        return "requires max_num_seqs=1"
    if model.max_model_len > MAX_LENGTH:
        return f"requires max_model_len <= {MAX_LENGTH}"
    # The separately validated DSpark checkpoint has its own layer count.
    if not draft and getattr(hf, "num_hidden_layers", None) != LAYERS:
        return f"requires {LAYERS} target layers"
    if not draft and getattr(hf, "num_hash_layers", 0):
        return "requires a target without hash layers"
    if steps not in PROPOSALS or getattr(vllm_config, "num_spec_tokens_for_verification", None) != steps:
        return "requires the matching five- or seven-token verification layout"
    if getattr(vllm_config, "ubatch_runner", None) is not None:
        return "requires decode without microbatching"
    if not get_current_hardware_profile().supports(HardwareCapability.DSV41_PACKED_CACHE):
        return "DSV4.1 packed-cache hardware support required"
    if not (is_deepseek_v41(model.hf_config) and _tp8(vllm_config.parallel_config)):
        return "DeepSeek-V4.1 requires pure TP8 without EP, EPLB, CP or microbatching"
    if (
        max(
            finegrained_tp.lmhead_tensor_parallel_size,
            finegrained_tp.embedding_tensor_parallel_size,
            finegrained_tp.shared_expert_tensor_parallel_size,
        )
        > 1
    ):
        return "incompatible LM-head, embedding or shared-expert TP"
    if vllm_config.kernel_config.moe_backend in ("deep_gemm_mega_moe", "deep_gemm_mega_moe_opt"):
        return "incompatible DeepGEMM expert layout"
    if ascend.enable_force_eplb or ascend.mix_placement or ascend.enable_shared_expert_dp:
        return "incompatible expert placement"
    if ascend.rl_config.enabled or ascend.weight_nz_mode != 2:
        return "requires weight_nz_mode=2 without RL weight reload"
    if vllm_config.lora_config or model.enable_sleep_mode or envs.VLLM_BATCH_INVARIANT:
        return "incompatible LoRA, sleep mode or batch invariance"
    if not (spec and spec.method == "dspark" and not getattr(spec, "enable_adaptive_verification", False)):
        return "requires DSpark with five or seven fixed proposals"
    if not (spec.draft_model_config and _tp8(spec.draft_parallel_config)):
        return "requires a TP8 draft model"
    if graph_mode is None or graph_mode.decode_mode() != CUDAGraphMode.FULL:
        return "requires FULL ACLGraph decode"
    if not draft and not _mxfp4(model.hf_config, vllm_config.quant_config, TARGET_EXPERTS, TARGET_TOPK):
        return (
            f"requires target MXFP4 ({TARGET_EXPERTS} experts, top-{TARGET_TOPK}, "
            f"{MX_GROUP_SIZE}x{MX_GROUP_SIZE} blocks)"
        )
    return None


def can_enable_low_latency(
    vllm_config: Any, ascend: Any, *, draft: bool = False
) -> tuple[bool, str, DecodeBackend | None]:
    """Validate both weight layouts before the target loader can pack its first expert."""
    # The runner reserves graph rows by verification width, which can differ from proposal count.
    failure = _check_runtime_constraints(vllm_config, ascend, draft=draft)
    if failure is not None:
        return False, failure, None

    spec = vllm_config.speculative_config
    model = vllm_config.model_config
    # Mirror the DSpark loader. A separate checkpoint owns its quantization.
    draft_quant = vllm_config.quant_config
    if not draft and spec.draft_model_config.model != model.model:
        from vllm.model_executor.models.utils import get_draft_quant_config

        draft_quant = get_draft_quant_config(vllm_config)
    if not _mxfp4(spec.draft_model_config.hf_text_config, draft_quant, DRAFT_EXPERTS, DRAFT_TOPK):
        return (
            False,
            f"requires draft MXFP4 ({DRAFT_EXPERTS} experts, top-{DRAFT_TOPK}, {MX_GROUP_SIZE}x{MX_GROUP_SIZE} blocks)",
            None,
        )

    abi_ok, abi_reason = _check_kernel_wheel_abi()
    if not abi_ok:
        return False, abi_reason, None

    target_mode = quant_mode(model.hf_config, vllm_config.quant_config)
    draft_mode = quant_mode(spec.draft_model_config.hf_text_config, draft_quant)
    # Inherit top-level model_quant_type (e.g., --hf-overrides) only for a shared checkpoint
    # when the draft config does not declare its own precision or algorithm.
    draft_hf = getattr(spec.draft_model_config.hf_text_config, "quantization_config", None) or {}
    if (
        spec.draft_model_config.model == model.model
        and draft_mode != target_mode
        and target_mode in _SUPPORTED_QUANT_MODES
        and not (getattr(draft_quant, "quant_description", None) or {}).get("model_quant_type")
        and not draft_hf.get("model_quant_type")
        and not draft_hf.get("moe_quant_algo")
    ):
        draft_mode = target_mode
    return True, "", DecodeBackend(decode_shape(vllm_config), target_mode, draft_mode)


def is_specialized_decode_enabled(ascend_config: Any | None = None) -> bool:
    if ascend_config is None:
        from vllm_ascend.ascend_config import get_ascend_config

        try:
            ascend_config = get_ascend_config()
        except RuntimeError:
            return False
    return getattr(ascend_config, "decode_backend", "auto") == "latency_specialized"


def create_decoder(model: Any, *, draft: bool) -> Any:
    if not is_specialized_decode_enabled():
        return None
    from .executor import DraftSpecializedDecoder, TargetSpecializedDecoder

    return DraftSpecializedDecoder(model) if draft else TargetSpecializedDecoder(model)


def is_tp8_vocab_embedding_eligible(config: Any, parallel: Any) -> bool:
    return (
        is_specialized_decode_enabled()
        and not getattr(config, "tie_word_embeddings", False)
        and (config.vocab_size, config.hidden_size, config.hc_mult) == (VOCAB, HIDDEN, HC_MULT)
        and _tp8(parallel)
    )


def is_uniform_dspark_decode_batch(batch: Any, shape: DecodeShape) -> bool:
    return (
        batch.num_reqs == shape.max_reqs
        and batch.num_tokens == shape.target_rows
        and not batch.has_prefill
        and not batch.has_structured_output_reqs
        and not batch.is_dummy
    )


def validate_backend(vllm_config: Any, ascend: Any, *, draft: bool) -> tuple[bool, str, DecodeBackend | None]:
    if vllm_config.model_config.architecture not in ("DeepseekV41ForCausalLM", "DeepseekV41DSparkModel"):
        return False, f"Unsupported decode architecture {vllm_config.model_config.architecture}", None
    return can_enable_low_latency(vllm_config, ascend, draft=draft)


@dataclass(frozen=True, slots=True)
class DecodeBackend:
    """Load worker-only modules after preflight, never during configuration parsing."""

    shape: DecodeShape
    target_mode: str | None
    draft_mode: str | None

    def open_window(self, device_group: Any, cpu_group: Any, rank: int) -> Any:
        comm = kernels().comm
        return comm.UbMemWindowContext.create(device_group, cpu_group, rank, comm.UbMemConfig())

    def speculator_class(self) -> type[Any]:
        from .speculator import SpecializedDSparkSpeculator

        return SpecializedDSparkSpeculator

    def make_metadata_replay(self) -> Any:
        from vllm_ascend.ops.rope_dsv4 import snapshot_default_rope
        from vllm_ascend.ops.triton.packed_cache_slot_mapping import _outputs_may_overlap

        from .replay import DecodeMetadataReplay

        return DecodeMetadataReplay(self.shape, _outputs_may_overlap, snapshot_default_rope)

    def create_metadata_ext(self, builder: Any) -> Any:
        from .attention import MetadataExtension

        return MetadataExtension(builder, self.shape, draft_w4a8=self.draft_mode == QUANT_MODE_W4A8)
