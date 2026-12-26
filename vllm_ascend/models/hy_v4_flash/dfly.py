# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from inspect import signature
from weakref import ref

import torch
import torch_npu
from torch import nn
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.models.hy_v4.common.dfly_speculator import HYV4DFlyQueryModel
from vllm.models.hy_v4.nvidia.dfly import (
    HYV4DFlyFeedForward,
    HYV4DFlyForCausalLM,
    HYV4DFlyFusion,
    HYV4DFlyHiddenCorrection,
)
from vllm.transformers_utils.configs.hy_v4 import HYV4Config

from vllm_ascend.device.device_config import get_ascend_device_type, is_950
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.hy_v4_flash.dfly_attention import FP8, DFlyAttention, get_mxfp8_scale_alg
from vllm_ascend.models.hy_v4_flash.dfly_config import DFLY_CHECKPOINT_PREFIX
from vllm_ascend.ops.triton.hy_v4_flash.gated_residual import gated_residual
from vllm_ascend.ops.triton.linearnorm.fused_eh_norm import fused_eh_norm
from vllm_ascend.ops.triton.step5.fused_add_rms_norm import rounded_add_rms_norm
from vllm_ascend.ops.vocab_parallel_embedding import AscendLogitsProcessor, project_fp32_lm_head
from vllm_ascend.quantization.methods.base import PreparedLinearInput
from vllm_ascend.utils import vllm_version_is

CHECKPOINT_PREFIX = DFLY_CHECKPOINT_PREFIX
MODEL_PREFIX = "dfly"
_HYV4DFLY_QUERY_MODEL_ACCEPTS_STEPS = "num_speculative_steps" in signature(HYV4DFlyQueryModel.__init__).parameters


def dual_rms_concat(a: torch.Tensor, b: torch.Tensor, norm_a: RMSNorm, norm_b: RMSNorm) -> torch.Tensor:
    """Normalize strided [T, H] inputs and return a fresh [T, 2H] tensor.

    Each norm supplies a contiguous weight [H] and variance_epsilon. Both
    halves are stored in a.dtype, without mutating inputs or norm weights.
    """
    return fused_eh_norm(
        None,
        a,
        b,
        norm_a.weight,
        norm_b.weight,
        norm_a.variance_epsilon,
        hidden_eps=norm_b.variance_epsilon,
        enable_fp_fusion=False,
    )


def _draft_add_rms_norm(
    hidden: torch.Tensor, residual: torch.Tensor, norm: RMSNorm
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep the residual out of place while fusing its addition and norm."""
    if (
        get_ascend_device_type() != AscendDeviceType.A5
        or hidden.device.type != "npu"
        or hidden.dtype != torch.bfloat16
        or hidden.shape != residual.shape
        or hidden.dtype != residual.dtype
        or norm.weight.dtype != hidden.dtype
    ):
        updated_residual = hidden + residual
        return norm(updated_residual), updated_residual
    return rounded_add_rms_norm(hidden, residual, norm.weight, norm.variance_epsilon)


class DFlyFeedForward(HYV4DFlyFeedForward):
    """Dense draft FFN with fused activation and MXFP8 quantization."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        scale_alg = get_mxfp8_scale_alg(self.down_proj, gate_up)
        if scale_alg is None:
            return self.down_proj(self.act_fn(gate_up))[0]
        quantized, scale = torch_npu.npu_swiglu_mx_quant(
            gate_up,
            activate_left=True,
            swiglu_mode=0,
            dst_type=torch.float8_e4m3fn,
            scale_alg=scale_alg,
        )
        return self.down_proj(PreparedLinearInput(quantized, scale, gate_up.dtype))[0]


class DFlyLayer(nn.Module):
    def __init__(self, vllm_config: VllmConfig, config: HYV4Config, index: int) -> None:
        super().__init__()
        prefix = f"{MODEL_PREFIX}.layers.{index}"
        hidden = config.hidden_size
        eps = config.rms_norm_eps
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)
        self.self_attn = DFlyAttention(vllm_config, config, f"{prefix}.self_attn")
        self.mlp = DFlyFeedForward(
            hidden, config.intermediate_size, config.hidden_act, vllm_config.quant_config, prefix=f"{prefix}.mlp"
        )

    def forward(
        self, positions: torch.Tensor, hidden_states: torch.Tensor, residual: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = _draft_add_rms_norm(hidden_states, residual, self.input_layernorm)
        hidden_states = self.self_attn(positions=positions, hidden_states=hidden_states)
        hidden_states, residual = _draft_add_rms_norm(hidden_states, residual, self.post_attention_layernorm)
        return self.mlp(hidden_states), residual


class DFlyFusion(HYV4DFlyFusion):
    def forward(self, anchor: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        if vllm_version_is("0.35.0"):
            fused, _ = self.eh_proj(dual_rms_concat(anchor, hidden, self.enorm, self.hnorm))
            return gated_residual(anchor, fused, self.gate)
        anchors = anchor[:, 0]
        fused, _ = self.eh_proj(dual_rms_concat(anchors, hidden, self.enorm, self.hnorm))
        anchor[:, 0] = gated_residual(anchors, fused, self.gate)
        return anchor


class DFlyHiddenCorrection(HYV4DFlyHiddenCorrection):
    def forward(self, hidden: torch.Tensor, previous_embed: torch.Tensor) -> torch.Tensor:
        combined = dual_rms_concat(hidden, previous_embed, self.hidden_norm, self.embed_norm)
        gate_up, _ = self.gate_up_proj(combined)
        correction, _ = self.down_proj(torch_npu.npu_swiglu(gate_up, dim=-1))
        return hidden + correction


class FlashDFlyDraft(nn.Module):
    sample_from_anchor = False
    fall_back_to_pt_during_load = False
    allow_patterns_overrides = ["*.safetensors"]
    packed_modules_mapping = {"gate_up_proj": ["gate_proj", "up_proj"]}
    weight_mapper = WeightsMapper(
        orig_to_new_stacked={".gate_proj.": (".gate_up_proj.", 0), ".up_proj.": (".gate_up_proj.", 1)}
    )

    def __init__(self, vllm_config: VllmConfig) -> None:
        super().__init__()
        if not vllm_version_is("0.35.0"):
            # Main's HYV4DFlyQueryModel.__init__ checks this attribute.
            self.logit_correction: nn.Module | None = None
        self._vllm_config = vllm_config
        self.config = config = vllm_config.model_config.hf_text_config
        self.sample_from_anchor = bool(getattr(config, "sample_from_anchor", type(self).sample_from_anchor))
        self.query_width = self.query_width_for(
            vllm_config.speculative_config.num_speculative_tokens, self.sample_from_anchor
        )
        self.quant_config = vllm_config.quant_config
        self.layers = nn.ModuleList(DFlyLayer(vllm_config, config, i) for i in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.logits_processor = AscendLogitsProcessor(config.vocab_size)
        self.logits_processor.use_all_gather = True
        self._lm_head: ref[nn.Module] | None = None
        self.ffn_width: int | None = None
        self._init_prediction(config)

    @classmethod
    def query_width_for(cls, steps: int, sample_from_anchor: bool | None = None) -> int:
        if sample_from_anchor is None:
            sample_from_anchor = cls.sample_from_anchor
        return steps if sample_from_anchor else steps + 1

    def _init_prediction(self, config: HYV4Config) -> None:
        self.mtp_fusion = DFlyFusion(config, prefix=f"{MODEL_PREFIX}.mtp_fusion", quant_config=self.quant_config)
        self.hidden_correction = DFlyHiddenCorrection(
            config, prefix=f"{MODEL_PREFIX}.hidden_correction", quant_config=self.quant_config
        )
        transfer = self._vllm_config.kv_transfer_config
        if is_950() and (transfer is None or transfer.kv_role != "kv_producer"):
            self.logits_processor.projection_hook = project_fp32_lm_head

    def bind_lm_head(self, head: nn.Module) -> None:
        self._lm_head = ref(head)

    def create_query_model(self, target, draft_tokens, sample_fn, confidence=None):
        adapter = FlashDFlyQueryAdapter(self, target)
        num_speculative_steps = self.query_width - (0 if self.sample_from_anchor else 1)
        if _HYV4DFLY_QUERY_MODEL_ACCEPTS_STEPS:
            return HYV4DFlyQueryModel(adapter, draft_tokens, sample_fn, num_speculative_steps)
        query_model = HYV4DFlyQueryModel(adapter, draft_tokens, sample_fn)
        query_model.sample_from_anchor = self.sample_from_anchor  # type: ignore[attr-defined]
        query_model.num_speculative_steps = num_speculative_steps  # type: ignore[attr-defined]
        return query_model

    @contextmanager
    def use_attention_metadata(self, metadata: dict) -> Iterator[None]:
        contexts = [(layer.self_attn, layer.self_attn.context) for layer in self.layers]
        try:
            for attention, _ in contexts:
                attention.context = metadata[attention.layer_name]
            yield
        finally:
            for attention, previous in contexts:
                attention.context = previous

    def _get_lm_head(self) -> nn.Module:
        head = self._lm_head() if self._lm_head is not None else None
        if head is None:
            raise RuntimeError("HY4 Flash DFly target LM head is not bound.")
        return head

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.logits_processor(self._get_lm_head(), hidden_states)

    def forward(self, embeddings: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden, residual = embeddings, None
        for layer in self.layers:
            hidden, residual = layer(positions, hidden, residual)
        return _draft_add_rms_norm(hidden, residual, self.norm)[0]

    @staticmethod
    def is_unused_checkpoint_weight(name: str) -> bool:
        if vllm_version_is("0.35.0"):
            return HYV4DFlyForCausalLM.is_unused_checkpoint_weight(name)
        if not name.startswith(CHECKPOINT_PREFIX):
            return True
        local = name.removeprefix(CHECKPOINT_PREFIX)
        return local.startswith(("confidence_head.", "lm_head."))

    @staticmethod
    def _normalize_weight_name(name: str) -> str:
        name = name.removeprefix(CHECKPOINT_PREFIX)
        if name.partition(".")[0].isdigit():
            return f"layers.{name}"
        if name.startswith("final_norm."):
            return name.replace("final_norm.", "norm.", 1)
        return name

    def _resolve_post_proj_norm(self, seen: set[str]) -> None:
        norms = {f"layers.{i}.self_attn.post_proj_norm.weight" for i in range(len(self.layers))}
        if norms & seen and not norms <= seen:
            raise ValueError("DFly requires consistent attention post-projection norms")
        if norms.isdisjoint(seen) and self.config.attn_post_proj_norm is None:
            for layer in self.layers:
                layer.self_attn.post_proj_norm = None

    def _validate_and_materialize_ffn(self, name: str, weight: torch.Tensor) -> None:
        shape = weight.shape[::-1] if name.endswith(".down_proj.weight") else weight.shape
        if len(shape) != 2 or shape[1] != self.config.hidden_size:
            raise ValueError(f"Invalid DFly FFN weight shape: {name} {tuple(weight.shape)}")
        width = shape[0]
        if self.ffn_width not in (None, width) or self.config.dfly_intermediate_size not in (None, width):
            raise ValueError(f"Inconsistent DFly FFN width for {name}: {width}")
        if self.ffn_width is not None:
            return
        if width < 1 or width % get_tensor_model_parallel_world_size():
            raise ValueError("DFly FFN width must be positive and divisible by TP")
        with set_current_vllm_config(self._vllm_config):
            for layer in self.layers:
                layer.mlp.materialize(width)
        self.ffn_width = width

    def _required_weights(self) -> dict[str, torch.dtype]:
        required = {}
        for name, param in self.named_parameters():
            if ".gate_up_proj." in name:
                for proj in self.packed_modules_mapping["gate_up_proj"]:
                    required[name.replace(".gate_up_proj.", f".{proj}.")] = param.dtype
            else:
                required[name] = param.dtype
        return required

    def _checkpoint_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> Iterator[tuple[str, torch.Tensor]]:
        # Only FFN scales arriving before the first matrix need buffering.
        pending: list[tuple[str, torch.Tensor]] = []
        for name, weight in weights:
            if self.is_unused_checkpoint_weight(name):
                continue
            name = self._normalize_weight_name(name)
            _, separator, leaf = name.partition(".mlp.")
            if separator:
                if leaf in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
                    self._validate_and_materialize_ffn(name, weight)
                    yield from pending
                    pending.clear()
                elif self.ffn_width is None:
                    pending.append((name, weight))
                    continue
            yield name, weight
        if self.ffn_width is None:
            raise ValueError("Missing required DFly FFN weights")

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        seen: set[str] = set()

        def checked_weights() -> Iterator[tuple[str, torch.Tensor]]:
            required = self._required_weights()
            for name, weight in self._checkpoint_weights(weights):
                if name in seen:
                    raise ValueError(f"Duplicate DFly tensor {name}")
                if name not in required and ".mlp." in name:
                    required = self._required_weights()
                if name not in required:
                    raise ValueError(f"Unexpected DFly tensor {name}")
                if (required[name] == FP8) != (weight.dtype == FP8):
                    raise ValueError(f"DFly FP8 storage mismatch for {name}: {weight.dtype} vs {required[name]}")
                seen.add(name)
                yield name, weight

        loaded = AutoWeightsLoader(self).load_weights(checked_weights(), mapper=self.weight_mapper)
        self._resolve_post_proj_norm(seen)
        missing = self._required_weights().keys() - seen
        if missing:
            raise ValueError(f"Missing required DFly weights: {sorted(missing)}")
        return loaded


class FlashDFlyQueryAdapter(nn.Module):
    """Present the upstream query-model interface without registering the target."""

    def __init__(self, draft: FlashDFlyDraft, target: nn.Module) -> None:
        super().__init__()
        self.model = draft
        self._target = ref(target)

    def embed_input_ids(self, ids: torch.Tensor) -> torch.Tensor:
        target = self._target()
        if target is None:
            raise RuntimeError("HY4 Flash DFly target embedding is not bound")
        return target.embed_input_ids(ids)

    def apply_hidden_correction(self, hidden: torch.Tensor, previous: torch.Tensor) -> torch.Tensor:
        return self.model.hidden_correction(hidden, self.embed_input_ids(previous))

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
        return self.model(inputs_embeds, positions)
