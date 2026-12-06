import torch
import torch_npu
from vllm.config import VllmConfig
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM, Qwen3DSparkModel

from vllm_ascend.models.quarot_utils import align_draft_weights
from vllm_ascend.utils import (
    ACL_FORMAT_FRACTAL_ND,
    ACL_FORMAT_FRACTAL_NZ,
    AscendDeviceType,
    get_ascend_device_type,
)


class AscendQwen3DSparkModel(Qwen3DSparkModel):
    @torch.no_grad()
    def _build_context_kv_buffers(self, layers_attn: list[torch.nn.Module], has_bias: bool) -> None:
        if get_ascend_device_type() != AscendDeviceType.A5:
            return super()._build_context_kv_buffers(layers_attn, has_bias)

        original_weights = []
        try:
            for attention in layers_attn:
                weight = attention.qkv_proj.weight
                if (
                    weight.device.type == "npu"
                    and weight.dtype in (torch.float16, torch.bfloat16)
                    and torch_npu.get_npu_format(weight) == ACL_FORMAT_FRACTAL_NZ
                ):
                    # A5 Cat cannot consume the sliced NZ checkpoint weights.
                    # Only the load-time fused copy needs ND; forward keeps NZ.
                    original_weights.append((weight, weight.data))
                    weight.data = torch_npu.npu_format_cast(weight.data, ACL_FORMAT_FRACTAL_ND)
            return super()._build_context_kv_buffers(layers_attn, has_bias)
        finally:
            for weight, original in reversed(original_weights):
                weight.data = original


class AscendQwen3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    model_cls = AscendQwen3DSparkModel

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        config = self.config
        self.enable_confidence_head = bool(getattr(config, "enable_confidence_head", False))

    def compute_confidence(self, head_hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        """Per-position acceptance probability for each drafted token."""
        if not self.enable_confidence_head:
            raise RuntimeError("The DSpark confidence head is disabled.")
        assert self.model.confidence_head is not None
        confidence = torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))
        # Non-finite estimates must not poison the adaptive budget or its
        # device-side draft ranking. Target verification checks every draft.
        return torch.nan_to_num(confidence, nan=1.0)

    def configure_target_aux_hidden_capture(self, target_model: torch.nn.Module) -> None:
        """Select draft auxiliary inputs, without changing target Eager/Graph mode."""
        set_capture_mode = getattr(target_model, "set_dspark_aux_capture_materialized", None)
        if set_capture_mode is None:
            get_language_model = getattr(target_model, "get_language_model", None)
            if callable(get_language_model):
                set_capture_mode = getattr(get_language_model(), "set_dspark_aux_capture_materialized", None)
        if set_capture_mode is not None:
            set_capture_mode(True)

    def post_process(self, vllm_config: VllmConfig) -> None:
        align_draft_weights(self, self.model.fc, vllm_config)
