import torch
from vllm.config import VllmConfig
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkForCausalLM

from vllm_ascend.models.quarot_utils import align_draft_weights


class AscendQwen3DSparkForCausalLM(Qwen3DSparkForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        copies = 1
        spec = vllm_config.speculative_config
        target = getattr(spec, "target_model_config", None) or vllm_config.model_config
        if getattr(getattr(target, "hf_text_config", None), "model_type", None) == "glm_loop_text":
            from vllm_ascend.models.glm54_spec_decode import shard_dflash2_config

            vllm_config, copies = shard_dflash2_config(vllm_config, get_tensor_model_parallel_world_size())
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._glm_kv_copies = copies

        config = self.config
        self.enable_confidence_head = bool(getattr(config, "enable_confidence_head", False))

    def load_weights(self, weights):
        if self._glm_kv_copies > 1:
            from vllm_ascend.models.glm54_spec_decode import expand_dflash2_weights

            weights = expand_dflash2_weights(weights, self._glm_kv_copies, self.config)
        return super().load_weights(weights)

    def compute_confidence(self, head_hidden: torch.Tensor, markov_embed: torch.Tensor) -> torch.Tensor:
        """Per-position acceptance probability for each drafted token."""
        if not self.enable_confidence_head:
            raise RuntimeError("The DSpark confidence head is disabled.")
        assert self.model.confidence_head is not None
        confidence = torch.sigmoid(self.model.confidence_head(head_hidden, markov_embed))
        # Non-finite estimates must not poison the adaptive budget or its
        # device-side draft ranking. Target verification checks every draft.
        return torch.nan_to_num(confidence, nan=1.0)

    def post_process(self, vllm_config: VllmConfig) -> None:
        align_draft_weights(self, self.model.fc, vllm_config)
