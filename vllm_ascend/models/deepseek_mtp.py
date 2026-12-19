from collections.abc import Iterable

import torch
import torch.nn as nn
from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather, tensor_model_parallel_all_reduce
from vllm.model_executor.models.deepseek_mtp import DeepSeekMTP
from vllm.model_executor.models.deepseek_v2 import GlmMoeDsaForCausalLM
from vllm.model_executor.models.utils import AutoWeightsLoader, WeightsMapper
from vllm.sequence import IntermediateTensors

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method
from vllm_ascend.ops.fused_moe.shared_experts import SharedExpertParallelMode
from vllm_ascend.utils import is_rot_weight_used


@support_torch_compile
class AscendDeepSeekMTP(DeepSeekMTP):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self.is_rot_weight_used = is_rot_weight_used(vllm_config)
        if self.is_rot_weight_used:
            self.rot = nn.Linear(self.config.hidden_size, self.config.hidden_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if self.is_rot_weight_used:
            hidden_states = self.rot(hidden_states)
        return super().forward(input_ids, positions, hidden_states, intermediate_tensors, inputs_embeds, spec_step_idx)

    def _maybe_set_own_lm_head(self, loaded_weights: set[str]) -> None:
        """Expose a checkpoint-provided MTP head to the runner.

        DeepSeekMTP always constructs ``shared_head``, so module existence does
        not prove head ownership. Treat it as independent only when its weight
        was loaded from the checkpoint.
        """
        mtp_layer_idx = self.model.mtp_start_layer_idx
        own_head_weight = f"model.layers.{mtp_layer_idx}.shared_head.head.weight"
        if own_head_weight not in loaded_weights:
            # GLM-5.3 and friends ship no MTP head, leaving shared_head.head at
            # its allocation-time contents. Record that so the proposer shares
            # the target head instead of inspecting those values.
            self.has_own_lm_head = False
            return

        self.has_own_lm_head = True
        mtp_layer = self.model.layers[str(mtp_layer_idx)]
        self.lm_head = mtp_layer.shared_head.head

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if self.quant_config is not None and (cache_scale_mapper := self.quant_config.get_cache_scale_mapper()):
            weights = cache_scale_mapper.apply(weights)

        weights_mapper = WeightsMapper(
            orig_to_new_prefix={"rot.": f"model.layers.{self.config.num_hidden_layers}.rot."},
        )
        loaded_weights = super().load_weights(weights_mapper.apply(weights))
        self._maybe_set_own_lm_head(loaded_weights)
        return loaded_weights

    def _rewrite_spec_layer_name(self, spec_layer: int, name: str) -> str:
        if "rot" in name:
            name = name.replace(f"model.layers.{spec_layer}.rot.", "rot.")
            return name
        return super()._rewrite_spec_layer_name(spec_layer, name)


class AscendGlmMoeDsaForCausalLM(GlmMoeDsaForCausalLM):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        if vllm_config.parallel_config.pipeline_parallel_size > 1:
            # EPLB maps and expert weights must describe the same local layers.
            self.num_moe_layers = len(self.moe_layers)

    def _supports_owner_sp_decode(self) -> bool:
        """Check the whole dense-prefix/SP-suffix layout before the first collective."""
        first_moe = self.config.first_k_dense_replace
        if (
            not 0 < first_moe < len(self.model.layers)
            or self.model.aux_hidden_state_layers
            or getattr(self.config, "llama_4_scaling", None) is not None
        ):
            return False

        for index, layer in enumerate(self.model.layers):
            if layer.use_mha or layer.use_sequence_parallel_moe != (index >= first_moe):
                return False
            if index < first_moe:
                continue
            if layer.self_attn.o_proj.reduce_results:
                return False
            experts = layer.mlp.experts
            if not isinstance(experts, AscendMoERunner):
                return False
            shared = experts.ascend_shared_experts
            mc2 = get_moe_comm_method(MoECommType.MC2, experts.moe_config)
            # Non-uniform MC2 ignores the active mask. The tail ranks must
            # participate in TP communication without routing padded tokens.
            if (
                mc2 is None
                or getattr(mc2.token_dispatcher, "global_bs", None) != 0
                or shared is None
                or not shared.multistream_overlap
                or shared.parallel_mode() is not SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY
                or not experts.is_internal_router
                or experts.routed_input_transform is not None
                or experts.routed_output_transform is not None
                or experts._megamoe_shared_expert_fused
            ):
                return False
        return True

    def try_owner_sp_decode(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor | None:
        """Replace padded attention reduce-scatter with a small all-reduce and a local slice."""
        tp = get_tp_group()
        tokens = positions.shape[0]
        if (
            torch.compiler.is_compiling()
            or kwargs
            or input_ids is None
            or intermediate_tensors is not None
            or inputs_embeds is not None
            or positions.ndim != 1
            or input_ids.shape != positions.shape
            or not 1 < tokens < tp.world_size
            or _EXTRA_CTX.is_draft_model
            or _EXTRA_CTX.in_profile_run
            or _EXTRA_CTX.num_tokens != tokens
            or _EXTRA_CTX.padded_num_tokens != tp.world_size
            or _EXTRA_CTX.mc2_mask is None
            or _EXTRA_CTX.mc2_mask.numel() != tp.world_size
            or _EXTRA_CTX.moe_comm_type is not MoECommType.MC2
            or not self._supports_owner_sp_decode()
        ):
            return None

        def local_row(value: torch.Tensor) -> torch.Tensor:
            rank = tp.rank_in_group
            if rank >= tokens:
                return torch.zeros_like(value[:1])
            # Give the local norm its own storage, including on rank zero.
            return value[rank : rank + 1].clone()

        backbone = self.model
        first_moe = self.config.first_k_dense_replace
        hidden = backbone.embed_input_ids(input_ids)
        residual = None
        for index, layer in enumerate(backbone.layers):
            if index < first_moe:
                hidden, residual = layer(positions, hidden, residual, None)
                continue

            hidden, residual = layer.input_layernorm(hidden, residual)
            if index == first_moe:
                residual = local_row(residual)
            else:
                hidden = tensor_model_parallel_all_gather(hidden, 0)[:tokens]
            partial = layer.self_attn(positions, hidden, None)
            # All-reduce replicas need not be bitwise equal. Only rank r uses
            # row r. Stock SP then gathers these rows for the shared experts.
            local = local_row(tensor_model_parallel_all_reduce(partial))
            hidden, residual = layer.post_attention_layernorm(local, residual)
            hidden = layer.mlp(hidden, already_sequence_parallel=True)

        combined = tensor_model_parallel_all_gather(torch.cat((hidden, residual), dim=-1), 0)[:tokens]
        hidden, residual = combined.chunk(2, dim=-1)
        return backbone.norm(hidden, residual.contiguous())[0]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = WeightsMapper(orig_to_new_prefix={"rot.": None})
        loader = AutoWeightsLoader(self)
        return loader.load_weights(weights, mapper=mapper)
