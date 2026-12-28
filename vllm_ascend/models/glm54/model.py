# SPDX-License-Identifier: Apache-2.0

from copy import copy

import torch
from torch import nn
from vllm.compilation.decorators import ignore_torch_compile
from vllm.distributed import parallel_state, tensor_model_parallel_all_gather
from vllm.model_executor import offloader
from vllm.model_executor.models import deepseek_v2
from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV2Model, DeepseekV2MoE
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.model_executor.models.utils import PPMissingLayer, extract_layer_index
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backends.mla.index_group import SparseMLAIndexGroupBuilder, get_sparse_mla_index_group_max_rows

from vllm_ascend.hisparse.utils import is_hisparse_enabled
from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM
from vllm_ascend.models.glm54.attention import use_loop_indices
from vllm_ascend.models.glm54.config import validate_glm54_config
from vllm_ascend.models.glm54.layout import expand_glm54_config, normalize_glm54_weight_name, remap_glm54_weight_name
from vllm_ascend.models.glm54.loop import DampGate, LoopAttention, register_mrope, use_model_rope


def map_glm54_checkpoint_weight(name, tensor, quant_config):
    name = normalize_glm54_weight_name(name)
    # Ascend's MXFP8 linear and MoE loaders name their UE8M0 parameter weight_scale.
    if name.endswith(".weight_scale_inv") and quant_config is not None:
        if quant_config.get_name() in ("mxfp8", "modelopt_mxfp8"):
            name = name.removesuffix("_inv")
            if tensor.dtype == torch.float8_e8m0fnu:
                tensor = tensor.view(torch.uint8)
    return name, tensor


class Glm54LaterCycleLayer(DeepseekV2DecoderLayer):
    def __init__(self, source, prefix, window, vllm_config):
        nn.Module.__init__(self)
        self.hidden_size = source.hidden_size
        self.layer_idx = extract_layer_index(prefix)
        self.use_mha = source.use_mha
        self.use_sequence_parallel_moe = source.use_sequence_parallel_moe
        self.routed_scaling_factor = source.routed_scaling_factor
        self.self_attn = LoopAttention(source.self_attn.mla_attn, f"{prefix}.self_attn", window, vllm_config)
        self.mlp = source.mlp
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm


def expand_loop_moe_calls(compilation_config, first_owned_entry, layout):
    registered = compilation_config.static_all_moe_layers
    owned = registered[first_owned_entry:]
    prelude = [name for name in owned if extract_layer_index(name) < layout.start]
    repeated = [name for name in owned if layout.start <= extract_layer_index(name) < layout.first_loop_end]
    coda = [name for name in owned if extract_layer_index(name) >= layout.first_loop_end]
    # The dispatcher consumes an entry per invocation, including reused layers.
    registered[first_owned_entry:] = prelude + repeated * layout.cycles + coda


def _make_hetero_layers(layout, rank, build_slot, prefix):
    # The middle ranks divide tokens and experts across the same logical slots.
    # vLLM's make_layers partitions slots into disjoint ranges.
    if rank == 0:
        start, end = 0, layout.start
    elif rank == 3:
        start, end = layout.coda_start, layout.effective_layers
    else:
        start, end = layout.start, layout.coda_start
    local = (build_slot(prefix=f"{prefix}.{i}") for i in range(start, end))
    # Shared weights must stay resident for every pass through the loop.
    owned = list(local) if rank in (1, 2) else offloader.get_offloader().wrap_modules(local)
    layers = nn.ModuleList(
        [PPMissingLayer() for _ in range(start)]
        + owned
        + [PPMissingLayer() for _ in range(end, layout.effective_layers)]
    )
    return start, end, layers


@ignore_torch_compile
class Glm54Model(DeepseekV2Model):
    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config
        self._allow_aot_compile = False
        self.do_not_compile = True
        self.loop_layout = layout = validate_glm54_config(vllm_config, worker=True)
        # Ascend finalizes MoE sequence parallelism after the model config hook.
        if vllm_config.parallel_config.use_sequence_parallel_moe:
            raise ValueError("GLM-5.4 does not support MoE sequence parallelism. Disable FlashComm1.")
        self.config = vllm_config.model_config.hf_config
        expand_glm54_config(self.config, layout)
        self.hidden_size = self.config.hidden_size
        self.vocab_size = self.config.vocab_size
        self.device = deepseek_v2.current_platform.device_type
        self.is_v32 = True
        self.use_mha = False
        self.num_redundant_experts = vllm_config.parallel_config.eplb_config.num_redundant_experts
        pipelined = vllm_config.parallel_config.pipeline_parallel_size == 4
        rank = parallel_state.get_pp_group().rank_in_group if pipelined else 0
        self.embed_tokens = (
            deepseek_v2.VocabParallelEmbedding(self.vocab_size, self.hidden_size, prefix=f"{prefix}.embed_tokens")
            if rank == 0
            else PPMissingLayer()
        )
        buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            self.config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )
        pattern = self.config.index_topk_pattern
        # The decoder looks up indexer_types by logical slot. Keep checkpoint and MTP numbering physical.
        decoder_config = copy(self.config)
        decoder_config.indexer_types = ["full" if kind == "F" else "shared" for kind in pattern]
        # The first shared indexer in the loop can refer to a prelude layer.
        first_anchor = pattern.rfind("F", 0, layout.start + 1)
        if first_anchor < 0:
            raise ValueError("GLM-5.4 loop layers require a preceding full indexer")
        sources: dict[int, DeepseekV2DecoderLayer] = {}
        current_buffer = buffer
        hisparse = is_hisparse_enabled(vllm_config)
        index_group_builder = None

        def build_slot(prefix):
            nonlocal current_buffer, index_group_builder
            slot = extract_layer_index(prefix)
            physical = layout.physical_layer(slot)
            if layout.first_loop_end <= slot < layout.coda_start:
                return Glm54LaterCycleLayer(sources[physical], prefix, self.config.loop_swa_window, vllm_config)
            is_anchor = pattern[slot] == "F"
            retained = is_anchor and first_anchor <= slot < layout.first_loop_end
            if is_anchor:
                current_buffer = torch.empty_like(buffer) if retained else buffer
                if hisparse:
                    index_group_builder = SparseMLAIndexGroupBuilder(
                        current_buffer, get_sparse_mla_index_group_max_rows(vllm_config)
                    )
            layer = DeepseekV2DecoderLayer(
                vllm_config=vllm_config,
                config=decoder_config,
                prefix=prefix,
                topk_indices_buffer=current_buffer,
                index_group_builder=index_group_builder,
            )
            if retained:
                layer.self_attn.mla_attn.impl.retain_loop_topk()
            sources[physical] = layer
            return layer

        first_moe_entry = len(vllm_config.compilation_config.static_all_moe_layers)
        context = self.compilation_config.static_forward_context
        previous_layers = set(context)
        if pipelined:
            self.start_layer, self.end_layer, self.layers = _make_hetero_layers(
                layout, rank, build_slot, prefix=f"{prefix}.layers"
            )
        else:
            self.start_layer, self.end_layer, self.layers = deepseek_v2.make_layers(
                layout.effective_layers, build_slot, prefix=f"{prefix}.layers"
            )
        # Other models may register SFA metadata in the same forward context.
        self.rope_layer_names = tuple(name for name in context if name not in previous_layers)
        self.fused_shared_expert_layers = deepseek_v2.get_fused_shared_expert_layers(
            self, DeepseekV2MoE, enable_eplb=vllm_config.parallel_config.enable_eplb
        )
        self.norm = (
            deepseek_v2.RMSNorm(self.hidden_size, eps=self.config.rms_norm_eps)
            if not pipelined or rank == 3
            else PPMissingLayer()
        )
        self.make_empty_intermediate_tensors = deepseek_v2.make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.hidden_size
        )
        self.aux_hidden_state_layers = ()
        expand_loop_moe_calls(vllm_config.compilation_config, first_moe_entry, layout)
        cycles = layout.cycles if not pipelined or rank in (1, 2) else 0
        self.damp_gates = nn.ModuleList(DampGate(self.hidden_size) for _ in range(cycles))
        register_mrope(self, self.config, self.device)

    def _run_layers(self, positions, hidden_states, residual, start, end):
        for idx in range(start, end):
            hidden_states, residual = self.layers[idx](positions, hidden_states, residual, None)
        return hidden_states, residual

    @staticmethod
    def _finish_region(hidden_states, residual, num_tokens):
        if residual is not None:
            hidden_states = hidden_states + residual
        if hidden_states.shape[0] != num_tokens:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)[:num_tokens]
        return hidden_states

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        if self.start_layer == 0:
            hidden_states = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        else:
            hidden_states = intermediate_tensors["hidden_states"]
        layout = self.loop_layout
        start, end = layout.start, layout.first_loop_end
        with (
            use_model_rope(positions, self.rope_frequency, self.rope_axes, hidden_states.dtype, self.rope_layer_names),
            use_loop_indices(),
        ):
            positions = positions[0] if positions.ndim == 2 else positions
            num_tokens = positions.shape[0]
            if self.start_layer == 0:
                hidden_states, residual = self._run_layers(positions, hidden_states, None, 0, start)
                hidden_states = self._finish_region(hidden_states, residual, num_tokens)
            for pass_idx, gate in enumerate(self.damp_gates):
                inputs = hidden_states
                offset = pass_idx * layout.loop_layers
                candidate, residual = self._run_layers(positions, inputs.clone(), None, start + offset, end + offset)
                candidate = self._finish_region(candidate, residual, num_tokens)
                hidden_states = gate(inputs, candidate)
            if self.end_layer < layout.effective_layers:
                return IntermediateTensors({"hidden_states": hidden_states})
            hidden_states, residual = self._run_layers(
                positions, hidden_states, None, layout.coda_start, self.end_layer
            )
            hidden_states = self.norm(hidden_states) if residual is None else self.norm(hidden_states, residual)[0]
            return self._finish_region(hidden_states, None, num_tokens)


class Glm54ForCausalLM(AscendGlmMoeDsaForCausalLM, SupportsMRoPE):
    model_cls = Glm54Model
    packed_modules_mapping = {
        **AscendGlmMoeDsaForCausalLM.packed_modules_mapping,
        "experts": ["experts.0.gate_proj", "experts.0.up_proj", "experts.0.down_proj"],
        "fused_qkv_a_proj": ["q_a_proj", "kv_a_proj_with_mqa"],
    }
    moe_mlp_layers: list[DeepseekV2MoE]
    _loaded_cycle_gates: set[str] | None = None

    def set_moe_parameters(self):
        super().set_moe_parameters()
        self.moe_mlp_layers = list({id(layer): layer for layer in self.moe_mlp_layers}.values())
        self.moe_layers = [layer.experts for layer in self.moe_mlp_layers]
        self.num_moe_layers = len(self.moe_layers)

    def get_mrope_input_positions(self, input_tokens, mm_features):
        if mm_features:
            raise ValueError("Use the multimodal GLM-5.4 wrapper for media inputs")
        return torch.arange(len(input_tokens)).repeat(3, 1), 0

    def load_weights(self, weights):
        layout = self.model.loop_layout

        def physical_weights():
            for name, tensor in weights:
                name, tensor = map_glm54_checkpoint_weight(name, tensor, getattr(self, "quant_config", None))
                name = remap_glm54_weight_name(name, layout)
                if name is None:
                    continue
                if name.startswith("loop_region_gate_1_"):
                    if not self.model.damp_gates:
                        continue
                    gate, parameter = name.split(".", 1)
                    cycle = int(gate.rsplit("_", 1)[1])
                    name = f"model.damp_gates.{cycle}.proj.{parameter}"
                yield name, tensor

        try:
            loaded = super().load_weights(physical_weights())
        except BaseException:
            self._loaded_cycle_gates = None
            raise
        # One weight update may span several buckets or interleaved multimodal groups.
        if self._loaded_cycle_gates is None:
            self._loaded_cycle_gates = set()
        self._loaded_cycle_gates.update(name for name in loaded if name.startswith("model.damp_gates."))
        return loaded

    def process_weights_after_loading(self) -> None:
        loaded = self._loaded_cycle_gates
        if loaded is None:
            return
        self._loaded_cycle_gates = None
        required = {
            f"model.damp_gates.{cycle}.proj.{parameter}"
            for cycle in range(len(self.model.damp_gates))
            for parameter in ("weight", "bias")
        }
        if missing := required - loaded:
            raise ValueError(f"GLM-5.4 checkpoint is missing cycle gate tensors: {sorted(missing)}")
