# SPDX-License-Identifier: Apache-2.0

from copy import copy

import torch
import vllm.model_executor.models.interfaces as interfaces
from torch import nn
from vllm.compilation.decorators import ignore_torch_compile
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.models import deepseek_v2
from vllm.model_executor.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV2Model, DeepseekV2MoE
from vllm.model_executor.models.interfaces import SupportsMRoPE
from vllm.model_executor.models.utils import PPMissingLayer, extract_layer_index
from vllm.sequence import IntermediateTensors

from vllm_ascend.ascend_forward_context import loop_pass
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl
from vllm_ascend.models import glm54_spec_decode
from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM
from vllm_ascend.models.glm54.config import validate_glm54_config
from vllm_ascend.models.glm54.layout import expand_glm54_config, remap_glm54_weight_name
from vllm_ascend.models.glm54.loop import DampGate, LoopAttention, interleaved_rope, register_mrope


def map_glm54_checkpoint_weight(name, tensor, quant_config):
    if name.startswith("model.language_model."):
        name = "model." + name.removeprefix("model.language_model.")
    name = name.replace(".self_attn.indexers_proj.", ".self_attn.indexer.weights_proj.")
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
        self.self_attn = LoopAttention(source.self_attn, f"{prefix}.self_attn", window, vllm_config)
        self.mlp = source.mlp
        self.input_layernorm = source.input_layernorm
        self.post_attention_layernorm = source.post_attention_layernorm


def expand_loop_moe_calls(compilation_config, first_owned_entry, loop):
    registered = compilation_config.static_all_moe_layers
    owned = registered[first_owned_entry:]
    prelude = [name for name in owned if extract_layer_index(name) < loop.start]
    repeated = [name for name in owned if loop.start <= extract_layer_index(name) < loop.end]
    coda = [name for name in owned if extract_layer_index(name) >= loop.end]
    # The dispatcher consumes an entry per invocation, including reused layers.
    registered[first_owned_entry:] = prelude + repeated * loop.cycles + coda


@ignore_torch_compile
class Glm54Model(DeepseekV2Model, interfaces.EagleModelMixin):
    supports_aux_hidden_states_over_pp = True

    def __init__(self, *, vllm_config, prefix=""):
        from vllm.distributed import parallel_state

        from vllm_ascend.models.glm54.pingpong import PingPong

        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config
        self._allow_aot_compile = False
        self.do_not_compile = True
        self.loop_config = validate_glm54_config(vllm_config)
        self.config = vllm_config.model_config.hf_config
        self.loop_layout = layout = expand_glm54_config(self.config)
        self.hidden_size = self.config.hidden_size
        self.vocab_size = self.config.vocab_size
        self.device = deepseek_v2.current_platform.device_type
        self.is_v32 = True
        self.use_mha = False
        self.num_redundant_experts = vllm_config.parallel_config.eplb_config.num_redundant_experts
        pp = vllm_config.parallel_config.pipeline_parallel_size
        self.stage = parallel_state.get_pp_group().rank_in_group if pp == 4 else None
        self.embed_tokens = (
            deepseek_v2.VocabParallelEmbedding(self.vocab_size, self.hidden_size, prefix=f"{prefix}.embed_tokens")
            if self.stage in (None, 0)
            else PPMissingLayer()
        )
        buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            self.config.index_topk,
            dtype=torch.int32,
            device=self.device,
        )
        pattern = self.config.index_topk_pattern
        anchors = {slot: pattern.rfind("F", 0, slot + 1) for slot in range(layout.first_loop_end)}
        retained = {anchors[slot] for slot in range(layout.start, layout.first_loop_end)}
        if -1 in retained:
            raise ValueError("GLM-5.4 loop layers require a preceding full indexer")
        sources = {}
        buffers = {}
        current_buffer = buffer
        slot_config = copy(self.config)
        slot_config.indexer_types = ["full" if kind == "F" else "shared" for kind in pattern]

        hisparse = getattr(getattr(vllm_config, "attention_config", None), "hisparse_config", None) is not None
        index_group_builder = None

        def build_slot(prefix):
            nonlocal current_buffer, index_group_builder
            slot = extract_layer_index(prefix)
            physical = layout.physical_layer(slot)
            if layout.first_loop_end <= slot < layout.coda_start:
                return Glm54LaterCycleLayer(sources[physical], prefix, self.loop_config.window, vllm_config)
            if slot == layout.coda_start and pattern[slot] != "F":
                current_buffer = buffers[layout.first_loop_end - 1]
            if pattern[slot] == "F":
                current_buffer = torch.empty_like(buffer) if slot in retained else buffer
                if hisparse:
                    from vllm.v1.attention.backends.mla.index_group import (
                        SparseMLAIndexGroupBuilder,
                        get_sparse_mla_index_group_max_rows,
                    )

                    index_group_builder = SparseMLAIndexGroupBuilder(
                        current_buffer, get_sparse_mla_index_group_max_rows(vllm_config)
                    )
            layer = DeepseekV2DecoderLayer(
                vllm_config=vllm_config,
                config=slot_config,
                prefix=prefix,
                topk_indices_buffer=current_buffer,
                index_group_builder=index_group_builder,
            )
            if slot in retained:
                layer.self_attn.mla_attn.mla_attn.impl.use_index_cache = True
            buffers[slot] = current_buffer
            sources[physical] = layer
            return layer

        first_moe_entry = len(vllm_config.compilation_config.static_all_moe_layers)
        if self.stage is None:
            self.start_layer, self.end_layer, self.layers = deepseek_v2.make_layers(
                layout.effective_layers, build_slot, prefix=f"{prefix}.layers"
            )
        else:
            # Both visits stay on the same owner. Retain global slot names
            # for the checkpoint loader and the hybrid KV cache planner.
            middle = layout.start + layout.loop_layers // 2
            if pattern[layout.start] != "F" or pattern[layout.coda_start] != "F":
                raise ValueError("The prelude and coda cuts require independent indexers")
            self.start_layer, self.end_layer = (
                (0, layout.start),
                (layout.start, middle),
                (middle, layout.first_loop_end),
                (layout.coda_start, layout.effective_layers),
            )[self.stage]
            self.layers = nn.ModuleList(PPMissingLayer() for _ in range(layout.effective_layers))
            for idx in range(self.start_layer, self.end_layer):
                self.layers[idx] = build_slot(f"{prefix}.layers.{idx}")
            if self.stage in (1, 2):
                for idx in range(self.start_layer, self.end_layer):
                    slot = idx + layout.loop_layers
                    self.layers[slot] = build_slot(f"{prefix}.layers.{slot}")
                self.index_buffers = list({id(buf): buf for buf in buffers.values()}.values())
                self.boundary_indices = buffers[middle - 1 if self.stage == 1 else middle]
                width = self.config.index_topk if pattern[middle] == "S" else 0
                self.route = PingPong(parallel_state.get_pp_group(), topk=width)
        self.fused_shared_expert_layers = deepseek_v2.get_fused_shared_expert_layers(
            self, DeepseekV2MoE, enable_eplb=vllm_config.parallel_config.enable_eplb
        )
        self.norm = (
            deepseek_v2.RMSNorm(self.hidden_size, eps=self.config.rms_norm_eps)
            if self.stage in (None, 3)
            else PPMissingLayer()
        )
        self.make_empty_intermediate_tensors = deepseek_v2.make_empty_intermediate_tensors_factory(
            ["hidden_states"], self.hidden_size
        )
        self.aux_hidden_state_layers = ()
        expand_loop_moe_calls(vllm_config.compilation_config, first_moe_entry, self.loop_config)
        self.damp_gates = nn.ModuleList(DampGate(self.hidden_size) for _ in range(layout.cycles))
        self.attention_impls = [
            layer.self_attn.mla_attn.mla_attn.impl for layer in self.layers if not isinstance(layer, PPMissingLayer)
        ]
        register_mrope(self, self.config, self.device)
        if any(not isinstance(layer.self_attn.mla_attn.mla_attn.impl, AscendSFAImpl) for layer in sources.values()):
            raise ValueError("GLM-5.4 requires the Ascend SFA backend")

        if self.stage is not None:
            from vllm_ascend.models.glm54.spec_pipeline import make_buffers

            self.make_empty_intermediate_tensors = make_buffers(self)

    def aux_hidden_state_slot_keys(self):
        # The loop visits ranks 1 and 2 twice. The ordinary contiguous
        # layer relay cannot infer ownership from start_layer/end_layer.
        if self.stage is not None:
            return (), ()
        return super().aux_hidden_state_slot_keys()

    def _run_layers(self, positions, hidden_states, residual, start, end):
        sharded = False
        for idx in range(start, end):
            if idx in getattr(self, "aux_hidden_state_layers", ()):
                capture = glm54_spec_decode.active_capture.get()
                if capture is not None and capture.decoder is self:
                    capture.capture(hidden_states, residual, positions.shape[0])
            layer = self.layers[idx]
            if sharded:
                hidden_states, residual = layer(
                    positions, hidden_states, residual, None, input_is_sequence_parallel=True
                )
            else:
                hidden_states, residual = layer(positions, hidden_states, residual, None)
            sharded = layer.use_sequence_parallel_moe
            if sharded and (
                positions.shape[0] == 1 or (idx + 1 < end and not self.layers[idx + 1].use_sequence_parallel_moe)
            ):
                # A one-row shard looks like the full input to the next decoder layer.
                states = torch.cat((hidden_states, residual), dim=-1)
                states = tensor_model_parallel_all_gather(states, 0)[: positions.shape[0]]
                hidden_states, residual = states.chunk(2, dim=-1)
                sharded = False
        return hidden_states, residual

    @staticmethod
    def _finish_region(hidden_states, residual, num_tokens):
        if residual is not None:
            hidden_states = hidden_states + residual
        if hidden_states.shape[0] != num_tokens:
            hidden_states = tensor_model_parallel_all_gather(hidden_states, 0)[:num_tokens]
        return hidden_states

    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None):
        stage = getattr(self, "stage", None)
        if stage in (None, 0):
            hidden_states = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        else:
            hidden_states = intermediate_tensors["hidden_states"]
        implementations = getattr(self, "attention_impls", ())
        if stage in (1, 2):
            from vllm_ascend.models.glm54.spec_pipeline import relay_positions

            relay_positions(self, positions)
        if getattr(self, "rope_frequency", None) is not None:
            rope = interleaved_rope(positions, self.rope_frequency, self.rope_axes, hidden_states.dtype)
            for impl in implementations:
                impl.position_rope = rope
        positions = positions[0] if positions.ndim == 2 else positions
        if stage is not None and (
            self.vllm_config.speculative_config is not None
            or not hasattr(self, "_run_pingpong")
            or not self.vllm_config.model_config.enforce_eager
            # A split slot would also need its own PCP permutation and DCP gather descriptors.
            or self.vllm_config.parallel_config.prefill_context_parallel_size > 1
            or self.vllm_config.parallel_config.decode_context_parallel_size > 1
        ):
            if stage and not isinstance(intermediate_tensors, IntermediateTensors):
                raise ValueError("Missing GLM-5.4 PP inputs")
            from vllm_ascend.models.glm54.spec_pipeline import pipeline_forward

            try:
                return pipeline_forward(self, positions, hidden_states, intermediate_tensors)
            finally:
                for impl in implementations:
                    impl.position_rope = None
        num_tokens = positions.shape[0]
        capture = glm54_spec_decode.ImageAuxCapture(self) if getattr(self, "aux_hidden_state_layers", ()) else None
        token = glm54_spec_decode.active_capture.set(capture) if capture is not None else None
        layout = self.loop_layout
        start, end = layout.start, layout.first_loop_end
        try:
            hidden_states, residual = self._run_layers(positions, hidden_states, None, 0, start)
            hidden_states = self._finish_region(hidden_states, residual, num_tokens)
            for pass_idx, gate in enumerate(self.damp_gates):
                inputs = hidden_states
                offset = pass_idx * layout.loop_layers
                with loop_pass(pass_idx):
                    candidate, residual = self._run_layers(
                        positions, inputs.clone(), None, start + offset, end + offset
                    )
                candidate = self._finish_region(candidate, residual, num_tokens)
                hidden_states = gate(inputs, candidate)
            hidden_states, residual = self._run_layers(
                positions, hidden_states, None, layout.coda_start, self.end_layer
            )
            if capture is not None and self.end_layer in capture.ids:
                capture.capture(hidden_states, residual, num_tokens)
            hidden_states = self.norm(hidden_states) if residual is None else self.norm(hidden_states, residual)[0]
            output = self._finish_region(hidden_states, None, num_tokens)
            return capture.finish(output) if capture is not None else output
        finally:
            if token is not None:
                glm54_spec_decode.active_capture.reset(token)
            for impl in implementations:
                impl.position_rope = None


def check_cycle_gate_weights(loaded: set[str], cycles: int, prefix: str = "") -> None:
    required = {
        f"{prefix}model.damp_gates.{cycle}.proj.{parameter}"
        for cycle in range(cycles)
        for parameter in ("weight", "bias")
    }
    if missing := required - loaded:
        raise ValueError(f"GLM-5.4 checkpoint is missing cycle gate tensors: {sorted(missing)}")


class Glm54ForCausalLM(AscendGlmMoeDsaForCausalLM, SupportsMRoPE):
    model_cls = Glm54Model
    validate_gate_weights_on_load = True

    def set_aux_hidden_state_layers(self, layers):
        self.model.aux_hidden_state_layers = glm54_spec_decode.validate_capture_layers(
            layers, self.model.loop_layout.effective_layers
        )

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
                    gate, parameter = name.split(".", 1)
                    cycle = int(gate.rsplit("_", 1)[1])
                    name = f"model.damp_gates.{cycle}.proj.{parameter}"
                yield name, tensor

        loaded = super().load_weights(physical_weights())
        if self.validate_gate_weights_on_load:
            check_cycle_gate_weights(loaded, layout.cycles)
        return loaded
