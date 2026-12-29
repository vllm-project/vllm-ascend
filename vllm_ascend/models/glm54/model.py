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

from vllm_ascend.ascend_forward_context import get_mrv2_in_dummy_run
from vllm_ascend.hisparse.utils import is_hisparse_enabled
from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM
from vllm_ascend.models.glm54.attention import use_loop_indices
from vllm_ascend.models.glm54.config import glm54_loop_pipeline, glm54_pp_slot_counts, validate_glm54_config
from vllm_ascend.models.glm54.handoff import receive_tensor, send_tensor
from vllm_ascend.models.glm54.layout import (
    expand_glm54_config,
    glm54_handoff_keys,
    glm54_inbound_anchor,
    glm54_stage_plans,
    normalize_glm54_weight_name,
    remap_glm54_weight_name,
)
from vllm_ascend.models.glm54.loop import DampGate, LoopAttention, register_mrope, use_model_rope
from vllm_ascend.utils import enable_sp


class LoopPipeline:
    """What a loop stage keeps of a microbatch between its two trips.

    ``additional_config.overlap_loop_stages`` has the worker (``LoopStage`` in
    ``vllm_ascend/models/glm54/loop_stage.py``) run a loop stage's forward for a
    microbatch in two calls. The first trip runs as soon as the engine has issued
    the microbatch's step, earlier than the engine asks for it; the second trip
    runs in the microbatch's own step and is what the stage hands on, so every
    stage still hands on the step's own microbatch. The next microbatch's first
    trip runs right before the current one's second trip, so at that point the
    stage holds two microbatches, and the first trip has overwritten the buffers
    the second trip reads: its result and its top-k tables are copied here.
    """

    TRIP1, TRIP2 = "trip1", "trip2"

    def __init__(self, model):
        self.model = model
        # The trip the next forward runs, as ``(trip, step)``: the worker sets it and the forward clears it.
        self.phase: tuple[str, int] | None = None
        # What the worker received for that trip: the previous loop stage's work, or the gate
        self.input: dict[str, torch.Tensor] | None = None
        # By step number, what is kept of each microbatch whose first trip ran and whose second trip has not.
        self.states: dict[int, dict] = {}
        # By step number, the gate asked of the last loop stage and not waited for yet
        self.gates: dict[int, tuple] = {}
        # Gates sent by the last loop stage, kept alive until the stages before have taken them
        self.posted: list = []
        layout, plan = model.loop_layout, model.stage_plan
        buffers: list[torch.Tensor] = []
        for slot in range(layout.start + plan.loop[0], layout.start + plan.loop[1]):
            buffer = model.layers[slot].self_attn.mla_attn.impl.topk_indices_buffer
            if buffer is not None and all(buffer is not kept for kept in buffers):
                buffers.append(buffer)
        if model.inbound_topk is not None and all(model.inbound_topk is not kept for kept in buffers):
            buffers.append(model.inbound_topk)
        self.tables = buffers
        self.wants_table = (
            model.inbound_topk is not None
        )  # the previous loop stage sends its table after its first trip

    def take_gate(self, step, like, last):
        """Asks the last loop stage for microbatch ``step``'s gate; ``await_gate`` waits for it.

        Only the first loop stage asks: it is the one that starts the second cycle from the gate.
        Asked for as soon as its first trip of the microbatch is done, so that the
        gate is on its way while this stage runs the microbatch before it. It is one tensor of
        a known shape, sent without metadata, so asking does not wait for the last stage.
        """
        buffer = torch.empty_like(like)
        self.gates[step] = (buffer, receive_tensor(parallel_state.get_pp_group(), buffer, last))

    def await_gate(self, step):
        buffer, work = self.gates.pop(step)
        work.wait()
        return buffer

    def pass_gate(self, gate, first):
        """The last loop stage's side: the gate of the microbatch whose first trip it has just folded."""
        group = parallel_state.get_pp_group()
        self.posted.append((gate, [send_tensor(group, gate, first)]))
        # The stages before have taken the older ones: they handed those microbatches on.
        del self.posted[:-4]

    def save_tables(self, num_tokens):
        """One copy of every top-k table this stage's layers read, as the first trip left them."""
        return [(buffer, buffer[:num_tokens].clone()) for buffer in self.tables]

    def use_tables(self, saved):
        """Puts a microbatch's tables back for its second trip: the trip after its first overwrote them."""
        for buffer, table in saved:
            buffer[: table.shape[0]].copy_(table)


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


@ignore_torch_compile
class Glm54Model(DeepseekV2Model):
    def __init__(self, *, vllm_config, prefix=""):
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        self.compilation_config = vllm_config.compilation_config
        self._allow_aot_compile = False
        self.do_not_compile = True
        self.loop_layout = layout = validate_glm54_config(vllm_config)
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
        buffers: dict[int, torch.Tensor] = {}
        # Top-k tables this stage reads but does not select: they arrive with the hand-off.
        inbound: dict[int, torch.Tensor] = {}
        current_buffer = buffer
        hisparse = is_hisparse_enabled(vllm_config)
        index_group_builder = None

        def build_slot(prefix):
            nonlocal current_buffer, index_group_builder
            slot = extract_layer_index(prefix)
            physical = layout.physical_layer(slot)
            if layout.first_loop_end <= slot < layout.coda_start:
                return Glm54LaterCycleLayer(sources[physical], prefix, self.config.loop_swa_window, vllm_config)
            if slot == layout.coda_start and layout.first_loop_end - 1 in buffers:
                # The last prelude layer holds the indices that shared coda layers reuse.
                current_buffer = buffers[layout.first_loop_end - 1]
            is_anchor = pattern[slot] == "F"
            retained = is_anchor and first_anchor <= slot < layout.first_loop_end
            anchor = None if slot >= layout.first_loop_end else pattern.rfind("F", 0, slot + 1)
            if not is_anchor and anchor is not None and anchor not in buffers:
                # This stage starts inside a group of layers sharing one indexer, and the
                # full indexer is on the previous stage: its table arrives with the hand-off.
                current_buffer = inbound.setdefault(anchor, torch.zeros_like(buffer))
            elif is_anchor:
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
            buffers[slot] = current_buffer
            sources[physical] = layer
            return layer

        first_moe_entry = len(vllm_config.compilation_config.static_all_moe_layers)
        context = self.compilation_config.static_forward_context
        previous_layers = set(context)
        pp_size = vllm_config.parallel_config.pipeline_parallel_size
        plans = glm54_stage_plans(layout, glm54_pp_slot_counts(layout, pp_size))
        if plans[0].loop_stages > 1:
            # A stage that shares the loop runs separated slot ranges, which upstream's
            # make_layers cannot express: every stage enters the loop once per cycle.
            plan = plans[parallel_state.get_pp_group().rank_in_group]
            # The stages before and after the loop keep the ordinary forward.
            self.stage_plan = plan if plan.loop is not None else None
            slots = plan.slots(layout)
            offload = offloader.get_offloader().wrap_modules
            modules = iter(offload(build_slot(f"{prefix}.layers.{slot}") for slot in slots))
            self.layers = nn.ModuleList(
                next(modules) if slot in slots else PPMissingLayer() for slot in range(layout.effective_layers)
            )
            self.start_layer, self.end_layer = slots[0], slots[-1] + 1
            # ModuleList may build lazily; build_slot must have run before its tables are looked up.
            for _ in self.layers:
                pass
            self.inbound_topk = self.outbound_topk = None
            if plan.loop is not None:
                # A cut inside a group of layers sharing an indexer sends that group's table along.
                anchor = glm54_inbound_anchor(layout, pattern, layout.start + plan.loop[0])
                if anchor is not None:
                    self.inbound_topk = inbound[anchor]
                if plan.loop_index + 1 < plan.loop_stages:
                    anchor = glm54_inbound_anchor(layout, pattern, layout.start + plan.loop[1])
                    if anchor is not None:
                        # The group the next stage starts in may begin before this stage, when the loop is
                        # on more than two stages: the table is then the one this stage was sent for its
                        # own first layers.
                        self.outbound_topk = buffers.get(anchor, self.inbound_topk)
                        if self.outbound_topk is None:
                            raise ValueError(
                                f"GLM-5.4 pipeline stage {parallel_state.get_pp_group().rank_in_group} has no "
                                f"top-k table of layer {anchor} to send the stage after it"
                            )
        else:
            self.inbound_topk = self.outbound_topk = self.loop_pipeline = None
            self.stage_plan = None
            self.start_layer, self.end_layer, self.layers = deepseek_v2.make_layers(
                layout.effective_layers, build_slot, prefix=f"{prefix}.layers"
            )
            slots = range(self.start_layer, self.end_layer)
        is_first_stage, is_last_stage = self.start_layer == 0, self.end_layer == layout.effective_layers
        self.embed_tokens = (
            deepseek_v2.VocabParallelEmbedding(self.vocab_size, self.hidden_size, prefix=f"{prefix}.embed_tokens")
            if is_first_stage
            else PPMissingLayer()
        )
        # Other models may register SFA metadata in the same forward context.
        self.rope_layer_names = tuple(name for name in context if name not in previous_layers)
        self.fused_shared_expert_layers = deepseek_v2.get_fused_shared_expert_layers(
            self, DeepseekV2MoE, enable_eplb=vllm_config.parallel_config.enable_eplb
        )
        self.norm = (
            deepseek_v2.RMSNorm(self.hidden_size, eps=self.config.rms_norm_eps) if is_last_stage else PPMissingLayer()
        )
        self.make_empty_intermediate_tensors = deepseek_v2.make_empty_intermediate_tensors_factory(
            glm54_handoff_keys(layout, self.start_layer), self.hidden_size
        )
        self.aux_hidden_state_layers = ()
        expand_loop_moe_calls(vllm_config.compilation_config, first_moe_entry, layout)
        self.damp_gates = nn.ModuleList(DampGate(self.hidden_size) for _ in range(layout.cycles))
        self.loop_pipeline = LoopPipeline(self) if self.stage_plan and glm54_loop_pipeline(plans) else None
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
        if intermediate_tensors is None:
            hidden_states = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
            residual = None
        else:
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors.tensors.get("residual")
        layout = self.loop_layout
        start, end = layout.start, layout.first_loop_end
        start_layer, end_layer = self.start_layer, self.end_layer
        with (
            use_model_rope(positions, self.rope_frequency, self.rope_axes, hidden_states.dtype, self.rope_layer_names),
            use_loop_indices(),
        ):
            positions = positions[0] if positions.ndim == 2 else positions
            num_tokens = positions.shape[0]
            plan = getattr(self, "stage_plan", None)
            if plan is not None:
                pipeline = self.loop_pipeline
                if pipeline is not None and pipeline.phase is not None:
                    return self._forward_loop_trip(positions, hidden_states, residual, intermediate_tensors, num_tokens)
                return self._forward_shared_loop(positions, hidden_states, residual, intermediate_tensors, num_tokens)
            hidden_states, residual = self._run_layers(
                positions, hidden_states, residual, start_layer, min(end_layer, start)
            )
            if end_layer < start:
                # The stage stops inside the prelude; the next one continues the residual stream.
                return self._hand_off(hidden_states, residual)
            if start_layer < start:
                hidden_states = self._finish_region(hidden_states, residual, num_tokens)
            if start_layer <= start and end_layer >= layout.coda_start:
                for pass_idx, gate in enumerate(self.damp_gates):
                    inputs = hidden_states
                    offset = pass_idx * layout.loop_layers
                    candidate, residual = self._run_layers(
                        positions, inputs.clone(), None, start + offset, end + offset
                    )
                    candidate = self._finish_region(candidate, residual, num_tokens)
                    hidden_states = gate(inputs, candidate)
            residual = residual if start_layer >= layout.coda_start else None
            hidden_states, residual = self._run_layers(
                positions, hidden_states, residual, max(start_layer, layout.coda_start), end_layer
            )
            if end_layer < layout.effective_layers:
                return self._hand_off(hidden_states, residual)
            hidden_states = self.norm(hidden_states) if residual is None else self.norm(hidden_states, residual)[0]
            return self._finish_region(hidden_states, None, num_tokens)

    def _hand_off(self, hidden_states, residual, cycle_input=None):
        """Pack the state that a stage which is not the last one sends onward.

        Every message to a stage carries the keys that stage declares, as the
        engine's hand-off requires. A stage after one that shares the loop and
        continuing it declares the loop input, so the stage before sends it along
        with its result, where it is not read.
        """
        tensors = {"hidden_states": hidden_states}
        if residual is not None:
            tensors["residual"] = residual
        if cycle_input is not None:
            tensors["cycle_input"] = cycle_input
        return IntermediateTensors(tensors)

    def _forward_shared_loop(self, positions, hidden_states, residual, intermediate_tensors, num_tokens):
        """Run this stage's share of a loop that several stages execute.

        The stages sharing the loop visit it in turn, once per cycle. A stage
        hands the unfinished cycle to the next one inside ``forward``; the last
        stage folds the finished cycle and returns the result to the others.
        The output of the last cycle is the stage's return value, so the next
        stage receives it through the usual hand-off. Every stage therefore
        sends the next one the same messages it expects to receive, in order.
        A stage whose first layers read the previous stage's top-k table is
        sent that table once, right after the first cycle's hand-off.
        """
        layout, plan = self.loop_layout, self.stage_plan
        group = parallel_state.get_pp_group()
        # The arguments upstream's hand-off uses, so both peers agree on one wire format.
        exchange = {"all_gather_group": None if enable_sp(self.vllm_config) else parallel_state.get_tp_group()}
        first, last = plan.loop_first_rank, plan.loop_first_rank + plan.loop_stages - 1
        previous = plan.loop_first_rank + plan.loop_index - 1
        following = plan.loop_first_rank + plan.loop_index + 1
        alone = get_mrv2_in_dummy_run()

        def send(tensors, dst):
            if not alone:
                group.send_tensor_dict(tensors, dst=dst, **exchange)

        def receive(src):
            return None if alone else group.recv_tensor_dict(src=src, **exchange)

        hidden_states, residual = self._run_layers(positions, hidden_states, residual, *plan.prelude)
        cycle_input = (
            self._finish_region(hidden_states, residual, num_tokens)
            if plan.loop_index == 0
            else intermediate_tensors["cycle_input"]
        )
        if self.inbound_topk is not None and not alone:
            # This stage's first layers read a table the previous stage selected, which
            # arrives as a message of its own right after the hand-off the worker took.
            self.inbound_topk[:num_tokens].copy_(receive(previous)["topk_indices"])
        for cycle in range(layout.cycles):
            if cycle and plan.loop_index and not alone:
                # A later visit continues the previous stage's work on the cycle.
                state = receive(previous)
                hidden_states, residual = state["hidden_states"], state.get("residual")
            elif cycle or plan.loop_index == 0:
                hidden_states, residual = cycle_input.clone(), None
            # else: the first visit continues the hand-off already in hidden_states and residual.
            base = layout.start + cycle * layout.loop_layers
            hidden_states, residual = self._run_layers(
                positions, hidden_states, residual, base + plan.loop[0], base + plan.loop[1]
            )
            if cycle == layout.cycles - 1:
                break
            if alone or plan.loop_index == plan.loop_stages - 1:
                # The last stage folds the finished cycle; the others get the result.
                candidate = self._finish_region(hidden_states, residual, num_tokens)
                cycle_input = self.damp_gates[cycle](cycle_input, candidate)
                for rank in range(first, last):
                    send({"cycle_input": cycle_input}, rank)
            else:
                # Pass the unfinished cycle on. The first visit also carries the loop
                # input, which the last stage needs for its gates, and the top-k table
                # that this stage selected for the next one's first layers.
                tensors = {"hidden_states": hidden_states, "residual": residual}
                if cycle == 0:
                    tensors["cycle_input"] = cycle_input
                send(tensors, following)
                if cycle == 0 and self.outbound_topk is not None:
                    # The next stage's first layers read the table this stage selected.
                    # It is a message of its own: the runner hands the model only the
                    # tensors it knows by name.
                    send({"topk_indices": self.outbound_topk[:num_tokens]}, following)
                cycle_input = receive(last)["cycle_input"]
        if alone or plan.loop_index == plan.loop_stages - 1:
            candidate = self._finish_region(hidden_states, residual, num_tokens)
            hidden_states = self.damp_gates[-1](cycle_input, candidate)
            return self._coda(positions, hidden_states, num_tokens)
        return self._hand_off(hidden_states, residual, cycle_input)

    def _coda(self, positions, hidden_states, num_tokens):
        """The layers after the loop, for the stage that also ends the model."""
        plan, layout = self.stage_plan, self.loop_layout
        hidden_states, residual = self._run_layers(positions, hidden_states, None, *plan.coda)
        if self.end_layer < layout.effective_layers:
            return self._hand_off(hidden_states, residual)
        hidden_states = self.norm(hidden_states) if residual is None else self.norm(hidden_states, residual)[0]
        return self._finish_region(hidden_states, None, num_tokens)

    def _loop_link(self):
        """The other stages sharing the loop, with ``post`` to them.

        ``post`` returns at once; the message is on its way whether or not the peer has asked
        for it. A loop stage must never wait for the one after it: it has the microbatch
        before to run in the meantime.
        """
        plan = self.stage_plan
        group = parallel_state.get_pp_group()
        # The arguments upstream's hand-off uses, so both peers agree on one wire format.
        exchange = {"all_gather_group": None if enable_sp(self.vllm_config) else parallel_state.get_tp_group()}
        first = plan.loop_first_rank
        return (
            first,
            first + plan.loop_stages - 1,
            first + plan.loop_index + 1,
            lambda tensors, dst: group.isend_tensor_dict(tensors, dst=dst, **exchange),
        )

    def _loop_trip(self, cycle, positions, hidden_states, residual):
        """This stage's layers of one cycle of the loop."""
        base = self.loop_layout.start + cycle * self.loop_layout.loop_layers
        loop = self.stage_plan.loop
        return self._run_layers(positions, hidden_states, residual, base + loop[0], base + loop[1])

    def _forward_loop_trip(self, positions, hidden_states, residual, intermediate_tensors, num_tokens):
        """One trip of this stage's share of the loop; which trip a call runs is the worker's choice."""
        plan, pipeline = self.stage_plan, self.loop_pipeline
        if pipeline is None or pipeline.phase is None:
            # The worker (loop_stage.py) sets both before it runs a stage's forward a trip at a time.
            raise RuntimeError("GLM-5.4 loop trip asked of a stage that does not share the loop")
        first, last, following, post = self._loop_link()
        last_stage = plan.loop_index == plan.loop_stages - 1
        trip, step = pipeline.phase
        incoming = pipeline.input
        pipeline.input = None
        if trip == LoopPipeline.TRIP1:
            if plan.loop_index:
                if incoming is None:
                    raise RuntimeError("GLM-5.4 loop stage got no work for its first trip")
                # This stage's first layers continue the previous loop stage's work, which the
                # worker took on the loop's own channel: the engine's hand-off is still one trip behind.
                hidden_states, residual = incoming["hidden_states"], incoming.get("residual")
                cycle_input = incoming["cycle_input"]
                if self.inbound_topk is not None:
                    self.inbound_topk[:num_tokens].copy_(incoming["topk_indices"])
            else:
                hidden_states, residual = self._run_layers(positions, hidden_states, residual, *plan.prelude)
                cycle_input = self._finish_region(hidden_states, residual, num_tokens)
                hidden_states, residual = cycle_input.clone(), None
            hidden_states, residual = self._loop_trip(0, positions, hidden_states, residual)
            # The next microbatch's first trip rewrites every buffer these live in.
            state = {
                "num_tokens": num_tokens,
                "tables": pipeline.save_tables(num_tokens),
                "hidden_states": hidden_states.clone(),
                "residual": None if residual is None else residual.clone(),
                "cycle_input": cycle_input.clone(),
            }
            if last_stage:
                # This stage folds the finished trip now and keeps the gated input for its final gate.
                state["gate"] = self.damp_gates[0](
                    cycle_input, self._finish_region(hidden_states, residual, num_tokens)
                )
                pipeline.pass_gate(state["gate"], first)
            else:
                post({key: state[key] for key in ("hidden_states", "residual", "cycle_input")}, following)
                if self.outbound_topk is not None:
                    # From a copy: the next microbatch's first trip rewrites the live table.
                    post({"topk_indices": self.outbound_topk[:num_tokens].clone()}, following)
                if not plan.loop_index:
                    pipeline.take_gate(step, state["cycle_input"], last)
            pipeline.states[step], pipeline.phase = state, None
            # Nothing to hand on yet: the worker drops this.
            return intermediate_tensors
        state, pipeline.phase = pipeline.states.pop(step), None
        if state["num_tokens"] != num_tokens:
            raise RuntimeError("GLM-5.4 loop stage got a different step than the one it suspended")
        pipeline.use_tables(state["tables"])
        if not plan.loop_index:
            # The first stage starts the second cycle from the gate. A stage in between goes on with what
            # the stage before it ran in that cycle, which is this step's hand-off, as for the last stage.
            hidden_states, residual = pipeline.await_gate(step), None
        pipeline.input = None
        hidden_states, residual = self._loop_trip(1, positions, hidden_states, residual)
        if last_stage:
            hidden_states = self.damp_gates[-1](state["gate"], self._finish_region(hidden_states, residual, num_tokens))
            return self._coda(positions, hidden_states, num_tokens)
        return self._hand_off(hidden_states, residual, state["cycle_input"])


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
            for cycle in range(self.model.loop_layout.cycles)
            for parameter in ("weight", "bias")
        }
        if missing := required - loaded:
            raise ValueError(f"GLM-5.4 checkpoint is missing cycle gate tensors: {sorted(missing)}")
