# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.utils.torch_utils import direct_register_custom_op

if TYPE_CHECKING:
    from .model import DeepseekV41Model


@dataclass(frozen=True)
class ReplayExchangePlan:
    """Indices in wire order, grouped by peer. Swapping the two sides restores the original layout."""

    send_rows: torch.Tensor
    recv_rows: torch.Tensor | slice
    send_counts: list[int]
    recv_counts: list[int]
    source_width: int
    target_width: int
    group: dist.ProcessGroup | None
    pcp_size: int


def _exchange_replay_rows(
    plan: ReplayExchangePlan,
    tensors: list[torch.Tensor],
    *,
    reverse: bool = False,
    buffers: tuple[torch.Tensor, ...] = (),
) -> list[torch.Tensor]:
    """Exchange states and optional trailing buffers, writing those buffers in place."""
    send, recv = plan.send_rows, plan.recv_rows
    splits, counts = plan.send_counts, plan.recv_counts
    width = plan.target_width
    if reverse:
        send, recv, splits, counts, width = recv, send, counts, splits, plan.source_width
    sources = [*tensors, *buffers]
    sizes = [prod(t.shape[1:]) * t.element_size() for t in sources]
    sent, received = sum(splits), sum(counts)
    if sent:
        selected = [t[send] if isinstance(send, slice) else t.index_select(0, send) for t in sources]
        packed = torch.cat([part.reshape(sent, -1).contiguous().view(torch.int8) for part in selected], dim=1)
    else:
        packed = tensors[0].new_empty((0, sum(sizes)), dtype=torch.int8)
    if plan.group is not None:
        incoming = packed.new_empty((received, sum(sizes)))
        dist.all_to_all_single(incoming, packed, output_split_sizes=counts, input_split_sizes=splits, group=plan.group)
    else:
        incoming = packed

    outputs = [t.new_zeros((width, *t.shape[1:])) for t in tensors]
    destinations = [*outputs, *(buffer[:width].zero_() for buffer in buffers)]
    if received:
        for out, part in zip(destinations, incoming.split(sizes, dim=1)):
            # Write into aligned typed output storage, even when a packed field starts at an odd byte.
            byte_rows = out.view(width, -1).view(torch.int8)
            if isinstance(recv, slice):
                byte_rows[recv].copy_(part)
            else:
                byte_rows.index_copy_(0, recv, part)
    return outputs


class AscendDecoderReplayLayers:
    """Gather and scatter the MRV2 decoder sub-batch, including sharded states."""

    def __init__(
        self,
        window: int,
        run_layers: Callable[..., tuple[torch.Tensor, ...]],
        row_buffers: list[torch.Tensor],
        write_batch_kv: Callable[..., None] | None = None,
        first_swa_prefix: str | None = None,
    ) -> None:
        self.window = window
        self.run_layers = run_layers
        self.row_buffers = row_buffers
        # PP exports these states in the original, query-local token layout.
        self.output_row_buffers: list[torch.Tensor] = []
        self.write_batch_kv = write_batch_kv
        self.first_swa_prefix = first_swa_prefix
        self.pcp_tail_cache_names: set[str] | None = None
        self.indexer_compress_ratios: set[int] = set()
        self.rows: torch.Tensor | None = None
        self.skip_decoder: bool = False
        self.context_factory: Callable[[], AbstractContextManager[None]] | None = None
        self.num_actual_rows = 0
        self.num_padded_rows: int | None = None
        self.sequence_parallel = False
        self.exchange_plans: tuple[ReplayExchangePlan, ...] = ()
        self.sp_replay_positions: torch.Tensor | None = None
        self.sp_replay_input_ids: torch.Tensor | None = None
        self.smla_compress_ratios: tuple[int, ...] | None = None
        self.first_swa_plan_ratios: tuple[int, ...] | None = None

    def __call__(self, *states: torch.Tensor | None, num_late_aux: int = 0) -> tuple[torch.Tensor, ...]:
        if self.skip_decoder:
            if self.write_batch_kv is not None:
                # The cut layer's cache is shared by later layers, so populate it
                # for every token even when skipping the decoder tail.
                self.write_batch_kv(*states[:4])
            hidden_states, pre_mix, positions = states[0], states[1], states[2]
            assert hidden_states is not None and pre_mix is not None and positions is not None
            return (
                hidden_states.new_zeros(hidden_states.shape),
                pre_mix.new_zeros(pre_mix.shape),
                *(hidden_states.new_zeros((positions.shape[0], hidden_states.shape[-1])) for _ in range(num_late_aux)),
            )
        if self.rows is None:
            if self.context_factory is not None:
                # A peer DP replica compacted its batch. Keep our original PCP
                # layout, but use the decoder's new cross-DP token counts.
                with self.context_factory():
                    return self.run_layers(*states)
            return self.run_layers(*states)
        assert self.context_factory is not None
        positions = states[2]
        assert positions is not None
        if self.write_batch_kv is not None:
            # The cut layer's cache is shared by later layers, so populate it
            # for every token before switching to replay-only metadata.
            self.write_batch_kv(*states[:4])
        with self.context_factory():
            rows = self.rows
            plans = self.exchange_plans
            if plans and plans[0].pcp_size > 1:
                return self._run_pcp_replay(
                    plans,
                    cast(torch.Tensor, states[0]),
                    cast(torch.Tensor, states[1]),
                    positions.shape[0],
                    self.sp_replay_positions,
                    self.sp_replay_input_ids if states[3] is not None else None,
                )
            for buffer in self.row_buffers:
                buffer[: rows.numel()].copy_(buffer.index_select(0, rows))
                if self.num_padded_rows is not None:
                    buffer[rows.numel() : self.num_padded_rows].zero_()
            replay_states: list[torch.Tensor | None]
            if plans:
                hidden, mix = _exchange_replay_rows(
                    plans[0], [cast(torch.Tensor, states[0]), cast(torch.Tensor, states[1])]
                )
                replay_states = [hidden, mix, self.sp_replay_positions, self.sp_replay_input_ids]
            else:
                replay_states = []
                for state in states:
                    if state is None:
                        replay_states.append(None)
                        continue
                    state = state.index_select(0, rows)
                    if self.num_padded_rows is not None:
                        padding = self.num_padded_rows - state.shape[0]
                        state = torch.cat((state, state.new_zeros((padding, *state.shape[1:]))))
                    replay_states.append(state)
            row_outputs = self.run_layers(*replay_states)
            for buffer in self.output_row_buffers:
                # Clone before clearing: packed values may overlap their final rows.
                values = buffer[: self.num_actual_rows].clone()
                buffer[: positions.shape[0]].zero_()
                buffer.index_copy_(0, rows[: self.num_actual_rows], values)
            outputs: list[torch.Tensor] = []
            if plans:
                outputs.extend(_exchange_replay_rows(plans[0], list(row_outputs[:2]), reverse=True))
                # Auxiliary states already use the full token layout.
                row_outputs = row_outputs[2:]
            for row_output in row_outputs:
                output = row_output.new_zeros((positions.shape[0], *row_output.shape[1:]))
                output.index_copy_(0, rows[: self.num_actual_rows], row_output[: self.num_actual_rows])
                outputs.append(output)
            return tuple(outputs)

    def _run_pcp_replay(
        self,
        plans: tuple[ReplayExchangePlan, ...],
        hidden: torch.Tensor,
        mix: torch.Tensor,
        original_tokens: int,
        positions: torch.Tensor | None,
        input_ids: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        if not self.sequence_parallel:
            hidden, mix = _exchange_replay_rows(plans[0], [hidden, mix], buffers=tuple(self.row_buffers))
            outputs = self.run_layers(hidden, mix, positions, input_ids)
            return tuple(
                _exchange_replay_rows(plans[0], list(outputs), reverse=True, buffers=tuple(self.output_row_buffers))
            )

        # Indexer projections, sparse indices and lengths are TP-replicated.
        # Each source lane carries only its hidden shard's rows across PCP.
        tp = get_tp_group()
        source_width = plans[0].source_width
        target_width = plans[-1].target_width
        src = tp.rank_in_group * source_width
        shards = [buf[src : src + source_width] for buf in self.row_buffers]
        for plan in plans:
            hidden, mix, *shards = _exchange_replay_rows(plan, [hidden, mix, *shards])
        compact_tokens = tp.world_size * target_width
        for buf, shard in zip(self.row_buffers, shards):
            dist.all_gather_into_tensor(buf[:compact_tokens], shard, group=tp.device_group)
        hidden, mix, *aux = self.run_layers(hidden, mix, positions, input_ids)
        dst = tp.rank_in_group * target_width
        restored = [hidden, mix, *(t[dst : dst + target_width] for t in aux)]
        for plan in reversed(plans):
            restored = _exchange_replay_rows(plan, restored, reverse=True)
        for i in range(2, len(restored)):
            restored[i] = tp.all_gather(restored[i], dim=0)[:original_tokens]
        return tuple(restored)


def dsv41_decoder_replay_forward(
    hidden_states: torch.Tensor,
    pre_mix: torch.Tensor,
    positions: torch.Tensor,
    input_ids: torch.Tensor | None,
    num_late_aux: int,
    layer_name: str,
    image_token_mask: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Run the decoder tail outside Dynamo's compiled model graph.

    The replay rows and attention context are mutable per-forward state. Resolve
    them only when this custom op executes so the compiler cannot specialize on
    the warmup value of ``AscendDecoderReplayLayers.rows``. During graph capture,
    ordinary tail operators remain in the graph; nested Ascend attention ops
    keep their own capture boundaries. Return all outputs so eager and compiled
    execution can use the same operator without caller-owned output buffers.
    """
    forward_context = get_forward_context()
    replay = forward_context.no_compile_layers[layer_name]
    states = (hidden_states, pre_mix, positions, input_ids)
    if getattr(replay, "skip_decoder", False):
        outputs = replay(*states, num_late_aux=num_late_aux)
    else:
        # Compact the mask with the same row selection as the routing IDs.
        outputs = replay(*states) if image_token_mask is None else replay(*states, image_token_mask)
    if len(outputs) - 2 != num_late_aux:
        raise RuntimeError(f"Decoder replay returned {len(outputs) - 2} auxiliary outputs, expected {num_late_aux}")
    return list(outputs)


def dsv41_decoder_replay_forward_fake(
    hidden_states: torch.Tensor,
    pre_mix: torch.Tensor,
    positions: torch.Tensor,
    input_ids: torch.Tensor | None,
    num_late_aux: int,
    layer_name: str,
    image_token_mask: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Fake outputs for decoder replay, including configured auxiliary states."""
    return [
        torch.empty_like(hidden_states),
        torch.empty_like(pre_mix),
        *(hidden_states.new_empty((positions.shape[0], hidden_states.shape[-1])) for _ in range(num_late_aux)),
    ]


direct_register_custom_op(
    op_name="dsv41_decoder_replay_forward",
    op_func=dsv41_decoder_replay_forward,
    mutates_args=[],
    fake_impl=dsv41_decoder_replay_forward_fake,
    dispatch_key="PrivateUse1",
)


def make_decoder_replay(model: "DeepseekV41Model", config: VllmConfig) -> AscendDecoderReplayLayers | None:
    if not getattr(config.cache_config, "swa_bounded_replay", False):
        return None
    parallel = config.parallel_config
    speculative = config.speculative_config
    draft_config = speculative.draft_model_config if speculative is not None else None
    draft_hf_config = getattr(draft_config, "hf_config", None)
    draft_window = getattr(draft_hf_config, "sliding_window", None)
    draft_layer_types = getattr(draft_hf_config, "layer_types", None) or ()
    cut = max(model.config.kv_source_layer_ids)
    start = getattr(model, "start_layer", 0)
    # Only the stage owning the last source can run its full-batch KV writer.
    trim_cut_layer = (
        start <= cut < model.end_layer
        and hasattr(model, "layers")
        and parallel.prefill_context_parallel_size == 1
        and cut not in getattr(model.config, "engram_layer_ids", ())
    )
    replay_start = max(start, cut if trim_cut_layer else cut + 1)
    if replay_start >= model.end_layer:
        return None
    if parallel.decode_context_parallel_size > 1 or parallel.use_ubatching:
        reason = "DCP and microbatching need a separate replay layout"
    elif model.use_sequence_parallel and parallel.pipeline_parallel_size > 1:
        reason = "SP replay requires a single pipeline stage"
    elif config.compilation_config.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
        reason = "replay prefill requires eager execution; use NONE or FULL_DECODE_ONLY"
    elif any(layer > cut for layer in model.config.engram_layer_ids):
        reason = "an Engram layer follows the last KV source"
    elif speculative is not None and not speculative.use_dspark():
        reason = "the replay adapter currently supports DSpark drafting only"
    elif draft_config is not None and (
        draft_window is None
        or draft_window > model.config.sliding_window
        or any(layer_type != "sliding_attention" for layer_type in draft_layer_types)
    ):
        reason = (
            f"the drafter (sliding window {draft_window}) reads hidden states "
            f"outside the target's {model.config.sliding_window}-token window"
        )
    elif config.lora_config is not None:
        reason = "LoRA token mappings need to follow the replay batch"
    else:
        model.decoder_replay_start = replay_start
        row_buffers = []
        cut_writes_index_outputs = trim_cut_layer and cut in getattr(model.config, "index_source_layer_ids", ())
        cut_writes_candidate_outputs = trim_cut_layer and cut == getattr(
            model.config, "candidate_source_layer_id", None
        )
        if not cut_writes_index_outputs:
            row_buffers.append(model.topk_indices_buffer)
        if not cut_writes_candidate_outputs:
            row_buffers.extend((model.candidate_indices_buffer, model.candidate_lengths_buffer))
        if not cut_writes_index_outputs:
            row_buffers.append(model.topk_lengths_buffer)
        write_batch_kv = model.layers[cut].write_kv if trim_cut_layer else None
        first_swa_prefix = model.layers[cut].self_attn.v41_impl.swa_prefix if trim_cut_layer else None
        logger.info_once(
            "Ascend MRV2 decoder bounded replay: layers %d-%d keep each prefill's last %d tokens.",
            replay_start,
            model.end_layer - 1,
            model.config.sliding_window,
        )
        replay = AscendDecoderReplayLayers(
            model.config.sliding_window,
            model._run_replay_layers,
            row_buffers,
            write_batch_kv=write_batch_kv,
            first_swa_prefix=first_swa_prefix,
        )
        replay.sequence_parallel = model.use_sequence_parallel
        if parallel.pipeline_parallel_size == 1 and parallel.prefill_context_parallel_size > 1:
            # The PCP tail starts after the last KV writer. It still reads the
            # source layer's long KV and index K through their original names.
            cache_names: set[str] = set()
            for i in range(replay_start, model.end_layer):
                impl = model.layers[i].self_attn.v41_impl
                cache_names.update(
                    name for name in (impl.swa_prefix, impl.long_kv_source_prefix, impl.index_k_source_prefix) if name
                )
            tail_layers_role = model.layers[replay_start].self_attn.topology.layers[replay_start : model.end_layer]
            replay.smla_compress_ratios = tuple(
                dict.fromkeys(layer_role.compress_ratio for layer_role in tail_layers_role)
            )
            replay.indexer_compress_ratios = {
                layer_role.compress_ratio for layer_role in tail_layers_role if layer_role.is_index_source
            }
            replay.pcp_tail_cache_names = cache_names
        ratios = getattr(model.config, "compress_ratios", None)
        if ratios is not None and parallel.prefill_context_parallel_size == 1:
            # The cut layer has its own replay floor. Its original full
            # batch cache writes use the target metadata before compaction.
            first_regular_layer = replay_start + int(first_swa_prefix is not None)
            replay.smla_compress_ratios = tuple(dict.fromkeys(ratios[first_regular_layer : model.end_layer]))
            if first_swa_prefix is not None:
                replay.first_swa_plan_ratios = (ratios[replay_start],)
        if parallel.pipeline_parallel_size > 1:
            replay.output_row_buffers = [
                model.topk_indices_buffer,
                model.topk_lengths_buffer,
                model.candidate_indices_buffer,
                model.candidate_lengths_buffer,
            ]
        return replay
    logger.warning_once("Ascend decoder bounded replay is disabled: %s.", reason)
    return None
