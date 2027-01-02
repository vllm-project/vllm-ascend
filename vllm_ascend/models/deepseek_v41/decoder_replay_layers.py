# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

import torch
from vllm.compilation.breakable_cudagraph import (
    eager_break_during_capture,
    is_breakable_cudagraph_enabled,
)
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.forward_context import get_forward_context, in_piecewise_cudagraph
from vllm.logger import logger

from vllm_ascend.attention.context_parallel.generic_dcp import is_pooled_pcp_producer

if TYPE_CHECKING:
    from .model import DeepseekV41Model


class AscendDecoderReplayLayers:
    """Gather and scatter the MRV2 decoder sub-batch, including sharded states."""

    def __init__(
        self,
        window: int,
        run_layers: Callable[..., tuple[torch.Tensor, ...]],
        row_buffers: list[torch.Tensor],
        write_batch_kv: Callable[..., None] | None = None,
        first_swa_prefix: str | None = None,
        has_early_aux: Callable[[], bool] | None = None,
    ) -> None:
        self.window = window
        self.run_layers = run_layers
        self.row_buffers = row_buffers
        # Layers before the replay break may capture aux hidden states in the
        # outer graph. Capture-time check because aux selection is configured
        # after model construction.
        self.has_early_aux = has_early_aux if has_early_aux is not None else (lambda: False)
        # PP exports these states in the original, query-local token layout.
        self.output_row_buffers: list[torch.Tensor] = []
        self.write_batch_kv = write_batch_kv
        self.first_swa_prefix = first_swa_prefix
        self.rows: torch.Tensor | None = None
        self.skip_decoder: bool = False
        self.context_factory: Callable[[], AbstractContextManager[None]] | None = None
        self.num_actual_rows = 0
        self.num_padded_rows: int | None = None
        self.sequence_parallel = False
        self.smla_plan_ratios: tuple[int, ...] | None = None
        self.first_swa_plan_ratios: tuple[int, ...] | None = None
        # Set by the model state with replay graphs: PIECEWISE model graphs of
        # this many tokens or more break out to the replay batch.
        self.trim_threshold: int | None = None
        # Runs the stripped batch on the captured graph of its bucket. Set by
        # the model state when replay graphs exist; None runs the layers eagerly.
        self.run_graph: Callable[..., tuple[torch.Tensor, ...]] | None = None
        # Vision models on MegaMoE pass a fifth replay input, so the state keeps
        # them off the four-input replay graphs.
        self.image_token_mask_replay: bool = False
        self._break_outputs: list[torch.Tensor] | None = None

    def _skip_outputs(self, states: tuple[torch.Tensor | None, ...], num_late_aux: int) -> tuple[torch.Tensor, ...]:
        """Zero placeholders for a skipped decoder tail.

        The cut layer's cache is shared by later layers, so populate it for
        every token even when skipping the decoder tail.
        """
        if self.write_batch_kv is not None:
            self.write_batch_kv(*states[:4])
        hidden_states, pre_mix, positions = states[0], states[1], states[2]
        assert hidden_states is not None and pre_mix is not None and positions is not None
        return (
            hidden_states.new_zeros(hidden_states.shape),
            pre_mix.new_zeros(pre_mix.shape),
            *(hidden_states.new_zeros((positions.shape[0], hidden_states.shape[-1])) for _ in range(num_late_aux)),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        pre_mix: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        *,
        num_late_aux: int,
        image_token_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, ...]:
        states = (hidden_states, pre_mix, positions, input_ids)
        if self.skip_decoder:
            replay_outputs = self(*states, num_late_aux=num_late_aux)
        elif image_token_mask is None:
            replay_outputs = self(*states)
        else:
            # Compact the image mask with the same rows as the routing IDs.
            replay_outputs = self(*states, image_token_mask)
        if len(replay_outputs) - 2 != num_late_aux:
            raise RuntimeError(
                f"Decoder replay returned {len(replay_outputs) - 2} auxiliary outputs, expected {num_late_aux}"
            )
        return replay_outputs

    def __call__(self, *states: torch.Tensor | None, num_late_aux: int = 0) -> tuple[torch.Tensor, ...]:
        if self.skip_decoder:
            return self._skip_outputs(states, num_late_aux)
        if self.uses_replay_batch():
            # A PIECEWISE graph cannot replay the trimmed batch: the graph
            # segments around it are captured at the batch's own token count.
            if in_piecewise_cudagraph():
                return self._run_in_graph_break(*states)
            return self._run_replay(states)
        if self.context_factory is not None:
            # A peer DP replica compacted its batch. Keep our original PCP
            # layout, but use the decoder's new cross-DP token counts.
            with self.context_factory():
                return self.run_layers(*states)
        return self.run_layers(*states)

    def uses_replay_batch(self) -> bool:
        """Whether this forward runs the layers on a replay batch.

        Inside a PIECEWISE graph the answer comes from the graph's token count
        rather than from the live state: no Python runs when the graph replays,
        so capture and replay have to agree on a value fixed by the graph size.
        """
        if self.trim_threshold is not None and in_piecewise_cudagraph():
            batch_descriptor = get_forward_context().batch_descriptor
            assert batch_descriptor is not None, (
                "A PIECEWISE graph of the decoder replay layers needs a batch "
                "descriptor to decide whether it breaks out."
            )
            return self.graph_uses_replay_batch(batch_descriptor.num_tokens)
        return self.rows is not None

    def graph_uses_replay_batch(self, num_tokens: int) -> bool:
        """Whether a PIECEWISE graph of `num_tokens` breaks out to the replay batch."""
        return self.trim_threshold is not None and num_tokens >= self.trim_threshold

    @eager_break_during_capture
    def _run_in_graph_break(self, *states: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
        """A graph break: the outputs land in fixed buffers the next segment reads."""
        if self.skip_decoder:
            # A capture-time Python branch is frozen in the graph, so a skip that
            # is decided at replay time has to happen here, inside the break.
            num_late_aux = 0 if self._break_outputs is None else max(len(self._break_outputs) - 2, 0)
            outputs = self._skip_outputs(states, num_late_aux)
        else:
            outputs = self._run_replay(states)
        if self._break_outputs is None:
            # Sized by the first call: the largest model graph is captured first.
            self._break_outputs = [torch.empty_like(out) for out in outputs]
        break_outputs = []
        for index, (buf, out) in enumerate(zip(self._break_outputs, outputs)):
            if out.shape[0] > buf.shape[0]:
                raise RuntimeError(
                    f"Decoder replay output {out.shape[0]} rows exceeds the captured "
                    f"{buf.shape[0]}-row buffer at index {index}: graphs must be "
                    "captured in descending order of size"
                )
            break_outputs.append(buf[: out.shape[0]].copy_(out))
        return tuple(break_outputs)

    def _run_replay(self, states: tuple[torch.Tensor | None, ...]) -> tuple[torch.Tensor, ...]:
        rows = self.rows
        if rows is None:
            # Capturing a graph that breaks out here, or a replica whose batch
            # stays whole: run the layers on the batch as captured.
            if self.context_factory is None:
                return self.run_layers(*states)
            with self.context_factory():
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
            for buffer in self.row_buffers:
                buffer[: rows.numel()].copy_(buffer.index_select(0, rows))
                if self.num_padded_rows is not None:
                    buffer[rows.numel() : self.num_padded_rows].zero_()
            replay_states: list[torch.Tensor | None] = []
            if self.run_graph is not None and len(states) == 4 and states[3] is not None:
                # The graph reads its inputs from the bucket's static buffers,
                # so gather them straight there instead of allocating them.
                # A None input_ids is not the same as the zero-filled buffer the
                # graph was captured with, so that step keeps the eager path.
                # The bucket is the width the replay metadata was built at, not
                # the kept-row count: an untrimmed break fills only the real
                # rows, so recomputing the bucket from them would pick a
                # narrower graph than the forward context replays.
                row_outputs = self.run_graph(rows, *states, bucket=self.num_padded_rows)
            else:
                for index, state in enumerate(states):
                    if state is None:
                        replay_states.append(None)
                        continue
                    sharded = self.sequence_parallel and index != 2
                    if sharded:
                        state = tensor_model_parallel_all_gather(state, dim=0)
                    state = state.index_select(0, rows)
                    if sharded:
                        state = state.chunk(get_tp_group().world_size)[get_tp_group().rank_in_group]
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
            outputs = []
            for index, row_output in enumerate(row_outputs):
                # Hidden states and pre-mix are SP-local; auxiliary states
                # have already been gathered by the model's layer loop.
                sharded = self.sequence_parallel and index < 2
                if sharded:
                    row_output = tensor_model_parallel_all_gather(row_output, dim=0)
                output = row_output.new_zeros((positions.shape[0], *row_output.shape[1:]))
                output.index_copy_(0, rows[: self.num_actual_rows], row_output[: self.num_actual_rows])
                if sharded:
                    tp = get_tp_group()
                    output = output.chunk(tp.world_size)[tp.rank_in_group]
                outputs.append(output)
            return tuple(outputs)


def supports_replay_graph_mode(compilation_config) -> bool:
    """Whether the replay layers can run under this graph mode.

    A PIECEWISE graph keeps the layers on the token count it was captured at, so
    trimming inside one needs a graph break, and only breakable capture has one.
    """
    mode = compilation_config.cudagraph_mode
    if mode in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
        return True
    return mode.has_piecewise_cudagraphs() and is_breakable_cudagraph_enabled(compilation_config)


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
        and not model.use_sequence_parallel
        and cut not in getattr(model.config, "engram_layer_ids", ())
    )
    replay_start = max(start, cut if trim_cut_layer else cut + 1)
    if replay_start >= model.end_layer:
        return None
    dcp = parallel.decode_context_parallel_size
    if model.use_sequence_parallel:
        reason = "decoder replay does not support sequence parallelism"
    elif parallel.use_ubatching:
        reason = "decoder replay does not support microbatching"
    # With TP1 and PCP=DCP, the PCP row owners also supply the sharded KV
    # and index pages, including ranks with no retained queries.
    elif dcp > 1 and (
        parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != dcp
    ):
        reason = "DCP replay requires TP=1, PP=1 and PCP=DCP"
    elif dcp > 1 and not is_pooled_pcp_producer(config):
        reason = "DCP replay requires a pure P-to-D producer with layerwise KV pooling"
    elif dcp > 1 and not config.model_config.enforce_eager:
        reason = "DCP replay requires enforce_eager"
    elif not supports_replay_graph_mode(config.compilation_config):
        reason = (
            "replay prefill needs eager execution or PIECEWISE graphs that break out "
            "to the replay batch; use NONE, FULL_DECODE_ONLY, or PIECEWISE with "
            "breakable cudagraph capture enabled"
        )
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
            has_early_aux=lambda: any(
                start <= layer_idx < replay_start for layer_idx in getattr(model, "aux_hidden_state_layers", ())
            ),
        )
        replay.sequence_parallel = model.use_sequence_parallel
        ratios = getattr(model.config, "compress_ratios", None)
        if ratios is not None and parallel.prefill_context_parallel_size == 1:
            # The cut layer has its own replay floor. Its original full
            # batch cache writes use the target metadata before compaction.
            first_regular_layer = replay_start + int(first_swa_prefix is not None)
            replay.smla_plan_ratios = tuple(dict.fromkeys(ratios[first_regular_layer : model.end_layer]))
            if first_swa_prefix is not None:
                replay.first_swa_plan_ratios = (ratios[replay_start],)
        if parallel.pipeline_parallel_size > 1:
            replay.output_row_buffers = [
                model.topk_indices_buffer,
                model.topk_lengths_buffer,
                model.candidate_indices_buffer,
                model.candidate_lengths_buffer,
            ]
        from vllm_ascend.ascend_config import is_deepgemm_mega_moe_requested

        # Vision models on MegaMoE hand the tail an extra per-token
        # image_token_mask, so the replay layers get five inputs. The
        # four-input replay graphs would never run for those steps; remember
        # that so the state does not budget graph buckets or count graph hits.
        replay.image_token_mask_replay = bool(getattr(model.config, "vision_n_layers", 0)) and (
            is_deepgemm_mega_moe_requested(config)
        )
        # TODO: add the image_token_mask as a fifth static replay graph input so
        # vision + MegaMoE configurations can use PIECEWISE trimming and graphs.
        return replay
    logger.warning_once("Ascend decoder bounded replay is disabled: %s.", reason)
    return None
