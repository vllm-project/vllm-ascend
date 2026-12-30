# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING, Any

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.logger import logger
from vllm.utils.math_utils import cdiv

from vllm_ascend.ascend_config import get_ascend_config, validate_additional_config_bool
from vllm_ascend.attention.context_parallel.generic_dcp import is_pooled_pcp_producer

if TYPE_CHECKING:
    from .model import DeepseekV41Model


def compute_lossless_decoder_replay_window(
    num_decoder_layers: int,
    sliding_window: int,
    block_size: int,
    *,
    enable_prefix_caching: bool = True,
    has_dspark_draft: bool = False,
    drop_eagle_block: bool = False,
) -> tuple[int, int, int]:
    """Compute the minimal block-aligned lossless replay window and warmups.

    Returns ``(window, target_warmup_tokens, draft_warmup_tokens)``.

    Across ``D`` stacked sliding-window decoder layers of window ``S``, a
    layer-``j`` (``0 <= j < D``) SWA KV write at position ``t`` depends on
    decoder inputs over ``[t - j * (S - 1), t]``, while the final decoder
    hidden state depends on ``[t - D * (S - 1), t]``. Therefore:

    * Target decoder SWA KV is bit-exact for ``t >= win_start + (D - 1) * (S - 1)``.
    * Final decoder logits and DSpark context SWA KV (projected pointwise from
      the final target hidden states) are bit-exact for ``t >= win_start + D * (S - 1)``.
    * First-token decode correctness requires ``window >= D * (S - 1) + 1``
      (and ``>= (D + 1) * (S - 1)`` with DSpark so its ``S - 1`` history slots
      preceding position ``P`` are exact).
    * With prefix caching enabled, retaining at least ``contiguous_blocks =
      cdiv(S - 1, B) + int(drop_eagle_block)`` full exact tail blocks across all
      prompt remainders ``P % B in [0, B - 1]`` requires
      ``window >= (cdiv(max_warmup + B - 1, B) + contiguous_blocks) * B``.
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")
    if sliding_window <= 0:
        raise ValueError(f"sliding_window must be positive, got {sliding_window}")
    step_span = max(0, sliding_window - 1)
    target_warmup = max(0, num_decoder_layers - 1) * step_span
    output_warmup = max(0, num_decoder_layers) * step_span
    draft_warmup = output_warmup if has_dspark_draft else target_warmup
    decode_span = max(sliding_window, output_warmup + 1, draft_warmup + step_span)
    min_blocks = cdiv(decode_span, block_size)
    if enable_prefix_caching:
        contiguous_blocks = cdiv(step_span, block_size) + int(drop_eagle_block)
        cache_blocks = cdiv(draft_warmup + block_size - 1, block_size) + contiguous_blocks
        min_blocks = max(min_blocks, cache_blocks)
    return min_blocks * block_size, target_warmup, draft_warmup


def _lossless_decoder_replay_enabled(config: VllmConfig) -> bool:
    additional = getattr(config, "additional_config", None)
    if isinstance(additional, dict) and "enable_lossless_decoder_replay" in additional:
        return validate_additional_config_bool(
            additional["enable_lossless_decoder_replay"],
            "additional_config.enable_lossless_decoder_replay",
        )
    try:
        return bool(get_ascend_config().enable_lossless_decoder_replay)
    except RuntimeError:
        return False


def _decoder_replay_disabled_reason(
    config: VllmConfig,
    hf_config: Any,
    cut: int,
    *,
    use_sequence_parallel: bool,
    lossless: bool,
) -> str | None:
    parallel = config.parallel_config
    speculative = config.speculative_config
    draft_config = speculative.draft_model_config if speculative is not None else None
    draft_hf_config = getattr(draft_config, "hf_config", None)
    draft_window = getattr(draft_hf_config, "sliding_window", None)
    draft_layer_types = getattr(draft_hf_config, "layer_types", None) or ()
    dcp = parallel.decode_context_parallel_size
    if use_sequence_parallel:
        return "decoder replay does not support sequence parallelism"
    if parallel.use_ubatching:
        return "decoder replay does not support microbatching"
    if lossless and getattr(parallel, "prefill_context_parallel_size", 1) > 1:
        return "lossless decoder replay currently requires prefill_context_parallel_size == 1"
    if lossless and dcp > 1:
        return "lossless decoder replay currently requires decode_context_parallel_size == 1"
    # With TP1 and PCP=DCP, the PCP row owners also supply the sharded KV
    # and index pages, including ranks with no retained queries.
    if dcp > 1 and (
        parallel.tensor_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != dcp
    ):
        return "DCP replay requires TP=1, PP=1 and PCP=DCP"
    if dcp > 1 and not is_pooled_pcp_producer(config):
        return "DCP replay requires a pure P-to-D producer with layerwise KV pooling"
    if dcp > 1 and not config.model_config.enforce_eager:
        return "DCP replay requires enforce_eager"
    if config.compilation_config.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL_DECODE_ONLY):
        return "replay prefill requires eager execution; use NONE or FULL_DECODE_ONLY"
    if any(layer > cut for layer in getattr(hf_config, "engram_layer_ids", ())):
        return "an Engram layer follows the last KV source"
    if speculative is not None and not speculative.use_dspark():
        return "the replay adapter currently supports DSpark drafting only"
    if draft_config is not None and (
        draft_window is None
        or draft_window > hf_config.sliding_window
        or any(layer_type != "sliding_attention" for layer_type in draft_layer_types)
    ):
        return (
            f"the drafter (sliding window {draft_window}) reads hidden states "
            f"outside the target's {hf_config.sliding_window}-token window"
        )
    if config.lora_config is not None:
        return "LoRA token mappings need to follow the replay batch"
    return None


def resolve_lossless_decoder_replay(
    config: VllmConfig,
    hf_config: Any,
    *,
    use_sequence_parallel: bool | None = None,
    num_layers: int | None = None,
) -> tuple[int, int, int]:
    """Return ``(window, target_warmup, draft_warmup)`` if active, else zeros."""
    cache_config = getattr(config, "cache_config", None)
    if cache_config is None or getattr(cache_config, "swa_bounded_replay", False):
        return 0, 0, 0
    if not _lossless_decoder_replay_enabled(config):
        return 0, 0, 0
    kv_sources = getattr(hf_config, "kv_source_layer_ids", None) or ()
    sliding_window = int(getattr(hf_config, "sliding_window", 0) or 0)
    total_layers = int(num_layers or getattr(hf_config, "num_hidden_layers", 0) or 0)
    if not kv_sources or sliding_window <= 0:
        return 0, 0, 0
    cut = max(kv_sources)
    if total_layers <= cut:
        return 0, 0, 0
    sp = (
        bool(getattr(config.parallel_config, "use_sequence_parallel_moe", False))
        if use_sequence_parallel is None
        else use_sequence_parallel
    )
    if _decoder_replay_disabled_reason(config, hf_config, cut, use_sequence_parallel=sp, lossless=True) is not None:
        return 0, 0, 0
    block_size = int(getattr(cache_config, "block_size", sliding_window) or sliding_window)
    enable_prefix_caching = bool(getattr(cache_config, "enable_prefix_caching", True))
    speculative = getattr(config, "speculative_config", None)
    has_dspark_draft = speculative is not None
    kv_transfer = getattr(config, "kv_transfer_config", None)
    is_kv_consumer = bool(getattr(kv_transfer, "is_kv_consumer", False))
    return compute_lossless_decoder_replay_window(
        total_layers - cut,
        sliding_window,
        block_size,
        enable_prefix_caching=enable_prefix_caching,
        has_dspark_draft=has_dspark_draft,
        drop_eagle_block=has_dspark_draft and is_kv_consumer,
    )


class AscendDecoderReplayLayers:
    """Gather and scatter the MRV2 decoder sub-batch, including sharded states."""

    def __init__(
        self,
        window: int,
        run_layers: Callable[..., tuple[torch.Tensor, ...]],
        row_buffers: list[torch.Tensor],
        write_batch_kv: Callable[..., None] | None = None,
        first_swa_prefix: str | None = None,
        *,
        swa_window: int | None = None,
        lossless: bool = False,
    ) -> None:
        self.window = window
        self.swa_window = swa_window if swa_window is not None else window
        self.lossless = lossless
        self.run_layers = run_layers
        self.row_buffers = row_buffers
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
            for buffer in self.row_buffers:
                buffer[: rows.numel()].copy_(buffer.index_select(0, rows))
                if self.num_padded_rows is not None:
                    buffer[rows.numel() : self.num_padded_rows].zero_()
            replay_states: list[torch.Tensor | None] = []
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


def make_decoder_replay(model: "DeepseekV41Model", config: VllmConfig) -> AscendDecoderReplayLayers | None:
    bounded_replay = bool(getattr(config.cache_config, "swa_bounded_replay", False))
    lossless_requested = not bounded_replay and _lossless_decoder_replay_enabled(config)
    if not bounded_replay and not lossless_requested:
        return None
    parallel = config.parallel_config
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
    reason = _decoder_replay_disabled_reason(
        config,
        model.config,
        cut,
        use_sequence_parallel=model.use_sequence_parallel,
        lossless=lossless_requested,
    )
    if reason is not None:
        logger.warning_once("Ascend decoder bounded replay is disabled: %s.", reason)
        return None

    if lossless_requested:
        replay_window, warmup_tokens, _ = resolve_lossless_decoder_replay(
            config,
            model.config,
            use_sequence_parallel=model.use_sequence_parallel,
            num_layers=int(getattr(model.config, "num_hidden_layers", 0) or model.end_layer),
        )
        if replay_window <= 0:
            return None
    else:
        replay_window = model.config.sliding_window
        warmup_tokens = 0

    model.decoder_replay_start = replay_start
    row_buffers = []
    cut_writes_index_outputs = trim_cut_layer and cut in getattr(model.config, "index_source_layer_ids", ())
    cut_writes_candidate_outputs = trim_cut_layer and cut == getattr(model.config, "candidate_source_layer_id", None)
    if not cut_writes_index_outputs:
        row_buffers.append(model.topk_indices_buffer)
    if not cut_writes_candidate_outputs:
        row_buffers.extend((model.candidate_indices_buffer, model.candidate_lengths_buffer))
    if not cut_writes_index_outputs:
        row_buffers.append(model.topk_lengths_buffer)
    write_batch_kv = model.layers[cut].write_kv if trim_cut_layer else None
    first_swa_prefix = model.layers[cut].self_attn.v41_impl.swa_prefix if trim_cut_layer else None
    if lossless_requested:
        logger.info_once(
            "Ascend MRV2 lossless decoder replay: layers %d-%d keep each prefill's last %d tokens "
            "(warmup=%d, swa_window=%d).",
            replay_start,
            model.end_layer - 1,
            replay_window,
            warmup_tokens,
            model.config.sliding_window,
        )
    else:
        logger.info_once(
            "Ascend MRV2 decoder bounded replay: layers %d-%d keep each prefill's last %d tokens.",
            replay_start,
            model.end_layer - 1,
            replay_window,
        )
    replay = AscendDecoderReplayLayers(
        replay_window,
        model._run_replay_layers,
        row_buffers,
        write_batch_kv=write_batch_kv,
        first_swa_prefix=first_swa_prefix,
        swa_window=model.config.sliding_window,
        lossless=lossless_requested,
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
    return replay
