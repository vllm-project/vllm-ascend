# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Per-model ownership of staged inputs, graph lifetimes and sampling state."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.forward_context import get_forward_context

from ..engram.model_state import EngramModelState
from . import ops
from .engram import TP8DeviceEngramRuntime
from .prepare import prepare_single_request
from .replay import try_replay_prepared_attention
from .runtime import CapturedDecodeOutputs, LowLatencyDecodeRuntime
from .shape import active_shape


class DeepseekV41SpecializedDecodeModelState(EngramModelState):
    _prepared_layout = None
    decode_specialization: LowLatencyDecodeRuntime | None = None

    def __init__(self, vllm_config, model, encoder_cache, device) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        self.shape = active_shape()
        self._captures: dict[Any, CapturedDecodeOutputs] = {}
        self._decoder = getattr(model, "language_model", model).model._specialized_decoder
        self._tp8_engram = TP8DeviceEngramRuntime.maybe_create(model, self.shape, self.max_num_reqs, self.device)

    def bind_decode(self, runner: Any) -> None:
        self.decode_specialization = LowLatencyDecodeRuntime(runner, self.shape)

    def supports_capture(self, desc: Any) -> bool:
        return desc.num_tokens == self.shape.target_rows

    @contextmanager
    def capture_scope(self, desc: Any):
        """Only defer the target tail for the descriptor being captured."""
        ctx = get_forward_context()
        decoder = self._decoder
        previous = ctx.skip_compiled
        self._captures.pop(desc, None)
        ctx.skip_compiled = True
        decoder.defer_tail = True
        decoder.pending_tail = None
        try:
            if self.device_metadata is not None:
                if decoder.resident is not None and not torch.compiler.is_compiling():
                    decoder.submit_metadata = self.device_metadata.begin_forward
                else:
                    self.device_metadata.begin_forward()
            yield self._capture_outputs
        finally:
            decoder.submit_metadata = None
            decoder.pending_tail = None
            decoder.defer_tail = False
            ctx.skip_compiled = previous

    def _capture_outputs(self, desc, result, hidden, aux):
        validated = ops.validate_decode_graph_outputs(result, hidden, aux)
        tail = self._decoder.pending_tail
        if validated is None:
            if tail is not None:
                raise RuntimeError("Deferred target lost its capture outputs")
            return result
        outputs, buffers = validated
        self._captures[desc] = CapturedDecodeOutputs(outputs, tail)
        return buffers[0][: desc.num_tokens], [x[: desc.num_tokens] for x in buffers[1:]]

    def replay_outputs(self, desc, result):
        record = self._captures.get(desc)
        if self.decode_specialization is not None:
            self.decode_specialization.replay = record
        if record is None:
            return result
        hidden, *aux = record.tensors
        return hidden, aux

    def release_graphs(self) -> None:
        self._captures.clear()
        self._prepared_layout = None
        if self.decode_specialization is not None:
            self.decode_specialization.invalidate()
        if self.device_metadata is not None:
            self.device_metadata.clear_replay()

    def initialize_kv_cache(self, kv_cache_config, block_tables) -> None:
        self.release_graphs()
        super().initialize_kv_cache(kv_cache_config, block_tables)

    def draft_ready(self, batch: Any) -> bool:
        return self.decode_specialization is not None and self.decode_specialization.draft_batch is batch

    def prepare_draft_inputs(self, shared: dict[str, Any], groups: list[dict[str, Any]]) -> bool:
        """ModelState hook invoked by upstream vllm DFlashSpeculator for single-request K=7 drafting."""
        num_reqs = shared.get("num_reqs_override")
        if num_reqs is None:
            num_reqs = shared["input_batch"].num_reqs
        if (
            self.shape.num_spec != 7
            or shared["num_speculative_steps"] != self.shape.num_spec
            or shared["max_num_reqs"] != self.shape.max_reqs
            or shared["cp_rank"] != 0
            or shared["cp_size"] != 1
            or num_reqs != self.shape.max_reqs
            or not groups
            or any(group["block_size"] <= 0 for group in groups)
        ):
            return False
        for group in groups:
            prepare_single_request(**shared, **group)
        return True

    def finish_execution(self, *, failed: bool) -> None:
        if failed and self.decode_specialization is not None:
            self.decode_specialization.clear_batch()
        super().finish_execution(failed=failed)

    def prepare_attn(
        self,
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        self._cg_mode = cudagraph_mode
        previous = self._prepared_layout
        self._prepared_layout = None
        layout = None
        if self.decode_specialization is not None and self.decode_specialization.attention_for(input_batch) is not None:
            layout, replayed = try_replay_prepared_attention(
                self,
                previous,
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                for_capture,
                ubatch_idx,
                model_specific_attn_metadata,
            )
            if replayed is not None:
                self._prepared_layout = layout
                return replayed

        result = super().prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        if for_capture and self._tp8_engram is not None:
            self._cg_mode = CUDAGraphMode.FULL
        self._prepared_layout = layout
        return result

    def prepare_engram_inputs(self, input_batch, req_states):
        self._engram_inputs = None
        if self.decode_specialization is not None and self.decode_specialization.attention_for(input_batch) is not None:
            return self.decode_specialization.engram_inputs.copy()
        window = self.lookback_token_ids
        if (
            window is not None
            and self._tp8_engram is not None
            and self._cg_mode == CUDAGraphMode.FULL
            and self.pcp_context is None
        ):
            prepared = self._tp8_engram.prepare(
                window,
                input_batch.num_tokens_after_padding,
                input_batch,
                req_states,
                dummy=input_batch.is_dummy or self.kvpp_is_dummy_run,
            )
            if prepared is not None:
                return prepared
        return super().prepare_engram_inputs(input_batch, req_states)

    def prepare_engram_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        self._engram_inputs = None
        window = self.lookback_token_ids
        if window is not None and self._tp8_engram is not None:
            prepared = self._tp8_engram.prepare(window, num_tokens, dummy=True)
            if prepared is not None:
                return prepared
        return super().prepare_engram_dummy_inputs(num_reqs, num_tokens)

    def _prepare_engram_before_forward(self, model, args, kwargs) -> None:
        if self.has_pending_engram:
            kwargs.update(self.prepare_engram())
        elif self._tp8_engram is not None:
            self._tp8_engram.before_forward(model, self._cg_mode, args, kwargs)
