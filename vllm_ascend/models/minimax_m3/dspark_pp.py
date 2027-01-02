# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""MiniMax Flash prefill transport and token-parallel DSpark projection."""

from contextlib import contextmanager

import torch
from vllm.distributed import get_pp_group, get_tp_group
from vllm.distributed.pp_transport import AsyncIntermediateTensors
from vllm.distributed.utils import get_pp_indices

# Changing the FC GEMM row count can change its BF16 rounding. Only this full
# prefill geometry has been checked against the replicated projection.
PREFILL_ROWS = 16384
_TP_SIZE = 4
_WIDTH = 6144
_AUX_BOUNDARIES = (4, 18, 32, 46, 60)
_MAIN = ("hidden_states", "residual")
_AUX = ("pp_transport_aux_hidden_states_0", "pp_transport_aux_hidden_states_1")


def use_token_parallel_fc(config) -> bool:
    spec = config.speculative_config
    if spec is None or spec.method != "dspark" or not spec.enforce_eager:
        return False
    draft = spec.draft_model_config
    if draft is None or "DSparkMiniMaxDraftModel" not in (draft.architectures or ()):
        return False
    from vllm_ascend.device.device_config import is_950

    # single_pp_stage() masks both the PP group and the draft's PP size.
    # SpeculativeConfig retains the target topology during draft construction.
    pc = spec.target_parallel_config
    target = config.model_config
    transfer = config.kv_transfer_config
    return (
        pc is not None
        and pc.pipeline_parallel_size == 2
        and target.enforce_eager
        and target.dtype == torch.bfloat16
        and target.hf_text_config.hidden_size == _WIDTH
        and target.hf_text_config.num_hidden_layers == 60
        and draft.hf_config.num_hidden_layers == 5
        and tuple(i + 1 for i in draft.hf_config.dspark_target_layer_ids) == _AUX_BOUNDARIES
        and config.scheduler_config.max_num_batched_tokens == PREFILL_ROWS
        and transfer is not None
        and transfer.is_kv_producer
        and not transfer.is_kv_consumer
        and not config.aux_output_config.enabled
        and pc.use_sequence_parallel_moe
        and pc.tensor_parallel_size == spec.draft_parallel_config.tensor_parallel_size == _TP_SIZE
        and pc.data_parallel_size == pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
        and not pc.use_ubatching
        and is_950()
        and get_pp_indices(60, 0, 2) == (0, 31)
    )


def project_local_rows(combine, parts: list[torch.Tensor], tp) -> torch.Tensor:
    """Use the two received shards and the matching rows of three local taps."""
    rows = PREFILL_ROWS // _TP_SIZE
    if (
        tp.world_size != _TP_SIZE
        or len(parts) != len(_AUX_BOUNDARIES)
        or any(
            p.shape != (rows if i < len(_AUX) else PREFILL_ROWS, _WIDTH) or p.dtype != torch.bfloat16
            for i, p in enumerate(parts)
        )
    ):
        raise ValueError("Inconsistent token-parallel DSpark inputs")
    start = tp.rank_in_group * rows
    local = [*parts[:2], *(part.narrow(0, start, rows) for part in parts[2:])]
    projected = combine(torch.cat(local, dim=-1))
    return tp.all_gather(projected.contiguous(), dim=0)


class DSparkPPTransport:
    """Scope sharded PP to real worker steps. Dummy and profiling calls bypass it."""

    def __init__(self, decoder):
        self.decoder = decoder

    @contextmanager
    def __call__(self, runner, num_tokens: int, received):
        pp = runner.pp_handler
        if received is None:
            self.decoder.shard_pp_prefill = (
                num_tokens == PREFILL_ROWS
                and (self.decoder.start_layer, self.decoder.end_layer) == (0, 31)
                and self.decoder.aux_hidden_state_layers == _AUX_BOUNDARIES
                and pp.local_aux_keys == _AUX
                and not pp.relay_positions
                and not pp.sequence_parallel
            )
            try:
                yield None
            finally:
                self.decoder.shard_pp_prefill = False
            return

        wire, handles, callbacks = received
        # An unsharded full batch (e.g. a mixed prefill/decode step) and a
        # short tail both use the ordinary upstream receive path.
        if num_tokens != PREFILL_ROWS or (wire and all(t.shape[:1] == (PREFILL_ROWS,) for t in wire.values())):
            yield AsyncIntermediateTensors(wire, handles, callbacks)
            return

        rows = PREFILL_ROWS // _TP_SIZE
        waited = 0

        def wait_until(end: int) -> None:
            nonlocal waited
            first_error = None
            while waited < end:
                handle = handles[waited]
                waited += 1
                try:
                    handle.wait()
                except Exception as exc:
                    # A failed receive must not leave other buffers in flight.
                    if first_error is None:
                        first_error = exc
                    end = len(handles)
            if first_error is not None:
                raise first_error

        try:
            tp = get_tp_group()
            dest = runner.intermediate_tensors.tensors
            if (
                callbacks
                or tuple(wire) != _MAIN + _AUX
                or len(handles) != len(wire)
                or pp.upstream_aux_keys != _AUX
                or pp.sequence_parallel
                or set(dest) != set(wire)
                or tp.world_size != _TP_SIZE
                or any(t.shape != (rows, _WIDTH) or t.dtype != torch.bfloat16 for t in wire.values())
                or any(t.shape != (PREFILL_ROWS, _WIDTH) or t.dtype != torch.bfloat16 for t in dest.values())
            ):
                raise RuntimeError("Inconsistent MiniMax sharded PP receive buffers")

            def prepare_main() -> None:
                wait_until(len(_MAIN))
                for key in _MAIN:
                    dest[key].copy_(tp.all_gather(wire[key], dim=0))

            # PPHandler skips copies from aliases of its own persistent buffers.
            # Only H/R are read during forward. The runner assembles the list of
            # auxiliary views afterwards without reading their contents.
            yield AsyncIntermediateTensors(dest, comm_postprocess=[prepare_main])
        finally:
            wait_until(len(handles))

        state = runner.execute_model_state
        batch = state.input_batch
        parts = state.aux_hidden_states
        if (
            batch.num_tokens != PREFILL_ROWS
            or batch.num_tokens_after_padding != PREFILL_ROWS
            or parts is None
            or len(parts) != len(_AUX_BOUNDARIES)
        ):
            raise RuntimeError("Invalid DSpark batch after sharded PP transfer")
        # Retain the received tensors directly until proposal. No copy or
        # gather of the two auxiliary shards is needed on the worker stream.
        parts[:2] = [wire[key] for key in _AUX]


def make_dspark_pp_transport(decoder, config):
    if (
        use_token_parallel_fc(config)
        and config.parallel_config.use_sequence_parallel_moe
        and get_pp_group().world_size == 2
        and not get_pp_group().use_cpu_custom_send_recv
    ):
        return DSparkPPTransport(decoder)
    return None
