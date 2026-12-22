# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from torch import nn
from vllm.distributed import parallel_state
from vllm.sequence import IntermediateTensors
from vllm.v1.worker.gpu.pp_utils import PPHandler

from vllm_ascend.models.qwen4_exp import model as qwen4_model


class _Mixer(nn.Module):
    def combine(self, hidden, block, injection):
        return hidden + block * injection

    def mix(self, hidden):
        return hidden, hidden[:, :1], None

    def combine_and_mix(self, hidden, block, injection):
        return self.mix(self.combine(hidden, block, injection))


class _DecoderLayer(nn.Module):
    def __init__(self, layer_index):
        super().__init__()
        self.layer_index = layer_index
        self.mlp_hyper_connection = _Mixer()

    def forward(self, hidden_states, prev_block_output, prev_injection, return_aux_hidden_state=False, **kwargs):
        if prev_block_output is not None:
            hidden_states = self.mlp_hyper_connection.combine(hidden_states, prev_block_output, prev_injection)
        block = hidden_states.new_tensor([self.layer_index + 1, self.layer_index + 3])
        result = (hidden_states, block, torch.ones_like(block))
        if return_aux_hidden_state:
            return (*result, hidden_states[:, :1] + 10 * (self.layer_index + 1))
        return result


def _make_stage(start, end, source):
    # Bypass NPU layer construction while running the real Ascend model forward.
    stage = qwen4_model.AscendQwen4ExpModel.__new__(qwen4_model.AscendQwen4ExpModel)
    nn.Module.__init__(stage)
    stage.config = SimpleNamespace(hidden_size=1, hc_count=2, num_hidden_layers=4)
    stage.start_layer, stage.end_layer = start, end
    stage.layers = nn.ModuleList(_DecoderLayer(i) for i in range(4))
    stage.use_hc_sequence_parallel = False
    stage._mtp_hidden_buffer = None
    stage.hyper_connection_mixer = _Mixer()
    stage._aux_hidden_state_source = source
    stage._block_input_handles = []
    stage._native_aux_enabled = True
    stage._pp_dflash2_relay = True
    stage._set_aux_hidden_state_layers((0, 1, 2, 3, 4))
    return stage


class TestDFlash2PipelineAux(TestCase):
    def test_pp_relays_taps_in_global_order_with_native_capture_available(self):
        inputs = torch.tensor([[1.0], [5.0]])
        positions = torch.arange(len(inputs))
        cases = (
            ("hc_mean", (0, 2, 5, 9, 14), (2, 3)),
            ("hc_mix", (10, 21, 33, 46, 10), (1, 2)),
        )
        for source, offsets, wire_counts in cases:
            for stage_ends in ((2, 4), (1, 2, 4)):
                with self.subTest(source=source, pp=len(stage_ends)):
                    self._check_pp_taps(source, offsets, wire_counts, stage_ends, inputs, positions)

    def _check_pp_taps(self, source, offsets, wire_counts, stage_ends, inputs, positions):
        group = SimpleNamespace(world_size=len(stage_ends))
        wire = None
        start = 0
        with (
            patch.object(qwen4_model, "get_pp_group", return_value=group),
            patch.object(qwen4_model, "model_parallel_is_initialized", return_value=True),
            patch.object(parallel_state, "get_pp_group", return_value=group),
            patch.object(parallel_state, "model_parallel_is_initialized", return_value=True),
        ):
            for rank, end in enumerate(stage_ends):
                group.is_first_rank = rank == 0
                group.is_last_rank = rank == len(stage_ends) - 1
                stage = _make_stage(start, end, source)
                handler = PPHandler.__new__(PPHandler)
                handler.configure_aux_hidden_state_relay(SimpleNamespace(model=stage))
                output = stage.forward(None, positions, intermediate_tensors=wire, inputs_embeds=inputs)
                if group.is_last_rank:
                    sampled, aux = handler.add_upstream_aux_hidden_states(wire, output)
                    break

                self.assertIsInstance(output, IntermediateTensors)
                wire = handler.relay_aux_hidden_states(wire, output)
                count = wire_counts[end - 1]
                expected_keys = tuple(f"aux_hidden_states_{i}" for i in range(count))
                self.assertEqual(set(wire.tensors), {"hidden_states", *expected_keys})
                for key, offset in zip(expected_keys, offsets[:count], strict=True):
                    torch.testing.assert_close(wire[key], inputs + offset)
                start = end

        torch.testing.assert_close(sampled, inputs + 10)
        for state, offset in zip(aux, offsets, strict=True):
            torch.testing.assert_close(state, inputs + offset)
