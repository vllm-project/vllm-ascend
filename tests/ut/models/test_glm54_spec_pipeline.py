# SPDX-License-Identifier: Apache-2.0
"""Exercise the real PP route with tiny CPU layers and a serial oracle."""

from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm_ascend.models.glm54.layout import Glm54Layout
from vllm_ascend.models.glm54.model import Glm54Model
from vllm_ascend.models.glm54.pingpong import PingPong
from vllm_ascend.models.glm54.spec_pipeline import make_buffers
from vllm_ascend.models.glm54_spec_decode import active_capture


def _step(stage, method, ids, rows):
    start, end = [(0, 26), (26, 40), (40, 54), (82, 106)][stage]
    group = SimpleNamespace(ranks=list(range(4)), device_group=dist.group.WORLD)

    def layer(positions, hidden, residual, extra):
        # The first indexer on stage 2 is shared across the PP cut.
        if stage == 2:
            assert decoder.boundary_indices.eq(1).all()
        if residual is not None:
            hidden = hidden + residual
        return hidden, torch.ones_like(hidden)

    layer.use_sequence_parallel_moe = False
    decoder = SimpleNamespace(
        stage=stage,
        vllm_config=SimpleNamespace(speculative_config=SimpleNamespace(method=method)),
        start_layer=start,
        end_layer=end,
        hidden_size=4,
        loop_layout=Glm54Layout(26, 28, 2, 78),
        layers=[layer] * 106,
        aux_hidden_state_layers=ids,
        damp_gates=[torch.add, torch.add],
        norm=lambda h, r: (2 * (h + r), r),
        _finish_region=Glm54Model._finish_region,
        boundary_indices=torch.full((rows, 2), stage, dtype=torch.int32),
    )
    decoder._run_layers = Glm54Model._run_layers.__get__(decoder)
    if stage in (1, 2):
        decoder.route = PingPong(group, topk=2)
    x = torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 4)
    incoming = make_buffers(decoder)(rows, x.dtype, x.device)
    if stage in (1, 3):
        for tensor in incoming.tensors.values():
            dist.recv(tensor, src=stage - 1)
    positions = torch.arange(rows).repeat(3, 1)
    if stage == 2:
        positions.fill_(-1)
    result = Glm54Model.forward(decoder, None, positions, incoming if stage else None, inputs_embeds=x)
    assert active_capture.get() is None
    if stage in (0, 2):
        for tensor in result.tensors.values():
            dist.send(tensor.contiguous(), dst=stage + 1)
    if stage == 2:
        assert decoder.boundary_indices.eq(1).all()
        assert positions[0].equal(torch.arange(rows))
    if stage == 3:
        output, states = result
        # Serial reference. Apply each gate before recording the next input.
        expected = [x]
        for i in range(1, 107):
            state = expected[-1] + 1
            if i in (54, 82):
                state = state + expected[i - 28]
            expected.append(state)
        torch.testing.assert_close(output, 2 * expected[-1])
        torch.testing.assert_close(states, [expected[i] for i in ids])


def _worker(rank, url):
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=4, timeout=timedelta(seconds=60))
    try:
        _step(rank, "dflash", (0, 26, 39, 40, 54, 68, 82, 106), 8)
        _step(rank, "dspark", (0, 40, 54, 68, 81, 82, 106), 1)
        _step(rank, "dflash", (82, 88, 94, 100, 106), 3)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="requires Gloo")
def test_spec_pipeline(tmp_path):
    mp.spawn(_worker, args=((tmp_path / "pp").as_uri(),), nprocs=4, join=True)
