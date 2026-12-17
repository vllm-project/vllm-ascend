# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config import LoRAConfig
from vllm.lora.layers import LoRAMapping

from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.utils import enable_custom_op


@pytest.mark.parametrize("max_loras", [1, 4])
@torch.inference_mode()
def test_lora_graph_replays_empty_mapping_and_restores_adapter(max_loras):
    """Replay the same LoRA-enabled graph without recapturing for idle rows."""
    torch.npu.set_device(0)
    enable_custom_op()
    device = torch.device("npu:0")
    dtype = torch.bfloat16
    rows, width, rank = 4, 1024, 16
    config = LoRAConfig(max_loras=max_loras, max_lora_rank=rank, lora_dtype=dtype)
    wrapper = PunicaWrapperNPU(rows, rows, device, lora_config=config)
    slots = [7] + [None] * (max_loras - 1)
    x = torch.ones(rows, width, device=device, dtype=dtype)
    a = torch.full((max_loras, 1, rank, width), 1 / width, device=device, dtype=dtype)
    b = torch.full((max_loras, 1, width, rank), 1 / rank, device=device, dtype=dtype)
    y = torch.empty_like(x)

    def select(adapter_id):
        ids = (adapter_id,) * rows
        wrapper.update_metadata(LoRAMapping(ids, ids), slots, max_loras + 1, width)

    def project():
        y.fill_(1)
        wrapper.add_lora_linear(y, x, (a,), (b,), 1.0, (width,))

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        select(7)
        project()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            project()

        # Seed every row with slot 0. The empty mapping must suppress its
        # delta on every row, including padding, without evicting the weights.
        for adapter_id, expected in ((7, 2), (0, 1), (7, 2)):
            select(adapter_id)
            graph.replay()
            torch.testing.assert_close(y.cpu(), torch.full((rows, width), expected, dtype=dtype))
