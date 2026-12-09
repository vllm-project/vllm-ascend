# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention import gdn
from vllm_ascend.ops import recurrent_pcp


class Projection(torch.nn.Module):
    def __init__(self, repeats=1):
        super().__init__()
        self.repeats = repeats

    def forward(self, hidden_states):
        return hidden_states.repeat(1, self.repeats), None


class OutputProjection(Projection):
    def __init__(self):
        super().__init__()
        self.pcp_group = SimpleNamespace(world_size=2, rank_in_group=1)

    def forward(self, hidden_states):
        # The baseline projection reduces the head shards before row selection.
        return hidden_states * 3, None


class Norm(torch.nn.Module):
    def forward(self, hidden_states, z):
        return hidden_states


class ForwardWrapper(torch.nn.Module):
    forward = gdn.AscendGatedDeltaNetAttention.forward

    def __init__(self, packed, block_layout):
        super().__init__()
        self.prefix = "gdn"
        self.pcp_block_layout = block_layout
        self.num_v_heads = self.tp_size = 1
        self.head_v_dim = self.key_dim = self.value_dim = 2
        self.out_proj = OutputProjection()
        self.in_proj_ba = Projection()
        self.norm = Norm()
        if packed:
            self.in_proj_qkvz = Projection(repeats=4)
            self.gqa_interleaved_layout = False
        else:
            self.in_proj_qkv = Projection()
            self.in_proj_z = Projection()

    def _split_ba_for_tp(self, value):
        return value[:, :1], value[:, 1:]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("block_layout", [False, True])
def test_gdn_forward_selects_block_gather_and_scatter(monkeypatch, packed, block_layout):
    metadata = SimpleNamespace(
        pcp_restore_mask=torch.tensor([True, True, True, False]),
        pcp_local_idx=torch.tensor([1, 3]),
        pcp_local_mask=torch.tensor([True, False]),
    )
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"gdn": metadata}))
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=1))
    monkeypatch.setattr(gdn, "supports_gdn_prepare", lambda *args: False)
    gathered = torch.arange(8).reshape(4, 2).float() + 1
    restore_flags = []
    scatter_flags = []

    def gather(hidden_states, size, prefix):
        assert (size, prefix) == (2, "gdn")
        restore_flags.append(True)
        return gathered

    def scatter(output, size, prefix):
        scatter_flags.append(False)
        return recurrent_pcp.pcp_scatter_tokens(output, size, prefix)

    def core(qkv, b, a, output, prefix, flag):
        output[:3].copy_(qkv[:3, :2, None].transpose(1, 2))

    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", gather)
    monkeypatch.setattr(torch.ops.vllm, "pcp_scatter_tokens", scatter)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core", core)
    layer = ForwardWrapper(packed, block_layout)
    output = torch.empty(2, 2)
    block_input = gathered[:3] if block_layout else torch.empty(2, 2)
    output = torch.empty_like(block_input)
    result = layer(block_input, output)
    assert restore_flags == ([] if block_layout else [True])
    assert scatter_flags == ([] if block_layout else [False])
    if block_layout:
        expected = gathered[:3] * 3
    else:
        indices = metadata.pcp_local_idx
        expected = gathered[indices].masked_fill(~(indices < 3)[:, None], 0) * 3
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
