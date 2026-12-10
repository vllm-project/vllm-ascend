# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.attention import gdn


class Projection(torch.nn.Module):
    def __init__(self, repeats=1):
        super().__init__()
        self.repeats = repeats

    def forward(self, hidden_states):
        return hidden_states.repeat(1, self.repeats), None


class OutputProjection(Projection):
    def __init__(self, combined_scatter=False):
        super().__init__()
        self.pcp_group = SimpleNamespace(world_size=2, rank_in_group=1)
        self.tp_group = SimpleNamespace(world_size=1)
        self.reduce_results = False
        self.combined_scatter = combined_scatter
        self.calls = []

    def can_reduce_scatter_rows(self, num_rows):
        return self.combined_scatter

    def forward(
        self,
        hidden_states,
        scatter_idx=None,
        scatter_mask=None,
        input_is_scatter_ordered=False,
        *,
        all_reduce_heads=False,
    ):
        # The baseline projection reduces the head shards before row selection.
        self.calls.append((scatter_idx is not None, input_is_scatter_ordered, all_reduce_heads))
        if scatter_idx is not None:
            hidden_states = hidden_states[scatter_idx].masked_fill(~scatter_mask[:, None], 0)
        if scatter_idx is not None or input_is_scatter_ordered:
            hidden_states = hidden_states.chunk(2)[1]
        return hidden_states * 3, None


class Norm(torch.nn.Module):
    def forward(self, hidden_states, z):
        return hidden_states


class ForwardWrapper(torch.nn.Module):
    forward = gdn.AscendGatedDeltaNetAttention.forward

    def __init__(self, packed, combined_scatter):
        super().__init__()
        self.prefix = "gdn"
        self.num_v_heads = self.tp_size = 1
        self.head_v_dim = self.key_dim = self.value_dim = 2
        self.out_proj = OutputProjection(combined_scatter)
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
@pytest.mark.parametrize("block_exit", [None, False, True], ids=["standalone", "interior", "exit"])
@pytest.mark.parametrize("combined_scatter", [False, True])
def test_gdn_forward_selects_block_gather_and_scatter(monkeypatch, packed, block_exit, combined_scatter):
    metadata = SimpleNamespace(
        pcp_restore_mask=torch.tensor([True, True, True, False]),
        pcp_local_idx=torch.tensor([1, 0]),
        pcp_local_mask=torch.tensor([True, False]),
        pcp_scatter_idx=torch.tensor([0, 2, 1, 0]),
        pcp_scatter_mask=torch.tensor([True, True, True, False]),
    )
    monkeypatch.setattr(gdn, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"gdn": metadata}))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    gathered = torch.arange(8).reshape(4, 2).float() + 1
    restore_flags = []
    scatter_flags = []

    def gather(hidden_states, size, prefix):
        assert (size, prefix) == (2, "gdn")
        restore_flags.append(True)
        return gathered

    def scatter(output, size, prefix):
        assert (size, prefix) == (2, "gdn")
        scatter_flags.append(False)
        return output[metadata.pcp_local_idx].masked_fill(~metadata.pcp_local_mask[:, None], 0)

    def core(qkv, b, a, output, prefix, flag):
        output[:3].copy_(qkv[:3, :2, None].transpose(1, 2))

    def core_norm(qkv, b, a, z, output, prefix, flag):
        core(qkv, b, a, output, prefix, flag)

    def packed_core_norm(qkvz, ba, output, prefix, flag):
        core(qkvz, None, None, output, prefix, flag)

    def packed_core_norm_scatter(qkvz, ba, output, scattered, indices, valid, prefix, flag):
        packed_core_norm(qkvz, ba, output, prefix, flag)
        scattered.copy_(output[indices].masked_fill(~valid[:, None, None], 0))

    monkeypatch.setattr(torch.ops.vllm, "pcp_gather_tokens", gather)
    monkeypatch.setattr(torch.ops.vllm, "pcp_scatter_tokens", scatter)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_attention_core_norm_with_output", core_norm)
    monkeypatch.setattr(torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_with_output", packed_core_norm)
    monkeypatch.setattr(
        torch.ops.vllm, "qwen_gdn_packed_attention_core_norm_scatter_with_output", packed_core_norm_scatter
    )
    layer = ForwardWrapper(packed, combined_scatter)
    block_input = torch.empty(2, 2) if block_exit is None else gathered[:3]
    output = torch.empty(3 if block_exit is False else 2, 2)
    result = layer(block_input, output, pcp_block_exit=block_exit)
    fused = combined_scatter and block_exit is not False
    assert restore_flags == ([True] if block_exit is None else [])
    assert scatter_flags == ([False] if block_exit is not False and not fused else [])
    assert layer.out_proj.calls == [(fused and not packed, fused and packed, block_exit is not None and not fused)]
    if block_exit is False:
        expected = gathered[:3] * 3
    else:
        expected = gathered[metadata.pcp_local_idx].masked_fill(~metadata.pcp_local_mask[:, None], 0) * 3
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
