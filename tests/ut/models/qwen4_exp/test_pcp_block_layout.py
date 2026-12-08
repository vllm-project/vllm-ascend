# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, local
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.models.qwen4_exp.pcp import PCPBlockLayoutMixin, configure_pcp_block_layout
from vllm_ascend.ops import recurrent_pcp


def index_mask(input_, indices, mask):
    return input_[indices].masked_fill(~mask[:, None], 0)


def metadata_for_rank(rank, size, local_rows, live_rows):
    # Cyclic token assignment exercises a non-identity PCP restoration.
    logical = torch.arange(size * local_rows)
    restore = logical.remainder(size) * local_rows + logical.div(size, rounding_mode="floor")
    valid = logical < live_rows
    inverse = torch.argsort(restore)
    local_indices = torch.arange(local_rows) * size + rank
    return SimpleNamespace(
        pcp_restore_idx=restore,
        pcp_restore_mask=valid,
        pcp_scatter_idx=inverse,
        pcp_scatter_mask=inverse < live_rows,
        pcp_logical_idx=logical,
        pcp_local_idx=local_indices,
        pcp_local_mask=local_indices < live_rows,
    )


@pytest.mark.parametrize("size,local_rows,live_rows", [(2, 4, 7), (4, 2, 5), (2, 1, 1), (2, 0, 0)])
def test_block_layout_round_trip(monkeypatch, size, local_rows, live_rows):
    logical = torch.arange(size * local_rows * 4).reshape(size * local_rows, 4).float() + 1
    logical[live_rows:] = 0
    metadata = [metadata_for_rank(rank, size, local_rows, live_rows) for rank in range(size)]
    original = logical[metadata[0].pcp_scatter_idx]
    for rank, meta in enumerate(metadata):
        group = SimpleNamespace(world_size=size, rank_in_group=rank, all_gather=lambda x, dim: original)
        monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda group=group: group)
        monkeypatch.setattr(
            recurrent_pcp, "get_forward_context", lambda meta=meta: SimpleNamespace(attn_metadata={"gdn": meta})
        )
        local_input = original.chunk(size)[rank]
        restored = recurrent_pcp.pcp_relayout_tokens(local_input, "gdn", True)
        torch.testing.assert_close(restored, logical.chunk(size)[rank], rtol=0, atol=0)
        group.all_gather = lambda x, dim: logical
        output = recurrent_pcp.pcp_relayout_tokens(restored, "gdn", False)
        torch.testing.assert_close(output, local_input, rtol=0, atol=0)
        fake = recurrent_pcp.pcp_relayout_tokens_fake(local_input, "gdn", True)
        assert (fake.shape, fake.dtype, fake.device) == (output.shape, output.dtype, output.device)


def test_no_metadata_and_logical_gather(monkeypatch):
    value = torch.randn(2, 8)
    group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather=lambda x, dim: torch.cat([x, x + 1]))
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: group)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    output = recurrent_pcp.pcp_relayout_tokens(value, "gdn", True)
    torch.testing.assert_close(value, output)
    assert output.data_ptr() != value.data_ptr()
    gathered = recurrent_pcp.pcp_gather_tokens(value, 2, "gdn", False)
    torch.testing.assert_close(gathered, torch.cat([value, value + 1]))
    torch.testing.assert_close(recurrent_pcp.pcp_scatter_tokens(gathered, 2, "gdn", True), value + 1)


def test_block_custom_op_fake_shapes_do_not_read_metadata(monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: pytest.fail("fake accessed runtime metadata"))
    with FakeTensorMode():
        local_input = torch.empty(3, 8)
        gathered = torch.ops.vllm.pcp_gather_tokens(local_input, 2, "gdn", False)
        assert gathered.shape == (6, 8)
        assert torch.ops.vllm.pcp_scatter_tokens(gathered, 2, "gdn", True).shape == local_input.shape
        assert torch.ops.vllm.pcp_relayout_tokens(local_input, "gdn", True).shape == local_input.shape


def test_run_boundaries_preserve_ple_and_singletons():
    def layer(gdn=True, ple=False):
        result = SimpleNamespace(ple=object() if ple else None, pcp_block_start=False, pcp_block_end=False)
        if gdn:
            result.linear_attn = SimpleNamespace(pcp_block_layout=False)
        return result

    layers = [layer(), layer(), layer(ple=True), layer(), layer(), layer(), layer(False), layer()]
    configure_pcp_block_layout(layers)
    assert [i for i, value in enumerate(layers) if value.pcp_block_start] == [0, 3]
    assert [i for i, value in enumerate(layers) if value.pcp_block_end] == [1, 5]
    assert not layers[2].linear_attn.pcp_block_layout
    assert not layers[7].linear_attn.pcp_block_layout


class CollectiveWorld:
    """Synchronous CPU reference collectives with one thread per PCP rank."""

    def __init__(self, size):
        self.barrier = Barrier(size, timeout=20)
        self.inputs = [None] * size

    def collective(self, rank, value, reduce_scatter=False):
        self.inputs[rank] = value
        self.barrier.wait()
        if reduce_scatter:
            result = torch.stack(self.inputs).sum(0).chunk(len(self.inputs))[rank].clone()
        else:
            result = torch.cat(self.inputs)
        self.barrier.wait()
        return result


class ReferenceHC:
    def combine(self, residual, output, injection):
        return residual + (output[:, None, :] * injection[:, :, None]).flatten(1)

    def mix(self, residual):
        streams = residual.reshape(residual.shape[0], 4, -1)
        return residual, torch.tanh(streams.mean(1)), torch.sigmoid(streams.mean(-1))


class ReferenceDecoder(torch.nn.Module):
    def __init__(self, group, metadata, layer_index, ple=False):
        super().__init__()
        self.group = group
        self.metadata = metadata
        self.ple = object() if ple else None
        self.attn_hyper_connection = self.mlp_hyper_connection = ReferenceHC()
        self.linear_attn = SimpleNamespace(prefix=f"gdn{layer_index}", pcp_block_layout=False)

    def forward(self, hidden_states, prev_block_output, prev_injection, positions, **kwargs):
        if prev_block_output is not None:
            hidden_states = self.attn_hyper_connection.combine(hidden_states, prev_block_output, prev_injection)
        if self.ple is not None:
            # A token-indexed external addition must stay in the original layout.
            hidden_states = hidden_states + kwargs["input_ids"][:, None] / 100
        hidden_states, block_input, injection = self.attn_hyper_connection.mix(hidden_states)
        logical_layout = self.linear_attn.pcp_block_layout
        gathered = recurrent_pcp.pcp_gather_tokens(
            block_input, self.group.world_size, self.linear_attn.prefix, not logical_layout
        )
        gathered = gathered.masked_fill(~self.metadata.pcp_restore_mask[:, None], 0)
        # A causal, cross-token operation catches wrong input token order.
        attention = gathered.cumsum(0) * (self.group.rank_in_group + 1)
        indices = self.metadata.pcp_logical_idx if logical_layout else self.metadata.pcp_scatter_idx
        mask = self.metadata.pcp_restore_mask if logical_layout else self.metadata.pcp_scatter_mask
        attention = self.group.reduce_scatter(index_mask(attention, indices, mask))
        hidden_states = self.mlp_hyper_connection.combine(hidden_states, attention, injection)
        hidden_states, block_input, injection = self.mlp_hyper_connection.mix(hidden_states)
        # Nonlinear token-wise routing and expert computation between GDN layers.
        expert = (block_input[:, 0] > 0).float()[:, None] + 1
        block_output = torch.sigmoid(block_input * expert) + block_input.square() / 10
        return hidden_states, block_output, injection


class BlockDecoder(PCPBlockLayoutMixin, ReferenceDecoder):
    pass


@pytest.mark.parametrize("size,live_rows", [(2, 7), (4, 5), (2, 1)])
@pytest.mark.parametrize("with_ple", [False, True])
@pytest.mark.parametrize("num_layers", [3, 6])
def test_consecutive_gdn_layers_match_baseline_with_hc_and_moe(monkeypatch, size, live_rows, with_ple, num_layers):
    local_rows = 4
    worker = local()
    metadata = [metadata_for_rank(rank, size, local_rows, live_rows) for rank in range(size)]
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: worker.group)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(torch.ops.vllm, "pcp_relayout_tokens", recurrent_pcp.pcp_relayout_tokens)
    logical = torch.linspace(-1, 1, size * local_rows * 8).reshape(size * local_rows, 8)
    original = logical[metadata[0].pcp_scatter_idx]

    def execute(enabled):
        world = CollectiveWorld(size)

        def run_rank(rank):
            meta = metadata[rank]
            group = SimpleNamespace(world_size=size, rank_in_group=rank)
            group.all_gather = lambda x, dim: world.collective(rank, x)
            group.reduce_scatter = lambda x: world.collective(rank, x, reduce_scatter=True)
            worker.group = group
            worker.context = SimpleNamespace(attn_metadata={f"gdn{i}": meta for i in range(num_layers)})
            layers = [BlockDecoder(group, meta, i, ple=with_ple and i == 2) for i in range(num_layers)]
            if enabled:
                configure_pcp_block_layout(layers)
            hidden = original.chunk(size)[rank]
            # Exercise a delayed HC tuple coming from a preceding decoder.
            output = hidden[:, :2] / 3
            injection = torch.full((local_rows, 4), 0.25)
            for layer in layers:
                hidden, output, injection = layer(
                    hidden,
                    output,
                    injection,
                    None,
                    input_ids=meta.pcp_local_idx,
                    query_start_loc=None,
                    ngram_context=None,
                )
            if output is not None:
                hidden = ReferenceHC().combine(hidden, output, injection)
            return hidden

        with ThreadPoolExecutor(max_workers=size) as pool:
            return list(pool.map(run_rank, range(size)))

    baseline = execute(False)
    optimized = execute(True)
    for meta, expected, actual in zip(metadata, baseline, optimized):
        torch.testing.assert_close(actual[meta.pcp_local_mask], expected[meta.pcp_local_mask], rtol=0, atol=0)
