# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ast
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, local
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.models.qwen4_exp import pcp as block_module
from vllm_ascend.models.qwen4_exp.pcp import (
    PCPBlockLayoutMixin,
    configure_pcp_block_layout,
    replicated_pcp_block_context,
)
from vllm_ascend.ops import recurrent_pcp
from vllm_ascend.ops import recurrent_pcp_context as pcp_context
from vllm_ascend.ops.fused_moe import prepare_finalize as moe_module


@pytest.mark.parametrize("replicated", [False, True])
def test_block_tp_reduction_does_not_use_physical_row_shortcut(replicated):
    # Four logical rows inside a block can coincidentally equal the result
    # shape of an ordinary combined TP x PCP scatter. The block still needs TP
    # reduction; the physical-row shortcut applies only outside the block.
    path = Path(__file__).resolve().parents[4] / "vllm_ascend/models/qwen4_exp/model.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_qwen4_exp_sp_reduce_scatter")
    namespace = dict(
        torch=torch,
        get_pcp_group=lambda: SimpleNamespace(world_size=2),
        get_tp_group=lambda: SimpleNamespace(world_size=2),
        get_forward_context=lambda: SimpleNamespace(
            attn_metadata={"gdn": SimpleNamespace(pcp_local_idx=torch.arange(8))}
        ),
        is_pcp_block_replicated=lambda: replicated,
        sp_reduce_scatter=lambda x: x.chunk(2)[0] * 2,
    )
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), namespace)
    value = torch.ones(4, 2)
    actual = namespace[function.name](value)
    torch.testing.assert_close(actual, torch.full((2, 2), 2.0) if replicated else value)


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
        num_actual_tokens=live_rows,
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
        restored = recurrent_pcp.pcp_block_gather_tokens(local_input, size, "gdn")[:live_rows]
        torch.testing.assert_close(restored, logical[:live_rows], rtol=0, atol=0)
        group.all_gather = lambda x, dim: logical
        output = recurrent_pcp.pcp_block_scatter_tokens(restored, local_rows, "gdn")
        torch.testing.assert_close(output, local_input, rtol=0, atol=0)
        fake = recurrent_pcp.pcp_block_scatter_tokens_fake(restored, local_rows, "gdn")
        assert (fake.shape, fake.dtype, fake.device) == (output.shape, output.dtype, output.device)


@pytest.mark.parametrize("context_style", ["attribute", "additional_kwargs"])
def test_profile_without_metadata(monkeypatch, context_style):
    value = torch.randn(2, 8)
    group = SimpleNamespace(world_size=2, rank_in_group=1, all_gather=lambda x, dim: torch.cat([x, x + 1]))
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: group)
    context = SimpleNamespace(attn_metadata=None)
    if context_style == "additional_kwargs":
        context.additional_kwargs = {"in_profile_run": True}
    else:
        context.in_profile_run = True
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: context)
    monkeypatch.setattr(pcp_context, "get_forward_context", lambda: context)
    output = recurrent_pcp.pcp_block_gather_tokens(value, 2, "gdn")
    torch.testing.assert_close(torch.cat([value, value + 1]), output)
    assert output.data_ptr() != value.data_ptr()
    gathered = recurrent_pcp.pcp_gather_tokens(value, 2, "gdn")
    torch.testing.assert_close(gathered, torch.cat([value, value + 1]))
    torch.testing.assert_close(recurrent_pcp.pcp_scatter_tokens(gathered, 2, "gdn"), value)


@pytest.mark.parametrize("missing_ranks", [(0,), (0, 1)])
@pytest.mark.parametrize("profile_run", [False, True])
@pytest.mark.parametrize("context_style", ["attribute", "additional_kwargs"])
def test_relayout_missing_metadata_participates_in_collective(monkeypatch, missing_ranks, profile_run, context_style):
    worker = local()
    world = CollectiveWorld(2)
    calls = [0, 0]
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: worker.group)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(pcp_context, "get_forward_context", lambda: worker.context)

    def run_rank(rank):
        def gather(value, dim):
            calls[rank] += 1
            return world.collective(rank, value)

        worker.group = SimpleNamespace(rank_in_group=rank, all_gather=gather)
        metadata = {} if rank in missing_ranks else {"gdn": metadata_for_rank(rank, 2, 2, 3)}
        worker.context = SimpleNamespace(attn_metadata=metadata)
        if context_style == "additional_kwargs":
            worker.context.additional_kwargs = {"in_profile_run": profile_run}
        else:
            worker.context.in_profile_run = profile_run
        value = torch.full((2, 8), float(rank))
        if rank in missing_ranks and not profile_run:
            with pytest.raises(ValueError, match="requires recurrent metadata outside profile runs"):
                recurrent_pcp.pcp_block_gather_tokens(value, 2, "gdn")
        else:
            result = recurrent_pcp.pcp_block_gather_tokens(value, 2, "gdn")
            assert result.shape == (4, 8)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(run_rank, range(2)))
    # Even a rank with missing metadata must enter this boundary's collective.
    assert calls == [1, 1]


@pytest.mark.parametrize("attn_metadata", [None, {}])
def test_block_gather_and_scatter_require_metadata_in_inference(monkeypatch, attn_metadata):
    calls = []
    value = torch.ones(2, 8)

    def gather(value, dim):
        calls.append("gather")
        return torch.cat([value, value])

    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: SimpleNamespace(rank_in_group=0, all_gather=gather))
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: SimpleNamespace(attn_metadata=attn_metadata))
    with pytest.raises(ValueError, match="PCP block relayout requires"):
        recurrent_pcp.pcp_block_gather_tokens(value, 2, "gdn")
    assert calls == ["gather"]
    with pytest.raises(ValueError, match="PCP block scatter requires"):
        recurrent_pcp.pcp_block_scatter_tokens(value, 2, "gdn")


@pytest.mark.parametrize("padding_value", [17.0, float("nan")])
def test_block_gather_and_scatter_mask_dirty_padding(monkeypatch, padding_value):
    metadata = metadata_for_rank(1, 2, 2, 3)
    metadata.pcp_restore_idx = torch.arange(4)
    gathered = torch.arange(32).reshape(4, 8).float()
    gathered[3] = padding_value
    group = SimpleNamespace(rank_in_group=1, all_gather=lambda value, dim: gathered)
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: group)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"gdn": metadata}))
    result = recurrent_pcp.pcp_block_gather_tokens(gathered[2:], 2, "gdn")
    torch.testing.assert_close(result[:3], gathered[:3], rtol=0, atol=0)
    torch.testing.assert_close(result[3], torch.zeros(8), rtol=0, atol=0)
    scattered = recurrent_pcp.pcp_block_scatter_tokens(gathered, 2, "gdn")
    torch.testing.assert_close(scattered, result[metadata.pcp_local_idx], rtol=0, atol=0)
    # Out-of-place masking must not change the collective's input buffer.
    if padding_value == padding_value:
        assert torch.all(gathered[3] == padding_value)
    else:
        assert torch.isnan(gathered[3]).all()


def test_block_custom_op_fake_shapes_do_not_read_metadata(monkeypatch):
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: pytest.fail("fake accessed runtime metadata"))
    with FakeTensorMode():
        local_input = torch.empty(3, 8)
        gathered = torch.ops.vllm.pcp_gather_tokens(local_input, 2, "gdn")
        assert gathered.shape == (6, 8)
        assert torch.ops.vllm.pcp_scatter_tokens(gathered, 2, "gdn").shape == local_input.shape
        assert torch.ops.vllm.pcp_block_gather_tokens(local_input, 2, "gdn").shape == (6, 8)
        assert torch.ops.vllm.pcp_block_scatter_tokens(gathered, 3, "gdn").shape == local_input.shape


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


@pytest.mark.parametrize("is_last_stage", [False, True])
def test_trailing_gdn_run_preserves_final_mixer_tuple(is_last_stage):
    layers = [SimpleNamespace(ple=None, linear_attn=SimpleNamespace(pcp_block_layout=False)) for _ in range(6)]
    # Keep an earlier optimizable run as well as a trailing three-layer run.
    layers[2] = SimpleNamespace(ple=None)
    configure_pcp_block_layout(layers, is_last_stage=is_last_stage)
    assert layers[0].pcp_block_start and layers[1].pcp_block_end
    assert all(layers[i].linear_attn.pcp_block_layout for i in (0, 1))
    assert all(layers[i].linear_attn.pcp_block_layout == (not is_last_stage) for i in (3, 4, 5))
    if is_last_stage:
        assert not getattr(layers[-1], "pcp_block_end", False)
    else:
        assert layers[3].pcp_block_start and layers[-1].pcp_block_end


class CollectiveWorld:
    """Synchronous CPU reference collectives with one thread per PCP rank."""

    def __init__(self, size):
        self.barrier = Barrier(size, timeout=20)
        self.inputs = [None] * size
        self.gathers = [0] * size

    def collective(self, rank, value, reduce_scatter=False, all_reduce=False):
        self.inputs[rank] = value
        self.barrier.wait()
        if reduce_scatter or all_reduce:
            result = torch.stack(self.inputs).sum(0)
            if reduce_scatter:
                result = result.chunk(len(self.inputs))[rank].clone()
        else:
            self.gathers[rank] += 1
            result = torch.cat(self.inputs)
        self.barrier.wait()
        return result


class ReferenceHC:
    def combine(self, residual, output, injection):
        return residual + (output[:, None, :] * injection[:, :, None]).flatten(1)

    def mix(self, residual):
        streams = residual.reshape(residual.shape[0], 4, residual.shape[1] // 4)
        return residual, torch.tanh(streams.mean(1)), torch.sigmoid(streams.mean(-1))

    def combine_and_mix(self, residual, output, injection):
        # Unlike decoder entry, the final mixer requires a pending HC tuple.
        assert output is not None and injection is not None
        return self.mix(self.combine(residual, output, injection))


class ReferenceDecoder(torch.nn.Module):
    def __init__(self, group, metadata, layer_index, ple=False, tp_group=None):
        super().__init__()
        self.group = group
        self.tp_group = tp_group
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
        replicated = self.linear_attn.pcp_block_layout
        if replicated:
            assert pcp_context.is_pcp_block_replicated()
            assert _EXTRA_CTX.moe_comm_type == MoECommType.ALLGATHER
            assert block_input.shape[0] == self.metadata.num_actual_tokens
            gathered = block_input
        else:
            block_input = block_input.masked_fill(~self.metadata.pcp_local_mask[:, None], float("nan"))
            gathered = recurrent_pcp.pcp_gather_tokens(block_input, self.group.world_size, self.linear_attn.prefix)
            assert torch.all(gathered[~self.metadata.pcp_restore_mask] == 0)
        head_rank = self.group.rank_in_group + 1
        if self.tp_group is not None:
            head_rank *= self.tp_group.rank_in_group + 1
        attention = self.group.all_reduce(gathered.cumsum(0) * head_rank)
        if self.tp_group is not None:
            # HeadParallelRowLinear retains its ordinary TP reduction when HC
            # tokens are replicated; block residency changes only PCP ownership.
            attention = self.tp_group.all_reduce(attention)
        if not replicated:
            attention = recurrent_pcp.pcp_scatter_tokens(attention, self.group.world_size, self.linear_attn.prefix)
        hidden_states = self.mlp_hyper_connection.combine(hidden_states, attention, injection)
        hidden_states, block_input, injection = self.mlp_hyper_connection.mix(hidden_states)
        # Exercise the production MoE prepare/finalize, not a test-only mask or
        # ownership conversion. Each PCP rank owns a fraction of expert work.
        prepare = moe_module.PrepareAndFinalizeWithAllGather(
            SimpleNamespace(
                pcp_size=self.group.world_size,
                dp_size=1,
                is_sequence_parallel=False,
            )
        )
        prepared = prepare.prepare(block_input, block_input[:, :1])
        expert_input = prepared.hidden_states
        expert = (expert_input[:, 0] > 0).float()[:, None] + 1
        partial = torch.sigmoid(expert_input * expert) + expert_input.square() / 10
        partial = partial * head_rank
        block_output = prepare.finalize(partial, True)
        if self.tp_group is not None:
            # The MoE runner reduces the remaining TP expert contributions.
            block_output = self.tp_group.all_reduce(block_output)
        return hidden_states, block_output, injection


class BlockDecoder(PCPBlockLayoutMixin, ReferenceDecoder):
    pass


def tp_shard(value, group):
    padding = -value.shape[0] % group.world_size
    return torch.nn.functional.pad(value, (0, 0, 0, padding)).chunk(group.world_size)[group.rank_in_group].clone()


def tp_reduce_scatter(value, group):
    padding = -value.shape[0] % group.world_size
    return group.reduce_scatter(torch.nn.functional.pad(value, (0, 0, 0, padding)), dim=0)


class SPReferenceDecoder(ReferenceDecoder):
    """HC remains TP-sharded while PCP ownership changes at block boundaries."""

    use_hc_sequence_parallel = True

    def forward(self, hidden_states, prev_block_output, prev_injection, positions, **kwargs):
        if prev_block_output is not None:
            hidden_states = self.attn_hyper_connection.combine(hidden_states, prev_block_output, prev_injection)
        hidden_states, block_input, injection = self.attn_hyper_connection.mix(hidden_states)
        block_input = self.tp_group.all_gather(block_input, dim=0)[: positions.shape[-1]]
        replicated = self.linear_attn.pcp_block_layout
        if replicated:
            assert block_input.shape[0] == self.metadata.num_actual_tokens
            gathered = block_input
        else:
            gathered = recurrent_pcp.pcp_gather_tokens(block_input, self.group.world_size, self.linear_attn.prefix)
        head_rank = (self.group.rank_in_group + 1) * (self.tp_group.rank_in_group + 1)
        attention = self.group.all_reduce(gathered.cumsum(0) * head_rank)
        if not replicated:
            attention = recurrent_pcp.pcp_scatter_tokens(attention, self.group.world_size, self.linear_attn.prefix)
        attention = tp_reduce_scatter(attention, self.tp_group)
        hidden_states = self.mlp_hyper_connection.combine(hidden_states, attention, injection)
        hidden_states, block_input, injection = self.mlp_hyper_connection.mix(hidden_states)
        prepare = moe_module.PrepareAndFinalizeWithAllGather(
            SimpleNamespace(pcp_size=self.group.world_size, dp_size=1, is_sequence_parallel=replicated)
        )
        if not replicated:
            block_input = self.tp_group.all_gather(block_input, dim=0)[: positions.shape[-1]]
        prepared = prepare.prepare(block_input, block_input[:, :1])
        expert_input = prepared.hidden_states
        expert = (expert_input[:, 0] > 0).float()[:, None] + 1
        partial = (torch.sigmoid(expert_input * expert) + expert_input.square() / 10) * head_rank
        block_output = prepare.finalize(partial, True)
        if not replicated:
            block_output = tp_reduce_scatter(block_output, self.tp_group)
        return hidden_states, block_output, injection


class SPBlockDecoder(PCPBlockLayoutMixin, SPReferenceDecoder):
    pass


@pytest.mark.parametrize("live_rows", [0, 1, 5, 8])
@pytest.mark.parametrize("hc_sp", [False, True])
def test_tp2_pcp2_blocks_restore_pipeline_boundaries(monkeypatch, live_rows, hc_sp):
    """Exercise both reduction axes and four PP stages with pending HC state."""
    tp_size = pcp_size = 2
    local_rows = 4
    worker = local()
    metadata = [metadata_for_rank(rank, pcp_size, local_rows, live_rows) for rank in range(pcp_size)]
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: worker.pcp)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(pcp_context, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(block_module, "get_pcp_group", lambda: worker.pcp)
    monkeypatch.setattr(block_module, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(moe_module, "get_pcp_group", lambda: worker.pcp)
    monkeypatch.setattr(moe_module, "get_tp_group", lambda: worker.tp)
    monkeypatch.setattr(block_module, "sp_all_gather", lambda x: worker.tp.all_gather(x, dim=0))
    monkeypatch.setattr(block_module, "sp_shard", lambda x: tp_shard(x, worker.tp))
    monkeypatch.setattr(type(_EXTRA_CTX), "_ctx", staticmethod(lambda: worker.context))
    monkeypatch.setattr(torch.ops.vllm, "pcp_block_gather_tokens", recurrent_pcp.pcp_block_gather_tokens)
    monkeypatch.setattr(torch.ops.vllm, "pcp_block_scatter_tokens", recurrent_pcp.pcp_block_scatter_tokens)
    logical = torch.linspace(-1, 1, pcp_size * local_rows * 8).reshape(pcp_size * local_rows, 8)
    physical = logical[metadata[0].pcp_scatter_idx]

    def execute(enabled):
        pcp_worlds = [CollectiveWorld(pcp_size) for _ in range(tp_size)]
        tp_worlds = [CollectiveWorld(tp_size) for _ in range(pcp_size)]

        def group(world, rank):
            return SimpleNamespace(
                world_size=len(world.inputs),
                rank_in_group=rank,
                all_gather=lambda x, dim=0: world.collective(rank, x),
                all_reduce=lambda x: world.collective(rank, x, all_reduce=True),
                reduce_scatter=lambda x, dim=0: world.collective(rank, x, reduce_scatter=True),
            )

        def run_rank(rank):
            pcp_rank, tp_rank = divmod(rank, tp_size)
            worker.pcp = group(pcp_worlds[tp_rank], pcp_rank)
            tp_group = group(tp_worlds[pcp_rank], tp_rank)
            worker.tp = tp_group
            meta = metadata[pcp_rank]
            worker.context = SimpleNamespace(
                attn_metadata={f"gdn{i}": meta for i in range(12)},
                additional_kwargs={"max_tokens_across_pcp": local_rows, "moe_comm_type": MoECommType.MC2},
            )
            hidden = physical.chunk(pcp_size)[pcp_rank].clone()
            if hc_sp:
                hidden = tp_shard(hidden, tp_group)
            output, injection = hidden[:, :2] / 3, torch.full((hidden.shape[0], 4), 0.25)
            decoder = SPBlockDecoder if hc_sp else BlockDecoder
            for stage in range(4):
                layers = [decoder(worker.pcp, meta, stage * 3 + i, tp_group=tp_group) for i in range(3)]
                if enabled:
                    configure_pcp_block_layout(layers, is_last_stage=stage == 3)
                for layer in layers:
                    hidden, output, injection = layer(
                        hidden,
                        output,
                        injection,
                        torch.arange(local_rows),
                        input_ids=None,
                        query_start_loc=None,
                        ngram_context=None,
                    )
                if stage == 3:
                    multi, sample, _ = ReferenceHC().combine_and_mix(hidden, output, injection)
                    hidden = torch.cat([multi, sample], dim=-1)
                    if hc_sp:
                        hidden = tp_group.all_gather(hidden, dim=0)[:local_rows]
                else:
                    if enabled:
                        assert output is None and injection is None
                    elif output is not None:
                        hidden = layers[-1].mlp_hyper_connection.combine(hidden, output, injection)
                    # Upstream PP sends only the materialized physical HC state.
                    assert hidden.shape == (local_rows // (tp_size if hc_sp else 1), 8)
                    hidden, output, injection = hidden.clone(), None, None
            assert not pcp_context.is_pcp_block_replicated()
            return hidden

        with ThreadPoolExecutor(max_workers=tp_size * pcp_size) as pool:
            return list(pool.map(run_rank, range(tp_size * pcp_size)))

    baseline, optimized = execute(False), execute(True)
    for rank, (expected, actual) in enumerate(zip(baseline, optimized)):
        valid = metadata[rank // tp_size].pcp_local_mask
        torch.testing.assert_close(actual[valid], expected[valid], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "size,live_rows,replicated_decode", [(2, 7, False), (4, 5, False), (2, 1, False), (2, 0, False), (2, 1, True)]
)
@pytest.mark.parametrize("with_ple", [False, True])
@pytest.mark.parametrize("num_layers", [3, 6])
@pytest.mark.parametrize("final_mixer", [False, True])
def test_consecutive_gdn_layers_match_baseline_with_hc_and_moe(
    monkeypatch, size, live_rows, replicated_decode, with_ple, num_layers, final_mixer
):
    local_rows = 1 if replicated_decode else 4
    worker = local()
    metadata = [metadata_for_rank(rank, size, local_rows, live_rows) for rank in range(size)]
    if replicated_decode:
        for meta in metadata:
            meta.pcp_restore_idx.zero_()
            meta.pcp_scatter_idx.zero_()
            meta.pcp_local_idx.zero_()
            meta.pcp_local_mask.fill_(True)
    monkeypatch.setattr(recurrent_pcp, "get_pcp_group", lambda: worker.group)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(pcp_context, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(block_module, "get_pcp_group", lambda: worker.group)
    monkeypatch.setattr(block_module, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(moe_module, "get_pcp_group", lambda: worker.group)
    monkeypatch.setattr(type(_EXTRA_CTX), "_ctx", staticmethod(lambda: worker.context))

    def gather_block(*args):
        worker.boundaries.append("gather")
        return recurrent_pcp.pcp_block_gather_tokens(*args)

    def scatter_block(*args):
        worker.boundaries.append("scatter")
        return recurrent_pcp.pcp_block_scatter_tokens(*args)

    monkeypatch.setattr(torch.ops.vllm, "pcp_block_gather_tokens", gather_block)
    monkeypatch.setattr(torch.ops.vllm, "pcp_block_scatter_tokens", scatter_block)
    logical = torch.linspace(-1, 1, size * local_rows * 8).reshape(size * local_rows, 8)
    original = logical[metadata[0].pcp_scatter_idx]

    def execute(enabled):
        world = CollectiveWorld(size)

        def run_rank(rank):
            meta = metadata[rank]
            group = SimpleNamespace(world_size=size, rank_in_group=rank)
            group.all_gather = lambda x, dim: world.collective(rank, x)
            group.reduce_scatter = lambda x, dim=0: world.collective(rank, x, reduce_scatter=True)
            group.all_reduce = lambda x: world.collective(rank, x, all_reduce=True)
            worker.group = group
            worker.boundaries = []
            worker.context = SimpleNamespace(
                attn_metadata={f"gdn{i}": meta for i in range(num_layers)},
                additional_kwargs={
                    "moe_comm_type": MoECommType.MC2,
                    "moe_comm_method": None,
                    "max_tokens_across_pcp": local_rows,
                },
            )
            layers = [BlockDecoder(group, meta, i, ple=with_ple and i == 2) for i in range(num_layers)]
            if enabled:
                configure_pcp_block_layout(layers, is_last_stage=final_mixer)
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
            if final_mixer:
                multi_hidden, sample_hidden, _ = ReferenceHC().combine_and_mix(hidden, output, injection)
                hidden = torch.cat([multi_hidden, sample_hidden], dim=-1)
            elif output is not None:
                hidden = ReferenceHC().combine(hidden, output, injection)
            if num_layers == 3 and not with_ple and not final_mixer:
                assert worker.boundaries == (["gather", "scatter"] if enabled else [])
                # Baseline gathers GDN inputs, MoE inputs, and router logits. The entire
                # replicated three-layer block has only its entry gather.
                assert world.gathers[rank] == (1 if enabled else 9)
            assert not pcp_context.is_pcp_block_replicated()
            assert _EXTRA_CTX.moe_comm_type == MoECommType.MC2
            return hidden

        with ThreadPoolExecutor(max_workers=size) as pool:
            return list(pool.map(run_rank, range(size)))

    baseline = execute(False)
    optimized = execute(True)
    for meta, expected, actual in zip(metadata, baseline, optimized):
        # Full vs local row counts can select different CPU vector math paths.
        torch.testing.assert_close(actual[meta.pcp_local_mask], expected[meta.pcp_local_mask], rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("fail", [False, True])
def test_replicated_context_restores_routing_after_nested_calls(monkeypatch, fail):
    original_method = object()
    context = SimpleNamespace(
        additional_kwargs={
            "moe_comm_type": MoECommType.MC2,
            "moe_comm_method": original_method,
        }
    )
    monkeypatch.setattr(block_module, "get_forward_context", lambda: context)
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: context)
    monkeypatch.setattr(pcp_context, "get_forward_context", lambda: context)
    monkeypatch.setattr(type(_EXTRA_CTX), "_ctx", staticmethod(lambda: context))
    try:
        with replicated_pcp_block_context():
            assert pcp_context.is_pcp_block_replicated()
            assert _EXTRA_CTX.moe_comm_type == MoECommType.ALLGATHER
            _EXTRA_CTX.moe_comm_method = "outer"
            with replicated_pcp_block_context():
                _EXTRA_CTX.moe_comm_method = "inner"
            assert _EXTRA_CTX.moe_comm_method == "outer"
            if fail:
                raise RuntimeError("decoder failed")
    except RuntimeError:
        assert fail
    assert pcp_context.PCP_BLOCK_CONTEXT_KEY not in context.additional_kwargs
    assert _EXTRA_CTX.moe_comm_type == MoECommType.MC2
    assert _EXTRA_CTX.moe_comm_method is original_method


@pytest.mark.parametrize("draft_routes", [None, {"draft": MoECommType.MC2}])
@pytest.mark.parametrize("mega_moe", [False, True])
def test_replicated_context_preserves_exact_forward_extras(monkeypatch, draft_routes, mega_moe):
    extras = {} if draft_routes is None else {"draft_moe_comm_types": draft_routes}
    extras["use_mega_moe"] = mega_moe
    original = extras.copy()
    monkeypatch.setattr(block_module, "get_forward_context", lambda: SimpleNamespace(additional_kwargs=extras))
    with replicated_pcp_block_context():
        route = MoECommType.FUSED_MC2 if mega_moe else MoECommType.ALLGATHER
        assert extras["moe_comm_type"] == route
        if draft_routes:
            assert extras["draft_moe_comm_types"] == {"draft": route}
    assert extras == original
    if draft_routes:
        assert extras["draft_moe_comm_types"] is draft_routes
