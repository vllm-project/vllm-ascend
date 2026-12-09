# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, local
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.ops import recurrent_pcp
from vllm_ascend.ops import recurrent_pcp_context as pcp_context
from vllm_ascend.ops.fused_moe import prepare_finalize as ops


class GroupWorld:
    def __init__(self, size):
        self.barrier = Barrier(size, timeout=20)
        self.inputs = [None] * size
        self.calls = [[] for _ in range(size)]

    def call(self, rank, value, kind):
        self.calls[rank].append(kind)
        self.inputs[rank] = value
        self.barrier.wait()
        if kind == "gather":
            output = torch.cat(self.inputs)
        else:
            output = torch.stack(self.inputs).sum(0)
            if kind == "scatter":
                output = output.chunk(len(self.inputs))[rank]
        output = output.clone()
        self.barrier.wait()
        return output

    def group(self, rank):
        return SimpleNamespace(
            world_size=len(self.inputs),
            rank_in_group=rank,
            all_gather=lambda value, dim=0: self.call(rank, value, "gather"),
            all_reduce=lambda value: self.call(rank, value, "reduce"),
            reduce_scatter=lambda value, dim=0: self.call(rank, value, "scatter"),
        )


@pytest.mark.parametrize("pcp_size,live_rows", [(2, (7, 3)), (3, (5, 1)), (2, (0, 3)), (2, (1, 8))])
def test_megamoe_replicas_dispatch_unique_tokens_and_restore_outputs(monkeypatch, pcp_size, live_rows):
    worker = local()
    monkeypatch.setattr(pcp_context, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(type(_EXTRA_CTX), "_ctx", staticmethod(lambda: worker.context))
    monkeypatch.setattr(ops, "get_pcp_group", lambda: worker.group)
    monkeypatch.setattr(ops, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(ops, "get_tensor_model_parallel_rank", lambda: 0)
    worlds = [GroupWorld(pcp_size) for _ in live_rows]
    values = [torch.arange(n * 2).reshape(n, 2).float() + 1 for n in live_rows]

    def run_rank(rank):
        dp, pcp = divmod(rank, pcp_size)
        worker.group = worlds[dp].group(pcp)
        worker.context = SimpleNamespace(
            additional_kwargs={
                pcp_context.PCP_BLOCK_CONTEXT_KEY: True,
                "use_mega_moe": True,
                "padded_num_tokens": 11,
                # Deliberately invalid runner mask: it describes the old layout.
                "mc2_mask": torch.ones(99, dtype=torch.bool),
            }
        )
        prepare = ops.PrepareAndFinalizeWithMC2(SimpleNamespace())
        value = values[dp]
        result = prepare.prepare(value, value[:, :1])
        assert result.hidden_states.shape == (11, 2)
        owned = result.hidden_states[result.mc2_mask]
        torch.testing.assert_close(result.router_logits[result.mc2_mask], owned[:, :1])
        # Stand-in for the expert dispatch/combine result. Poison inactive rows
        # to verify they never reach the live logical output after the gather.
        output = result.hidden_states.square() + 0.5
        output[~result.mc2_mask] = float("nan")
        restored = prepare.finalize(output, False, result.padded_hidden_states_shape)
        torch.testing.assert_close(restored, value.square() + 0.5)
        return owned

    with ThreadPoolExecutor(max_workers=len(live_rows) * pcp_size) as pool:
        owned = list(pool.map(run_rank, range(len(live_rows) * pcp_size)))
    for dp, value in enumerate(values):
        torch.testing.assert_close(torch.cat(owned[dp * pcp_size : (dp + 1) * pcp_size]), value)
        assert worlds[dp].calls == [["gather"] for _ in range(pcp_size)]


@pytest.mark.parametrize("pcp_size,live_rows", [(2, (7, 3)), (3, (5, 1)), (2, (0, 3))])
def test_replicated_moe_matches_sharded_dp_pcp_without_pcp_gather(monkeypatch, pcp_size, live_rows):
    dp_size = len(live_rows)
    local_rows = [(count + pcp_size - 1) // pcp_size for count in live_rows]
    max_local_rows = max(local_rows)
    worker = local()
    monkeypatch.setattr(recurrent_pcp, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(pcp_context, "get_forward_context", lambda: worker.context)
    monkeypatch.setattr(type(_EXTRA_CTX), "_ctx", staticmethod(lambda: worker.context))
    monkeypatch.setattr(ops, "get_pcp_group", lambda: worker.pcp)
    monkeypatch.setattr(ops, "get_dp_group", lambda: worker.dp)
    logical = [torch.arange(count * 2).reshape(count, 2).float() / 16 + dp for dp, count in enumerate(live_rows)]

    def execute(replicated):
        pcp_worlds = [GroupWorld(pcp_size) for _ in range(dp_size)]
        dp_worlds = [GroupWorld(dp_size) for _ in range(pcp_size)]

        def run_rank(rank):
            dp, pcp = divmod(rank, pcp_size)
            worker.pcp, worker.dp = pcp_worlds[dp].group(pcp), dp_worlds[pcp].group(dp)
            worker.context = SimpleNamespace(
                additional_kwargs={
                    pcp_context.PCP_BLOCK_CONTEXT_KEY: replicated,
                    "max_tokens_across_dp": max_local_rows,
                    "max_tokens_across_pcp": dp_size * max_local_rows,
                }
            )
            if replicated:
                value = logical[dp]
            else:
                value = torch.zeros(local_rows[dp], 2)
                owned = logical[dp][pcp::pcp_size]
                value[: owned.shape[0]] = owned
            prepare = ops.PrepareAndFinalizeWithAllGather(
                SimpleNamespace(
                    dp_size=dp_size,
                    pcp_size=pcp_size,
                    dp_group=worker.dp,
                    is_sequence_parallel=False,
                )
            )
            result = prepare.prepare(value, value[:, :1])
            # Both modes evaluate exactly one common token axis per expert
            # owner. Replicated inputs must not double the routing workload.
            assert result.hidden_states.shape == (dp_size * pcp_size * max_local_rows, 2)
            partial = (result.hidden_states.square() + 0.5) * (rank + 1)
            return prepare.finalize(partial, True)

        with ThreadPoolExecutor(max_workers=dp_size * pcp_size) as pool:
            output = list(pool.map(run_rank, range(dp_size * pcp_size)))
        if replicated:
            for world in pcp_worlds:
                assert world.calls == [["reduce"] for _ in range(pcp_size)]
        return output

    baseline, replicated = execute(False), execute(True)
    for dp, count in enumerate(live_rows):
        for pcp in range(pcp_size):
            rank = dp * pcp_size + pcp
            torch.testing.assert_close(
                replicated[rank][pcp::pcp_size], baseline[rank][: (count + pcp_size - 1 - pcp) // pcp_size]
            )
            torch.testing.assert_close(
                replicated[rank], (logical[dp].square() + 0.5) * sum(range(1, dp_size * pcp_size + 1))
            )


def test_replicated_moe_rejects_unconverted_token_ids(monkeypatch):
    monkeypatch.setattr(
        pcp_context,
        "get_forward_context",
        lambda: SimpleNamespace(
            additional_kwargs={pcp_context.PCP_BLOCK_CONTEXT_KEY: True},
        ),
    )
    prepare = ops.PrepareAndFinalizeWithAllGather(SimpleNamespace(is_sequence_parallel=False))
    with pytest.raises(ValueError, match="token-id based"):
        prepare.all_gather_input_ids(torch.arange(3))


def test_default_moe_does_not_require_a_forward_context(monkeypatch):
    monkeypatch.setattr(pcp_context, "is_forward_context_available", lambda: False)
    monkeypatch.setattr(pcp_context, "get_forward_context", lambda: pytest.fail("read absent forward context"))
    prepare = ops.PrepareAndFinalizeWithAllGather(
        SimpleNamespace(
            is_sequence_parallel=False,
            pcp_size=1,
            dp_size=1,
        )
    )
    value = torch.randn(3, 2)
    result = prepare.prepare(value, value[:, :1])
    assert result.hidden_states is value
    assert prepare.finalize(value, True) is value


def test_replicated_moe_rejects_sequence_parallel_dp2(monkeypatch):
    monkeypatch.setattr(
        pcp_context,
        "get_forward_context",
        lambda: SimpleNamespace(
            additional_kwargs={pcp_context.PCP_BLOCK_CONTEXT_KEY: True},
        ),
    )
    prepare = ops.PrepareAndFinalizeWithAllGather(SimpleNamespace(is_sequence_parallel=True, dp_size=2))
    with pytest.raises(ValueError, match="require DP = 1"):
        prepare.prepare(torch.randn(2, 4), torch.randn(2, 1))
