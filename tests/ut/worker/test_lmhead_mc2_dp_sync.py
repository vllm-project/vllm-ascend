# SPDX-License-Identifier: Apache-2.0

"""Exercise synchronized DP lengths through V2 context and MC2 preparation."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend import ascend_forward_context as afc
from vllm_ascend import platform, utils
from vllm_ascend.ops.fused_moe import prepare_finalize

_ORIG_GET_MC2_MASK = afc.get_mc2_mask


@pytest.fixture
def mc2_context(monkeypatch):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(decode_context_parallel_size=1, prefill_context_parallel_size=1),
    )
    reserved = torch.zeros(8, dtype=torch.bool)
    monkeypatch.setattr(utils, "lmhead_tp_enable", lambda: True)
    monkeypatch.setattr(platform, "is_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "get_mc2_mask", lambda: reserved)
    monkeypatch.setattr(afc, "get_mrv2_in_profile_run", lambda: False)
    monkeypatch.setattr(afc, "select_moe_comm_method", lambda *_, **__: afc.MoECommType.MC2)
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: False)
    monkeypatch.setattr(afc, "_is_decode_only_node", lambda _: True)
    monkeypatch.setattr("vllm.distributed.get_dp_group", lambda: SimpleNamespace(world_size=2))
    monkeypatch.setattr("vllm.distributed.get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr("vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method", lambda _: None)
    monkeypatch.setattr("vllm_ascend.quantization.utils.get_dynamic_mx_quant_scale_alg", lambda *_: 0)

    def build(local_tokens, *, graph=False):
        # Eager keeps local input rows; a graph already has the global bucket.
        metadata = SimpleNamespace(query_start_loc=torch.tensor([0, local_tokens]))
        return platform.NPUPlatform.set_additional_forward_context(
            attn_metadata={"layer": metadata},
            vllm_config=config,
            dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([2, 8])),
            num_tokens=8 if graph else local_tokens,
            cudagraph_runtime_mode=CUDAGraphMode.FULL if graph else CUDAGraphMode.NONE,
        )

    return build


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("local_tokens", [0, 2, 8])
def test_dp_max_length_and_mask_survive_tp_split(monkeypatch, mc2_context, graph, local_tokens):
    kwargs = mc2_context(local_tokens, graph=graph)
    # The platform uses the supplied token count, including the graph bucket.
    active_tokens = 8 if graph else local_tokens
    expected = torch.arange(8) < active_tokens
    assert kwargs["padded_num_tokens"] == 8
    torch.testing.assert_close(kwargs["mc2_mask"], expected)
    monkeypatch.setattr(afc, "get_forward_context", lambda: SimpleNamespace(additional_kwargs=kwargs))
    monkeypatch.setattr(prepare_finalize, "get_dynamic_mx_quant_scale_alg", lambda: 0)
    monkeypatch.setattr(prepare_finalize, "get_tensor_model_parallel_world_size", lambda: 2)
    for rank in (0, 1):
        monkeypatch.setattr(prepare_finalize, "get_tensor_model_parallel_rank", lambda rank=rank: rank)
        layer = prepare_finalize.PrepareAndFinalizeWithMC2(MagicMock())
        # In eager, the two ranks may start with different row counts.
        rows = 8 if graph else local_tokens
        hidden = torch.randn(rows, 4)
        prepared = layer.prepare(hidden, torch.zeros(rows, 2))
        assert prepared.hidden_states.shape == (4, 4)
        torch.testing.assert_close(prepared.mc2_mask, expected[rank * 4 : (rank + 1) * 4])
        assert int(prepared.mc2_mask.sum()) == max(0, min(4, active_tokens - rank * 4))


def test_full_graph_mc2_mask_survives_subsequent_smaller_eager_step(monkeypatch, mc2_context):
    monkeypatch.setattr(afc, "_reserved_mc2_mask", None)
    monkeypatch.setattr(afc, "_mc2_tokens_capacity", None)
    monkeypatch.setattr(afc, "is_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "get_mc2_mask", _ORIG_GET_MC2_MASK)
    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=2),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=8),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=8),
        speculative_config=None,
    )
    afc.set_mc2_mask(vllm_cfg, torch.device("cpu"))

    captured_full = mc2_context(8, graph=True)["mc2_mask"]
    eager_small = mc2_context(2, graph=False)["mc2_mask"]
    assert eager_small.tolist() == [True] * 2 + [False] * 6
    assert captured_full.tolist() == [True] * 8
