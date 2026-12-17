# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.models.deepseek_v2 import GlmMoeDsaForCausalLM
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.models import deepseek_mtp
from vllm_ascend.models.deepseek_mtp import AscendGlmMoeDsaForCausalLM
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.shared_experts import SharedExpertParallelMode
from vllm_ascend.worker.v2 import aclgraph_utils
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager


@pytest.mark.parametrize("pp_size,local_layers", [(1, 75), (2, 39), (2, 36), (2, 0), (3, 24)])
def test_eplb_layer_count_matches_local_weights_only_for_v2_pp(pp_size, local_layers):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(pipeline_parallel_size=pp_size),
    )
    original_count = 75 if local_layers else 0

    def init(self, *, vllm_config, prefix):
        nn.Module.__init__(self)
        assert vllm_config is config
        assert prefix == "target"
        self.num_moe_layers = original_count
        self.moe_layers = [object() for _ in range(local_layers)]

    with patch.object(GlmMoeDsaForCausalLM, "__init__", init):
        model = AscendGlmMoeDsaForCausalLM(vllm_config=config, prefix="target")

    expected = local_layers if pp_size > 1 else original_count
    assert model.num_moe_layers == expected
    assert len(model.moe_layers) == local_layers


@pytest.mark.parametrize("width", [1, 2, 3, 4, 8])
def test_uniform_sp_decode_buckets(width):
    manager = ModelAclGraphManager.__new__(ModelAclGraphManager)
    manager.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
    manager.varlen_decode = False
    parallel = SimpleNamespace(
        tensor_parallel_size=16,
        data_parallel_size=1,
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        enable_expert_parallel=True,
        enable_eplb=False,
    )
    spec = SimpleNamespace(
        method="mtp", uses_dynamic_speculative_decoding=lambda: False, enable_adaptive_verification=False
    )
    manager.vllm_config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        lora_config=None,
        kv_transfer_config=None,
        speculative_config=spec if width > 1 else None,
        uniform_decode_query_len=width,
    )

    def desc(n, q):
        return BatchExecutionDescriptor(cg_mode=CUDAGraphMode.FULL, num_tokens=n * q, num_reqs=n, uniform_token_count=q)

    sizes = (1, 2, 4, 8, 16)
    manager._capture_descs = {CUDAGraphMode.FULL: [desc(n, width) for n in sizes]}
    candidates = {n * width for n in sizes if 1 < n * width < 16}
    assert manager._uniform_sp_buckets() == candidates
    # Same token count, distinct layout. Other buckets remain valid.
    manager._capture_descs[CUDAGraphMode.FULL].append(desc(1, 2 * width))
    assert manager._uniform_sp_buckets() == candidates - {2 * width}
    if width > 1:
        with patch.object(spec, "uses_dynamic_speculative_decoding", lambda: True):
            assert not manager._uniform_sp_buckets()
        with patch.object(spec, "enable_adaptive_verification", True):
            assert not manager._uniform_sp_buckets()
    parallel.data_parallel_size = 2
    assert not manager._uniform_sp_buckets()
    parallel.data_parallel_size = 1
    manager.varlen_decode = True
    assert not manager._uniform_sp_buckets()


def test_sp_capture_requires_padding_and_records_success_only(monkeypatch):
    original = MagicMock(return_value="stock")
    original.try_owner_sp_decode.side_effect = [None, "owner"]
    wrapper = aclgraph_utils.ModelWithContext(original)
    wrapper.sp_decode_tokens = frozenset({4})
    ctx = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.NONE, is_padding=torch.zeros(2, dtype=torch.bool))
    extra = SimpleNamespace(num_tokens=4)
    monkeypatch.setattr(aclgraph_utils, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(aclgraph_utils, "_EXTRA_CTX", extra)
    monkeypatch.setattr(torch.npu, "is_current_stream_capturing", lambda: True)
    assert wrapper() == "stock"
    ctx.is_padding = torch.zeros(4, dtype=torch.bool)
    assert wrapper() == "stock"
    assert not wrapper.captured_sp_tokens
    assert wrapper() == "owner"
    assert wrapper.captured_sp_tokens == {4}
    extra.num_tokens = 1
    ctx.is_padding = torch.zeros(1, dtype=torch.bool)
    assert wrapper() == "stock"


@pytest.mark.parametrize("rank", [0, 1, 3])
def test_owner_sp_routes_only_local_rows_and_gathers_residual(monkeypatch, rank):
    states = torch.arange(1, 9, dtype=torch.bfloat16).view(2, 4)
    ctx = SimpleNamespace(
        is_draft_model=False,
        in_profile_run=False,
        num_tokens=2,
        padded_num_tokens=4,
        moe_comm_type=MoECommType.MC2,
        mc2_mask=torch.tensor([True, True, False, False]),
    )
    mc2 = SimpleNamespace(token_dispatcher=SimpleNamespace(global_bs=0))
    monkeypatch.setattr(deepseek_mtp, "get_moe_comm_method", lambda *args: mc2)
    monkeypatch.setattr(deepseek_mtp, "get_tp_group", lambda: SimpleNamespace(rank_in_group=rank, world_size=4))
    monkeypatch.setattr(deepseek_mtp, "_EXTRA_CTX", ctx)

    def reduce(x):
        # A poisoned non-owner replica must never enter the residual or the MLP.
        out = torch.full_like(x, float("nan"))
        if rank < len(x):
            out[rank] = 2 * x[rank]
        return out

    def local(x):
        return x[rank : rank + 1] if rank < len(x) else torch.zeros_like(x[:1])

    def gather(shard, dim):
        assert dim == 0
        if shard.shape[1] == 4:
            full = 12 * states + 1
        else:
            full = torch.cat((36 * states + 4, 36 * states + 3), dim=-1)
        if rank < len(states):
            torch.testing.assert_close(shard, local(full))
        return torch.cat((full, torch.full_like(full, float("nan"))))

    monkeypatch.setattr(deepseek_mtp, "tensor_model_parallel_all_reduce", reduce)
    monkeypatch.setattr(deepseek_mtp, "tensor_model_parallel_all_gather", gather)
    dense = MagicMock(use_mha=False, use_sequence_parallel_moe=False, return_value=(states, states))
    runner = MagicMock(
        spec=AscendMoERunner,
        is_internal_router=True,
        routed_input_transform=None,
        routed_output_transform=None,
        _megamoe_shared_expert_fused=False,
        moe_config=object(),
    )
    runner.ascend_shared_experts = SimpleNamespace(
        multistream_overlap=True, parallel_mode=lambda: SharedExpertParallelMode.SEQUENCE_PARALLEL_ONLY
    )
    routed = []

    def experts(x, already_sequence_parallel):
        assert already_sequence_parallel
        routed.append(x)
        return x + 1

    def layer():
        return SimpleNamespace(
            use_mha=False,
            use_sequence_parallel_moe=True,
            mlp=MagicMock(experts=runner, side_effect=experts),
            input_layernorm=lambda x, r: (x + r, x + r),
            self_attn=MagicMock(
                side_effect=lambda positions, x, scaling: x, o_proj=SimpleNamespace(reduce_results=False)
            ),
            post_attention_layernorm=lambda x, r: (x + r, x + r),
        )

    model = AscendGlmMoeDsaForCausalLM.__new__(AscendGlmMoeDsaForCausalLM)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(first_k_dense_replace=1)
    model.model = SimpleNamespace(
        embed_input_ids=lambda _: states,
        layers=[dense, layer(), layer()],
        aux_hidden_state_layers=(),
        norm=lambda x, r: (x + r, r),
    )
    ids = torch.arange(2)
    result = model.try_owner_sp_decode(ids, ids)
    torch.testing.assert_close(routed[0], local(6 * states))
    # The mock MLP adds one even on padding ranks. Its residual stays local.
    expected = local(36 * states + 3) if rank < len(states) else torch.ones_like(states[:1])
    torch.testing.assert_close(routed[1], expected)
    torch.testing.assert_close(result, 72 * states + 7)

    dense.reset_mock()
    # All incompatible cases fall back before the first dense-layer collective.
    for obj, field, bad in [
        (ctx, "mc2_mask", torch.ones(2, dtype=torch.bool)),
        (ctx, "is_draft_model", True),
        (mc2.token_dispatcher, "global_bs", 4),
        (model.model.layers[-1].self_attn.o_proj, "reduce_results", True),
    ]:
        with patch.object(obj, field, bad):
            assert model.try_owner_sp_decode(ids, ids) is None
    dense.assert_not_called()
