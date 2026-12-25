# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.ascend_config import AscendConfig
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.distributed.expert_transfer.dspark_expert_pool import DSparkExpertPool
from vllm_ascend.models.deepseek_v41 import model as model_module
from vllm_ascend.models.deepseek_v41 import non_bos_expert_guard as guard_module
from vllm_ascend.models.deepseek_v41.decoder_replay_layers import AscendDecoderReplayLayers
from vllm_ascend.ops.fused_moe import prepare_finalize as prepare_module
from vllm_ascend.ops.fused_moe import routed_experts as routed_module
from vllm_ascend.ops.fused_moe.router import fused_topk_router as router_module
from vllm_ascend.ops.fused_moe.router.grouped_topk_router import AscendGroupedTopKRouter


def _cfg(**overrides):
    defaults = dict(num_hidden_layers=40, n_routed_experts=384, scoring_func="sqrtsoftplus", bos_token_id=0)
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _bias_for(layer_idx: int, *, drift: float = 0.0) -> torch.Tensor:
    bias = torch.zeros(384, dtype=torch.bfloat16)
    for eid, val in guard_module.DSV41_1214_NON_BOS_GUARD_SPEC.get(layer_idx, ()):
        bias[eid] = val + drift
    return bias


def _layer(layer_idx: int, *, bias=None, bias_vl=None, is_draft: bool = False):
    router = router_module.AscendFusedTopKRouter(
        top_k=6,
        global_num_experts=384,
        scoring_func="sqrtsoftplus",
        routed_scaling_factor=1.5,
        e_score_correction_bias=_bias_for(layer_idx) if bias is None else bias,
        bias_vl=bias_vl,
    )
    mlp = SimpleNamespace(
        is_draft_layer=is_draft,
        n_routed_experts=128 if is_draft else 384,
        experts=SimpleNamespace(router=router),
    )
    return SimpleNamespace(layer_idx=layer_idx, mlp=mlp)


def test_default_off_1214_table_reload_and_rejections():
    assert AscendConfig(sparse_kv_offload_config=SimpleNamespace(enabled=False)).enable_non_bos_expert_guard is False
    spec = guard_module.DSV41_1214_NON_BOS_GUARD_SPEC
    assert len(spec) == 19
    assert sum(len(v) for v in spec.values()) == 22
    assert 36 not in spec

    layers = [_layer(i, bias_vl=_bias_for(i)) for i in range(40)] + [_layer(37, is_draft=True)]
    assert guard_module.configure_dsv41_non_bos_expert_guard(_cfg(), layers, enabled=False) == 0
    assert all(layer.mlp.experts.router.e_score_correction_bias_non_bos is None for layer in layers)

    assert guard_module.configure_dsv41_non_bos_expert_guard(_cfg(), layers, enabled=True) == 19
    assert layers[36].mlp.experts.router.e_score_correction_bias_non_bos is None
    assert layers[40].mlp.experts.router.e_score_correction_bias_non_bos is None
    r37 = layers[37].mlp.experts.router
    assert r37.e_score_correction_bias_non_bos[290].item() == pytest.approx(
        guard_module.DSV41_NON_BOS_GUARD_MASK_VALUE, abs=32.0
    )
    assert r37.bias_vl_non_bos[290].item() == pytest.approx(guard_module.DSV41_NON_BOS_GUARD_MASK_VALUE, abs=32.0)
    assert r37.e_score_correction_bias[290].item() == pytest.approx(37.75, abs=0.25)

    # Weight reload onto mismatched 1017-like weights clears stale masks cleanly.
    layers[37].mlp.experts.router.e_score_correction_bias = _bias_for(37, drift=-30.0)
    assert guard_module.configure_dsv41_non_bos_expert_guard(_cfg(), layers, enabled=True) == 0
    assert all(layer.mlp.experts.router.e_score_correction_bias_non_bos is None for layer in layers)

    # Missing bias on any guarded layer fails fingerprint (no silent skip).
    missing = _layer(15)
    missing.mlp.experts.router.e_score_correction_bias = None
    valid = _layer(37)
    assert guard_module.configure_dsv41_non_bos_expert_guard(_cfg(), [missing, valid], enabled=True) == 0
    assert valid.mlp.experts.router.e_score_correction_bias_non_bos is None

    # Non-fused router (e.g. 310P / CustomRoutingRouter) fails fast instead of silent bypass.
    grouped = AscendGroupedTopKRouter(
        top_k=6,
        global_num_experts=384,
        num_expert_group=1,
        topk_group=1,
        scoring_func="sqrtsoftplus",
        e_score_correction_bias=_bias_for(37),
    )
    bad_layer = SimpleNamespace(
        layer_idx=37,
        mlp=SimpleNamespace(is_draft_layer=False, n_routed_experts=384, experts=SimpleNamespace(router=grouped)),
    )
    with pytest.raises(RuntimeError, match="does not support DeepSeek-V4.1 non-BOS expert guard"):
        guard_module.configure_dsv41_non_bos_expert_guard(_cfg(), [bad_layer], enabled=True)


@pytest.mark.parametrize("peer_vote,expected_layers", [(0, 0), (1, 2)])
def test_pp_unanimous_fingerprint_sync(monkeypatch, peer_vote, expected_layers):
    fake_group = SimpleNamespace(world_size=2, cpu_group="pp_cpu")
    monkeypatch.setattr(guard_module, "get_pp_group", lambda: fake_group)
    monkeypatch.setattr(torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)

    def fake_all_reduce(tensor, op, group):
        assert op == torch.distributed.ReduceOp.MIN and group == "pp_cpu"
        tensor.fill_(min(int(tensor.item()), peer_vote))

    monkeypatch.setattr(torch.distributed, "all_reduce", fake_all_reduce)
    assert guard_module.configure_dsv41_non_bos_expert_guard(_cfg(), [_layer(15), _layer(37)], enabled=True) == (
        expected_layers
    )


def test_a5_mega_gate_dspark_pool_and_text_only_shared_buffer(monkeypatch):
    ctx = SimpleNamespace(in_profile_run=False, moe_comm_type=MoECommType.FUSED_MC2)
    monkeypatch.setattr(routed_module, "_EXTRA_CTX", ctx)
    monkeypatch.setattr(routed_module, "get_moe_comm_type_for_layer", lambda *_: MoECommType.FUSED_MC2)
    backend = SimpleNamespace(supports_mega_gate=lambda *args: True)

    r_guarded = _layer(37).mlp.experts.router
    r_guarded.configure_non_bos_expert_guard((290,))
    r_unguarded = _layer(36).mlp.experts.router
    for router, expected in ((r_guarded, False), (r_unguarded, True)):
        experts = object.__new__(routed_module.AscendRoutedExperts)
        torch.nn.Module.__init__(experts)
        experts.mix_placement = False
        experts.router = router
        experts.layer_name = "layers.37.mlp.experts"
        assert experts.can_use_mega_gate(backend, gate=object(), hidden_states=torch.zeros(2, 16)) is expected

    seen_bias: list[torch.Tensor] = []

    def _fake_route_experts(logits, roles, bias, *a, **kw):
        seen_bias.append(bias)
        return torch.zeros(2, 6), torch.zeros(2, 6, dtype=torch.int32)

    monkeypatch.setattr(
        "vllm_ascend.distributed.expert_transfer.dspark_expert_pool.route_experts",
        _fake_route_experts,
    )
    pool = object.__new__(DSparkExpertPool)
    pool.num_rows, pool.workspace_rows, pool.workspaces, pool.suffix_experts = 2, 4, {}, 1
    pool.roles = torch.zeros(4, dtype=torch.int32)
    pool.route(r_guarded, torch.zeros(2, 384, dtype=torch.float32))
    assert torch.equal(seen_bias[0], r_guarded.e_score_correction_bias_non_bos.float())

    model = object.__new__(model_module.DeepseekV41Model)
    torch.nn.Module.__init__(model)
    model.config = _cfg()
    model.device = torch.device("cpu")
    model.start_layer, model.decoder_replay_start, model.end_layer = 0, 20, 40
    model._enable_non_bos_expert_guard = True
    model.layers = [_layer(i, bias_vl=None) for i in range(40)]
    vllm_cfg = SimpleNamespace(
        parallel_config=SimpleNamespace(
            data_parallel_size=2, prefill_context_parallel_size=1, tensor_parallel_size=1, use_ubatching=False
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=16),
    )
    monkeypatch.setattr(model_module, "select_moe_comm_method", lambda *_: MoECommType.ALLGATHER)
    model._init_routing_input_ids_cache(vllm_cfg)
    assert model.layers[15].mlp.experts.router.is_routing_input_ids_producer is True
    assert (
        model.layers[18].mlp.experts.router.routing_input_ids_buffer
        is model.layers[15].mlp.experts.router.routing_input_ids_buffer
    )
    assert model.layers[17].mlp.experts.router.routing_input_ids_buffer is None
    assert model.layers[20].mlp.experts.router.is_routing_input_ids_producer is True
    assert (
        model.layers[37].mlp.experts.router.routing_input_ids_buffer
        is model.layers[20].mlp.experts.router.routing_input_ids_buffer
    )
    assert model.layers[36].mlp.experts.router.routing_input_ids_buffer is None


def test_router_single_kernel_fallback_and_gating_map(monkeypatch):
    logits = torch.zeros(4, 384, dtype=torch.bfloat16)
    bias = _bias_for(37)
    bias_vl = _bias_for(37)
    bias_vl[10] = 20.0
    input_ids = torch.tensor([0, 42, router_module.DEEPSEEK_V4_IMAGE_SENTINEL_BASE_ID, -1], dtype=torch.int32)
    recorded = []

    def fake_kernel(**kwargs):
        recorded.append(kwargs)
        w, idx = router_module.select_deepseek_v4_vision_experts(
            router_logits=kwargs["x"],
            input_ids=kwargs["input_ids"],
            tid2eid=kwargs["tid2eid"],
            bias_vl=kwargs["bias_vl"],
            text_bias=kwargs["bias"],
            top_k=kwargs["k"],
            renormalize=True,
            routed_scaling_factor=kwargs["routed_scaling_factor"],
            image_sentinel_lo=kwargs["image_sentinel_lo"],
            bias_alt=kwargs.get("bias_alt"),
            alt_token_id=kwargs.get("alt_token_id", -1),
        )
        return w, idx.to(torch.int32), None

    monkeypatch.setattr(router_module.torch.ops._C_ascend, "moe_gating_top_k_hash", fake_kernel, raising=False)
    monkeypatch.setattr(
        router_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2)
    )
    router = _layer(37, bias=bias, bias_vl=bias_vl).mlp.experts.router
    router.configure_non_bos_expert_guard((290,))
    _, ids_fused = router._compute_native_routing(
        logits, logits, torch.int32, input_ids=input_ids, input_ids_are_local=True
    )
    assert len(recorded) == 1 and recorded[0]["alt_token_id"] == 0 and recorded[0]["bias_alt"] is bias
    assert 290 in ids_fused[0].tolist()
    assert 290 not in ids_fused[1].tolist() and 290 not in ids_fused[2].tolist() and 290 not in ids_fused[3].tolist()
    assert 10 in ids_fused[2].tolist()

    monkeypatch.setattr(
        router_module, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType._310P)
    )
    _, ids_fallback = router._compute_native_routing(
        logits, logits, torch.int32, input_ids=input_ids, input_ids_are_local=True
    )
    assert torch.equal(ids_fallback, ids_fused)

    text_router = _layer(37, bias=bias, bias_vl=None).mlp.experts.router
    text_router.eplb_state = SimpleNamespace()
    monkeypatch.setattr(router_module, "enable_custom_op", lambda: True)
    assert text_router._can_fuse_gating_map() is True
    text_router.configure_non_bos_expert_guard((290,))
    assert text_router._can_fuse_gating_map() is False
    _, ids_text_fb = text_router._compute_native_routing(
        logits, logits, torch.int32, input_ids=input_ids, input_ids_are_local=True
    )
    assert 290 in ids_text_fb[0].tolist() and 290 not in ids_text_fb[1].tolist() and 290 not in ids_text_fb[3].tolist()
    text_router.clear_non_bos_expert_guard()
    assert text_router._can_fuse_gating_map() is True


def test_all_padding_sites_preserve_bos_and_eplb_masks(monkeypatch):
    ctx = SimpleNamespace(max_tokens_across_dp=4, max_tokens_across_pcp=8, padded_num_tokens=4)
    monkeypatch.setattr(prepare_module, "_EXTRA_CTX", ctx)
    gather = lambda tensor, dim=0: torch.cat((tensor, tensor), dim=dim)
    monkeypatch.setattr(prepare_module, "get_pcp_group", lambda: SimpleNamespace(all_gather=gather))

    ag = prepare_module.PrepareAndFinalizeWithAllGather(
        SimpleNamespace(is_sequence_parallel=False, dp_size=2, pcp_size=1, dp_group=SimpleNamespace(all_gather=gather))
    )
    ag.num_tokens = 2
    assert ag.all_gather_input_ids(torch.tensor([0, 7], dtype=torch.int32)).tolist() == [0, 7, -1, -1, 0, 7, -1, -1]
    assert ag.all_gather_eplb_mask(torch.tensor([True, True], dtype=torch.bool)).tolist() == [
        True,
        True,
        False,
        False,
        True,
        True,
        False,
        False,
    ]

    a2a = object.__new__(prepare_module.PrepareAndFinalizeWithAll2All)
    a2a.moe_config = SimpleNamespace(tp_size=4, tp_rank=3)
    a2a.tp_size, a2a.tp_rank, a2a.replace_allreduce, a2a.num_tokens = 4, 3, False, 2
    assert a2a.pad_and_split_input_ids(torch.tensor([0, 7], dtype=torch.int32)).tolist() == [-1]
    assert a2a.pad_and_split_input_ids(torch.tensor([True, False], dtype=torch.bool)).tolist() == [False]

    mc2 = object.__new__(prepare_module.PrepareAndFinalizeWithMC2)
    mc2.moe_config = SimpleNamespace(tp_size=2, tp_rank=1)
    mc2.tp_size, mc2.tp_rank, mc2.replace_allreduce, mc2.num_tokens = 2, 1, False, 2
    assert mc2.pad_and_split_input_ids(torch.tensor([0, 7], dtype=torch.int32)).tolist() == [-1, -1]
    assert mc2.pad_and_split_input_ids(torch.tensor([True, True], dtype=torch.bool)).tolist() == [False, False]

    # Exercise real AscendDecoderReplayLayers.__call__ padding on index 3 (input_ids).
    seen: list[tuple[torch.Tensor, ...]] = []

    def _capture_run_layers(*args):
        seen.append(args)
        return torch.zeros(4, 2), torch.zeros(4, 2)

    replay = object.__new__(AscendDecoderReplayLayers)
    replay.context_factory = nullcontext
    replay.write_batch_kv = None
    replay.row_buffers = ()
    replay.output_row_buffers = ()
    replay.skip_decoder = False
    replay.use_replay = False
    replay.sequence_parallel = False
    replay.rows = torch.tensor([0, 1])
    replay.num_actual_rows = 2
    replay.num_padded_rows = 4
    replay.run_layers = _capture_run_layers
    replay(torch.ones(2, 2), torch.ones(2, 2), torch.tensor([0, 1]), torch.tensor([0, 7]))
    assert seen[0][2].tolist() == [0, 1, 0, 0]
    assert seen[0][3].tolist() == [0, 7, -1, -1]
