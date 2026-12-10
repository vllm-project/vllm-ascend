import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import CUDAGraphMode

from vllm_ascend import ascend_forward_context as afc
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.quantization.quant_type import QuantType


@pytest.fixture(autouse=True)
def reset_mc2_tokens_capacity(monkeypatch):
    monkeypatch.setattr(afc, "_mc2_tokens_capacity", None)
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_prefill_mc2=False, enable_fused_mc2=0, megamoe_shared_expert_fusion=False),
    )


def _make_vllm_config(
    *,
    enable_expert_parallel: bool = True,
    world_size: int = 8,
    pipeline_parallel_size: int = 1,
    tensor_parallel_size: int = 1,
    num_experts: int = 128,
    quant_type: str | None = None,
    top_k_experts: int = 1,
    num_experts_per_tok: int | None = None,
    cudagraph_capture_sizes: list[int] | None = None,
    max_cudagraph_capture_size: int = 0,
    max_num_batched_tokens: int = 0,
    hidden_size: int = 2048,
    kv_connector: str | None = None,
    kv_role: str | None = None,
    recompute_scheduler_enable: bool = False,
):
    hf_text_config_attrs: dict[str, object] = {"top_k_experts": top_k_experts}
    if quant_type is not None:
        hf_text_config_attrs["quantize"] = quant_type
    if num_experts_per_tok is not None:
        hf_text_config_attrs["num_experts_per_tok"] = num_experts_per_tok
    hf_text_config_attrs["hidden_size"] = hidden_size

    model_config = SimpleNamespace(
        enforce_eager=True,
        hf_text_config=SimpleNamespace(**hf_text_config_attrs),
        get_num_experts=lambda: num_experts,
    )
    parallel_config = SimpleNamespace(
        enable_expert_parallel=enable_expert_parallel,
        world_size_across_dp=world_size,
        pipeline_parallel_size=pipeline_parallel_size,
        tensor_parallel_size=tensor_parallel_size,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    compilation_config = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.NONE,
        cudagraph_capture_sizes=cudagraph_capture_sizes or [],
        max_cudagraph_capture_size=max_cudagraph_capture_size,
    )
    compilation_config.decode_cudagraph_capture_request_sizes = None
    kv_transfer_config = (
        SimpleNamespace(kv_connector=kv_connector, kv_role=kv_role)
        if kv_connector is not None or kv_role is not None
        else None
    )
    return SimpleNamespace(
        model_config=model_config,
        parallel_config=parallel_config,
        compilation_config=compilation_config,
        scheduler_config=SimpleNamespace(
            max_num_batched_tokens=max_num_batched_tokens,
            recompute_scheduler_enable=recompute_scheduler_enable,
        ),
        kv_transfer_config=kv_transfer_config,
    )


def _patch_select_moe_comm_method_deps(
    monkeypatch,
    *,
    device_type,
    capacity: int = 128,
    ep_world_size: int = 8,
    enable_fused_mc2: int = 0,
    deepgemm_mega_moe: bool = False,
    is_moe: bool = True,
):
    monkeypatch.setattr(afc, "is_moe_model", lambda _: is_moe)
    monkeypatch.setattr(afc, "get_mc2_tokens_capacity", lambda: capacity)
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(
        afc, "get_ep_group", lambda: SimpleNamespace(world_size=ep_world_size, _deepgemm_supported=deepgemm_mega_moe)
    )
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_fused_mc2=enable_fused_mc2),
    )


def test_deepseek_v4_forward_passes_input_ids_to_layers(monkeypatch):
    from vllm.forward_context import ForwardContext, override_forward_context

    from vllm_ascend.models.deepseek_v4 import model as deepseek_v4

    monkeypatch.setattr(
        deepseek_v4,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )

    layer = MagicMock()
    layer.layer_idx = 0
    layer.side_effect = lambda _positions, hidden_states, *_args, **_kwargs: (hidden_states, None)
    model = SimpleNamespace(
        hc_mult=1,
        use_sequence_parallel_moe=False,
        layers=[layer],
        start_layer=0,
        end_layer=1,
        aux_hidden_state_layers=set(),
        _needs_mtp_hidden_states=True,
        _mtp_hidden_buffer=torch.empty(3, 4),
        hc_head=lambda hidden_states, *_: hidden_states.squeeze(1),
        hc_head_fn=None,
        hc_head_scale=None,
        hc_head_base=None,
        norm=lambda hidden_states: hidden_states,
    )
    input_ids = torch.tensor([11, 22, 33])
    forward_context = ForwardContext(
        no_compile_layers={},
        attn_metadata={},
        slot_mapping={},
        additional_kwargs={},
    )

    with override_forward_context(forward_context):
        deepseek_v4.DeepseekV4Model.forward(
            model,
            input_ids,
            positions=torch.arange(input_ids.numel()),
            intermediate_tensors=None,
            inputs_embeds=torch.randn(input_ids.numel(), 4),
        )

    assert layer.call_args.kwargs["input_ids"] is input_ids
    assert "input_ids" not in forward_context.additional_kwargs


def test_set_mc2_tokens_capacity_without_cudagraph_aligns_per_tp_rank():
    vllm_config = _make_vllm_config(tensor_parallel_size=6)

    afc.set_mc2_tokens_capacity(vllm_config, max_num_reqs=200, uniform_decode_query_len=3)

    assert afc.get_mc2_tokens_capacity() == 600


def test_set_mc2_tokens_capacity_with_cudagraph_uses_capture_size_and_aligns(monkeypatch):
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(
            enable_prefill_mc2=False,
            enable_fused_mc2=0,
            scheduler_config=SimpleNamespace(recompute_scheduler_enable=True),
        ),
    )
    vllm_config = _make_vllm_config(
        tensor_parallel_size=8,
        cudagraph_capture_sizes=[1, 2],
        max_cudagraph_capture_size=257,
        kv_role="kv_consumer",
    )

    afc.set_mc2_tokens_capacity(vllm_config, max_num_reqs=16, uniform_decode_query_len=1)

    assert afc.get_mc2_tokens_capacity() == 264


def test_set_mc2_tokens_capacity_prefill_mc2_uses_max_num_batched_tokens(monkeypatch):
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_prefill_mc2=True, enable_fused_mc2=0),
    )
    vllm_config = _make_vllm_config(tensor_parallel_size=8, max_num_batched_tokens=513)

    afc.set_mc2_tokens_capacity(vllm_config, max_num_reqs=16, uniform_decode_query_len=1)

    assert afc.get_mc2_tokens_capacity() == 520


@pytest.mark.parametrize(
    "prefill_tokens,decode_sizes,query_lens,token_cap,tp_size,expected",
    [
        (16, [1, 2, 3, 4], {4: 1024}, None, 2, 16),
        (16, [1, 2, 3, 4], {4: 256}, None, 2, 16),
        (8, [1, 4, 16], {4: 16}, None, 2, 64),
        (8, [1, 4, 16], {4: 16}, 20, 2, 20),
        (8, [1, 4, 16], {1: 16, 4: 3}, None, 2, 16),
        (17, [1, 2], {4: 16}, None, 6, 18),
        (4096, [1, 2], {4: 16}, None, 2, 1024),
    ],
)
def test_mc2_capacity_excludes_independent_draft_capture_grid(
    monkeypatch, prefill_tokens, decode_sizes, query_lens, token_cap, tp_size, expected
):
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _: False)
    vllm_config = _make_vllm_config(
        tensor_parallel_size=tp_size,
        cudagraph_capture_sizes=[4, 8, 12, 16, 1024],
        max_cudagraph_capture_size=1024,
        max_num_batched_tokens=8192,
    )
    compilation_config = vllm_config.compilation_config
    compilation_config.decode_cudagraph_capture_request_sizes = decode_sizes
    compilation_config.max_decode_cudagraph_capture_tokens = token_cap
    compilation_config.max_prefill_cudagraph_capture_tokens = prefill_tokens
    vllm_config.get_decode_cudagraph_query_lens = lambda _: query_lens
    original_sizes = compilation_config.cudagraph_capture_sizes.copy()

    afc.set_mc2_tokens_capacity(vllm_config, max_num_reqs=1024, uniform_decode_query_len=4)

    assert afc.get_mc2_tokens_capacity() == expected
    assert compilation_config.cudagraph_capture_sizes == original_sizes
    assert compilation_config.max_cudagraph_capture_size == 1024
    assert compilation_config.decode_cudagraph_capture_request_sizes == decode_sizes
    if expected == 16:
        assert afc._select_fused_or_capacity_moe_comm_method(16, vllm_config, expected) == MoECommType.MC2
        assert afc._select_fused_or_capacity_moe_comm_method(1024, vllm_config, expected) == MoECommType.ALLTOALL


def test_is_decode_only_node_false_without_kv_transfer():
    assert afc._is_decode_only_node(_make_vllm_config()) is False


def test_is_decode_only_node_true_for_decode_bench_connector(monkeypatch):
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(
            enable_fused_mc2=0,
            scheduler_config=SimpleNamespace(recompute_scheduler_enable=True),
        ),
    )
    vllm_config = _make_vllm_config(kv_connector="DecodeBenchConnector", kv_role="kv_both")

    assert afc._is_decode_only_node(vllm_config) is True


def test_is_decode_only_node_true_for_kv_consumer(monkeypatch):
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(
            enable_fused_mc2=0,
            scheduler_config=SimpleNamespace(recompute_scheduler_enable=True),
        ),
    )
    vllm_config = _make_vllm_config(kv_role="kv_consumer")

    assert afc._is_decode_only_node(vllm_config) is True


def test_is_decode_only_node_false_without_recompute_scheduler(monkeypatch):
    # With recompute scheduling disabled, prefill runs locally on the
    # decode node, so it is not a decode-only node.
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(
            enable_fused_mc2=0,
            scheduler_config=SimpleNamespace(recompute_scheduler_enable=False),
        ),
    )
    vllm_config = _make_vllm_config(
        kv_connector="DecodeBenchConnector",
        kv_role="kv_both",
        recompute_scheduler_enable=False,
    )

    assert afc._is_decode_only_node(vllm_config) is False


def test_select_moe_comm_method_returns_none_for_non_moe(monkeypatch):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        is_moe=False,
    )

    assert afc.select_moe_comm_method(16, _make_vllm_config()) is None


@pytest.mark.parametrize(
    ("enable_expert_parallel", "ep_world_size"),
    [
        (False, 8),
        (True, 1),
    ],
)
def test_select_moe_comm_method_uses_allgather_without_effective_expert_parallel(
    monkeypatch,
    enable_expert_parallel,
    ep_world_size,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        ep_world_size=ep_world_size,
    )
    vllm_config = _make_vllm_config(enable_expert_parallel=enable_expert_parallel)

    assert afc.select_moe_comm_method(16, vllm_config) == MoECommType.ALLGATHER


@pytest.mark.parametrize("tokens", [16, 256])
def test_select_moe_comm_method_uses_deepgemm_across_mc2_threshold(monkeypatch, tokens):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A5,
        deepgemm_mega_moe=True,
    )
    config = _make_vllm_config()
    config.kernel_config = SimpleNamespace(moe_backend="deep_gemm_mega_moe")
    assert afc.select_moe_comm_method(tokens, config) == MoECommType.FUSED_MC2


@pytest.mark.parametrize(
    ("num_tokens", "expected"),
    [
        (128, MoECommType.MC2),
        (129, MoECommType.ALLGATHER),
    ],
)
def test_select_moe_comm_method_a2_uses_mc2_within_capacity(monkeypatch, num_tokens, expected):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A2,
        capacity=128,
        ep_world_size=16,
    )
    vllm_config = _make_vllm_config(world_size=16, num_experts=128)

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "ep_world_size", "expected"),
    [
        (128, 8, MoECommType.FUSED_MC2),
        (4097, 8, MoECommType.FUSED_MC2),
        (128, 128, MoECommType.MC2),
        (4097, 128, MoECommType.ALLGATHER),
    ],
)
def test_select_moe_comm_method_a2_enable_fused_mc2(
    monkeypatch,
    num_tokens,
    ep_world_size,
    expected,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A2,
        capacity=128,
        ep_world_size=ep_world_size,
        enable_fused_mc2=1,
    )
    vllm_config = _make_vllm_config(world_size=ep_world_size, num_experts=128, quant_type="w4a8")

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


@pytest.mark.parametrize("cann_megamoe_available", [True, False])
def test_select_moe_comm_method_a2_cann_megamoe_selection(monkeypatch, cann_megamoe_available):
    # EP=48 is above the plain dispatch_ffn_combine bound (32), so only the
    # MegaMoe capability branch can select FUSED_MC2 here.
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A2,
        capacity=128,
        ep_world_size=48,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _: cann_megamoe_available)
    vllm_config = _make_vllm_config(world_size=48, num_experts=128, quant_type="w4a8")

    expected = MoECommType.FUSED_MC2 if cann_megamoe_available else MoECommType.ALLGATHER
    assert afc.select_moe_comm_method(4097, vllm_config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "ep_world_size", "expected"),
    [
        (128, 8, MoECommType.FUSED_MC2),
        (128, 128, MoECommType.MC2),
        (4097, 8, MoECommType.FUSED_MC2),
        (4097, 128, MoECommType.ALLTOALL),
    ],
)
def test_select_moe_comm_method_a3_enable_fused_mc2_mode_1(
    monkeypatch,
    num_tokens,
    ep_world_size,
    expected,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        capacity=128,
        ep_world_size=ep_world_size,
        enable_fused_mc2=1,
    )

    vllm_config = _make_vllm_config(quant_type="w4a8")

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "expected"),
    [
        (128, MoECommType.MC2),
        (129, MoECommType.ALLTOALL),
    ],
)
def test_select_moe_comm_method_a3_without_fused_mc2(
    monkeypatch,
    num_tokens,
    expected,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        capacity=128,
    )
    vllm_config = _make_vllm_config()

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "ep_world_size", "expected"),
    [
        (128, 8, MoECommType.FUSED_MC2),
    ],
)
def test_select_moe_comm_method_a3_quant_w4a16(
    monkeypatch,
    num_tokens,
    ep_world_size,
    expected,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        capacity=128,
        ep_world_size=ep_world_size,
        enable_fused_mc2=1,
    )

    vllm_config = _make_vllm_config(quant_type="w4a16")

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "ep_world_size", "expected"),
    [
        (128, 8, MoECommType.FUSED_MC2),
    ],
)
def test_select_moe_comm_method_a3_quant_w4a8(
    monkeypatch,
    num_tokens,
    ep_world_size,
    expected,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        capacity=128,
        ep_world_size=ep_world_size,
        enable_fused_mc2=1,
    )

    vllm_config = _make_vllm_config(quant_type="w4a8")

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "ep_world_size", "expected"),
    [
        (128, 8, MoECommType.FUSED_MC2),
    ],
)
def test_select_moe_comm_method_a3_quant_w8a8(
    monkeypatch,
    num_tokens,
    ep_world_size,
    expected,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        capacity=128,
        ep_world_size=ep_world_size,
        enable_fused_mc2=1,
    )

    vllm_config = _make_vllm_config(quant_type="w8a8")

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "ep_world_size", "expected"),
    [
        (128, 8, MoECommType.FUSED_MC2),
    ],
)
def test_select_moe_comm_method_a3_mc2_invalid_hidden_size(
    monkeypatch,
    num_tokens,
    ep_world_size,
    expected,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        capacity=128,
        ep_world_size=ep_world_size,
        enable_fused_mc2=1,
    )

    vllm_config = _make_vllm_config(quant_type="w4a8", hidden_size=512)

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "world_size", "top_k_experts", "expected"),
    [
        (128, 4, 2, MoECommType.MC2),
        (129, 2, 4, MoECommType.ALLGATHER),
        (129, 8, 4, MoECommType.ALLTOALL),
    ],
)
def test_select_moe_comm_method_a5(monkeypatch, num_tokens, world_size, top_k_experts, expected):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A5,
        capacity=128,
    )
    vllm_config = _make_vllm_config(world_size=world_size, top_k_experts=top_k_experts)

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


@pytest.mark.parametrize("draft", [False, True], ids=["target", "bf16_draft"])
@pytest.mark.parametrize(("tokens", "expected"), [(512, MoECommType.MC2), (513, MoECommType.ALLGATHER)])
def test_a5_kimi_k3_top_k_at_mc2_boundary(monkeypatch, draft, tokens, expected):
    _patch_select_moe_comm_method_deps(
        monkeypatch, device_type=AscendDeviceType.A5, capacity=1024, ep_world_size=4, enable_fused_mc2=int(draft)
    )
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    config = _make_vllm_config(world_size=4)
    kimi_text_config = SimpleNamespace(num_experts_per_token=4)
    if draft:
        config.speculative_config = SimpleNamespace(draft_model_config=SimpleNamespace(hf_text_config=kimi_text_config))
        monkeypatch.setattr(afc, "is_drafter_moe_model", lambda _: True)
    else:
        config.model_config.hf_text_config = kimi_text_config

    assert afc.select_moe_comm_method(tokens, config, is_draft_model=draft) is expected


@pytest.mark.parametrize("num_tokens", [128, 4096])
def test_select_moe_comm_method_a5_uses_megamoe_when_enabled(monkeypatch, num_tokens):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A5,
        capacity=128,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    vllm_config = _make_vllm_config(world_size=8, top_k_experts=8)

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == MoECommType.FUSED_MC2


@pytest.mark.parametrize("num_tokens", [128, 4096])
@pytest.mark.parametrize("draft_quant", [QuantType.NONE, QuantType.W8A8MXFP, QuantType.W4A8MXFP, QuantType.W4A4MXFP])
def test_select_moe_comm_method_a5_preserves_draft_quant_guard(monkeypatch, num_tokens, draft_quant):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A5,
        capacity=128,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    vllm_config = _make_vllm_config(world_size=8, top_k_experts=4)
    expected = MoECommType.FUSED_MC2
    if draft_quant == QuantType.NONE:
        expected = MoECommType.MC2 if num_tokens <= 128 else MoECommType.ALLTOALL
    assert (
        afc.select_moe_comm_method(num_tokens, vllm_config, is_draft_model=True, draft_moe_quant_type=draft_quant)
        == expected
    )


@pytest.mark.parametrize(
    ("draft_quant", "has_speculative_config", "expected"),
    [
        (QuantType.W8A8MXFP, False, MoECommType.FUSED_MC2),
        (QuantType.NONE, False, MoECommType.ALLTOALL),
        (QuantType.W8A8MXFP, True, MoECommType.ALLTOALL),
    ],
)
def test_select_moe_comm_method_a5_standalone_draft_quantization(
    monkeypatch, draft_quant, has_speculative_config, expected
):
    _patch_select_moe_comm_method_deps(monkeypatch, device_type=AscendDeviceType.A5, capacity=128, enable_fused_mc2=1)
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    vllm_config = _make_vllm_config(world_size=8, top_k_experts=4)
    vllm_config.model_config.draft_moe_quant_type = draft_quant
    vllm_config.speculative_config = SimpleNamespace(draft_model_config=None) if has_speculative_config else None

    assert afc.select_draft_moe_comm_routes(129, vllm_config) == (expected, {})


@pytest.mark.parametrize(
    ("num_tokens", "expected"),
    [(2048, MoECommType.MC2), (2049, MoECommType.ALLGATHER), (4096, MoECommType.ALLGATHER)],
)
def test_select_moe_comm_method_a5_unquantized_draft_four_cards_topk_ten(monkeypatch, num_tokens, expected):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A5,
        capacity=4096,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    vllm_config = _make_vllm_config(world_size=4, tensor_parallel_size=4, top_k_experts=10)

    assert afc.get_mc2_tokens_capacity() == 4096
    assert afc.get_standard_mc2_capacity(4) == 2048
    assert (
        afc.select_moe_comm_method(num_tokens, vllm_config, is_draft_model=True, draft_moe_quant_type=QuantType.NONE)
        == expected
    )


@pytest.mark.parametrize("device_type", [AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("target_is_moe", [True, False])
def test_draft_megamoe_uses_its_own_model_identity(monkeypatch, device_type, target_is_moe):
    from vllm_ascend import utils

    def model_config(is_moe):
        fields = {"num_experts": 8} if is_moe else {}
        return SimpleNamespace(hf_text_config=SimpleNamespace(to_dict=lambda: fields))

    target = _make_vllm_config()
    target.model_config = model_config(target_is_moe)
    draft = _make_vllm_config()
    draft.model_config = model_config(not target_is_moe)
    draft.speculative_config = SimpleNamespace(method="mtp", draft_model_config=draft.model_config)
    monkeypatch.setattr(utils, "_IS_MOE_MODEL", None)
    monkeypatch.setattr(utils, "_IS_DRAFTER_MOE_MODEL", None)
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    monkeypatch.setattr(afc, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=1))
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    monkeypatch.setattr(afc, "get_ep_group", lambda: SimpleNamespace(world_size=8))

    assert afc.use_cann_megamoe(target) is target_is_moe
    with afc.mrv2_draft_routing_context(draft):
        assert afc.use_cann_megamoe(target) is not target_is_moe
    assert afc.use_cann_megamoe(target) is target_is_moe


@pytest.mark.parametrize("ep_world_size", [8, 16])
@pytest.mark.parametrize("num_tokens", [128, 4096])
@pytest.mark.parametrize("cann_megamoe", [False, True])
@pytest.mark.parametrize("draft_quant", [QuantType.NONE, QuantType.W4A16, QuantType.W8A8, QuantType.W4A8])
def test_select_moe_comm_method_a2_preserves_draft_quant_guard(
    monkeypatch,
    ep_world_size,
    num_tokens,
    cann_megamoe,
    draft_quant,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A2,
        capacity=128,
        ep_world_size=ep_world_size,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _: cann_megamoe)
    monkeypatch.setattr(afc, "is_drafter_moe_model", lambda _: True)
    vllm_config = _make_vllm_config(world_size=ep_world_size, num_experts=512, quant_type="w8a8")
    vllm_config.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(get_num_experts=lambda: 128),
    )

    if draft_quant not in (QuantType.W8A8, QuantType.W4A8):
        expected = MoECommType.MC2 if (ep_world_size >= 16 and num_tokens <= 128) else MoECommType.ALLGATHER
    else:
        expected = MoECommType.FUSED_MC2

    assert (
        afc.select_moe_comm_method(
            num_tokens,
            vllm_config,
            is_draft_model=True,
            draft_moe_quant_type=draft_quant,
        )
        == expected
    )


@pytest.mark.parametrize("num_tokens", [128, 4096])
@pytest.mark.parametrize("cann_megamoe", [False, True])
@pytest.mark.parametrize("draft_quant", [QuantType.NONE, QuantType.W4A16, QuantType.W8A8, QuantType.W4A8])
def test_select_moe_comm_method_a3_preserves_draft_quant_guard(
    monkeypatch,
    num_tokens,
    cann_megamoe,
    draft_quant,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        capacity=128,
        ep_world_size=8,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _: cann_megamoe)
    vllm_config = _make_vllm_config(world_size=8, quant_type="w8a8")

    if draft_quant not in (QuantType.W8A8, QuantType.W4A8):
        expected = MoECommType.MC2 if num_tokens <= 128 else MoECommType.ALLTOALL
    else:
        expected = MoECommType.FUSED_MC2

    assert (
        afc.select_moe_comm_method(
            num_tokens,
            vllm_config,
            is_draft_model=True,
            draft_moe_quant_type=draft_quant,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("device_type", "num_tokens", "bf16_expected"),
    [
        (AscendDeviceType.A2, 128, MoECommType.MC2),
        (AscendDeviceType.A2, 129, MoECommType.ALLGATHER),
        (AscendDeviceType.A3, 128, MoECommType.MC2),
        (AscendDeviceType.A3, 129, MoECommType.ALLTOALL),
    ],
)
def test_select_draft_moe_comm_routes_mixed_quant_on_a2_and_a3(
    monkeypatch,
    device_type,
    num_tokens,
    bf16_expected,
):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=device_type,
        capacity=128,
        ep_world_size=16,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "is_drafter_moe_model", lambda _: True)
    vllm_config = _make_vllm_config(world_size=16, num_experts=128, quant_type="w8a8")
    vllm_config.speculative_config = SimpleNamespace(
        draft_model_config=SimpleNamespace(
            get_num_experts=lambda: 128,
            draft_moe_quant_types={"quantized": QuantType.W8A8, "bf16": QuantType.NONE},
        )
    )

    default_route, layer_routes = afc.select_draft_moe_comm_routes(num_tokens, vllm_config)

    assert default_route == bf16_expected
    assert layer_routes == {
        "quantized": MoECommType.FUSED_MC2,
        "bf16": bf16_expected,
    }


@pytest.mark.parametrize(("device_type", "expected"), [(AscendDeviceType.A3, False), (AscendDeviceType.A5, True)])
def test_mxfp_megamoe_weight_requirement_is_scoped_to_mrv2_draft(monkeypatch, device_type, expected):
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))

    assert not afc.draft_megamoe_requires_mxfp()
    with afc.mrv2_draft_routing_context(_make_vllm_config()):
        assert afc.draft_megamoe_requires_mxfp() is expected


def test_select_moe_comm_method_310p_uses_allgather(monkeypatch):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType._310P,
    )

    assert afc.select_moe_comm_method(128, _make_vllm_config()) == MoECommType.ALLGATHER


@pytest.mark.parametrize("model_owned", [False, True])
def test_set_ascend_forward_context_pins_current_vllm_config(monkeypatch, model_owned):
    vllm_config = _make_vllm_config()
    seen: dict[str, object] = {"config": None, "inside": False}

    @contextmanager
    def fake_set_current(config):
        seen["config"] = config
        seen["inside"] = True
        try:
            yield
        finally:
            seen["inside"] = False

    @contextmanager
    def fake_set_forward_context(**_kwargs):
        yield

    forward_context = SimpleNamespace(dp_metadata=None)

    monkeypatch.setattr(afc, "set_current_vllm_config", fake_set_current)
    monkeypatch.setattr(afc, "set_forward_context", fake_set_forward_context)
    monkeypatch.setattr(afc, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(afc, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(afc, "get_dp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(afc, "has_layer_idx", lambda _model: False)
    monkeypatch.setattr(afc, "select_moe_comm_method", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(afc, "get_mc2_mask", lambda: None)

    legacy_method = object()
    target_method = object()
    draft_method = object()
    moe_mod_name = "vllm_ascend.ops.fused_moe.moe_comm_method"
    if moe_mod_name in sys.modules:
        monkeypatch.setattr(sys.modules[moe_mod_name], "get_moe_comm_method", lambda _t: legacy_method)
    else:
        monkeypatch.setitem(sys.modules, moe_mod_name, SimpleNamespace(get_moe_comm_method=lambda _t: legacy_method))

    for expected in (target_method, draft_method, target_method):
        model = SimpleNamespace(moe_comm_methods={None: expected}) if model_owned else None
        with afc.set_ascend_forward_context(None, vllm_config, num_tokens=4, model_instance=model):
            assert seen["inside"] is True
            assert seen["config"] is vllm_config
            assert forward_context.moe_comm_method is (expected if model_owned else legacy_method)

    assert seen["inside"] is False


def test_extra_ctx_getattr_does_not_lookup_runner_state(monkeypatch):
    forward_context = SimpleNamespace(additional_kwargs={}, capturing=True)
    monkeypatch.setattr(afc, "get_forward_context", lambda: forward_context)

    assert afc._EXTRA_CTX.capturing is None
    afc._EXTRA_CTX.capturing = False
    assert forward_context.additional_kwargs["capturing"] is False


def test_extra_ctx_default_v2_hides_gpu_capturing_flag(monkeypatch):
    # GPU V2 ForwardContext has no vllm_config; Ascend extras live in
    # additional_kwargs and must not read the GPU capturing attribute.
    forward_context = SimpleNamespace(
        additional_kwargs={},
        capturing=True,
    )
    monkeypatch.setattr(afc, "get_forward_context", lambda: forward_context)

    assert afc._EXTRA_CTX.capturing is None
    afc._EXTRA_CTX.capturing = False
    assert afc._EXTRA_CTX.capturing is False
    assert forward_context.capturing is True
    assert forward_context.additional_kwargs["capturing"] is False


def test_extra_ctx_uses_additional_kwargs(monkeypatch):
    forward_context = SimpleNamespace(
        additional_kwargs={},
        capturing=True,
    )
    monkeypatch.setattr(afc, "get_forward_context", lambda: forward_context)

    assert afc._EXTRA_CTX.capturing is None
    afc._EXTRA_CTX.capturing = False
    assert afc._EXTRA_CTX.capturing is False
    assert forward_context.capturing is True
    assert forward_context.additional_kwargs["capturing"] is False


@pytest.mark.parametrize(
    "tp,pcp,dcp,tokens,requests,query,method,expected",
    [
        (1, 8, 1, 16384, 500, 2, "mtp", 3923),
        (8, 1, 1, 16384, 500, 2, "mtp", 16384),
        (3, 8, 1, 513, 16, 1, "mtp", 111),
        (1, 16, 1, 16384, 512, 4, "mtp", 3968),
        (1, 8, 1, 16384, 64, 4, "dspark", 2400),
        (1, 8, 1, 16384, 64, 4, "dflash", 2400),
        (1, 8, 8, 16384, 64, 4, "dspark", 3464),
    ],
)
@pytest.mark.parametrize("prefill_mc2", [True, False])
def test_prefill_mc2_capacity_reuses_profile_budget(
    monkeypatch, tp, pcp, dcp, tokens, requests, query, method, expected, prefill_mc2
):
    monkeypatch.setattr(
        afc, "get_ascend_config", lambda: SimpleNamespace(enable_prefill_mc2=prefill_mc2, enable_fused_mc2=1)
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _: True)
    config = _make_vllm_config(tensor_parallel_size=tp, max_num_batched_tokens=tokens)
    config.parallel_config.prefill_context_parallel_size = pcp
    config.parallel_config.decode_context_parallel_size = dcp
    config.speculative_config = SimpleNamespace(method=method, num_speculative_tokens=query - 1)
    afc.set_mc2_tokens_capacity(config, requests, query)
    assert afc.get_mc2_tokens_capacity() == expected


@pytest.mark.parametrize("pcp", [1, 8])
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("mega_moe", [False, True])
def test_decode_mc2_capacity_keeps_local_graph_and_request_budget(monkeypatch, pcp, graph, mega_moe):
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(
            enable_prefill_mc2=False, enable_fused_mc2=int(mega_moe), megamoe_shared_expert_fusion=False
        ),
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _: mega_moe)
    monkeypatch.setattr(afc, "_is_decode_only_node", lambda _: True)
    config = _make_vllm_config(
        tensor_parallel_size=8,
        max_num_batched_tokens=16384,
        cudagraph_capture_sizes=[257] if graph else [],
        max_cudagraph_capture_size=257 if graph else 0,
    )
    config.parallel_config.prefill_context_parallel_size = pcp
    config.speculative_config = SimpleNamespace(num_speculative_tokens=2)
    afc.set_mc2_tokens_capacity(config, 200, 3)
    if mega_moe:
        # MegaMoe has no per-forward fallback, so its symmetric buffer must
        # cover the scheduler-sized profile batch even on decode-only nodes.
        # PCP>1 keeps the replicated-draft bound from get_pcp_profile_num_tokens.
        expected = 16384 if pcp == 1 else 2976
    else:
        expected = 264 if graph else 600
    assert afc.get_mc2_tokens_capacity() == expected


@pytest.mark.parametrize("device_type", [AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("shared_fusion", [False, True])
def test_shared_expert_megamoe_capacity_covers_decode_profiling(monkeypatch, device_type, shared_fusion):
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(
            enable_prefill_mc2=False,
            enable_fused_mc2=1,
            megamoe_shared_expert_fusion=shared_fusion,
            scheduler_config=SimpleNamespace(recompute_scheduler_enable=True),
        ),
    )
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    monkeypatch.setattr(afc, "is_moe_model", lambda _: True)
    monkeypatch.setattr(afc, "get_ep_group", lambda: SimpleNamespace(world_size=16))
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    config = _make_vllm_config(
        tensor_parallel_size=8,
        max_num_batched_tokens=512,
        cudagraph_capture_sizes=[432],
        max_cudagraph_capture_size=432,
        kv_role="kv_consumer",
    )
    afc.set_mc2_tokens_capacity(config, 432, 1)
    # MegaMoe always sizes the symmetric buffer from the scheduler budget so
    # it covers the scheduler-sized profile batch, with or without shared
    # expert fusion.
    assert afc.get_mc2_tokens_capacity() == 512


@pytest.mark.parametrize("fused,mega_moe,expected", [(0, False, 1024), (1, False, 1024), (1, True, 32768)])
def test_prefill_mc2_capacity_keeps_per_rank_operator_limit(monkeypatch, fused, mega_moe, expected):
    monkeypatch.setattr(
        afc, "get_ascend_config", lambda: SimpleNamespace(enable_prefill_mc2=True, enable_fused_mc2=fused)
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _: mega_moe)
    config = _make_vllm_config(tensor_parallel_size=2, max_num_batched_tokens=524288)
    config.parallel_config.prefill_context_parallel_size = 8
    config.speculative_config = None
    afc.set_mc2_tokens_capacity(config, 500, 1)
    assert afc.get_mc2_tokens_capacity() == expected
