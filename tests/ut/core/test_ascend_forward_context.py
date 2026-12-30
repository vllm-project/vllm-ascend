import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from vllm.config import CUDAGraphMode, ParallelConfig
from vllm.model_executor.model_loader import utils as model_loader_utils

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
    data_parallel_size: int | None = None,
    prefill_context_parallel_size: int = 1,
    num_experts: int = 128,
    quant_type: str | None = None,
    top_k_experts: int = 1,
    num_experts_per_tok: int | None = None,
    cudagraph_capture_sizes: list[int] | None = None,
    max_cudagraph_capture_size: int = 0,
    max_num_batched_tokens: int = 0,
    max_num_seqs: int = 256,
    hidden_size: int = 2048,
    kv_connector: str | None = None,
    kv_role: str | None = None,
    recompute_scheduler_enable: bool = False,
    **parallel_overrides,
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
    resolved_dp = (
        data_parallel_size
        if data_parallel_size is not None
        else max(1, world_size // (pipeline_parallel_size * tensor_parallel_size * prefill_context_parallel_size))
    )
    parallel_config = SimpleNamespace(
        enable_expert_parallel=enable_expert_parallel,
        world_size_across_dp=world_size,
        pipeline_parallel_size=pipeline_parallel_size,
        tensor_parallel_size=tensor_parallel_size,
        data_parallel_size=resolved_dp,
        prefill_context_parallel_size=prefill_context_parallel_size,
        decode_context_parallel_size=1,
        **parallel_overrides,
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
            max_num_seqs=max_num_seqs,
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
    ep_ranks: list[int] | None = None,
    ep_rank_in_group: int = 0,
    enable_fused_mc2: int = 0,
    megamoe_shared_expert_fusion: bool = False,
    deepgemm_mega_moe: bool = False,
    is_moe: bool = True,
    **ascend_overrides,
):
    monkeypatch.setattr(afc, "is_moe_model", lambda _: is_moe)
    monkeypatch.setattr(afc, "get_mc2_tokens_capacity", lambda: capacity)
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: get_hardware_profile(device_type))
    resolved_ranks = list(range(ep_world_size)) if ep_ranks is None else ep_ranks
    monkeypatch.setattr(
        afc,
        "get_ep_group",
        lambda: SimpleNamespace(
            world_size=ep_world_size,
            ranks=resolved_ranks,
            rank_in_group=ep_rank_in_group,
            _deepgemm_supported=deepgemm_mega_moe,
        ),
    )
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(
            enable_fused_mc2=enable_fused_mc2,
            megamoe_shared_expert_fusion=megamoe_shared_expert_fusion,
            **ascend_overrides,
        ),
    )
    # enable_fused_mc2=1 has no MegaMoe weights, whatever is installed.
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: False)
    # Keep the selector tests independent of the host hardware profile.
    monkeypatch.setattr(afc, "get_ascend_device_type", lambda: device_type)
    monkeypatch.setattr(afc.torch.npu, "is_current_stream_capturing", lambda: False)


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
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: False)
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


@pytest.mark.parametrize("device_type", [AscendDeviceType.A3, AscendDeviceType.A5])
def test_lora_ep_only_switches_to_allgather_for_full_batches(monkeypatch, device_type):
    _patch_select_moe_comm_method_deps(monkeypatch, device_type=device_type, ep_world_size=2)
    capturing = False
    monkeypatch.setattr(afc.torch.npu, "is_current_stream_capturing", lambda: capturing)
    config = _make_vllm_config(tensor_parallel_size=2, world_size=2)
    config.lora_config = SimpleNamespace()
    config.model_config.enforce_eager = False
    config.compilation_config.cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY

    # The same engine can run eager prefill, captured decode and an eager
    # batch outside the capture sizes. A previous FULL batch must not stick.
    assert afc.select_moe_comm_method(1, config) == MoECommType.ALLTOALL
    for mode, capturing, expected in (
        (CUDAGraphMode.NONE, False, MoECommType.ALLTOALL),
        (CUDAGraphMode.FULL, True, MoECommType.ALLGATHER),
        (CUDAGraphMode.NONE, True, MoECommType.ALLGATHER),
        (CUDAGraphMode.NONE, False, MoECommType.ALLTOALL),
        (CUDAGraphMode.PIECEWISE, True, MoECommType.ALLTOALL),
    ):
        assert afc.select_moe_comm_method(1, config, cudagraph_runtime_mode=mode) == expected
        assert afc.select_draft_moe_comm_routes(1, config, cudagraph_runtime_mode=mode) == (expected, {})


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
    monkeypatch.setattr(afc, "get_current_vllm_config_or_none", lambda: config)
    fallback = MoECommType.MC2 if tokens <= 128 else MoECommType.ALLTOALL
    assert afc.select_moe_comm_method(tokens, config) is fallback
    afc.record_deepgemm_moe_layer("packed", True)
    assert afc.select_moe_comm_method(tokens, config) == MoECommType.FUSED_MC2

    afc.record_deepgemm_moe_layer("unpacked", False)
    default, overrides = afc.select_target_moe_comm_routes(tokens, config)
    assert default is fallback
    assert overrides == {"packed": MoECommType.FUSED_MC2}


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
    # EP=48 exceeds the dispatch bound (32), so only the MegaMoe branch can
    # select FUSED_MC2; keep the batch within the token bound.
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A2,
        capacity=128,
        ep_world_size=48,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: cann_megamoe_available)
    vllm_config = _make_vllm_config(world_size=48, num_experts=128, quant_type="w4a8", max_num_seqs=8192)

    expected = MoECommType.FUSED_MC2 if cann_megamoe_available else MoECommType.ALLGATHER
    assert afc.select_moe_comm_method(4097, vllm_config) == expected


@pytest.mark.parametrize(
    ("num_tokens", "ep_world_size", "expected"),
    [
        (256, 8, MoECommType.FUSED_MC2),
        (4097, 8, MoECommType.ALLGATHER),
        (4097, 48, MoECommType.ALLGATHER),
    ],
)
def test_select_moe_comm_method_a2_token_gate(monkeypatch, num_tokens, ep_world_size, expected):
    # Within the bound -> MegaMoe; above it the batch falls through to the
    # non-fused policy at any EP size, and the plain dispatch branch is
    # reserved for the enable_fused_mc2=1 case without MegaMoe.
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A2,
        capacity=128,
        ep_world_size=ep_world_size,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: True)
    vllm_config = _make_vllm_config(world_size=ep_world_size, num_experts=128, quant_type="w4a8", max_num_seqs=256)

    assert afc.select_moe_comm_method(num_tokens, vllm_config) == expected


def test_select_moe_comm_method_a2_plain_dispatch_above_token_bound(monkeypatch):
    # Without MegaMoe weights, enable_fused_mc2=1 keeps dispatch_ffn_combine
    # for large batches when EP <= 32. This is the pre-gate behavior and is
    # distinct from the token-gated MegaMoe path.
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A2,
        capacity=128,
        ep_world_size=8,
        enable_fused_mc2=1,
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: False)
    vllm_config = _make_vllm_config(world_size=8, num_experts=128, quant_type="w4a8", max_num_seqs=256)

    assert afc.select_moe_comm_method(4097, vllm_config) == MoECommType.FUSED_MC2


def test_select_moe_comm_method_a2_shared_expert_fusion_ignores_token_gate(monkeypatch):
    # enable_fused_mc2=3 (shared-expert fusion) must keep the same comm method
    # for every batch size, so torch.compile never specializes the graph on a
    # batch-size-dependent shared-expert branch.
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A2,
        capacity=128,
        ep_world_size=48,
        enable_fused_mc2=1,
        megamoe_shared_expert_fusion=True,
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: True)
    vllm_config = _make_vllm_config(world_size=48, num_experts=128, quant_type="w4a8", max_num_seqs=256)

    assert afc.select_moe_comm_method(4097, vllm_config) == MoECommType.FUSED_MC2


def test_should_run_megamoe_for_batch_token_gate(monkeypatch):
    # Bound is max_num_seqs without speculation and max_num_seqs * (1 + k) with MTP.
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: True)
    monkeypatch.setattr(afc, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    vllm_config = _make_vllm_config(max_num_seqs=256)

    assert afc.should_run_megamoe_for_batch(256, vllm_config) is True
    assert afc.should_run_megamoe_for_batch(257, vllm_config) is False
    assert afc.should_run_megamoe_for_batch(None, vllm_config) is False

    vllm_config.speculative_config = SimpleNamespace(num_speculative_tokens=4)
    assert afc.should_run_megamoe_for_batch(1280, vllm_config) is True
    assert afc.should_run_megamoe_for_batch(1281, vllm_config) is False

    # A3 and A5 keep the fused operator for every batch.
    for device_type in (AscendDeviceType.A3, AscendDeviceType.A5):
        monkeypatch.setattr(afc, "get_ascend_device_type", lambda device_type=device_type: device_type)
        assert afc.should_run_megamoe_for_batch(4097, vllm_config) is True

    # A KV connector (PD disaggregation or a transfer feature) restores the
    # upstream all-batch behavior on A2.
    monkeypatch.setattr(afc, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    connector_config = _make_vllm_config(max_num_seqs=256, kv_connector="llm_datadist", kv_role="kv_consumer")
    assert afc.should_run_megamoe_for_batch(4097, connector_config) is True


def test_should_run_megamoe_for_batch_shared_expert_fusion(monkeypatch):
    # Shared-expert fusion (enable_fused_mc2=3) bypasses the token gate so the
    # compiled graph keeps a single shared-expert code path across batches.
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: True)
    monkeypatch.setattr(afc, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    monkeypatch.setattr(
        afc,
        "get_ascend_config",
        lambda: SimpleNamespace(enable_fused_mc2=1, megamoe_shared_expert_fusion=True),
    )
    vllm_config = _make_vllm_config(max_num_seqs=256)

    assert afc.should_run_megamoe_for_batch(256, vllm_config) is True
    assert afc.should_run_megamoe_for_batch(4097, vllm_config) is True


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


def _make_linear_moe_layer(num_experts: int, tp_size: int, top_k: int = 6, ep_rank: int = 0):
    local = num_experts // tp_size
    start = ep_rank * local
    expert_map = torch.tensor(
        [idx - start if start <= idx < start + local else -1 for idx in range(num_experts)],
        dtype=torch.int32,
    )
    return SimpleNamespace(
        moe_config=SimpleNamespace(
            num_experts=num_experts,
            num_local_experts=local,
            experts_per_token=top_k,
            ep_rank=ep_rank,
        ),
        ascend_expert_map=expert_map,
    )


def _attach_linear_moe_layers(cfg, num_experts: int, tp_size: int, top_k: int = 6, ep_rank: int = 0):
    layer = _make_linear_moe_layer(num_experts, tp_size, top_k=top_k, ep_rank=ep_rank)
    cfg.compilation_config.static_all_moe_layers = ["l0"]
    cfg.compilation_config.static_forward_context = {"l0": layer}
    return layer


@pytest.mark.parametrize(
    ("num_tokens", "tp", "cfg_kw", "patch_kw", "is_draft", "expected"),
    [
        (None, 8, {"local_world_size": 8}, {}, False, MoECommType.ALLGATHER),
        (0, 8, {"local_world_size": 8}, {}, False, MoECommType.ALLGATHER),
        (1, 2, {"local_world_size": 2}, {}, False, MoECommType.ALLGATHER),
        (64, 4, {"local_world_size": 4}, {}, False, MoECommType.ALLGATHER),
        (64, 8, {"local_world_size": 8}, {}, True, MoECommType.ALLGATHER),
        (
            128,
            8,
            {"world_size": 16, "pipeline_parallel_size": 2, "local_world_size": 8},
            {"ep_ranks": list(range(8, 16))},
            False,
            MoECommType.ALLGATHER,
        ),
        (128, 8, {"local_world_size": 4}, {}, False, MoECommType.MC2),
        (128, 4, {"local_world_size": 6}, {"ep_ranks": [4, 5, 6, 7]}, False, MoECommType.MC2),
        (128, 8, {}, {}, False, MoECommType.MC2),
        (128, 8, {"local_world_size": 8}, {"ep_ranks": []}, False, MoECommType.MC2),
        (129, 8, {"local_world_size": 8}, {}, False, MoECommType.ALLTOALL),
        (128, 8, {"local_world_size": 8}, {"device_type": AscendDeviceType.A5}, False, MoECommType.MC2),
        (128, 16, {"local_world_size": 16}, {}, False, MoECommType.MC2),
        (128, 4, {"world_size": 8, "data_parallel_size": 2, "local_world_size": 8}, {}, False, MoECommType.MC2),
        (
            128,
            4,
            {"world_size": 8, "prefill_context_parallel_size": 2, "local_world_size": 8},
            {},
            False,
            MoECommType.MC2,
        ),
        (
            128,
            4,
            {"world_size": 8, "data_parallel_size": 1, "local_world_size": 8},
            {"ep_world_size": 8},
            False,
            MoECommType.MC2,
        ),
        (128, 8, {"local_world_size": 8, "use_sequence_parallel_moe": True}, {}, False, MoECommType.MC2),
        (128, 8, {"local_world_size": 8, "enable_eplb": True}, {}, False, MoECommType.MC2),
        (128, 8, {"local_world_size": 8, "enable_fault_tolerance": True}, {}, False, MoECommType.MC2),
        (128, 8, {"local_world_size": 8, "expert_placement_strategy": "round_robin"}, {}, False, MoECommType.MC2),
        (128, 8, {"local_world_size": 8}, {"mix_placement": True}, False, MoECommType.MC2),
        (128, 8, {"local_world_size": 8}, {"enable_prefill_mc2": True}, False, MoECommType.MC2),
        (128, 8, {"local_world_size": 8}, {"mc2_comm_alg": "fullmesh_v2"}, False, MoECommType.MC2),
        (128, 8, {"local_world_size": 8}, {"enable_shared_expert_dp": True}, False, MoECommType.MC2),
        (128, 8, {"local_world_size": 8}, {"enable_fused_mc2": 1}, False, MoECommType.FUSED_MC2),
    ],
)
def test_a3_single_node_dp1_allgather_selection_and_guards(
    monkeypatch, num_tokens, tp, cfg_kw, patch_kw, is_draft, expected
):
    _patch_select_moe_comm_method_deps(
        monkeypatch, **{"device_type": AscendDeviceType.A3, "capacity": 128, "ep_world_size": tp, **patch_kw}
    )
    cfg = _make_vllm_config(**{"world_size": tp, "tensor_parallel_size": tp, **cfg_kw})
    _attach_linear_moe_layers(cfg, 128, tp)
    assert afc.select_moe_comm_method(num_tokens, cfg, is_draft_model=is_draft) == expected


@pytest.mark.parametrize(
    ("tp", "num_e", "draft_spec", "layer_specs", "expected"),
    [
        (4, 128, None, None, MoECommType.ALLGATHER),
        (4, 130, None, None, MoECommType.MC2),
        (4, 128, (130, 4, 0), None, MoECommType.MC2),
        (8, 384, (0, None, 0), None, MoECommType.ALLGATHER),
        (8, 384, (384, 6, 0), None, MoECommType.ALLGATHER),
        (8, 384, (64, 3, 0), None, MoECommType.ALLGATHER),
        (8, 384, (384, 3, 0), None, MoECommType.MC2),
        (4, 128, (0, None, 1), None, MoECommType.MC2),
        (8, 128, None, "no_layers", MoECommType.MC2),
        (8, 128, None, "missing_entry", MoECommType.MC2),
        (8, 128, None, [("l0", "no_moe_config")], MoECommType.MC2),
        (8, 128, None, [("l0", "ep_rank_none")], MoECommType.MC2),
        (8, 128, None, [("l0", "ep_rank_neg")], MoECommType.MC2),
        (8, 128, None, [("l0", "ep_rank_bool")], MoECommType.MC2),
        (8, 128, None, [("l0", "ep_rank_str")], MoECommType.MC2),
        (8, 128, None, [("l0", "ep_rank_oob")], MoECommType.MC2),
        (8, 128, None, [("l0", "ep_rank_mismatch")], MoECommType.MC2),
        (8, 128, None, [("l0", "no_expert_map")], MoECommType.MC2),
        (8, 128, None, [("l0", "nonlinear_map")], MoECommType.MC2),
        (8, 128, None, [("l0", "static_slots")], MoECommType.MC2),
        (8, 128, None, [("l0", "redundant")], MoECommType.MC2),
        (8, 128, None, [("l0", "sp")], MoECommType.MC2),
        (8, 128, None, [("l0", "rw")], MoECommType.MC2),
        (8, 128, None, [("l0", "routed_rw")], MoECommType.MC2),
        (8, 128, None, [("l0", "eplb")], MoECommType.MC2),
        (4, 128, None, [("l0", (130, 33, 8))], MoECommType.MC2),
        (4, 128, None, [("l0", (128, 33, 8))], MoECommType.MC2),
        (4, 128, None, [("l0", (128, 0, 8))], MoECommType.MC2),
        (8, 384, None, [("t", (384, 48, 6)), ("d", (384, 48, 3))], MoECommType.MC2),
        (8, 384, None, [("d", (384, 48, 3)), ("t", (384, 48, 6))], MoECommType.MC2),
    ],
)
def test_a3_single_node_allgather_layer_and_draft_invariants(monkeypatch, tp, num_e, draft_spec, layer_specs, expected):
    _patch_select_moe_comm_method_deps(monkeypatch, device_type=AscendDeviceType.A3, capacity=128, ep_world_size=tp)
    cfg = _make_vllm_config(
        world_size=tp, tensor_parallel_size=tp, local_world_size=tp, num_experts=num_e, num_experts_per_tok=6
    )
    if draft_spec is not None:
        d_e, d_k, slots = draft_spec
        d_cfg = SimpleNamespace(hf_text_config=SimpleNamespace(num_experts_per_tok=d_k), get_num_experts=lambda: d_e)
        cfg.speculative_config = SimpleNamespace(
            max_num_new_slots_for_drafting=slots, target_model_config=cfg.model_config, draft_model_config=d_cfg
        )
    if layer_specs is None:
        if num_e % tp == 0:
            _attach_linear_moe_layers(cfg, num_e, tp)
    elif layer_specs == "no_layers":
        pass
    elif layer_specs == "missing_entry":
        cfg.compilation_config.static_all_moe_layers = ["l0"]
        cfg.compilation_config.static_forward_context = {}
    else:
        ns = SimpleNamespace
        valid = _make_linear_moe_layer(num_e, tp)
        swapped = valid.ascend_expert_map.clone()
        swapped[0], swapped[-1] = swapped[-1].item(), swapped[0].item()

        def _with_ep_rank(val):
            return ns(
                moe_config=ns(num_experts=num_e, num_local_experts=num_e // tp, experts_per_token=6, ep_rank=val),
                ascend_expert_map=valid.ascend_expert_map,
            )

        presets = {
            "no_moe_config": ns(ascend_expert_map=valid.ascend_expert_map),
            "ep_rank_none": _with_ep_rank(None),
            "ep_rank_neg": _with_ep_rank(-1),
            "ep_rank_bool": _with_ep_rank(False),
            "ep_rank_str": _with_ep_rank("0"),
            "ep_rank_oob": _with_ep_rank(tp),
            "ep_rank_mismatch": _with_ep_rank(1),
            "no_expert_map": ns(moe_config=valid.moe_config),
            "nonlinear_map": ns(moe_config=valid.moe_config, ascend_expert_map=swapped),
            "static_slots": ns(
                moe_config=valid.moe_config,
                ascend_expert_map=valid.ascend_expert_map,
                _static_logical_to_local_slot={0: 0},
            ),
            "redundant": ns(
                moe_config=valid.moe_config,
                ascend_expert_map=valid.ascend_expert_map,
                global_redundant_expert_num=1,
            ),
            "sp": ns(moe_config=ns(is_sequence_parallel=True)),
            "rw": ns(apply_router_weight_on_input=True),
            "routed_rw": ns(routed_experts=ns(apply_router_weight_on_input=True)),
            "eplb": ns(router=ns(eplb_state=object())),
        }

        def _build(spec):
            if isinstance(spec, str):
                return presets[spec]
            e_tot, e_loc, topk = spec
            layer = _make_linear_moe_layer(e_tot, tp, top_k=topk) if e_loc > 0 and e_tot % tp == 0 else ns()
            layer.moe_config = ns(num_experts=e_tot, num_local_experts=e_loc, experts_per_token=topk, ep_rank=0)
            return layer

        built = {n: _build(s) for n, s in layer_specs}
        cfg.compilation_config.static_all_moe_layers = list(built)
        cfg.compilation_config.static_forward_context = built
    assert afc.select_moe_comm_method(128, cfg) == expected


def test_a3_single_node_allgather_real_parallel_config(monkeypatch):
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    _patch_select_moe_comm_method_deps(monkeypatch, device_type=AscendDeviceType.A3, capacity=128, ep_world_size=8)
    for dp, tp, backend, expected in (
        (1, 8, "flashinfer_all2allv", MoECommType.ALLGATHER),
        (2, 4, "flashinfer_all2allv", MoECommType.MC2),
        (1, 8, "allgather_reducescatter", MoECommType.MC2),
    ):
        cfg = _make_vllm_config(world_size=8, tensor_parallel_size=tp, data_parallel_size=dp)
        _attach_linear_moe_layers(cfg, 128, tp)
        cfg.parallel_config = ParallelConfig(
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            enable_expert_parallel=True,
            distributed_executor_backend="external_launcher",
            all2all_backend=backend,
        )
        assert afc.select_moe_comm_method(128, cfg) == expected


@pytest.mark.parametrize(
    ("quant_type", "hidden_size"),
    [
        ("w4a16", 2048),
        ("w4a8", 2048),
        ("w8a8", 2048),
        ("w4a8", 512),  # MC2 hidden-size gate does not depend on the quant type.
    ],
)
def test_select_moe_comm_method_a3_quant_flavours_use_fused_mc2(monkeypatch, quant_type, hidden_size):
    _patch_select_moe_comm_method_deps(
        monkeypatch,
        device_type=AscendDeviceType.A3,
        capacity=128,
        ep_world_size=8,
        enable_fused_mc2=1,
    )

    vllm_config = _make_vllm_config(quant_type=quant_type, hidden_size=hidden_size)

    assert afc.select_moe_comm_method(128, vllm_config) == MoECommType.FUSED_MC2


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


@pytest.mark.parametrize(
    ("num_tokens", "enable_fused_mc2", "regular_comm_type"),
    [(1, 0, MoECommType.MC2), (256, 0, MoECommType.ALLTOALL), (1, 1, MoECommType.FUSED_MC2)],
)
@pytest.mark.parametrize("staged_draft", [False, True])
def test_model_post_gemm2_requirement_keeps_staged_dispatch(
    monkeypatch, num_tokens, enable_fused_mc2, regular_comm_type, staged_draft
):
    _patch_select_moe_comm_method_deps(monkeypatch, device_type=AscendDeviceType.A5, enable_fused_mc2=enable_fused_mc2)
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    config = _make_vllm_config(world_size=8, top_k_experts=4)
    monkeypatch.setattr(afc, "is_drafter_moe_model", lambda _: True)
    target = config.model_config
    draft = _make_vllm_config().model_config
    target.hf_config = target.hf_text_config
    draft.hf_config = draft.hf_text_config
    config.speculative_config = SimpleNamespace(draft_model_config=draft)
    staged_config = draft if staged_draft else target

    class PostGemm2Model:
        requires_per_route_post_gemm2 = True

    resolve = MagicMock(side_effect=lambda model_config: PostGemm2Model if model_config is staged_config else object)
    monkeypatch.setattr(model_loader_utils, "get_model_cls", resolve)

    for is_draft in (False, True):
        needs_staged_dispatch = is_draft == staged_draft
        expected = MoECommType.ALLGATHER if needs_staged_dispatch else regular_comm_type
        assert (
            afc.select_moe_comm_method(
                num_tokens, config, is_draft_model=is_draft, draft_moe_quant_type=QuantType.W8A8MXFP
            )
            == expected
        )
        assert afc.use_cann_megamoe(config, is_draft_model=is_draft) == (
            bool(enable_fused_mc2) and not needs_staged_dispatch
        )
        assert afc.should_run_megamoe_for_batch(num_tokens, config, is_draft_model=is_draft) == (
            bool(enable_fused_mc2) and not needs_staged_dispatch
        )

    config.lora_config = object()
    with pytest.raises(NotImplementedError, match="per-route post-GEMM2"):
        afc.select_moe_comm_method(num_tokens, config, is_draft_model=staged_draft)
    assert afc.select_moe_comm_method(num_tokens, config, is_draft_model=not staged_draft) == MoECommType.ALLTOALL
    assert resolve.call_count == 2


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


@pytest.mark.parametrize("target_is_moe", [True, False])
def test_a5_draft_megamoe_uses_its_own_model_identity(monkeypatch, target_is_moe):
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
    monkeypatch.setattr(afc, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5))
    monkeypatch.setattr(afc, "get_ascend_config", lambda: SimpleNamespace(enable_fused_mc2=1))
    monkeypatch.setattr(afc, "is_mega_moe_supported", lambda: True)
    monkeypatch.setattr(afc, "get_ep_group", lambda: SimpleNamespace(world_size=8))

    assert afc.use_cann_megamoe(target) is target_is_moe
    with afc.mrv2_draft_routing_context(draft):
        assert afc.use_cann_megamoe(target) is not target_is_moe
    assert afc.use_cann_megamoe(target) is target_is_moe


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


def test_extra_ctx_lives_in_additional_kwargs_and_hides_gpu_capturing(monkeypatch):
    # GPU V2 ForwardContext has no vllm_config; Ascend extras live in
    # additional_kwargs, start unset, and must not read (or write) the GPU
    # ``capturing`` attribute on the forward context itself.
    forward_context = SimpleNamespace(additional_kwargs={}, capturing=True)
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
        (1, 8, 8, 16384, 64, 4, "dspark", 2400),
    ],
)
@pytest.mark.parametrize("prefill_mc2", [True, False])
def test_prefill_mc2_capacity_reuses_profile_budget(
    monkeypatch, tp, pcp, dcp, tokens, requests, query, method, expected, prefill_mc2
):
    monkeypatch.setattr(
        afc, "get_ascend_config", lambda: SimpleNamespace(enable_prefill_mc2=prefill_mc2, enable_fused_mc2=1)
    )
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: True)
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
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: mega_moe)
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
    monkeypatch.setattr(afc, "use_cann_megamoe", lambda _, **_kwargs: mega_moe)
    config = _make_vllm_config(tensor_parallel_size=2, max_num_batched_tokens=524288)
    config.parallel_config.prefill_context_parallel_size = 8
    config.speculative_config = None
    afc.set_mc2_tokens_capacity(config, 500, 1)
    assert afc.get_mc2_tokens_capacity() == expected


@pytest.mark.parametrize(
    ("mode", "num_tokens", "expected"),
    [
        (CUDAGraphMode.NONE, 1, MoECommType.ALLGATHER),
        (CUDAGraphMode.NONE, 4096, MoECommType.ALLGATHER),
        (CUDAGraphMode.NONE, 4097, MoECommType.ALLTOALL),
        (CUDAGraphMode.FULL, 8192, MoECommType.ALLGATHER),
        (CUDAGraphMode.PIECEWISE, 1, MoECommType.ALLTOALL),
    ],
)
def test_single_node_dp1_lora_uses_allgather_within_token_bound(monkeypatch, mode, num_tokens, expected):
    monkeypatch.setattr(afc, "is_moe_model", lambda _cfg: True)
    monkeypatch.setattr(afc, "_should_use_single_node_allgather", lambda _cfg: True)
    monkeypatch.setattr(afc, "requires_per_route_post_gemm2", lambda *_a, **_kw: False)
    monkeypatch.setattr(afc, "get_ep_group", lambda: SimpleNamespace(world_size=8))
    monkeypatch.setattr(afc.torch.npu, "is_current_stream_capturing", lambda: False, raising=False)
    config = _make_vllm_config(tensor_parallel_size=8)
    config.parallel_config.enable_expert_parallel = True
    config.lora_config = SimpleNamespace(max_loras=1)
    assert afc.select_moe_comm_method(num_tokens, config, cudagraph_runtime_mode=mode) == expected
