# SPDX-License-Identifier: Apache-2.0
"""Checkpoint integration tests using production functions and CPU tensors."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops import gdn_checkpoint
from vllm_ascend.ops.triton.fla import chunk


def chunk_metadata():
    return SimpleNamespace(
        **{
            name: torch.zeros(1, dtype=torch.int32)
            for name in (
                "chunk_indices_chunk64",
                "chunk_offsets_chunk64",
                "chunk_indices_large_block",
                "block_indices_cumsum",
            )
        }
    )


@pytest.mark.parametrize(
    "missing",
    [None, "chunk_indices_chunk64", "chunk_offsets_chunk64", "chunk_indices_large_block", "block_indices_cumsum"],
)
def test_checkpoint_requires_device_metadata(missing):
    metadata = chunk_metadata() if missing else None
    if missing:
        setattr(metadata, missing, None)
    with pytest.raises(ValueError, match="prebuilt device chunk metadata"):
        chunk.chunk_gated_delta_rule_checkpoint(*(None for _ in range(7)), metadata, None, None)


def test_checkpoint_normalizes_inputs_preserving_write_buffer(monkeypatch):
    inputs = [torch.empty(1, 3, 4, 8).transpose(1, 2) for _ in range(6)]
    starts = torch.tensor([0, 0, 4, 0], dtype=torch.int32)[::2]
    offsets = torch.tensor([0, 9], dtype=torch.int32)[::2]
    workspace = torch.empty(1, 3, 8, 8)
    expected = (torch.empty(1), torch.empty(1))
    monkeypatch.setattr(chunk, "l2norm_fwd", lambda tensor: tensor)

    def forward(q, k, v, g, beta, scale, initial, final, **kwargs):
        assert all(
            t.is_contiguous() for t in (q, k, v, g, beta, initial, kwargs["cu_seqlens"], kwargs["checkpoint_offsets"])
        )
        assert kwargs["checkpoint_output"] is workspace
        assert kwargs["use_triton_recurrence"]
        return None, expected[0], None, expected[1], None, None, None

    monkeypatch.setattr(chunk, "chunk_gated_delta_rule_fwd", forward)
    actual = chunk.chunk_gated_delta_rule_checkpoint(*inputs, starts, chunk_metadata(), workspace, offsets)
    assert actual[0] is expected[0]
    assert actual[1] is expected[1]


@pytest.mark.parametrize("creates_checkpoint,rejected_host_plan", [(False, False), (True, False), (True, True)])
def test_checkpoint_export_uses_metadata_and_cache_dtype(monkeypatch, creates_checkpoint, rejected_host_plan):
    initial = torch.zeros(1, 2, 8, 4)
    final = torch.zeros(1, 2, 4, 8)
    output = torch.empty(1)
    workspace = torch.empty_like(final)
    checkpoint = SimpleNamespace(checkpoint_offsets=torch.tensor([64]), offsets=[64]) if creates_checkpoint else None
    metadata = SimpleNamespace(
        checkpoint=checkpoint,
        prefill_query_start_loc=torch.tensor([0, 128]),
        non_spec_prefill_metadata=SimpleNamespace(chunk=chunk_metadata()),
    )
    layer = SimpleNamespace(
        _ascend_checkpoint_workspace=workspace,
        kv_cache=(torch.empty(2, 3, 4), torch.empty(2, 2, 8, 4, dtype=torch.bfloat16)),
        _checkpoint_exporter=SimpleNamespace(export=Mock()),
        use_fused_checkpoint_prefill=rejected_host_plan,
    )
    backend = Mock(return_value=(output, final))
    monkeypatch.setattr(gdn_checkpoint, "chunk_gated_delta_rule_checkpoint", backend)
    raw = torch.empty(128, 4)
    q = torch.empty(1)
    if rejected_host_plan:
        q = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16)
        profile = SimpleNamespace(
            device_adaptor_family=gdn_checkpoint.DeviceAdaptorFamily.STANDARD,
            supports=lambda _: True,
        )
        monkeypatch.setattr(gdn_checkpoint, "get_current_hardware_profile", lambda: profile)
    result, state = gdn_checkpoint.run_gdn_checkpoint_prefill(
        layer, metadata, raw, q, *(torch.empty(1) for _ in range(4)), initial
    )
    assert result is output
    torch.testing.assert_close(state, final.transpose(-1, -2))
    args, kwargs = backend.call_args
    assert args[5].data_ptr() == initial.data_ptr()
    assert args[6] is metadata.prefill_query_start_loc
    assert kwargs["checkpoint_state_dtype"] == torch.bfloat16
    assert (args[8] is None) == (checkpoint is None)
    assert layer._checkpoint_exporter.export.call_count == int(creates_checkpoint)
    if creates_checkpoint:
        assert layer._checkpoint_exporter.export.call_args.kwargs["raw_qkv"] is raw


def producer_config():
    return SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True, prefix_cache_retention_interval=0),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, use_ubatching=False
        ),
        model_config=SimpleNamespace(dtype=torch.bfloat16, enforce_eager=True),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096, async_scheduling=True, scheduler_cls=None),
        kv_transfer_config=SimpleNamespace(
            kv_connector="MooncakeConnectorV2",
            kv_role="kv_producer",
            kv_connector_extra_config={"prefill": {"tp_size": 4, "pp_size": 2}, "decode": {"tp_size": 2}},
        ),
    )


@pytest.mark.parametrize(
    "section,field,value",
    [
        ("kv_transfer_config", "kv_connector", "MultiConnector"),
        ("kv_transfer_config", "kv_role", "kv_consumer"),
        ("kv_transfer_config", "kv_role", "kv_both"),
        ("kv_transfer_config", "kv_connector_extra_config", {"prefill": {}, "decode": {}, "pool": {}}),
        ("kv_transfer_config", "kv_connector_extra_config", {"prefill": {}, "decode": {}, "use_layerwise": True}),
        ("kv_transfer_config", "kv_connector_extra_config", {}),
        ("model_config", "enforce_eager", False),
        ("cache_config", "enable_prefix_caching", False),
        ("cache_config", "prefix_cache_retention_interval", None),
        ("cache_config", "prefix_cache_retention_interval", 1664),
        ("parallel_config", "decode_context_parallel_size", 2),
        ("parallel_config", "prefill_context_parallel_size", 2),
        ("parallel_config", "use_ubatching", True),
    ],
)
def test_unsupported_pd_keeps_split_prefill(section, field, value):
    config = producer_config()
    setattr(getattr(config, section), field, value)
    assert not gdn_checkpoint._supports_checkpoint_boundary_policy(config)


def test_local_prefill_allows_default_retention_interval():
    config = producer_config()
    config.kv_transfer_config = None
    config.cache_config.prefix_cache_retention_interval = None
    assert gdn_checkpoint._supports_checkpoint_boundary_policy(config)


def test_producer_allows_additional_connector_options():
    config = producer_config()
    config.kv_transfer_config.kv_connector_extra_config["kv_lease_duration"] = 60
    assert gdn_checkpoint._supports_checkpoint_boundary_policy(config)


@pytest.mark.parametrize("producer", [False, True])
def test_initialize_gdn_checkpoints(monkeypatch, producer):
    config = SimpleNamespace(gdn_internal_prefill_checkpoints=True)
    monkeypatch.setattr(gdn_checkpoint, "get_ascend_config", lambda: config)
    monkeypatch.setattr(
        gdn_checkpoint, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2)
    )
    layer = torch.nn.Module()
    layer.vllm_config = producer_config()
    if producer:
        assert gdn_checkpoint._supports_checkpoint_boundary_policy(layer.vllm_config)
    else:
        layer.vllm_config.kv_transfer_config = None
    layer.head_k_dim = layer.head_v_dim = 128
    layer.conv_kernel_size = 4

    gdn_checkpoint.initialize_gdn_checkpoints(layer)

    assert layer._ascend_internal_checkpoint_enabled
    assert layer._checkpoint_alignment == 64
    assert layer._checkpoint_exporter.state_len == 3


def test_initialize_gdn_checkpoints_skips_nonstandard_adaptor(monkeypatch):
    config = SimpleNamespace(gdn_internal_prefill_checkpoints=True)
    monkeypatch.setattr(gdn_checkpoint, "get_ascend_config", lambda: config)
    monkeypatch.setattr(
        gdn_checkpoint,
        "get_current_hardware_profile",
        lambda: get_hardware_profile(AscendDeviceType.A5),
    )
    layer = torch.nn.Module()
    layer.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, use_ubatching=False),
        model_config=SimpleNamespace(dtype=torch.bfloat16),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
        kv_transfer_config=None,
    )
    layer.head_k_dim = layer.head_v_dim = 128
    layer.conv_kernel_size = 4

    gdn_checkpoint.initialize_gdn_checkpoints(layer)

    assert not getattr(layer, "_ascend_internal_checkpoint_enabled", False)


@pytest.mark.parametrize("offsets", [[64], [64, 0, 128]])
def test_fla_checkpoint_preserves_row_order_and_cached_precision(offsets):
    lengths = [73, 5, 141][: len(offsets)]
    chunk = gdn_checkpoint._segment_metadata(tuple(lengths))
    tokens = torch.arange(sum(lengths)).reshape(1, -1, 1, 1).to(torch.bfloat16)
    initial = torch.arange(len(lengths)).float().reshape(-1, 1, 1, 1)
    states = torch.empty_like(initial)
    checkpoint = SimpleNamespace(offsets=offsets, checkpoint_offsets=torch.tensor(offsets))
    calls = []

    def forward(q, k, v, g, beta, *, initial_state, cu_seqlens, disable_recompute, **kwargs):
        assert disable_recompute
        calls.append((cu_seqlens, initial_state.clone()))
        return v.reshape(1, -1, 1, 1), initial_state + 0.333

    output, final = gdn_checkpoint._run_fla_prefill(
        (tokens,) * 5, initial, chunk, checkpoint, states, torch.bfloat16, forward
    )
    active = [i for i, offset in enumerate(offsets) if offset]
    rounded = (initial + 0.333).bfloat16().float()
    expected = initial + 0.333
    expected[active] = rounded[active] + 0.333
    assert len(calls) == 2
    assert calls[1][0] == ((0, 9) if len(offsets) == 1 else (0, 9, 22))
    torch.testing.assert_close(calls[1][1], rounded[active], rtol=0, atol=0)
    torch.testing.assert_close(states[active], rounded[active], rtol=0, atol=0)
    torch.testing.assert_close(output, tokens)
    torch.testing.assert_close(final, expected)


def test_fla_checkpoint_keeps_unreserved_fp32_row_unsplit():
    chunk = gdn_checkpoint._segment_metadata((73, 69))
    tokens = torch.arange(142).reshape(1, -1, 1, 1).to(torch.bfloat16)
    initial = torch.zeros(2, 1, 1, 1, dtype=torch.bfloat16)
    states = torch.empty(2, 1, 1, 1, dtype=torch.float32)
    checkpoint = SimpleNamespace(
        offsets=[64, 64],
        checkpoint_offsets=torch.tensor([64, 0], dtype=torch.int32),
    )
    calls = []

    def forward(q, k, v, beta, g, *, initial_state, cu_seqlens, disable_recompute, **kwargs):
        calls.append(initial_state)
        return v.reshape(1, -1, 1, 1), initial_state.float() + 0.333

    _, final = gdn_checkpoint._run_fla_prefill(
        (tokens,) * 5, initial, chunk, checkpoint, states, torch.bfloat16, forward
    )

    assert len(calls) == 3
    assert calls[1].dtype == torch.bfloat16
    assert calls[1].shape[0] == 1
    assert calls[2].dtype == torch.float32
    assert calls[2].shape[0] == 1
    assert states[1].item() == pytest.approx(0.333)
    assert final[1].item() == pytest.approx(0.666)


def test_workspace_sharing_and_fallback():
    context: dict[str, SimpleNamespace] = {}
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        compilation_config=SimpleNamespace(static_forward_context=context),
    )

    def layer(heads=2, exports=True):
        return SimpleNamespace(
            _exports_checkpoints=exports,
            _ascend_checkpoint_workspace=None,
            vllm_config=config,
            num_v_heads=heads,
            tp_size=1,
            head_k_dim=4,
            head_v_dim=8,
        )

    first, second, different, fallback = layer(), layer(), layer(3), layer(exports=False)
    context.update(first=first, second=second, different=different, fallback=fallback)
    for candidate in context.values():
        gdn_checkpoint.ensure_gdn_checkpoint_workspace(candidate, torch.empty(1))
    assert first._ascend_checkpoint_workspace is second._ascend_checkpoint_workspace
    assert first._ascend_checkpoint_workspace is not different._ascend_checkpoint_workspace
    assert first._ascend_checkpoint_workspace.shape == (2, 2, 8, 4)
    assert first._ascend_checkpoint_workspace.dtype == torch.float32
    assert fallback._ascend_checkpoint_workspace is None


@pytest.mark.parametrize("suppress_level", [0, 3])
def test_chunk_forward_only_returns_converted_intermediates_when_requested(monkeypatch, suppress_level):
    q = torch.zeros(1, 4, 1, 8, dtype=torch.bfloat16)
    v = torch.zeros_like(q)
    g = torch.zeros(1, 4, 1)
    initial = torch.zeros(1, 1, 8, 8)
    h, v_new = torch.ones_like(q), torch.ones_like(v)
    monkeypatch.setattr(chunk, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    monkeypatch.setattr(chunk, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(chunk, "chunk_local_cumsum", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(chunk, "chunk_scaled_dot_kkt_fwd", lambda **kwargs: torch.zeros(1))
    monkeypatch.setattr(chunk, "solve_tril", lambda **kwargs: kwargs["A"])
    monkeypatch.setattr(chunk, "recompute_w_u_fwd", lambda **kwargs: (q, v))
    monkeypatch.setattr(chunk, "chunk_gated_delta_rule_fwd_h", lambda **kwargs: (h, v_new, initial))
    # SUPPRESS_LEVEL moved into the function body, so the mock targets the
    # defining module -- same pattern as the #19210 mock follow-up.
    # Resolve the module explicitly to avoid depending on parent attributes,
    # which may be absent on older vLLM versions or with mocked CPU modules.
    monkeypatch.setattr(
        import_module("vllm.third_party.flash_linear_attention.ops.utils"),
        "SUPPRESS_LEVEL",
        suppress_level,
    )
    monkeypatch.setattr(
        torch.ops._C_ascend, "chunk_fwd_o_vllm", lambda *args, **kwargs: v.transpose(1, 2).contiguous(), raising=False
    )
    result = chunk.chunk_gated_delta_rule_fwd(q, q, v, g, g, 0.1, initial, True, use_triton_recurrence=True)
    torch.testing.assert_close(result[1], v)
    assert result[3] is initial
    if suppress_level == 0:
        assert result[4:] == (None, None, None)
    else:
        assert result[4] is q
        torch.testing.assert_close(result[5], h)
        torch.testing.assert_close(result[6], v_new)


@pytest.mark.parametrize(
    "n,block,cut,expected",
    [
        (4095, 1152, 4032, (3456, 576, 63)),
        (1151, 1152, 1088, ()),
        (2048, 1024, 1024, (1024, 1024)),
        (65, 128, 64, ()),
    ],
)
def test_single_checkpoint_plan(n, block, cut, expected):
    from vllm_ascend.attention.gdn_attn_builder import _checkpoint_plan

    m = SimpleNamespace(
        num_reqs=1,
        num_actual_tokens=n,
        query_start_loc_cpu=torch.tensor([0, n]),
        seq_lens_cpu_upper_bound=torch.tensor([n]),
        mamba_prefill_checkpoints={0: (cut, 1)},
    )
    checkpoint = SimpleNamespace(offsets=[cut], query_lens=[n])
    plan = _checkpoint_plan(m, checkpoint, block)
    assert plan.cut == cut and plan.projection_lengths == expected
    assert _checkpoint_plan(m, None, block).cut == 0
    for offsets in (None, [], [0], [cut - 1], [n], [cut, cut]):
        assert _checkpoint_plan(m, SimpleNamespace(offsets=offsets, query_lens=[n]), block) is None
    m.mamba_prefill_checkpoints = {0: (cut, 0)}
    assert _checkpoint_plan(m, checkpoint, block) is None
    m.mamba_prefill_checkpoints = {0: (cut, 2)}
    assert _checkpoint_plan(m, checkpoint, block) == plan
    m.seq_lens_cpu_upper_bound += 64
    assert _checkpoint_plan(m, checkpoint, block) is None
    m.num_reqs = 2
    assert _checkpoint_plan(m, None, block) is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("tail", [1, 63, 64])
def test_fused_checkpoint_matches_cache_resume(dtype, tail):
    n = 128 + tail
    checkpoint = SimpleNamespace(offsets=[128])
    chunk_meta = SimpleNamespace(checkpoint_plan=SimpleNamespace(cut=128))
    metadata = SimpleNamespace(
        checkpoint=checkpoint,
        prefill_query_start_loc=torch.tensor([0, n]),
        non_spec_prefill_metadata=SimpleNamespace(chunk=chunk_meta),
    )
    cache = torch.zeros(3, 2, 4, 4, dtype=dtype)
    initial = torch.zeros_like(cache[:1])
    conv = torch.zeros(3, 3, 24)
    raw = torch.randn(n, 24)
    layer = SimpleNamespace(kv_cache=(conv, cache), _checkpoint_exporter=Mock())
    q = torch.randn(1, 2, n, 4).transpose(1, 2)
    gate = torch.randn(1, n, 2)
    calls = []

    def kernel(q, k, v, g, beta, initial_state, scale, **kwargs):
        length = q.shape[1]
        assert g.shape[1] == beta.shape[1] == length
        assert q.transpose(1, 2).is_contiguous()
        meta = kwargs["prebuilt_meta"]
        assert meta.cu_seqlens_host == (0, length)
        indices = meta.chunk_indices_chunk64_host
        assert indices[1::2] == tuple(range((length + 63) // 64))
        assert not any(indices[::2])
        calls.append((length, initial_state))
        return v + initial_state.float().mean(), initial_state.float() + 1.003

    output, final = gdn_checkpoint.run_fused_checkpoint_prefill(
        layer, metadata, raw, (q, q, q, gate, gate), initial, kernel
    )
    assert [length for length, _ in calls] == [128, tail]
    layer._checkpoint_exporter.export.assert_called_once()
    args, kwargs = layer._checkpoint_exporter.export.call_args
    assert args[0] is checkpoint and kwargs["raw_qkv"] is raw
    assert kwargs["conv_state"].stride() == conv.transpose(1, 2).stride()
    assert kwargs["recurrent_state"] is cache
    assert calls[1][1] is kwargs["recurrent_checkpoint"]
    expected = (initial.float() + 1.003).to(dtype)
    torch.testing.assert_close(calls[1][1], expected, atol=0, rtol=0)
    torch.testing.assert_close(output[:, :128], q[:, :128])
    torch.testing.assert_close(output[:, 128:], q[:, 128:] + expected.float().mean())
    torch.testing.assert_close(final, expected.float() + 1.003)
