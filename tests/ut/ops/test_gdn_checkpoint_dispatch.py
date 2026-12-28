# SPDX-License-Identifier: Apache-2.0
"""Checkpoint integration tests using production functions and CPU tensors."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn
from vllm_ascend.attention.gdn import AscendGatedDeltaNetAttention
from vllm_ascend.device import device_op
from vllm_ascend.device.device_op import BaseDeviceAdaptor
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops import gdn_checkpoint
from vllm_ascend.ops.triton.fla import chunk
from vllm_ascend.utils import vllm_version_is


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


@pytest.mark.parametrize("creates_checkpoint", [False, True])
@pytest.mark.parametrize("use_replayssm", [False, True])
def test_checkpoint_export_uses_metadata_and_cache_dtype(monkeypatch, creates_checkpoint, use_replayssm):
    initial = torch.zeros(1, 2, 8, 4)
    final = torch.zeros(1, 2, 4, 8)
    output = torch.empty(1)
    workspace = torch.empty_like(final)
    checkpoint = SimpleNamespace(checkpoint_offsets=torch.tensor([64])) if creates_checkpoint else None
    metadata = SimpleNamespace(
        checkpoint=checkpoint,
        prefill_query_start_loc=torch.tensor([0, 128]),
        non_spec_prefill_metadata=SimpleNamespace(chunk=chunk_metadata()),
    )
    kv_cache: tuple = (torch.empty(2, 3, 4), torch.empty(2, 2, 8, 4, dtype=torch.bfloat16))
    trackers = torch.zeros(2, 2, dtype=torch.int32) if use_replayssm else None
    if trackers is not None:
        kv_cache = kv_cache + (trackers,)
    layer = SimpleNamespace(
        _ascend_checkpoint_workspace=workspace,
        use_replayssm=use_replayssm,
        kv_cache=kv_cache,
        _checkpoint_exporter=SimpleNamespace(export=Mock()),
    )
    backend = Mock(return_value=(output, final))
    monkeypatch.setattr(gdn_checkpoint, "chunk_gated_delta_rule_checkpoint", backend)
    raw = torch.empty(128, 4)
    result, state = gdn_checkpoint.run_gdn_checkpoint_prefill(
        layer,
        metadata,
        raw,
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
        torch.empty(1),
        initial,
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
        export_kwargs = layer._checkpoint_exporter.export.call_args.kwargs
        assert export_kwargs["raw_qkv"] is raw
        if vllm_version_is("0.36.0"):
            assert "trackers" not in export_kwargs
        elif use_replayssm:
            assert export_kwargs["trackers"] is trackers
        else:
            assert export_kwargs["trackers"] is None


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
    assert not getattr(layer, "_ascend_cann_gdn_prefill", False)
    assert layer._checkpoint_alignment == 64
    assert layer._checkpoint_exporter.state_len == 3


def test_initialize_gdn_checkpoints_marks_qwen4_for_cann(monkeypatch):
    config = SimpleNamespace(gdn_internal_prefill_checkpoints=True)
    monkeypatch.setattr(gdn_checkpoint, "get_ascend_config", lambda: config)
    monkeypatch.setattr(
        gdn_checkpoint, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A2)
    )
    layer = torch.nn.Module()
    layer.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True, prefix_cache_retention_interval=0),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, decode_context_parallel_size=1, use_ubatching=False
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            enforce_eager=True,
            hf_text_config=SimpleNamespace(model_type="qwen4_exp_text"),
            architecture="Qwen4ExpForCausalLM",
        ),
        speculative_config=None,
        scheduler_config=SimpleNamespace(max_num_batched_tokens=4096, async_scheduling=True, scheduler_cls=None),
        kv_transfer_config=None,
    )
    layer.head_k_dim = layer.head_v_dim = 128
    layer.conv_kernel_size = 4

    gdn_checkpoint.initialize_gdn_checkpoints(layer)

    assert layer._ascend_internal_checkpoint_enabled
    assert layer._ascend_cann_gdn_prefill


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("available", [True, False])
def test_chunk32_checkpoint_requires_fla_on_producer(monkeypatch, available, tp_size):
    config = SimpleNamespace(gdn_internal_prefill_checkpoints=True)
    monkeypatch.setattr(gdn_checkpoint, "get_ascend_config", lambda: config)
    monkeypatch.setattr(
        gdn_checkpoint, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    monkeypatch.setattr(gdn, "_get_fla_gdn_prefill_op", lambda: Mock() if available else None)
    layer = torch.nn.Module()
    layer.vllm_config = producer_config()
    layer.tp_size = tp_size
    layer.head_k_dim = layer.head_v_dim = 128
    layer.conv_kernel_size = 4
    gdn_checkpoint.initialize_gdn_checkpoints(layer)
    assert getattr(layer, "_ascend_checkpoint_chunk32", False) is available
    assert getattr(layer, "_ascend_internal_checkpoint_enabled", False) is available


@pytest.mark.parametrize(
    "offsets,decodes,sizes", [([64], 0, [64, 11]), ([0], 0, [75]), ([64], 1, [75]), ([0, 64], 0, [75])]
)
def test_chunk32_projection_preserves_single_prefill_boundary(offsets, decodes, sizes):
    metadata = SimpleNamespace(checkpoint=SimpleNamespace(offsets=offsets), num_decodes=decodes, num_spec_decodes=0)
    x = torch.arange(75).view(-1, 1)
    result = gdn_checkpoint.project_checkpoint_output(lambda t: (t + len(t), None), x, metadata)
    torch.testing.assert_close(result, torch.cat([part + size for part, size in zip(x.split(sizes), sizes)]))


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


@pytest.mark.parametrize("cache_dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_copy_checkpoint_states_rounds_valid_rows(cache_dtype):
    final = torch.tensor([1.00390625, 0.12345, 0.333], dtype=torch.float32).reshape(3, 1, 1, 1)
    states = torch.full_like(final, -1.0)
    checkpoint = SimpleNamespace(
        checkpoint_offsets=torch.tensor([64, 0, 64], dtype=torch.int32),
        valid_state_mask=torch.tensor([True, False, True]),
    )
    valid_offsets = gdn_checkpoint._copy_checkpoint_states(checkpoint, [64, 64, 64], final, states, cache_dtype)
    if cache_dtype == torch.float32:
        assert valid_offsets is None
        expected = final
    else:
        assert valid_offsets == [64, 0, 64]
        expected = final.clone()
        expected[[0, 2]] = final[[0, 2]].to(cache_dtype).to(final.dtype)
    torch.testing.assert_close(states, expected, rtol=0, atol=0)


def test_segment_metadata_caches_host_descriptors():
    first = gdn_checkpoint._segment_metadata((64, 5, 128))
    assert gdn_checkpoint._segment_metadata((64, 5, 128)) is first
    assert first.cu_seqlens_host == (0, 64, 69, 197)


def test_copy_checkpoint_states_skips_exact_fp32_cache():
    final = torch.tensor([1.00390625, 0.12345, 0.333], dtype=torch.bfloat16).reshape(3, 1, 1, 1)
    states = torch.full(final.shape, -1.0)
    assert gdn_checkpoint._copy_checkpoint_states(SimpleNamespace(), [64, 64, 64], final, states, torch.float32) is None
    torch.testing.assert_close(states, final.float(), rtol=0, atol=0)


def test_cann_prefill_bf16_final_with_fp32_cache_and_invalid_row(monkeypatch):
    chunk = gdn_checkpoint._segment_metadata((73, 69))
    tokens = torch.arange(142).reshape(1, -1, 1, 1).to(torch.bfloat16)
    initial = torch.zeros(2, 1, 1, 1, dtype=torch.float32)
    states = torch.empty(2, 1, 1, 1, dtype=torch.float32)
    checkpoint = SimpleNamespace(
        offsets=[64, 64],
        checkpoint_offsets=torch.tensor([64, 0], dtype=torch.int32),
        state_indices=torch.tensor([5, -1], dtype=torch.int32),
        valid_state_mask=torch.tensor([True, False]),
    )
    calls = []

    monkeypatch.setattr(gdn_checkpoint, "l2norm_fwd", lambda x: x)

    def fake_cann(q, k, v, g, beta, *, initial_state, scale, actual_seq_lengths):
        calls.append((tuple(actual_seq_lengths.tolist()), initial_state.clone()))
        return v.clone(), (initial_state.float() + 0.333).to(torch.bfloat16)

    monkeypatch.setattr(gdn_checkpoint.DeviceOperator, "cann_gdn_prefill", staticmethod(fake_cann))
    output, final = gdn_checkpoint._run_cann_prefill((tokens,) * 5, initial, chunk, checkpoint, states, torch.float32)

    prefix_final = (initial + 0.333).to(torch.bfloat16)
    assert len(calls) == 2
    assert calls[0][0] == (64, 64)
    assert calls[1][0] == (9, 5)
    torch.testing.assert_close(states, prefix_final.float(), rtol=0, atol=0)
    expected_final = (states + 0.333).to(torch.bfloat16)
    assert final.dtype == torch.bfloat16
    torch.testing.assert_close(output, tokens)
    torch.testing.assert_close(final, expected_final)
    assert not hasattr(checkpoint, "valid_offsets")


@pytest.mark.parametrize("offsets", [None, [0, 0]])
def test_cann_prefill_without_active_checkpoint_runs_single_batch(monkeypatch, offsets):
    lengths = (7, 9)
    chunk = gdn_checkpoint._segment_metadata(lengths)
    tokens = torch.arange(16).reshape(1, 16, 1, 1).to(torch.bfloat16)
    gate = torch.zeros(1, 16, 1, dtype=torch.float32)
    beta = torch.zeros(1, 16, 1, dtype=torch.bfloat16)
    inputs = (tokens, tokens, tokens, gate, beta)
    initial = torch.zeros(2, 1, 1, 1)
    checkpoint = (
        None
        if offsets is None
        else SimpleNamespace(offsets=offsets, checkpoint_offsets=torch.zeros(2, dtype=torch.int32))
    )
    states = None if offsets is None else torch.full((2, 1, 1, 1), 5.0)
    norm_calls, cann_calls = [], []

    def fake_norm(x):
        norm_calls.append(x)
        return x

    monkeypatch.setattr(gdn_checkpoint, "l2norm_fwd", fake_norm)

    def fake_cann(q, k, v, g, beta, *, initial_state, scale, actual_seq_lengths):
        cann_calls.append((actual_seq_lengths.tolist(), initial_state, q.shape))
        return v.clone(), torch.zeros_like(initial_state)

    monkeypatch.setattr(gdn_checkpoint.DeviceOperator, "cann_gdn_prefill", staticmethod(fake_cann))
    output, final = gdn_checkpoint._run_cann_prefill(inputs, initial, chunk, checkpoint, states, torch.float32)

    assert len(norm_calls) == 2
    assert len(cann_calls) == 1
    assert cann_calls[0][0] == [7, 9]
    assert cann_calls[0][1] is initial
    torch.testing.assert_close(output, tokens)
    assert final.shape == initial.shape
    if states is not None:
        assert torch.equal(states, torch.full_like(states, 5.0))


def test_cann_prefill_splits_checkpoint_and_preserves_row_order(monkeypatch):
    lengths = (73, 5, 141)
    total = sum(lengths)
    chunk = gdn_checkpoint._segment_metadata(lengths)
    tokens = torch.arange(total).reshape(1, -1, 1, 1).to(torch.bfloat16)
    gate = torch.zeros(1, total, 1, dtype=torch.float32)
    beta = torch.zeros(1, total, 1, dtype=torch.bfloat16)
    inputs = (tokens, tokens, tokens, gate, beta)
    initial = torch.arange(3, dtype=torch.float32).reshape(3, 1, 1, 1)
    states = torch.full((3, 1, 1, 1), -1.0)
    offsets = [64, 0, 128]
    checkpoint = SimpleNamespace(
        offsets=offsets,
        checkpoint_offsets=torch.tensor(offsets, dtype=torch.int32),
        state_indices=torch.tensor([2, 3, 4], dtype=torch.int32),
        valid_state_mask=torch.tensor([True, True, True]),
    )
    norm_calls, calls = [], []

    def fake_norm(x):
        norm_calls.append(x)
        return x

    monkeypatch.setattr(gdn_checkpoint, "l2norm_fwd", fake_norm)

    def fake_cann(q, k, v, g, beta, *, initial_state, scale, actual_seq_lengths):
        calls.append((tuple(actual_seq_lengths.tolist()), initial_state.clone()))
        return v.clone(), (initial_state.float() + 0.333).to(torch.bfloat16)

    monkeypatch.setattr(gdn_checkpoint.DeviceOperator, "cann_gdn_prefill", staticmethod(fake_cann))
    output, final = gdn_checkpoint._run_cann_prefill(inputs, initial, chunk, checkpoint, states, torch.float32)

    prefix_final = (initial + 0.333).to(torch.bfloat16)
    assert len(norm_calls) == 2
    assert len(calls) == 2
    assert calls[0][0] == (64, 5, 128)
    assert calls[1][0] == (9, 13)
    torch.testing.assert_close(calls[0][1], initial)
    torch.testing.assert_close(states, prefix_final.float(), rtol=0, atol=0)
    torch.testing.assert_close(calls[1][1], states[[0, 2]].to(torch.float32), rtol=0, atol=0)
    expected_final = prefix_final.clone()
    expected_final[[0, 2]] = (states[[0, 2]] + 0.333).to(torch.bfloat16)
    torch.testing.assert_close(output, tokens)
    torch.testing.assert_close(final, expected_final)
    assert not hasattr(checkpoint, "valid_offsets")


def test_cann_prefill_keeps_unreserved_fp32_row_unsplit(monkeypatch):
    chunk = gdn_checkpoint._segment_metadata((73, 69))
    tokens = torch.arange(142).reshape(1, -1, 1, 1).to(torch.bfloat16)
    initial = torch.zeros(2, 1, 1, 1, dtype=torch.bfloat16)
    states = torch.empty(2, 1, 1, 1, dtype=torch.float32)
    checkpoint = SimpleNamespace(
        offsets=[64, 64],
        checkpoint_offsets=torch.tensor([64, 0], dtype=torch.int32),
        state_indices=torch.tensor([5, -1], dtype=torch.int32),
        valid_state_mask=torch.tensor([True, False]),
    )
    calls = []

    monkeypatch.setattr(gdn_checkpoint, "l2norm_fwd", lambda x: x)

    def fake_cann(q, k, v, g, beta, *, initial_state, scale, actual_seq_lengths):
        calls.append((tuple(actual_seq_lengths.tolist()), initial_state))
        return v.clone(), initial_state.float() + 0.333

    monkeypatch.setattr(gdn_checkpoint.DeviceOperator, "cann_gdn_prefill", staticmethod(fake_cann))
    _, final = gdn_checkpoint._run_cann_prefill((tokens,) * 5, initial, chunk, checkpoint, states, torch.bfloat16)

    assert len(calls) == 3
    assert calls[0][0] == (64, 64)
    assert calls[1][0] == (9,)
    assert calls[1][1].dtype == torch.bfloat16
    assert calls[1][1].shape[0] == 1
    assert calls[2][0] == (5,)
    assert calls[2][1].dtype == torch.float32
    assert calls[2][1].shape[0] == 1
    assert states[1].item() == pytest.approx(0.333)
    assert final[1].item() == pytest.approx(0.666)
    assert checkpoint.valid_offsets == [64, 0]


def test_cann_gdn_prefill_operator_converts_layout_and_dtype(monkeypatch):
    tokens, nk, nv, d = 7, 2, 4, 8
    q = torch.randn(1, tokens, nk, d).to(torch.bfloat16)
    k = torch.randn(1, tokens, nk, d).to(torch.bfloat16)
    v = torch.randn(1, tokens, nv, d).to(torch.bfloat16)
    g = torch.randn(1, tokens, nv).to(torch.bfloat16)
    beta = torch.randn(1, tokens, nv)
    initial = torch.randn(2, nv, d, d)
    actual = torch.tensor([3, 4], dtype=torch.int64)
    expected_out = torch.randn(tokens, nv, d).to(torch.bfloat16)
    expected_final = torch.randn(2, nv, d, d).to(torch.bfloat16)

    def fake_op(q_in, k_in, v_in, *, beta, initial_state, actual_seq_lengths, scale, g):
        assert q_in.shape == (tokens, nk, d) and q_in.is_contiguous() and q_in.dtype == torch.bfloat16
        assert k_in.shape == (tokens, nk, d) and k_in.is_contiguous() and k_in.dtype == torch.bfloat16
        assert v_in.shape == (tokens, nv, d) and v_in.is_contiguous() and v_in.dtype == torch.bfloat16
        assert g.shape == (tokens, nv) and g.is_contiguous() and g.dtype == torch.float32
        assert beta.shape == (tokens, nv) and beta.is_contiguous() and beta.dtype == torch.bfloat16
        assert initial_state.shape == (2, nv, d, d)
        assert initial_state.dtype == torch.bfloat16 and initial_state.is_contiguous()
        assert actual_seq_lengths.dtype == torch.int32
        assert actual_seq_lengths.tolist() == [3, 4]
        assert scale == d**-0.5
        return expected_out, expected_final

    monkeypatch.setattr(device_op.torch_npu, "npu_chunk_gated_delta_rule", fake_op, raising=False)
    out, final = BaseDeviceAdaptor.cann_gdn_prefill(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=initial, scale=d**-0.5, actual_seq_lengths=actual
    )
    assert out.shape == (1, tokens, nv, d)
    assert torch.equal(out.squeeze(0), expected_out)
    assert final is expected_final


@pytest.mark.parametrize(
    "cann_flag,probe,fla_available,q_dtype,expected",
    [
        (True, True, True, torch.bfloat16, "cann"),
        (True, False, True, torch.bfloat16, "fla"),
        (True, False, False, torch.bfloat16, "triton"),
        (False, True, True, torch.bfloat16, "fla"),
        (False, True, False, torch.bfloat16, "triton"),
        (True, True, True, torch.float16, "triton"),
    ],
)
def test_gdn_checkpoint_backend_selection(monkeypatch, cann_flag, probe, fla_available, q_dtype, expected):
    profile = get_hardware_profile(AscendDeviceType.A2)
    monkeypatch.setattr(gdn_checkpoint, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(AscendGatedDeltaNetAttention, "_probe_fused_chunk", staticmethod(lambda: probe))
    monkeypatch.setattr(gdn, "_get_fla_gdn_prefill_op", lambda: object() if fla_available else None)
    calls = []
    output = torch.zeros(1)
    final = torch.zeros(1, 1)

    def mark(name):
        def backend(*args, **kwargs):
            calls.append(name)
            return output, final

        return backend

    monkeypatch.setattr(gdn_checkpoint, "_run_cann_prefill", mark("cann"))
    monkeypatch.setattr(gdn_checkpoint, "_run_fla_prefill", mark("fla"))
    monkeypatch.setattr(gdn_checkpoint, "chunk_gated_delta_rule_checkpoint", mark("triton"))
    layer = SimpleNamespace(
        _ascend_cann_gdn_prefill=cann_flag,
        kv_cache=(torch.zeros(1), SimpleNamespace(dtype=torch.float32)),
        _checkpoint_exporter=Mock(),
    )
    metadata = SimpleNamespace(
        checkpoint=None,
        prefill_query_start_loc=torch.zeros(2, dtype=torch.int32),
        non_spec_prefill_metadata=SimpleNamespace(chunk=SimpleNamespace(cu_seqlens_host=(0, 16))),
    )
    q = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=q_dtype)
    result_output, result_final = gdn_checkpoint.run_gdn_checkpoint_prefill(
        layer, metadata, None, q, object(), object(), object(), object(), torch.zeros(1, 1, 1, 1)
    )
    assert calls == [expected]
    assert result_output is output
    torch.testing.assert_close(result_final, final.transpose(-1, -2) if expected == "triton" else final)
