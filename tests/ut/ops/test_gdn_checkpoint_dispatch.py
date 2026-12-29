# SPDX-License-Identifier: Apache-2.0
"""Checkpoint integration tests using production functions and CPU tensors."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend.attention import gdn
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
@pytest.mark.parametrize("native", [False, True])
def test_initialize_gdn_checkpoints(monkeypatch, producer, native):
    monkeypatch.setattr(
        gdn_checkpoint, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A3)
    )
    monkeypatch.setattr(gdn, "use_fla_checkpoint_prefill", lambda: native)
    monkeypatch.setattr(gdn, "get_forward_context", lambda: SimpleNamespace(attn_metadata=None))
    config = SimpleNamespace(gdn_internal_prefill_checkpoints=True)
    monkeypatch.setattr(gdn_checkpoint, "get_ascend_config", lambda: config)
    layer = torch.nn.Module()
    layer.vllm_config = producer_config()
    if producer:
        assert gdn_checkpoint._supports_checkpoint_boundary_policy(layer.vllm_config)
    else:
        layer.vllm_config.kv_transfer_config = None
    layer.head_k_dim = layer.head_v_dim = 128
    layer.conv_kernel_size = 4
    layer._exports_checkpoints = True
    layer.num_v_heads = layer.tp_size = 1
    layer.vllm_config.scheduler_config.max_num_seqs = 2
    layer.vllm_config.compilation_config = SimpleNamespace()

    gdn_checkpoint.initialize_gdn_checkpoints(layer)

    assert layer._ascend_internal_checkpoint_enabled
    assert layer._ascend_gdn_prefill_backend == ("fla" if native else "triton")
    assert layer._checkpoint_alignment == 64
    assert layer._checkpoint_exporter.state_len == 3
    gdn.AscendGatedDeltaNetAttention._forward_core(layer, *(torch.empty(1) for _ in range(4)))
    assert (layer._ascend_checkpoint_workspace is None) is native


@pytest.mark.parametrize("tp_size", [1, 2])
@pytest.mark.parametrize("available", [True, False])
def test_chunk32_checkpoint_requires_fla_on_producer(monkeypatch, available, tp_size):
    config = SimpleNamespace(gdn_internal_prefill_checkpoints=True)
    monkeypatch.setattr(gdn_checkpoint, "get_ascend_config", lambda: config)
    monkeypatch.setattr(
        gdn_checkpoint, "get_current_hardware_profile", lambda: get_hardware_profile(AscendDeviceType.A5)
    )
    monkeypatch.setattr(gdn, "use_fla_checkpoint_prefill", lambda: available)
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


def test_split_fla_shares_contiguous_qkv_between_stages(monkeypatch):
    from vllm_ascend.device.device_op import DeviceOperator

    plan = SimpleNamespace(pack=None, first_tokens=128, first=0, second=1, tail_rows=None)
    meta = SimpleNamespace(
        non_spec_prefill_metadata=SimpleNamespace(fla_checkpoint_plan=plan),
        checkpoint=None,
        prefill_query_start_loc=None,
    )
    qkv = [torch.randn(1, heads, 145, 8).transpose(1, 2) for heads in (2, 2, 4)]
    spans = []

    def prefill(q, k, v, g, beta, state, *args, **kwargs):
        assert kwargs["disable_recompute"]
        spans.append((q, k, v))
        return v, state

    monkeypatch.setattr(DeviceOperator, "fla_gdn_prefill", prefill)
    monkeypatch.setattr(gdn_checkpoint, "_write_gdn_checkpoint", lambda *args: None)
    gates = torch.zeros(1, 145, 4)
    initial = torch.zeros(1, 4, 8, 8)
    output, _ = gdn_checkpoint.run_fla_checkpoint_prefill(None, meta, None, *qkv, gates, gates, initial, None)
    torch.testing.assert_close(output, qkv[2])
    for first, tail, source in zip(*spans, qkv, strict=True):
        assert first.is_contiguous() and tail.is_contiguous()
        assert first.untyped_storage().data_ptr() == tail.untyped_storage().data_ptr()
        torch.testing.assert_close(first, source[:, :128])
        torch.testing.assert_close(tail, source[:, 128:])


@pytest.mark.parametrize("offsets", [[64, 0, 128], [0, 64, 145], [129, 64, 0], [0, 0, 0], [64, 0, 0]])
def test_packed_final_states_without_full_h(monkeypatch, offsets):
    from vllm_ascend.attention import gdn_attn_builder as builder
    from vllm_ascend.device.device_op import BaseDeviceAdaptor, DeviceOperator

    lengths = [129, 64, 145]
    starts = torch.tensor([0, 129, 193, 338])
    calls = []

    def chunks(_, cu, device, build_device_metadata):
        indices = tuple(i for r, n in enumerate(cu.diff().tolist()) for c in range((n + 63) // 64) for i in (r, c))
        return SimpleNamespace(cu_seqlens_host=tuple(cu.tolist()), chunk_indices_chunk64_host=indices, keep_meta=None)

    monkeypatch.setattr(builder, "_build_non_spec_chunked_prefill_metadata", chunks)
    monkeypatch.setattr(DeviceOperator, "fla_gdn_prefill", staticmethod(BaseDeviceAdaptor.fla_gdn_prefill))
    plan = builder.plan_fla_checkpoints(None, lengths, offsets, torch.device("cpu"))
    meta = SimpleNamespace(
        non_spec_prefill_metadata=SimpleNamespace(
            chunk=chunks(None, starts, torch.device("cpu"), False),
            fla_checkpoint_plan=plan,
        ),
        checkpoint=SimpleNamespace(checkpoint_offsets=torch.tensor(offsets)),
        prefill_query_start_loc=starts,
    )
    saved = []
    state_ptrs: list[int] = []

    def save(layer, checkpoint, raw_qkv, states, cu_seqlens):
        assert states.dtype == torch.bfloat16 and states.is_contiguous()
        assert states.data_ptr() == state_ptrs[0]
        saved.append(states.clone())

    monkeypatch.setattr(gdn_checkpoint, "_write_gdn_checkpoint", save)

    def kernel(q, k, v, g, beta, **kwargs):
        assert kwargs["chunk_size"] == 64 and kwargs["output_final_state"] and kwargs["disable_recompute"]
        assert not {"checkpoint_offsets", "checkpoint_state", "return_intermediate_states"}.intersection(kwargs)
        cu = kwargs["cu_seqlens"]
        calls.append(len(cu) - 1)
        y = v if kwargs["layout"] == "BSND" else v.transpose(1, 2)
        parts = [
            y[:, lo:hi].cumsum(1) + kwargs["initial_state"][i]
            for i, (lo, hi) in enumerate(zip(cu[:-1], cu[1:], strict=True))
        ]
        last = torch.cat([x[:, -1:] for x in parts], 0)
        state_ptrs.append(last.data_ptr())
        return torch.cat(parts, 1), last

    x = torch.ones(1, 338, 1, 1, dtype=torch.bfloat16)
    init = torch.tensor([1, 2, 3], dtype=x.dtype).view(3, 1, 1, 1)
    output, final = gdn_checkpoint.run_fla_checkpoint_prefill(
        None, meta, None, x, x, x, x[..., 0], x[..., 0], init, kernel
    )
    tails = sum(0 < off < n for n, off in zip(lengths, offsets, strict=True))
    assert calls == ([3, tails] if tails else [3])
    assert saved[0].flatten().tolist() == [
        i + (off or n) for i, (n, off) in enumerate(zip(lengths, offsets, strict=True), 1)
    ]
    assert final.flatten().tolist() == [130, 66, 148]
    assert output.flatten().tolist() == [i + t for i, n in enumerate(lengths, 1) for t in range(1, n + 1)]
