# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

import vllm_ascend.models.glm5next.kda as model_kda
from vllm_ascend.device.hardware import device_type_from_soc_version
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.ops.tilelang import fused_kda
from vllm_ascend.utils import vllm_version_is


@pytest.mark.parametrize(
    ("soc_version", "has_tilelang", "expected"),
    [
        ("Ascend950DT_9581", True, True),
        ("Ascend950DT_9582", True, True),
        ("Ascend950PR_9579", True, True),
        ("Ascend950DT_9582", False, False),
        ("Ascend910B4", True, False),
        ("Ascend910_9382", True, False),
        ("Ascend310P3", True, False),
    ],
)
def test_fused_kda_hardware_eligibility(monkeypatch, soc_version, has_tilelang, expected):
    profile = get_hardware_profile(device_type_from_soc_version(soc_version))
    monkeypatch.setattr(fused_kda, "get_current_hardware_profile", lambda: profile)
    monkeypatch.setattr(fused_kda, "HAS_TILELANG", has_tilelang)
    layer = SimpleNamespace(
        use_recoverssm=True,
        tp_size=1,
        pcp_size=1,
        projection_tp=None,
        hidden_size=4096,
        num_heads=64,
        head_dim=128,
        conv_size=4,
    )
    assert fused_kda.supports_fused_kda(layer, SimpleNamespace(lora_config=None)) is expected


@pytest.mark.parametrize(
    ("starts", "pages", "checkpoints", "accepted", "eligible"),
    [
        ([0, 2, 4], [5, 1], [2, 6], [1, 2], True),
        ([0, 1, 4], [5, 1], [2, 6], [1, 2], False),
        ([0, 2, 4, 4], [5, 1], [2, 6], [1, 2], False),
        ([0, 2, 4], [5, 0], [2, 6], [1, 2], False),
        ([0, 2, 4], [5, 1], [2, 7], [1, 2], False),
        ([0, 2, 4], [5, 1], [2, 6], [1, 3], False),
    ],
)
def test_fused_kda_prepares_only_valid_uniform_requests(starts, pages, checkpoints, accepted, eligible):
    metadata = SimpleNamespace(
        num_spec_decodes=2,
        spec_state_indices_tensor=torch.tensor(checkpoints).unsqueeze(1),
        spec_query_start_loc=torch.tensor(starts),
        spec_decode_metadata=SimpleNamespace(
            spec_causal_conv1d=SimpleNamespace(
                cache_indices=torch.tensor(pages),
                num_accepted_tokens=torch.tensor(accepted),
            )
        ),
    )
    context = SimpleNamespace(additional_kwargs={})
    packed = fused_kda._get_fused_kda_inputs(context, metadata, 2, (6, 7, 2))
    if eligible:
        torch.testing.assert_close(packed, torch.tensor((pages, checkpoints, accepted), dtype=torch.int32))
    else:
        assert packed is None
    assert fused_kda._get_fused_kda_inputs(context, metadata, 2, (6, 7, 2)) is packed
    # The next forward can reuse the metadata object with different page IDs.
    metadata.spec_state_indices_tensor.zero_()
    next_context = SimpleNamespace(additional_kwargs={})
    assert fused_kda._get_fused_kda_inputs(next_context, metadata, 2, (6, 7, 2)) is None


@pytest.mark.parametrize("eligible", [False, True])
@pytest.mark.parametrize("needs_output_buffer", [False, True])
def test_fused_kda_uses_custom_op_boundary_or_falls_back(monkeypatch, eligible, needs_output_buffer):
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "kda"
    layer._enable_fused_kda = True
    layer.projection_tp = None
    layer.local_num_heads = 2
    layer.head_dim = 2
    layer.local_projection_size = 4
    hidden = torch.arange(8, dtype=torch.float32).view(2, 4)
    projected = torch.arange(36, dtype=torch.float32).view(2, 18)
    events = []

    def linear(name, fn):
        def run(x):
            events.append(name)
            return (fn(x),)

        return run

    layer.in_proj_qkvbfg_a = linear("in", lambda x: projected)
    layer.f_b_proj = linear("f", lambda x: x.repeat(1, 2))
    layer.g_b_proj = linear("g", lambda x: x.repeat(1, 2))
    layer.o_proj = linear("out", lambda x: x + 1)
    layer._forward_core = Mock(side_effect=lambda **kwargs: kwargs["core_attn_out"].fill_(5))
    layer.o_norm = Mock(side_effect=lambda x, g: x + 2)
    context = SimpleNamespace(attn_metadata={"kda": None})
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: context)

    def fast(model, merged, f_gate, g_gate, out, metadata, ctx):
        events.append("core")
        assert merged is projected and model is layer and ctx is context
        torch.testing.assert_close(f_gate.reshape(2, 4), projected[:, 14:16].repeat(1, 2))
        torch.testing.assert_close(g_gate.reshape(2, 4), projected[:, 16:].repeat(1, 2))
        if eligible:
            out.fill_(3)
        return eligible

    monkeypatch.setattr(model_kda, "try_fused_kda", fast)
    output_buffer = torch.zeros_like(hidden) if needs_output_buffer else None
    result = layer._forward(hidden, output_buffer)
    if needs_output_buffer:
        assert result is None
    assert events == ["in", "f", "g", "core", "out"]
    assert layer._forward_core.call_count == layer.o_norm.call_count == int(not eligible)
    torch.testing.assert_close(
        output_buffer if needs_output_buffer else result, torch.full_like(hidden, 4 if eligible else 8)
    )


def test_fused_kda_graph_warmup_without_metadata():
    context = SimpleNamespace(cudagraph_runtime_mode=fused_kda.CUDAGraphMode.FULL)
    assert fused_kda.try_fused_kda(None, None, None, None, None, None, context) is False


@pytest.mark.parametrize("mode", [fused_kda.CUDAGraphMode.NONE, fused_kda.CUDAGraphMode.FULL])
@pytest.mark.parametrize(("ordinary", "spec"), [(0, 0), (1, 0), (0, 1)])
def test_prefill_uses_native_kda_with_or_without_decode(monkeypatch, mode, ordinary, spec):
    monkeypatch.setattr(fused_kda, "GDNAttentionMetadata", SimpleNamespace)
    metadata = SimpleNamespace(
        num_prefills=1, num_decodes=ordinary, num_spec_decodes=spec, fused_kda_sequences=object()
    )
    assert not fused_kda.try_fused_kda(
        None, None, None, None, None, metadata, SimpleNamespace(cudagraph_runtime_mode=mode)
    )


def test_fused_kda_reuses_binding_and_launches_one_verifier(monkeypatch):
    events = Mock()
    factory = Mock(return_value=events.verify)
    factory.supports_tuned_device.return_value = True
    monkeypatch.setattr(fused_kda, "FusedKDAVerify", factory)
    monkeypatch.setattr(fused_kda, "GDNAttentionMetadata", SimpleNamespace)
    monkeypatch.setattr(torch, "npu", SimpleNamespace(is_current_stream_capturing=lambda: False), raising=False)
    monkeypatch.setattr(fused_kda, "wait_for_kv_layer_from_connector", events.wait, raising=False)
    monkeypatch.setattr(fused_kda, "maybe_save_kv_layer_to_connector", events.save, raising=False)

    records = SimpleNamespace(
        **{name: torch.empty(1, 1, 2, 1) for name in ("correction", "key_gate", "decay_cache", "normalized_key_cache")}
    )
    layer = SimpleNamespace(
        prefix="kda",
        _fused_kda_binding=None,
        _merged_conv_weight=object(),
        _conv_state_dim_first=False,
        num_spec=1,
        recoverssm_records=records,
        kv_cache=(torch.empty(2, 4, 1), torch.empty(2, 1)),
    )
    metadata = SimpleNamespace(
        num_prefills=0,
        num_decodes=0,
        num_spec_decodes=1,
        num_actual_tokens=2,
        spec_state_indices_tensor=torch.tensor([[1]]),
        spec_query_start_loc=torch.tensor([0, 2]),
        spec_decode_metadata=SimpleNamespace(
            spec_causal_conv1d=SimpleNamespace(
                cache_indices=torch.tensor([1]),
                num_accepted_tokens=torch.tensor([1]),
            )
        ),
    )
    device = SimpleNamespace(type="npu")

    def activation(shape):
        tensor = Mock(device=device, dtype=torch.bfloat16, shape=shape)
        tensor.is_contiguous.return_value = True
        return tensor

    projected = activation((2, 24896))
    f_gate = activation((1, 2, 64, 128))
    g_gate = activation((2, 64, 128))
    out = activation((1, 2, 64, 128))
    conv, state = layer.kv_cache
    layer.kv_cache = Mock(device=device, size=conv.size), state
    context = SimpleNamespace(cudagraph_runtime_mode=fused_kda.CUDAGraphMode.NONE, additional_kwargs={})
    for _ in range(2):
        assert fused_kda.try_fused_kda(layer, projected, f_gate, g_gate, out, metadata, context)
    factory.assert_called_once_with(layer, records_by_request=True)
    assert [event[0] for event in events.mock_calls] == ["wait", "verify", "save"] * 2
    assert events.verify.call_args_list[0].args[3] is events.verify.call_args_list[1].args[3]


@pytest.mark.parametrize("needs_output_buffer", [False, True])
def test_projection_tp_uses_shared_kda_boundary_with_live_metadata(monkeypatch, needs_output_buffer):
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "projection_tp"
    layer._needs_output_buffer = needs_output_buffer
    layer.local_num_heads, layer.head_dim = 1, 4
    context = SimpleNamespace(attn_metadata=None, no_compile_layers={layer.prefix: layer})
    seen = []

    def project(owner, hidden):
        assert owner is layer
        seen.append(("projection", context.attn_metadata))
        padded = torch.nn.functional.pad(hidden, (0, 0, 0, 1))
        return padded * 2, torch.zeros(1, 3, 1, 4), torch.zeros(1, 3, 1), torch.zeros(3, 1, 4)

    def core(qkv_proj_states, g1, beta, core_attn_out):
        seen.append(("core", context.attn_metadata))
        if context.attn_metadata is None:
            core_attn_out.zero_()
        else:
            core_attn_out.copy_(qkv_proj_states.view(1, 3, 1, 4))

    def norm(output, gate):
        seen.append(("norm", context.attn_metadata))
        return output

    def output_projection(hidden):
        seen.append(("output", context.attn_metadata))
        return hidden * 3, None

    layer.projection_tp = SimpleNamespace(project=project)
    layer._forward_core, layer.o_norm, layer.o_proj = core, norm, output_projection
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: context)
    name = "glm5next_kda_forward_with_output" if needs_output_buffer else "glm5next_kda_forward"
    library = torch.library.Library("vllm", "IMPL", "CPU")
    hidden = torch.arange(8, dtype=torch.float32).view(2, 4)
    try:
        # CPU-platform runs already register the kernel when importing KDA.
        if not torch._C._dispatch_has_kernel_for_dispatch_key(f"vllm::{name}", "CPU"):
            library.impl(name, getattr(model_kda, name))
        with torch.inference_mode():
            compiled = torch.compile(layer, backend="eager", fullgraph=True)
            torch.testing.assert_close(compiled(hidden, torch.arange(2)), torch.zeros_like(hidden))
            context.attn_metadata = {"live": True}
            torch.testing.assert_close(compiled(hidden, torch.arange(2)), hidden * 6)
    finally:
        library._destroy()
    assert seen == [
        (stage, metadata) for metadata in (None, {"live": True}) for stage in ("projection", "core", "norm", "output")
    ]


@pytest.mark.parametrize("needs_output_buffer", [False, True])
def test_projection_tp_all_empty_skips_core_and_output(monkeypatch, needs_output_buffer):
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "empty_projection_tp"
    layer.projection_tp = SimpleNamespace(project=lambda owner, hidden: None)
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: SimpleNamespace(attn_metadata={}))
    hidden = torch.empty(0, 4)
    output = torch.empty_like(hidden) if needs_output_buffer else None
    result = layer._forward(hidden, output)
    if needs_output_buffer:
        assert result is None
    else:
        assert result is not None and result.shape == hidden.shape


def test_glm_kda_backend_declares_pcp_support() -> None:
    backend = model_kda.Glm5NextLinearAttention.get_attn_backend(None)

    assert backend.supports_pcp()
    assert not model_kda.AscendGDNHostMetadataBackend.supports_pcp()
    assert backend.get_builder_cls() is model_kda.Glm5NextGDNHostMetadataBuilder


@pytest.mark.parametrize(
    "pcp_size,pcp_rank,is_prefilling,decode_sharded",
    [
        pytest.param(
            pcp_size,
            pcp_rank,
            is_prefilling,
            decode_sharded,
            id=f"pcp{pcp_size}-rank{pcp_rank}-{batch_kind}-sharded{decode_sharded}",
        )
        for pcp_size, pcp_rank in ((1, 0), (2, 0), (2, 1))
        for batch_kind, is_prefilling in (("decode", [False]), ("prefill", [True]), ("mixed", [False, True]))
        # The flag only changes execution for PCP decode and mixed batches.
        for decode_sharded in ((False, True) if pcp_size > 1 and batch_kind != "prefill" else (False,))
    ],
)
@pytest.mark.parametrize("needs_output_buffer", [False, True])
@pytest.mark.parametrize("pcp_projection", [False, True])
def test_kda_pcp_restores_global_order_and_returns_local_output(
    monkeypatch, pcp_size, pcp_rank, is_prefilling, needs_output_buffer, pcp_projection, decode_sharded
):
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer"
    # Set by __init__ from the CUDA graph mode, which this fixture skips.
    # True dispatches to the mutable op writing a graph-owned buffer, False to
    # the variant returning its own output.
    layer._needs_output_buffer = needs_output_buffer
    layer.projection_tp = None
    layer.is_pcp_decode_sharded = decode_sharded and pcp_size > 1
    layer.local_projection_size = 2
    layer.local_num_heads = 1
    layer.head_dim = 2

    def project(x):
        projected = torch.zeros(x.shape[0], 11)
        projected[:, 0] = x[:, 0]
        return projected, None

    layer.in_proj_qkvbfg_a = project
    layer.f_b_proj = lambda x: (torch.zeros(x.shape[0], 2), None)
    layer.g_b_proj = lambda x: (torch.zeros(x.shape[0], 2), None)
    # The gated norm runs directly inside the unified custom op.
    layer.o_norm = lambda output, gate: output
    layer.o_proj = lambda x: (x, None)
    if pcp_projection:
        projection = model_kda.PCPRowParallelLinear.__new__(model_kda.PCPRowParallelLinear)
        torch.nn.Module.__init__(projection)
        projection.input_is_parallel = True
        projection.tp_rank, projection.tp_size = pcp_rank, pcp_size
        projection.skip_bias_add = True
        projection.bias = None
        projection.reduce_results = True
        projection.return_bias = True
        projection.quant_method = SimpleNamespace(apply=lambda _, inputs, bias: inputs)
        projection.pcp_group = SimpleNamespace(
            world_size=pcp_size,
            all_reduce=Mock(side_effect=lambda values: values),
            reduce_scatter=Mock(side_effect=lambda values, dim: values.chunk(pcp_size, dim=dim)[pcp_rank]),
        )
        projection.tp_group = SimpleNamespace(world_size=1)
        layer.o_proj = projection
    seen = []

    def run_kda(qkv_proj_states, g1, beta, core_attn_out):
        seen.extend(qkv_proj_states[:, 0].tolist())
        core_attn_out[0, :, 0, 0] = qkv_proj_states[:, 0]
        core_attn_out[0, :, 0, 1].zero_()

    layer._forward_core = run_kda
    mixed = is_prefilling == [False, True]
    gathered_rows = [0, 1, 2, 5, 0, 1, 3, 4] if mixed else [0, 1, 6, -1, 2, 3, 4, 5]
    restore = [0, 1, 2, 6, 7, 3] if mixed else [0, 1, 4, 5, 6, 7, 2]
    mapping = [0, 1, 2, 5, 0, 1, 3, 4] if mixed else [0, 1, 6, 0, 2, 3, 4, 5]
    if decode_sharded and mixed:
        gathered_rows, restore, mapping = (
            [0, 1, 2, 5, 3, 4, -1, -1],
            [0, 1, 2, 4, 5, 3],
            [0, 1, 2, 5, 3, 4, 0, 0],
        )
    elif decode_sharded and not any(is_prefilling):
        # One request: the other PCP rank still advances its state heads.
        gathered_rows, restore, mapping = [0, -1, -1, -1, -1, -1, -1, -1], [0], [0] * 8
    pcp_context = SimpleNamespace(
        global_batch=SimpleNamespace(is_prefilling_np=torch.tensor(is_prefilling), has_prefill=any(is_prefilling)),
        hidden_restore_idx=torch.tensor(restore),
        padded_gather_idx=torch.tensor(mapping),
    )
    gathers_pcp = pcp_size > 1 and (any(is_prefilling) or decode_sharded)
    metadata = SimpleNamespace(pcp_context=pcp_context if pcp_size > 1 else None)
    monkeypatch.setattr(
        model_kda,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"layer": metadata}, no_compile_layers={"layer": layer}),
    )
    gathered = torch.tensor(gathered_rows, dtype=torch.float32)[:, None].expand(-1, 2).clone()
    pcp_group = SimpleNamespace(
        world_size=pcp_size,
        rank_in_group=pcp_rank,
        all_gather=lambda x, dim: gathered if gathers_pcp else pytest.fail("batch must not gather PCP tokens"),
    )
    layer.pcp_group = pcp_group
    layer.pcp_size = pcp_group.world_size
    layer.pcp_rank = pcp_group.rank_in_group

    # Both KDA custom ops are registered against the NPU dispatch key, so a CPU
    # runner cannot dispatch them. Call their implementations directly instead.
    monkeypatch.setattr(torch.ops.vllm, "glm5next_kda_forward_with_output", model_kda.glm5next_kda_forward_with_output)
    monkeypatch.setattr(torch.ops.vllm, "glm5next_kda_forward", model_kda.glm5next_kda_forward)

    local_input = gathered[pcp_rank * 4 : (pcp_rank + 1) * 4]
    output = layer(local_input, torch.arange(4))

    assert seen == (list(range(len(restore))) if gathers_pcp else local_input[:, 0].tolist())
    expected = mapping[pcp_rank * 4 : (pcp_rank + 1) * 4] if gathers_pcp else local_input[:, 0].tolist()
    assert output[:, 0].tolist() == expected
    assert torch.count_nonzero(output[:, 1]) == 0
    if pcp_projection:
        use_reduce_scatter = gathers_pcp and (decode_sharded or not mixed)
        assert projection.pcp_group.reduce_scatter.call_count == int(use_reduce_scatter)
        assert projection.pcp_group.all_reduce.call_count == int(pcp_size > 1 and not use_reduce_scatter)
        if mixed and pcp_size > 1 and not decode_sharded:
            assert projection.pcp_group.all_reduce.call_args.args[0].shape[0] == 6


@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("needs_output_buffer", [False, True])
def test_kda_decode_advances_state_when_request_ownership_changes(monkeypatch, rank, needs_output_buffer):
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer"
    layer.is_pcp_decode_sharded = True
    layer.pcp_size, layer.pcp_rank = 2, rank
    layer.projection_tp = None
    layer.local_projection_size, layer.local_num_heads, layer.head_dim = 2, 1, 2
    layer.in_proj_qkvbfg_a = lambda x: (torch.nn.functional.pad(x, (0, 9)), None)
    layer.f_b_proj = layer.g_b_proj = lambda x: (torch.zeros(x.shape[0], 2), None)
    layer.o_norm = lambda output, gate: output
    layer.o_proj = lambda x: (x, None)
    metadata = SimpleNamespace()
    context = SimpleNamespace(attn_metadata={"layer": metadata})
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: context)
    state: dict[str, float] = {}

    def recurrent(qkv_proj_states, g1, beta, core_attn_out):
        # A CPU recurrence makes stale or misordered request state observable;
        # the device convolution and KDA kernels are outside this routing test.
        assert qkv_proj_states.shape[0] == len(metadata.request_ids)
        core_attn_out.zero_()
        for row, req in enumerate(metadata.request_ids):
            state[req] = state.get(req, 0) + qkv_proj_states[row, 0].item()
            core_attn_out[0, row, 0, 0] = state[req]

    layer._forward_core = recurrent
    steps = [
        (["a", "b", "c"], [10, 20, 30], [0, 2, 1, 0], [0, 2, 1], [10, 20, 30]),
        (["b", "c"], [1, 2], [0, 1], [0, 1], [21, 32]),
        (["c"], [3], [0, 0], [0], [35]),
    ]
    for requests, values, mapping, restore, expected_global in steps:
        metadata.request_ids = requests
        metadata.pcp_context = SimpleNamespace(
            global_batch=SimpleNamespace(
                is_prefilling_np=torch.zeros(len(requests), dtype=torch.bool), has_prefill=False
            ),
            hidden_restore_idx=torch.tensor(restore),
            padded_gather_idx=torch.tensor(mapping),
        )
        global_hidden = torch.tensor([[value, 0] for value in values], dtype=torch.float32)
        gathered = global_hidden[mapping]
        layer.pcp_group = SimpleNamespace(all_gather=Mock(return_value=gathered))
        local_input = gathered.chunk(2)[rank]
        output_buffer = torch.empty_like(local_input) if needs_output_buffer else None
        result = layer._forward(local_input, output_buffer)
        output = output_buffer if needs_output_buffer else result
        expected = torch.tensor(expected_global, dtype=torch.float32)[mapping].chunk(2)[rank]
        torch.testing.assert_close(output[:, 0], expected)
        layer.pcp_group.all_gather.assert_called_once()
    assert state == {"a": 10, "b": 21, "c": 35}


@pytest.mark.parametrize("recover", [False, True])
def test_cache_spec_allocates_one_checkpoint_and_compact_records(recover):
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.use_recoverssm = recover
    layer.tp_size, layer.num_heads, layer.head_dim, layer.num_spec, layer.conv_size = 4, 8, 128, 5, 4
    layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    cache = SimpleNamespace(
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype="auto",
        use_kda_recoverssm=recover,
        use_replayssm=recover,
        mamba_block_size=16,
        mamba_page_size_padded=None,
        mamba_cache_mode="none",
        enable_prefix_caching=False,
    )
    layer.cache_config = cache
    config = SimpleNamespace(cache_config=cache, num_speculative_tokens=5)
    if vllm_version_is("0.34.0"):
        spec = layer.get_kv_cache_spec(config)
        assert spec.num_speculative_blocks == (0 if recover else 5)
    else:
        allocation = layer.get_kv_cache_config(config)
        spec = allocation.spec
        assert allocation.manager_config.params.num_speculative_blocks == (0 if recover else 5)
    assert spec.shapes[1] == (2, 128, 128)
    assert len(spec.shapes) == len(spec.dtypes) == 2
    assert spec.dtypes == (torch.bfloat16, torch.float32)


@pytest.mark.parametrize(
    ("speculative", "spec_only", "recover"),
    [(False, False, False), (True, False, False), (True, True, False), (True, False, True), (True, True, True)],
)
@pytest.mark.parametrize("dim_first", [False, True])
def test_decode_and_prefill_use_their_own_metadata_and_merge_outputs(
    monkeypatch, speculative, spec_only, dim_first, recover
):
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer"
    layer.local_num_heads = 1
    layer.head_dim = layer.local_projection_size = 128
    layer.kda_lower_bound = -4.0
    layer.use_recoverssm = recover
    layer.num_spec = 1
    state_shape = (8, 384, 6) if dim_first else (8, 6, 384)
    layer.kv_cache = (torch.zeros(state_shape, dtype=torch.bfloat16), torch.zeros(8, 1, 128, 128))
    layer.recoverssm_records = (
        SimpleNamespace(
            correction=torch.zeros(1, 1, 2, 128),
            key_gate=torch.zeros(1, 1, 2, 256, dtype=torch.bfloat16),
            decay_cache=None,
            normalized_key_cache=None,
        )
        if recover
        else None
    )
    layer._conv_state_dim_first = dim_first
    layer._merged_conv_weight = None
    # Checkpoints retain FP32 convolution weights; AscendC needs the activation
    # dtype and [width, q|k|v] ordering in the cached packed weight.
    layer.conv1d = SimpleNamespace(
        weight=torch.arange(1, 4).repeat_interleave(128).float().view(384, 1, 1).expand(-1, 1, 4)
    )
    layer.A_log = torch.zeros(1)
    layer.dt_bias = torch.zeros(128)
    layer.process_weights_after_loading(torch.bfloat16)
    tokens = 2 if spec_only else (5 if speculative else 4)
    metadata = object.__new__(model_kda.GDNAttentionMetadata)
    values = dict(
        has_initial_state=torch.tensor([True, False]),
        non_spec_query_start_loc=torch.tensor([0, 1, 4]),
        non_spec_state_indices_tensor=torch.tensor([2, 5]),
        num_actual_tokens=tokens,
        spec_sequence_masks=None,
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        num_accepted_tokens=None,
        num_spec_decodes=0,
        num_prefills=1,
        num_decodes=1,
        num_decode_tokens=1,
        prefill_state_indices=torch.tensor([5]),
        prefill_has_initial_state=torch.tensor([False]),
        non_spec_prefill_metadata=SimpleNamespace(chunk=object()),
    )
    if speculative:
        values.update(
            has_initial_state=torch.tensor([False]),
            non_spec_query_start_loc=torch.tensor([0, 3]),
            non_spec_state_indices_tensor=torch.tensor([5]),
            spec_sequence_masks=torch.tensor([True, False]),
            spec_query_start_loc=torch.tensor([0, 2]),
            spec_state_indices_tensor=torch.tensor([[2, 3]]),
            spec_token_indx=torch.tensor([0, 1]),
            non_spec_token_indx=torch.tensor([2, 3, 4]),
            num_accepted_tokens=torch.tensor([1]),
            num_spec_decodes=1,
            num_decodes=0,
            num_decode_tokens=0,
        )
    if spec_only:
        values.update(num_prefills=0, non_spec_token_indx=None)
        if recover:
            values.update(spec_sequence_masks=None, spec_token_indx=None)
    for name, value in values.items():
        setattr(metadata, name, value)
    prefill_conv = SimpleNamespace(
        query_start_loc=metadata.non_spec_query_start_loc,
        cache_indices=metadata.non_spec_state_indices_tensor[:, None],
        initial_state_mode=metadata.has_initial_state,
    )
    metadata.non_spec_prefill_metadata.causal_conv1d = prefill_conv
    if speculative:
        metadata.spec_decode_metadata = SimpleNamespace(
            spec_causal_conv1d=SimpleNamespace(
                query_start_loc=metadata.spec_query_start_loc,
                cache_indices=metadata.spec_state_indices_tensor,
                num_accepted_tokens=metadata.num_accepted_tokens,
                output_buffer=torch.zeros(tokens + 1, 384, dtype=torch.bfloat16),
            )
        )
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"layer": metadata}))
    events: list[object] = []
    monkeypatch.setattr(model_kda, "wait_for_kv_layer_from_connector", lambda prefix: events.append(("load", prefix)))
    monkeypatch.setattr(model_kda, "maybe_save_kv_layer_to_connector", lambda *args: events.append("save"))
    conv_calls = []
    conv_entry = model_kda.causal_conv1d

    def cpu_conv_entry(x, weight, state, *args, **kwargs):
        # This UT checks model dispatch and layout; the NPU tests exercise the
        # non-contiguous state's device-side gather/scatter and original alias.
        assert state.data_ptr() == layer.kv_cache[0].data_ptr()
        assert state.shape == (8, 6, 384)
        return conv_entry(x, weight, state.contiguous(), *args, **kwargs)

    monkeypatch.setattr(model_kda, "causal_conv1d", cpu_conv_entry)

    def conv(output, x, weight, **kwargs):
        assert events[:1] == [("load", "layer")]
        assert "save" not in events
        conv_calls.append(kwargs["run_mode"])
        state = kwargs["conv_state"]
        assert state.shape == (8, 6, 384)
        assert weight.shape == (4, 384)
        assert weight.dtype == x.dtype == state.dtype == torch.bfloat16
        expected_weight = torch.arange(1, 4, dtype=torch.bfloat16).repeat_interleave(128).expand(4, 384)
        torch.testing.assert_close(weight, expected_weight)
        assert weight is layer._merged_conv_weight
        if kwargs["run_mode"] == 0:
            torch.testing.assert_close(kwargs["cache_indices_opt"], prefill_conv.cache_indices[:, 0])
            assert kwargs["initial_state_mode_opt"] is prefill_conv.initial_state_mode
            assert kwargs["num_accepted_tokens_opt"] is None
        else:
            spec_conv = metadata.spec_decode_metadata.spec_causal_conv1d
            torch.testing.assert_close(kwargs["cache_indices_opt"], spec_conv.cache_indices[:, 0])
            assert kwargs["cache_indices_opt"].is_contiguous()
            assert kwargs["num_accepted_tokens_opt"] is spec_conv.num_accepted_tokens
            assert kwargs["initial_state_mode_opt"] is None
        return x.clone()

    def fla_fn(x, weight, bias=None, **kwargs):
        return conv(
            torch.zeros_like(x),
            x,
            weight,
            run_mode=0,
            conv_state=kwargs["conv_states"],
            cache_indices_opt=kwargs["cache_indices"],
            initial_state_mode_opt=kwargs["has_initial_state"],
            num_accepted_tokens_opt=None,
        )

    def fla_update(x, conv_state, weight, bias=None, **kwargs):
        expected_buffer = metadata.spec_decode_metadata.spec_causal_conv1d.output_buffer
        assert kwargs["out"].data_ptr() == expected_buffer.data_ptr()
        return conv(
            torch.zeros_like(x),
            x,
            weight,
            run_mode=1,
            conv_state=conv_state,
            cache_indices_opt=kwargs["conv_state_indices"],
            initial_state_mode_opt=None,
            num_accepted_tokens_opt=kwargs["num_accepted_tokens"],
        )

    monkeypatch.setattr(
        "vllm_ascend.models.glm5next.ops.causal_conv1d.causal_conv1d_fn",
        fla_fn,
    )
    monkeypatch.setattr(
        "vllm_ascend.models.glm5next.ops.causal_conv1d.causal_conv1d_update",
        fla_update,
    )
    calls: list[str] = []

    def recurrent(q, k, v, gate, beta, state, starts, indices, *args, **kwargs):
        events.append("state_write")
        calls.append("recurrent")
        assert kwargs.get("output_buffer") is None
        assert q.shape[1] == (2 if speculative else 1)
        torch.testing.assert_close(starts, torch.tensor([0, q.shape[1]]))
        torch.testing.assert_close(k, q + 8, rtol=0, atol=0)
        torch.testing.assert_close(v, q + 16, rtol=0, atol=0)
        assert state is layer.kv_cache[1]
        expected_indices = metadata.spec_state_indices_tensor if speculative else metadata.non_spec_state_indices_tensor
        assert indices is expected_indices
        state_slots = indices[: starts.numel() - 1].reshape(-1)
        state.index_fill_(0, state_slots, 2.0)
        return q * 2

    def prefill(q, k, v, gate, beta, state, indices, initial, chunk, *args):
        events.append("state_write")
        calls.append("prefill")
        assert q.shape[1] == 3
        assert chunk is metadata.non_spec_prefill_metadata.chunk
        torch.testing.assert_close(indices, metadata.prefill_state_indices)
        torch.testing.assert_close(k, q + 8, rtol=0, atol=0)
        torch.testing.assert_close(v, q + 16, rtol=0, atol=0)
        assert state is layer.kv_cache[1]
        state.index_fill_(0, indices, 3.0)
        return q * 3

    monkeypatch.setattr(model_kda, "recurrent_kda", recurrent)

    def verify(q, k, v, gate, beta, a_log, bias, bound, state, correction, kg, starts, indices, capacity, **kwargs):
        assert kwargs["store_raw_gate"] is True
        assert correction is layer.recoverssm_records.correction and kg is layer.recoverssm_records.key_gate
        assert capacity == 2 and a_log.shape == (1,)
        torch.testing.assert_close(indices, metadata.spec_state_indices_tensor[:, 0])
        assert state is layer.kv_cache[1]
        assert q.shape[1] == 2
        torch.testing.assert_close(starts, torch.tensor([0, q.shape[1]]))
        torch.testing.assert_close(k, q + 8, rtol=0, atol=0)
        torch.testing.assert_close(v, q + 16, rtol=0, atol=0)
        events.append("recover_verify")
        calls.append("recover_verify")
        # RecoverSSM verification records compact updates without mutating the
        # persistent checkpoint. The accepted updates are committed later.
        return q * 2

    monkeypatch.setattr(model_kda, "kda_recoverssm_verify", verify)
    monkeypatch.setattr(model_kda, "chunk_kda", prefill)
    # Distinguish tokens, channels and Q/K/V so swaps and partial writes fail.
    query = torch.arange(1, tokens + 1, dtype=torch.bfloat16)[:, None]
    query = query + torch.arange(128, dtype=torch.bfloat16)[None, :] / 128
    qkv = torch.cat((query, query + 8, query + 16), dim=-1)
    out = torch.full((1, tokens + 1, 1, 128), float("nan"), dtype=torch.bfloat16)
    layer._forward_core(qkv, torch.zeros(1, tokens, 1, 128), torch.zeros(1, tokens, 1), out)
    expected = query * 3
    recurrent_tokens = 2 if speculative else 1
    expected[:recurrent_tokens] = query[:recurrent_tokens] * 2
    torch.testing.assert_close(out[:, :tokens], expected[None, :, None, :], rtol=0, atol=0)
    # Rows outside the scheduled token groups are left untouched.
    assert torch.isnan(out[:, tokens:]).all()
    expected_state = torch.zeros_like(layer.kv_cache[1])
    if not recover:
        recurrent_slots = (
            metadata.spec_state_indices_tensor.reshape(-1)
            if speculative
            else metadata.non_spec_state_indices_tensor[: metadata.num_decodes]
        )
        expected_state.index_fill_(0, recurrent_slots, 2.0)
    if not spec_only:
        expected_state.index_fill_(0, metadata.prefill_state_indices, 3.0)
    torch.testing.assert_close(layer.kv_cache[1], expected_state, rtol=0, atol=0)
    spec_call = "recover_verify" if recover else "recurrent"
    assert calls == ([spec_call] if spec_only else [spec_call, "prefill"])
    assert conv_calls == ([1] if spec_only else ([1, 0] if speculative else [0]))
    spec_event = "recover_verify" if recover else "state_write"
    expected_execution_events = [spec_event]
    if not spec_only:
        expected_execution_events.append("state_write")
    assert events == [("load", "layer"), *expected_execution_events, "save"]


@pytest.mark.parametrize(("width", "num_spec"), [(1, 0), (5, 0), (3, 3)])
def test_unsupported_conv_width_is_rejected_before_execution(monkeypatch, width, num_spec):
    monkeypatch.setattr(
        model_kda.GatedDeltaNetAttention, "__init__", lambda self, *a, **kw: torch.nn.Module.__init__(self)
    )
    config = SimpleNamespace(linear_head_dim=128, linear_conv_kernel_dim=width)
    vllm_config = SimpleNamespace(
        quant_config=None,
        model_config=SimpleNamespace(dtype=torch.bfloat16, hf_text_config=SimpleNamespace(model_type="glm5_next_text")),
        cache_config=SimpleNamespace(use_replayssm=False),
        speculative_config=SimpleNamespace(num_speculative_tokens=num_spec),
    )
    with pytest.raises(ValueError, match="causal-conv requires"):
        model_kda.Glm5NextLinearAttention(config, vllm_config)


@pytest.mark.parametrize("metadata", [None, {}])
def test_profile_does_not_touch_the_connector(monkeypatch, metadata):
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer"
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: SimpleNamespace(attn_metadata=metadata))

    def unexpected(*args):
        pytest.fail("Profiling must not advance the layerwise connector")

    monkeypatch.setattr(model_kda, "wait_for_kv_layer_from_connector", unexpected)
    monkeypatch.setattr(model_kda, "maybe_save_kv_layer_to_connector", unexpected)
    output = torch.ones(1)
    layer._forward_core(None, None, None, output)
    assert output.item() == 0


@pytest.mark.parametrize("empty", [False, True])
def test_plain_decode_writes_padded_destination_directly(monkeypatch, empty):
    layer = model_kda.Glm5NextLinearAttention.__new__(model_kda.Glm5NextLinearAttention)
    torch.nn.Module.__init__(layer)
    layer.prefix = "layer"
    layer.local_num_heads = 1
    layer.head_dim = layer.local_projection_size = 128
    layer.kda_lower_bound = -4.0
    layer.use_recoverssm = False
    layer._conv_state_dim_first = False
    layer.kv_cache = (torch.zeros(8, 3, 384), torch.zeros(8, 1, 128, 128))
    layer._merged_conv_weight = torch.ones(4, 384)
    layer.A_log = torch.zeros(1)
    layer.dt_bias = torch.zeros(128)
    starts = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
    ids = torch.tensor([2, 4, 6], dtype=torch.int32)
    metadata = object.__new__(model_kda.GDNAttentionMetadata)
    for key, value in dict(
        non_spec_query_start_loc=starts,
        non_spec_state_indices_tensor=ids,
        num_actual_tokens=0 if empty else 4,
        spec_sequence_masks=None,
        spec_query_start_loc=None,
        spec_state_indices_tensor=None,
        spec_token_indx=None,
        non_spec_token_indx=None,
        num_accepted_tokens=None,
        num_spec_decodes=0,
        num_prefills=0,
        num_decodes=0 if empty else 3,
        num_decode_tokens=3,
        non_spec_decode_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(query_start_loc=starts, cache_indices=ids[:, None], output_buffer=None)
        ),
    ).items():
        setattr(metadata, key, value)
    monkeypatch.setattr(model_kda, "get_forward_context", lambda: SimpleNamespace(attn_metadata={"layer": metadata}))
    monkeypatch.setattr(model_kda, "causal_conv1d", lambda x, *args, **kwargs: x)
    target = torch.full((1, 8, 1, 128), float("nan"))
    calls = []
    events = []
    monkeypatch.setattr(model_kda, "wait_for_kv_layer_from_connector", lambda prefix: events.append("load"))
    monkeypatch.setattr(model_kda, "maybe_save_kv_layer_to_connector", lambda *args: events.append("save"))

    def recurrent(q, k, v, gate, beta, state, ends, slots, *args, output_buffer=None):
        assert output_buffer is target
        # The old zero/copy chain must not overwrite the direct destination.
        assert torch.isnan(target).all()
        assert ends.data_ptr() == starts.data_ptr()
        assert slots is ids and state is layer.kv_cache[1]
        target.zero_()
        target[:, :3].copy_(q[:, :3] * 2)
        calls.append(True)
        events.append("state_write")
        return target

    monkeypatch.setattr(model_kda, "recurrent_kda", recurrent)
    qkv = torch.arange(4 * 384, dtype=torch.float32).reshape(4, 384)
    layer._forward_core(qkv, torch.zeros(1, 4, 1, 128), torch.zeros(1, 4, 1), target)
    assert events == (["load", "save"] if empty else ["load", "state_write", "save"])
    if empty:
        assert calls == []
        assert torch.isnan(target).all()
        return
    assert calls == [True]
    torch.testing.assert_close(target[0, :3, 0], qkv[:3, :128] * 2)
    assert torch.count_nonzero(target[:, 3:]) == 0


@pytest.mark.parametrize(
    "mode", [fused_kda.CUDAGraphMode.NONE, fused_kda.CUDAGraphMode.PIECEWISE, fused_kda.CUDAGraphMode.FULL_DECODE_ONLY]
)
@pytest.mark.parametrize("eligible", [False, True])
def test_fused_kda_metadata_builder_prepares_graph_before_capture(monkeypatch, mode, eligible):
    from vllm_ascend.models.glm5next import recoverssm_metadata as builders

    base = builders.AscendKDARecoverSSMMetadataBuilder

    def init(parent, *args):
        parent.decode_cudagraph_max_bs = 4

    monkeypatch.setattr(base, "__init__", init)
    layer = SimpleNamespace(
        _enable_fused_kda=eligible, _merged_conv_weight=object(), _fused_kda_binding=None, kv_cache=(object(), object())
    )
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(prefill_context_parallel_size=1, pcp_shard_decode_requests=False),
        compilation_config=SimpleNamespace(static_forward_context={"kda": layer}, cudagraph_mode=mode),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    builder = builders.Glm5NextRecoverSSMMetadataBuilder(None, ["kda"], config, torch.device("cpu"))
    verify = Mock()

    def bind(layer):
        if layer._fused_kda_binding is None:
            layer._fused_kda_binding = (object(), object(), object(), verify)
        return verify

    monkeypatch.setattr(builders, "bind_fused_kda", bind)
    metadata = SimpleNamespace(
        num_prefills=1,
        num_prefill_tokens=4,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=0,
        num_spec_decode_tokens=0,
        has_initial_state=torch.tensor([False]),
        non_spec_state_indices_tensor=torch.tensor([5]),
        non_spec_prefill_metadata=SimpleNamespace(
            causal_conv1d=SimpleNamespace(cache_indices=torch.tensor([3]), query_start_loc=torch.tensor([0, 4]))
        ),
    )
    monkeypatch.setattr(base, "build", lambda *args, **kwargs: metadata)
    assert getattr(builder.build(0, None), "fused_kda_sequences", None) is None
    assert layer._fused_kda_binding is None
    metadata.num_prefills = metadata.num_prefill_tokens = 0
    metadata.num_decodes = metadata.num_decode_tokens = 1
    metadata.has_initial_state = torch.tensor([True])
    metadata.non_spec_decode_metadata = SimpleNamespace(
        causal_conv1d=SimpleNamespace(cache_indices=torch.tensor([3]), query_start_loc=None)
    )
    if not eligible:
        assert builder._sequence_table is None
        assert getattr(builder.build(0, None), "fused_kda_sequences", None) is None
        assert layer._fused_kda_binding is None
        return
    first = builder.build(0, None).fused_kda_sequences
    assert first[1, :7].tolist() == [0, 1, 3, 5, 1, 1, -1]
    metadata.non_spec_state_indices_tensor[0] = 7
    assert builder.build(0, None).fused_kda_sequences is first
    assert first[0, :2].tolist() == [1, 1] and first[1, 3].item() == 7
    assert verify.sequence_kernel.call_count == int(mode != fused_kda.CUDAGraphMode.NONE)


def test_fused_kda_capture_prepares_only_bound_layers(monkeypatch):
    from vllm_ascend.models.glm5next import recoverssm_metadata as builders

    metadata = SimpleNamespace(num_prefills=0, num_spec_decodes=11, num_decodes=0)
    monkeypatch.setattr(builders.AscendKDARecoverSSMMetadataBuilder, "build_for_cudagraph_capture", lambda *_: metadata)
    builder = object.__new__(builders.Glm5NextRecoverSSMMetadataBuilder)
    builder.vllm_config = SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=5))
    builder._sequence_table = torch.empty((12, 8), dtype=torch.int32)
    verify = Mock()
    builder._fused_layers = [
        SimpleNamespace(_enable_fused_kda=False, _fused_kda_binding=None),
        SimpleNamespace(_enable_fused_kda=True, _fused_kda_binding=None),
        SimpleNamespace(_enable_fused_kda=True, _fused_kda_binding=(None, None, None, verify)),
    ]
    common = SimpleNamespace(num_reqs=11, num_actual_tokens=66)
    assert builder.build_for_cudagraph_capture(common) is metadata
    verify.prepare_uniform_graph.assert_called_once_with(11, 6)


def test_fused_kda_full_graph_capability():
    from vllm.v1.attention.backend import AttentionCGSupport

    from vllm_ascend.models.glm5next.recoverssm_metadata import Glm5NextRecoverSSMMetadataBuilder

    config = SimpleNamespace(compilation_config=SimpleNamespace(static_forward_context={}))
    cache = SimpleNamespace(dtypes=(torch.bfloat16, torch.float32))
    support = Glm5NextRecoverSSMMetadataBuilder.get_cudagraph_support(config, cache)
    assert support == AttentionCGSupport.UNIFORM_BATCH
