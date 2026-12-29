# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-card tests for GDN RecoverSSM cache binding and commit orchestration."""

from functools import lru_cache
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.e2e.nightly.single_node.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (  # noqa: E402
    HISTORY,
    QWEN_27B,
    QWEN_35B,
    check_accuracy,
    check_records,
    cpu_reference,
    model_inputs,
    packed_layer,
    replay_commit,
    verify,
)
from vllm_ascend.attention import recoverssm_gdn as gdn_context  # noqa: E402
from vllm_ascend.ops.tilelang import gdn_recoverssm_adapter as gdn_ops  # noqa: E402


@pytest.fixture
def npu():
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    torch.manual_seed(419)
    return torch.device("npu")


@pytest.fixture
def mocked_commit(monkeypatch):
    layer, _ = packed_layer(torch.device("cpu"), 3, 1, 2, 8, 8, 3, torch.float32, True)
    monkeypatch.setattr(gdn_context, "is_conv_state_dim_first", lambda: True)
    context = gdn_context.GDNRecoverSSMCommitContext.create([layer], spec_query_len=3, max_num_reqs=1)
    launches = Mock()
    for name in ("prepare_commit_plan", "compact_conv_state", "_triton_commit"):
        monkeypatch.setattr(gdn_ops, name, getattr(launches, name))
    return context, launches


@pytest.mark.parametrize("commit_conv", [True, False])
def test_context_reuses_plan_and_respects_commit_conv(mocked_commit, commit_conv):
    context, launches = mocked_commit
    indices = torch.tensor([1], dtype=torch.int32)
    offsets = torch.tensor([0, 3], dtype=torch.int32)
    counts = torch.tensor([2], dtype=torch.int32)
    plan = context.commit_plan

    context.commit(counts, indices, offsets, commit_conv=commit_conv)

    expected_order = ["prepare_commit_plan", "_triton_commit"]
    if commit_conv:
        expected_order.insert(1, "compact_conv_state")
        conv = launches.compact_conv_state.call_args.args
        assert conv[6] is plan.commit_lens
        assert conv[7] is plan.final_state_indices
    assert [entry[0] for entry in launches.mock_calls] == expected_order
    prepared = launches.prepare_commit_plan.call_args.args
    assert prepared[0] is counts
    assert prepared[1] is indices
    assert prepared[2] is offsets
    assert prepared[3] is plan.commit_lens
    kernel_args = launches._triton_commit.call_args
    assert kernel_args.args[3] is indices
    assert kernel_args.args[4] is plan.commit_lens
    assert kernel_args.args[5] is plan.final_state_indices
    assert kernel_args.args[6] is plan.boundary_state_indices
    assert kernel_args.args[7] is plan.boundary_recovery_lens
    assert kernel_args.kwargs == {"spec_query_len": 3, "align_mode": False}


def test_context_does_not_launch_for_empty_batch_or_invalid_align(mocked_commit):
    context, launches = mocked_commit
    empty = torch.empty(0, dtype=torch.int32)
    context.commit(empty, empty, torch.tensor([0], dtype=torch.int32))
    assert launches.mock_calls == []
    indices = torch.tensor([1], dtype=torch.int32)
    with pytest.raises(ValueError, match="align metadata is incomplete"):
        context.commit(indices, indices, torch.tensor([0, 1]), block_table=indices.reshape(1, 1))
    assert launches.mock_calls == []


def logical_conv(layer, channel_first):
    conv = layer.kv_cache[0]
    return conv if channel_first else conv.transpose(-2, -1)


def qwen36_config(window, align=False):
    return NS(
        model_config=NS(
            architecture="Qwen3_5MoeForConditionalGeneration",
            dtype=torch.bfloat16,
            hf_text_config=NS(
                model_type="qwen3_5_moe_text",
                linear_num_key_heads=16,
                linear_num_value_heads=32,
                linear_key_head_dim=128,
                linear_value_head_dim=128,
            ),
        ),
        cache_config=NS(
            use_replayssm=True,
            mamba_cache_dtype="bfloat16",
            mamba_ssm_cache_dtype="bfloat16",
            enable_prefix_caching=align,
        ),
        parallel_config=NS(tensor_parallel_size=2),
        speculative_config=NS(
            method="dflash" if window == 8 else "mtp",
            draft_model_config=NS(architectures=["DFlash2DraftModel"]) if window == 8 else None,
            num_speculative_tokens=window - 1,
        ),
        scheduler_config=NS(max_num_seqs=4),
        compilation_config=NS(static_forward_context={}),
    )


@pytest.mark.parametrize("window", [2, 3, 4, 8])
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_qwen36_a5_conv_reuses_output_and_qkv_storage(npu, window):
    from vllm_ascend.attention.gdn import _rearrange_decode_qkv
    from vllm_ascend.device.device_config import is_950

    if not is_950():
        pytest.skip("requires Ascend 950")
    causal_conv1d_update = pytest.importorskip("fla_npu.ops.ascendc").causal_conv1d_update
    hk, hv, dim = 8, 16, 128
    channels = (2 * hk + hv) * dim
    layer, _ = packed_layer(npu, 4, hk, hv, dim, dim, window, torch.bfloat16, gdn_context.is_conv_state_dim_first())
    conv = layer.kv_cache[0]
    weight = torch.randn(4, channels, device=npu, dtype=torch.bfloat16)
    for tokens in (1, 2 * window):
        x = torch.randn(tokens, channels + 128, device=npu, dtype=torch.bfloat16)[:, :channels]
        output = torch.empty_like(x, memory_format=torch.contiguous_format)
        starts = torch.tensor([0, 1] if tokens == 1 else [0, window, 2 * window], device=npu, dtype=torch.int32)
        ids = torch.arange(1, starts.numel(), device=npu, dtype=torch.int32)
        result = causal_conv1d_update(
            x,
            conv,
            weight,
            bias=None,
            activation="silu",
            conv_state_indices=ids,
            num_accepted_tokens=torch.ones_like(ids),
            query_start_loc=starts,
            max_query_len=window,
            null_block_id=0,
            out=output,
        )
        torch.npu.synchronize()
        assert result.data_ptr() == output.data_ptr()
        assert result.stride() == (channels, 1)
        qkv = _rearrange_decode_qkv(result, hk * dim, hv * dim, dim, dim, allow_strided=True)
        for tensor in qkv:
            assert tensor.untyped_storage().data_ptr() == result.untyped_storage().data_ptr()
            assert tensor.stride()[1:] == (channels, dim, 1)


@pytest.mark.parametrize("window", [2, 3, 4, 8])
@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize("graph_mode", [False, True])
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_qwen36_a5_tilelang_verify_and_commit(npu, monkeypatch, record_property, window, align, graph_mode):
    from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry

    from vllm_ascend.attention.gdn import _rearrange_decode_qkv
    from vllm_ascend.attention.gdn_recoverssm_metadata import AscendGDNRecoverSSMMetadataBuilder
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.ops.tilelang import HAS_TILELANG
    from vllm_ascend.ops.tilelang.gdn_recoverssm import commit as commit_module
    from vllm_ascend.ops.tilelang.gdn_recoverssm import verify as verify_module
    from vllm_ascend.ops.tilelang.gdn_recoverssm._jit import _GDNTileLangJitKernel

    if not (HAS_TILELANG and is_950()):
        pytest.skip("requires TileLang on Ascend 950")
    pytest.importorskip("tilelang.ascend.language")

    # Use fresh per-device wrappers so a previous test cannot mask a missed key.
    monkeypatch.setattr(gdn_ops, "_tilelang_ops", lru_cache(gdn_ops._tilelang_ops.__wrapped__))
    monkeypatch.setattr(
        verify_module, "_default_chunked_kernel", lru_cache(verify_module._default_chunked_kernel.__wrapped__)
    )
    monkeypatch.setattr(
        commit_module, "_default_commit_kernels", lru_cache(commit_module._default_commit_kernels.__wrapped__)
    )
    monkeypatch.setattr(gdn_ops, "_triton_verify", Mock(side_effect=AssertionError("Triton Verify fallback")))
    monkeypatch.setattr(gdn_ops, "_triton_commit", Mock(side_effect=AssertionError("Triton Commit fallback")))

    hk, hv, channels = 8, 16, 4096
    config = qwen36_config(window, align)
    assert gdn_ops.uses_tilelang_gdn_recovery(config)
    raw_page_bytes = channels * (window + 2) * 2 + hv * 128 * 128 * 2 + hv * window * 257 * 4
    padding = (-raw_page_bytes) % 1024 or 1024
    channel_first = gdn_context.is_conv_state_dim_first()
    layer, backing = packed_layer(npu, 5, hk, hv, 128, 128, window, torch.bfloat16, channel_first, padding)
    layer.num_k_heads, layer.tp_size, layer.vllm_config = 16, 2, config
    layer.use_gdn_recoverssm = True
    config.compilation_config.static_forward_context["gdn0"] = layer
    # The capture's fixed token buffer is wider than the live requests.
    inputs = model_inputs(npu, 3 * window, hk, hv, 128, 128)
    # Qwen3.6 loads dt_bias in the model dtype and A_log in FP32.
    inputs = (*inputs[:3], inputs[3].bfloat16(), *inputs[4:])
    layer.A_log, layer.dt_bias = inputs[0], inputs[3]
    block_size = 8
    builder = object.__new__(AscendGDNRecoverSSMMetadataBuilder)
    builder.layer_names = ["gdn0"]
    builder.num_spec = window - 1
    builder.kv_cache_spec = NS(block_size=block_size)
    builder.vllm_config = config
    builder._context = None
    group = NS(metadata_builders=[builder], get_metadata_builder=lambda _: builder)

    registry = JitWarmupRegistry(config)
    with registry.activate():
        gdn_context.prepare_gdn_recoverssm(config, NS(), attn_groups=[[group]])
    assert len(registry) > 0
    registry.warmup()
    context = builder._get_context()
    assert context.commit_layout is not None

    # The ordinary graph manager runs an eager forward before capture. Reject
    # cache misses even during that eager forward and the post-sampler Commit.
    original_launch = _GDNTileLangJitKernel.launch
    launches = []

    def require_warmed_kernel(self, jit_impl, args, kwargs=None):
        call_kwargs = dict(kwargs or {})
        call_kwargs.update(call_kwargs.pop("__tune_params", {}))
        key, _ = jit_impl.func.parse_args(*args, **call_kwargs)
        assert jit_impl._kernel_cache.get(key) is not None, f"runtime key not warmed: {key}"
        launches.append(type(self))
        return original_launch(self, jit_impl, args, kwargs)

    monkeypatch.setattr(_GDNTileLangJitKernel, "launch", require_warmed_kernel)

    _, checkpoint, replay = layer.kv_cache
    conv = logical_conv(layer, channel_first)
    output = torch.empty_like(inputs[-1], memory_format=torch.contiguous_format)
    pages, offsets, accepted = (
        [1, 2, 0],
        [0, window, window + 1, window + 1],
        [window if window == 8 else window - 1, 1],
    )
    ids = torch.tensor(pages, dtype=torch.int32, device=npu)
    starts = torch.tensor(offsets, dtype=torch.int32, device=npu)
    counts = torch.tensor(accepted, dtype=torch.int32, device=npu)
    computed = torch.tensor([7, 1], dtype=torch.int32, device=npu) if align else None
    table = torch.tensor([[1, 3], [2, 4]], dtype=torch.int32, device=npu) if align else None

    expected, histories, records = cpu_reference(inputs, checkpoint, offsets, pages)
    initial = checkpoint.clone()
    expected_state, expected_conv = initial.clone(), conv.clone()
    for row, count in enumerate(accepted):
        writes = [(pages[row], count)]
        if align and row == 0:
            writes = [(1, 1), (3 if count > 1 else 1, count)]
        for dst, length in writes:
            expected_state[dst].copy_(histories[row][length])
            expected_conv[dst, :, :HISTORY].copy_(conv[pages[row], :, length - 1 : length - 1 + HISTORY])

    # An MTP-configured service also runs zero-draft, one-token decode. Its
    # singleton token axes must use the same packed QKV compile key.
    single_packed = torch.cat([tensor[0, :1].reshape(1, -1) for tensor in inputs[4:]], dim=-1)
    single_qkv = _rearrange_decode_qkv(single_packed, hk * 128, hv * 128, 128, 128, allow_strided=True)
    single_output = gdn_ops.gdn_recoverssm_verify(
        layer.A_log,
        inputs[1][:1],
        inputs[2][0, :1],
        layer.dt_bias,
        *single_qkv,
        checkpoint_state=checkpoint,
        replay_cache=replay,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=npu),
        state_indices=ids[:1],
        spec_query_len=window,
        use_tilelang=True,
        zero_output_padding=True,
    )
    check_accuracy(single_output, expected[:, :1], record_property, "qwen36/single-token/verify")
    torch.testing.assert_close(checkpoint, initial, atol=0, rtol=0)

    def launch_verify(verify_inputs):
        # Qwen3.6 has a separate gated-normalization output buffer. Verify
        # therefore allocates its own output; copy it into a graph-stable test view.
        verified = gdn_ops.gdn_recoverssm_verify(
            *verify_inputs,
            checkpoint_state=checkpoint,
            replay_cache=replay,
            query_start_loc=starts,
            state_indices=ids,
            spec_query_len=window,
            use_tilelang=gdn_ops.uses_tilelang_gdn_recovery(config),
            zero_output_padding=True,
        )
        output.copy_(verified)

    # Exercise both registered QKV layouts without compiling a runtime key.
    contiguous_inputs = (*inputs[:4], *(tensor.contiguous() for tensor in inputs[4:]))
    for layout, verify_inputs in (("packed", inputs), ("dense", contiguous_inputs)):
        launch_verify(verify_inputs)
        if graph_mode:
            torch.npu.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                launch_verify(verify_inputs)
            graph.replay()
            torch.npu.synchronize()
        check_accuracy(output, expected, record_property, f"qwen36/{layout}/verify")
        check_records(replay, records, 128, record_property, f"qwen36/{layout}/replay")
        torch.testing.assert_close(checkpoint, initial, atol=0, rtol=0)
        assert torch.count_nonzero(output[:, offsets[-1] :]).item() == 0

    # The actual runner commits after rejection sampling, outside the captured
    # forward graph and over only real requests (no padded/null row).
    before_commit = backing.clone()
    for mapped in (False, True):
        if mapped:
            backing.copy_(before_commit)
        mapping = torch.tensor([1, 0], dtype=torch.int32, device=npu) if mapped else None
        launches.clear()
        context.commit(
            counts.flip(0) if mapped else counts,
            ids[:2],
            starts[:3],
            request_indices=mapping,
            block_table=table.flip(0) if align and mapped else table,
            num_computed_tokens=computed.flip(0) if align and mapped else computed,
            mamba_block_size=block_size if align else None,
        )
        assert launches == [
            commit_module.PlanJitKernel,
            commit_module.CompactJitKernel,
            commit_module.StateCommitJitKernel,
        ]
        check_accuracy(checkpoint, expected_state, record_property, f"qwen36/commit/mapped={mapped}")
        torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)
        assert torch.all(backing[:, -padding:] == 165)

    if window == 8:
        # Position four adds less than half a BF16 ULP at 1. Subtracting 1 at
        # position five reveals any premature rounding between the two halves.
        checkpoint[1:3].fill_(1)
        checkpoint[3:5].fill_(-1)
        replay[1:3].fill_(float("nan"))
        replay[1:3, :, :4].fill_(1)
        replay[1:3, :, :3, :128].zero_()
        replay[1:3, :, 3, :128].fill_(2**-9)
        replay[2, :, 4].fill_(1)
        replay[2, :, 4, :128].fill_(-1)
        # The generic W8 kernel fuses state * decay + product. Rounding
        # the first multiplication separately would produce -2**-23.
        checkpoint[1, 0].fill_(1.5)
        replay[1, 0, 3, :128].fill_(-1.5)
        replay[1, 0, 3, -1].fill_(1 - 2**-24)
        launches.clear()
        # With alignment, row one ends exactly at the block edge and row two
        # crosses it. The rounded snapshot must not feed the final update.
        context.commit(
            counts.new_tensor([4, 5]),
            ids[:2],
            starts.new_tensor([0, 8, 16]),
            block_table=table,
            num_computed_tokens=counts.new_tensor([4, 4]) if align else None,
            mamba_block_size=block_size if align else None,
            commit_conv=False,
        )
        assert launches == [commit_module.PlanJitKernel, commit_module.StateCommitJitKernel]
        assert torch.all(checkpoint[1, 0] == -3 * 2**-25)
        assert torch.all(checkpoint[1, 1:] == 1)
        if align:
            assert torch.all(checkpoint[2] == 1)
            assert torch.all(checkpoint[3] == -1)
        assert torch.all(checkpoint[4 if align else 2] == 2**-9)
        torch.testing.assert_close(conv, expected_conv, atol=0, rtol=0)

    if window == 8 and align:
        # Reverse the aliasing above: page 1 is both source and final page.
        # Unit decay, delta and key give an exact snapshot equal to the step.
        backing.copy_(before_commit)
        original_conv = conv[1].clone()
        replay[1].fill_(1)
        for step in range(1, window):
            checkpoint[1].zero_()
            conv[1].copy_(original_conv)
            context.commit(
                counts[:1],
                ids[:1],
                starts[:2],
                block_table=counts.new_tensor([[3, 1]]),
                num_computed_tokens=counts.new_tensor([block_size - step]),
                mamba_block_size=block_size,
            )
            for page, n in ((3, step), (1, window)):
                assert torch.all(checkpoint[page] == n)
                history = original_conv[:, n - 1 : n - 1 + HISTORY]
                torch.testing.assert_close(conv[page, :, :HISTORY], history, atol=0, rtol=0)


@pytest.mark.parametrize("window", [2, 3, 4, 8])
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_qwen36_a5_repeated_bf16_commit(npu, record_property, window):
    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.ops.tilelang import HAS_TILELANG

    if not (HAS_TILELANG and is_950()):
        pytest.skip("requires TileLang on Ascend 950")
    pytest.importorskip("tilelang.ascend.language")
    hk, hv, channels = 8, 16, 4096
    channel_first = gdn_context.is_conv_state_dim_first()
    config = qwen36_config(window)
    layers = []
    contexts = []
    for dtype, tilelang in ((torch.bfloat16, True), (torch.bfloat16, False), (torch.float32, False)):
        raw_bytes = channels * (window + 2) * 2 + hv * 128 * 128 * dtype.itemsize + hv * window * 257 * 4
        layer, _ = packed_layer(npu, 3, hk, hv, 128, 128, window, dtype, channel_first, (-raw_bytes) % 1024)
        layer.num_k_heads, layer.tp_size = 16, 2
        layer.vllm_config = config if tilelang else None
        if layers:
            layer.kv_cache[1].copy_(layers[0].kv_cache[1])
        layers.append(layer)
        contexts.append(gdn_context.GDNRecoverSSMCommitContext.create([layer], spec_query_len=window, max_num_reqs=2))
    assert contexts[0].commit_layout is not None
    assert all(context.commit_layout is None for context in contexts[1:])
    indices = torch.tensor([1, 2], dtype=torch.int32, device=npu)
    offsets = torch.tensor([0, window, 2 * window], dtype=torch.int32, device=npu)
    for step in range(16):
        inputs = model_inputs(npu, 2 * window, hk, hv, 128, 128)
        inputs = (*inputs[:3], inputs[3].bfloat16(), *inputs[4:])
        accepted = torch.tensor([step % window + 1, (step + 1) % window + 1], dtype=torch.int32, device=npu)
        outputs = []
        for index, (layer, context) in enumerate(zip(layers, contexts)):
            _, checkpoint, replay = layer.kv_cache
            outputs.append(
                gdn_ops.gdn_recoverssm_verify(
                    *inputs,
                    checkpoint_state=checkpoint,
                    replay_cache=replay,
                    query_start_loc=offsets,
                    state_indices=indices,
                    spec_query_len=window,
                    use_tilelang=(index == 0),
                    zero_output_padding=(index == 0),
                )
            )
            context.commit(accepted, indices, offsets, commit_conv=False)
        for name, actual, bf16, fp32 in (
            ("verify", *outputs),
            ("checkpoint", *(layer.kv_cache[1][1:] for layer in layers)),
        ):
            check_accuracy(actual, bf16, record_property, f"step{step}/{name}/same-bf16")
            # Record the state-dtype change separately from kernel error.
            for tag, observed in (("tilelang-bf16", actual), ("triton-bf16", bf16)):
                error = (observed.float() - fp32.float()).abs()
                record_property(f"step{step}/{name}/{tag}-vs-fp32-max", error.max().item())


@pytest.mark.parametrize(
    "global_hv,tp,spec_query_len,state_dtype,channel_first",
    [
        pytest.param(QWEN_35B, 4, 5, torch.float32, True, id="qwen36-tp4-mtp4"),
        pytest.param(QWEN_27B, 2, 9, torch.bfloat16, False, id="qwen38-tp2-dflash8"),
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_multilayer_verify_and_commit_across_steps(
    npu, monkeypatch, record_property, global_hv, tp, spec_query_len, state_dtype, channel_first
):
    monkeypatch.setattr(gdn_context, "is_conv_state_dim_first", lambda: channel_first)
    hk, hv = 16 // tp, global_hv // tp
    pairs = [
        packed_layer(npu, 5, hk, hv, 128, 128, spec_query_len, state_dtype, channel_first, gap) for gap in (256, 512)
    ]
    layers, backings = zip(*pairs)
    for layer in layers:
        layer.num_k_heads, layer.tp_size = 16, tp
    context = gdn_context.GDNRecoverSSMCommitContext.create(layers, spec_query_len=spec_query_len, max_num_reqs=4)
    query_start_offsets = [0, spec_query_len, spec_query_len + 2, spec_query_len + 3, spec_query_len + 3]
    query_start_loc = torch.tensor(query_start_offsets, dtype=torch.int64, device=npu)
    spec_to_sampler_rows = torch.tensor([2, 0, 1, 3], dtype=torch.int32, device=npu)
    # Spec row 1 reads sampler row 0 and clamps 99 to its two-token query span.
    sampler_accepted_counts = torch.tensor([99, 1, spec_query_len - 1, -1], dtype=torch.int32, device=npu)
    for step, pages in enumerate(([3, 1, 0, 2], [1, 3, 0, 2])):
        indices = torch.tensor(pages, dtype=torch.int32, device=npu)
        expected_layers = []
        for layer_no, layer in enumerate(layers):
            label = f"step{step}/layer{layer_no}"
            _, state, replay = layer.kv_cache
            initial = state.clone()
            conv = logical_conv(layer, channel_first)
            original_conv = conv.clone()
            inputs = model_inputs(npu, query_start_offsets[-1], hk, hv, 128, 128)
            expected, histories, records = cpu_reference(inputs, state, query_start_offsets, pages)
            out = torch.empty_like(inputs[-1], memory_format=torch.contiguous_format)
            assert verify(inputs, layer, query_start_loc, indices, spec_query_len, out=out) is out
            check_accuracy(out, expected, record_property, f"{label}/verify")
            check_records(replay, records, 128, record_property, label)
            torch.testing.assert_close(state, initial, atol=0, rtol=0)
            torch.testing.assert_close(out[:, -1], torch.zeros_like(out[:, -1]), atol=0, rtol=0)
            expected_state, expected_conv = initial.clone(), original_conv.clone()
            for row, count in enumerate((spec_query_len - 1, 2)):
                page = pages[row]
                expected_state[page].copy_(histories[row][count])
                expected_conv[page, :, :HISTORY] = original_conv[page, :, count - 1 : count - 1 + HISTORY]
                replay[page, :, count:].fill_(float("nan"))
            expected_layers.append((expected_state, expected_conv))
        context.commit(sampler_accepted_counts, indices, query_start_loc, request_indices=spec_to_sampler_rows)
        for layer_no, (layer, backing, (state, conv)) in enumerate(zip(layers, backings, expected_layers)):
            check_accuracy(layer.kv_cache[1], state, record_property, f"step{step}/layer{layer_no}/commit")
            torch.testing.assert_close(layer.kv_cache[1][[0, 2, 4]], state[[0, 2, 4]], atol=0, rtol=0)
            torch.testing.assert_close(logical_conv(layer, channel_first), conv, atol=0, rtol=0)
            assert torch.all(backing[:, -(256 if layer_no == 0 else 512) :] == 165)


@pytest.mark.parametrize("window,capacity", [(0, 2), (4, 0), (4, 2)])
def test_context_rejects_invalid_capacity_or_no_layers(window, capacity):
    layers = [object()] if min(window, capacity) == 0 else []
    with pytest.raises(ValueError, match="requires layers and positive capacities"):
        gdn_context.GDNRecoverSSMCommitContext.create(layers, spec_query_len=window, max_num_reqs=capacity)


@pytest.mark.parametrize(
    "prior,count,table,graph_mode,state_dtype",
    [
        pytest.param(6, 4, [3, 4], False, torch.float32, id="cross"),
        pytest.param(6, 2, [3, 4], True, torch.bfloat16, id="exact"),
        pytest.param(1, 2, [3, 4], False, torch.bfloat16, id="relocate"),
        pytest.param(1, 2, [1, 4], True, torch.float32, id="in-place"),
        pytest.param(6, 0, [3, 4], False, torch.float32, id="no-acceptance"),
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_align_final_and_boundary_routes(
    npu, monkeypatch, record_property, prior, count, table, graph_mode, state_dtype
):
    hk, hv, dim, spec_query_len, block_size = 4, 12, 128, 5, 8
    monkeypatch.setattr(gdn_context, "is_conv_state_dim_first", lambda: True)
    pairs = [packed_layer(npu, 8, hk, hv, dim, dim, spec_query_len, state_dtype, layout) for layout in (True, False)]
    layers, backings = zip(*pairs)
    layers[1].kv_cache = (layers[1].kv_cache[0].transpose(-1, -2), *layers[1].kv_cache[1:])
    context = gdn_context.GDNRecoverSSMCommitContext.create(layers, spec_query_len=spec_query_len, max_num_reqs=3)
    assert context.conv_shared_dim_stride is None
    pages, offsets = [1, 2, 0], [0, 5, 7, 8]
    starts = torch.tensor([0, -1, 5, -1, 7, -1, 8], dtype=torch.int64, device=npu)[::2]
    indices = torch.tensor(pages, dtype=torch.int32, device=npu)
    counts = torch.tensor([9, -1, 7, -1, count, -1], dtype=torch.int32, device=npu)[::2]
    mapping = torch.tensor([2, -1, 0, -1, 1, -1], dtype=torch.int32, device=npu)[::2]
    computed = torch.tensor([1, 0, prior], dtype=torch.int32, device=npu)
    table_data = [[6, 7], [0, 0], table]
    block_table = torch.tensor(table_data, dtype=torch.int64, device=npu).repeat_interleave(2, dim=1)[:, ::2]
    expected_layers = []
    for layer_no, layer in enumerate(layers):
        conv, state, replay = layer.kv_cache
        inputs = model_inputs(npu, offsets[-1], hk, hv, dim, dim)
        golden, history, records = cpu_reference(inputs, state, offsets, pages)
        output = verify(inputs, layer, starts, indices, spec_query_len)
        check_accuracy(output, golden, record_property, f"align_verify{layer_no}")
        check_records(replay, records, dim, record_property, f"align_replay{layer_no}")
        expected_state, expected_conv = state.clone(), conv.clone()
        untouched = set(range(state.shape[0]))
        for row, (previous, accepted, destinations) in enumerate(((prior, count, table), (1, 2, [6, 7]))):
            if not accepted:
                continue
            writes = [(destinations[(previous + accepted - 1) // block_size], accepted)]
            boundary = block_size - previous % block_size
            if accepted >= boundary:
                writes.append((destinations[previous // block_size], boundary))
            for destination, length in writes:
                expected_state[destination].copy_(history[row][length])
                expected_conv[destination, :, :HISTORY] = conv[pages[row], :, length - 1 : length - 1 + HISTORY]
                untouched.discard(destination)
        expected_layers.append((expected_state, expected_conv, sorted(untouched)))

    def launch():
        context.commit(counts, indices, starts, mapping, block_table, computed, block_size)

    replay_commit(launch, backings, graph_mode)
    for layer_no, (layer, (state, conv, untouched_pages)) in enumerate(zip(layers, expected_layers)):
        check_accuracy(layer.kv_cache[1], state, record_property, f"align_commit{layer_no}")
        torch.testing.assert_close(layer.kv_cache[1][untouched_pages], state[untouched_pages], atol=0, rtol=0)
        torch.testing.assert_close(layer.kv_cache[0], conv, atol=0, rtol=0)


@pytest.mark.parametrize(
    "global_hv,tp,spec_query_len,batch,layer_count,graph_mode",
    [
        pytest.param(QWEN_35B, 4, 5, 11, 30, False, id="qwen36-mtp4"),
        pytest.param(QWEN_27B, 4, 9, 12, 48, True, id="qwen38-dflash8"),
    ],
)
@pytest.mark.skip_global_cleanup
@torch.inference_mode()
def test_model_packed_page_commit(
    npu, monkeypatch, record_property, global_hv, tp, spec_query_len, batch, layer_count, graph_mode
):
    monkeypatch.setattr(gdn_context, "is_conv_state_dim_first", lambda: False)
    hk, hv = 16 // tp, global_hv // tp
    pairs = [
        packed_layer(npu, batch + 2, hk, hv, 128, 128, spec_query_len, torch.float32, False) for _ in range(layer_count)
    ]
    layers, backings = zip(*pairs)
    count_cpu = torch.arange(batch, dtype=torch.int32) % spec_query_len + 1
    starts = torch.arange(batch + 1, dtype=torch.int32, device=npu) * spec_query_len
    indices = torch.arange(1, batch + 1, dtype=torch.int32, device=npu)
    counts = count_cpu.to(npu)
    for layer_no, layer in enumerate(layers):
        conv, state, replay = layer.kv_cache
        state.fill_(0.02 * (1 + layer_no % 5))
        replay[..., :-1].zero_()
        replay[..., -1].fill_(0.75)
        conv.copy_(torch.arange(spec_query_len + HISTORY - 1, device=npu, dtype=torch.bfloat16)[None, :, None])

    context = gdn_context.GDNRecoverSSMCommitContext.create(layers, spec_query_len=spec_query_len, max_num_reqs=batch)

    def launch():
        context.commit(counts, indices, starts)

    replay_commit(launch, backings, graph_mode)
    # Zero effective key and correction reduce recovery to scalar decay.
    factors = torch.ones(batch + 2, dtype=torch.float64)
    factors[1:-1] = 0.75 ** count_cpu.double()
    for layer_no, (layer, raw) in enumerate(zip(layers, backings)):
        conv, state, replay = layer.kv_cache
        initial = torch.tensor(0.02 * (1 + layer_no % 5), dtype=torch.float32).double()
        golden = (initial * factors)[:, None, None, None].expand(state.shape)
        check_accuracy(state, golden, record_property, f"packed_layer{layer_no}")
        torch.testing.assert_close(state[[0, batch + 1]].cpu().double(), golden[[0, batch + 1]], atol=0, rtol=0)
        sequence = torch.arange(spec_query_len + HISTORY - 1, dtype=torch.bfloat16)
        expected_conv = sequence.expand(batch + 2, -1).clone()
        for page, count in enumerate(count_cpu.tolist(), start=1):
            expected_conv[page, :HISTORY] = sequence[count - 1 : count - 1 + HISTORY]
        torch.testing.assert_close(conv.cpu(), expected_conv[..., None].expand(conv.shape), atol=0, rtol=0)
        assert replay[..., :-1].count_nonzero() == 0
        assert (replay[..., -1] == 0.75).all()
        assert (raw[:, -256:] == 165).all()
