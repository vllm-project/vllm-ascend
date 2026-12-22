# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""NPU comparisons against upstream PLE, including state writeback."""

from dataclasses import fields, replace
from itertools import accumulate
from types import SimpleNamespace

import pytest
import torch
import torch_npu  # noqa: F401
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.checkpoint import MambaPrefillCheckpointExporter
from vllm.models.qwen4_exp.common.ops.ple import ple_conv as upstream_ple_conv
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.models.qwen4_exp import ple as ple_adapter
from vllm_ascend.models.qwen4_exp.ple import _ple_conv_ascend, patch_upstream_ple_short_conv


def _check_output_accuracy(expected: torch.Tensor, actual: torch.Tensor) -> tuple[float, float]:
    atol = rtol = 2**-9 if expected.dtype == torch.float16 else 2**-6
    max_abs_limit = 0.1 if expected.dtype == torch.float16 else 1.0
    expected_fp32 = expected.float()
    abs_error = (expected_fp32 - actual.float()).abs()
    within_tolerance = abs_error <= atol + rtol * expected_fp32.abs()
    pass_ratio = torch.count_nonzero(within_tolerance).item() / expected.numel()
    max_abs = abs_error.max().item()
    assert pass_ratio >= 0.99, f"only {pass_ratio:.6%} of elements meet the mixed tolerance"
    assert max_abs <= max_abs_limit, f"max absolute error {max_abs} exceeds {max_abs_limit}"
    return pass_ratio, max_abs


@pytest.mark.parametrize("dtype,max_abs_limit", [(torch.float16, 0.1), (torch.bfloat16, 1.0)])
def test_output_accuracy_uses_mixed_tolerance(dtype, max_abs_limit):
    expected = torch.zeros(100, dtype=dtype)
    actual = expected.clone()
    actual[0] = 0.02
    pass_ratio, _ = _check_output_accuracy(expected, actual)
    assert pass_ratio == 0.99

    actual[1] = 0.02
    with pytest.raises(AssertionError, match="mixed tolerance"):
        _check_output_accuracy(expected, actual)

    actual[1] = 0
    actual[0] = max_abs_limit * 2
    with pytest.raises(AssertionError, match="max absolute error"):
        _check_output_accuracy(expected, actual)


def test_model_dispatch_uses_ascend_kernels(monkeypatch):
    from vllm.models.qwen4_exp.amd import ple_layer

    patch_upstream_ple_short_conv()
    assert ple_layer.ple_conv is _ple_conv_ascend
    calls = []
    monkeypatch.setattr(ple_adapter, "ple_conv_prefill", lambda *args, **kwargs: calls.append("ascend_prefill"))
    monkeypatch.setattr(ple_adapter, "ple_conv_decode", lambda *args, **kwargs: calls.append("decode"))
    monkeypatch.setattr(ple_adapter, "ple_conv_spec", lambda *args, **kwargs: calls.append("spec"))
    for mode in ("prefill", "decode", "spec"):
        ple_layer.ple_conv(mode=mode)
    assert calls == ["ascend_prefill", "decode", "spec"]


def _common_metadata(query_lens, seq_lens, block_table, is_prefilling):
    query_start_loc = torch.tensor([0, *accumulate(query_lens)], dtype=torch.int32)
    seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int32)
    return CommonAttentionMetadata(
        query_start_loc=query_start_loc,
        query_start_loc_cpu=query_start_loc,
        seq_lens=seq_lens_cpu,
        seq_lens_cpu_upper_bound=seq_lens_cpu,
        num_reqs=len(query_lens),
        num_actual_tokens=sum(query_lens),
        max_query_len=max(query_lens),
        max_seq_len=max(seq_lens),
        block_table_tensor=torch.tensor(block_table, dtype=torch.int32),
        slot_mapping=torch.full((sum(query_lens),), -1, dtype=torch.int64),
        is_prefilling=torch.tensor(is_prefilling),
    )


def _metadata_to_npu(metadata):
    # Build and verify the real metadata on CPU, then exercise the NPU dispatch.
    updates = {}
    for field in fields(metadata):
        value = getattr(metadata, field.name)
        if isinstance(value, torch.Tensor) and not field.name.endswith("_cpu"):
            updates[field.name] = value.to("npu")
    if metadata.checkpoint is not None:
        updates["checkpoint"] = replace(
            metadata.checkpoint,
            checkpoint_offsets=metadata.checkpoint.checkpoint_offsets.to("npu"),
            state_indices=metadata.checkpoint.state_indices.to("npu"),
        )
    return replace(metadata, **updates)


def test_internal_checkpoint_matches_prefill_resume(monkeypatch):
    from vllm import forward_context
    from vllm.model_executor.layers.mamba import mamba_utils

    patch_upstream_ple_short_conv()
    layer_cls = ple_adapter.AscendPLELayer
    layer = layer_cls.__new__(layer_cls)
    torch.nn.Module.__init__(layer)
    layer.prefix = "ple"
    layer.short_conv_dilation = 3
    layer.conv_state_len = 9
    layer._checkpoint_exporter = MambaPrefillCheckpointExporter(state_len=layer.conv_state_len)
    layer.num_spec_tokens = 3
    channels = 8192  # Qwen4-35B-A3B: four residual streams of width 2048.
    layer.hc_hidden_size = channels
    layer.model_config = SimpleNamespace(dtype=torch.bfloat16)
    layer.cache_config = SimpleNamespace(
        enable_prefix_caching=True,
        mamba_cache_mode="align",
        mamba_cache_dtype="auto",
        mamba_block_size=128,
        mamba_page_size_padded=None,
        prefix_match_unit=64,
        hash_block_size=64,
        cache_hit_alignment_tokens=64,
        use_replayssm=False,
        replayssm_buffer_len=0,
    )
    config = SimpleNamespace(
        cache_config=layer.cache_config,
        model_config=layer.model_config,
        compilation_config=SimpleNamespace(
            static_forward_context={layer.prefix: layer},
            cudagraph_mode=CUDAGraphMode.NONE,
            max_cudagraph_capture_size=None,
        ),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        scheduler_config=SimpleNamespace(max_num_seqs=3),
        speculative_config=SimpleNamespace(
            num_speculative_tokens=layer.num_spec_tokens,
            max_num_new_slots_for_drafting=0,
            use_eagle_block_drop=lambda: False,
        ),
        num_speculative_tokens=layer.num_spec_tokens,
        num_spec_tokens_for_verification=layer.num_spec_tokens,
        num_hash_lookahead_tokens=0,
        use_flashinfer_replayssm=False,
    )
    monkeypatch.setattr(
        ple_adapter, "get_ascend_config", lambda: SimpleNamespace(gdn_internal_prefill_checkpoints=True)
    )
    monkeypatch.setattr(ple_adapter, "get_pp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(mamba_utils, "is_conv_state_dim_first", lambda: False)
    monkeypatch.setattr(ple_adapter, "wait_for_kv_layer_from_connector", lambda _prefix: None)

    boundary, prefill_len = 192, 199
    prefill_start = 5  # One regular decode token and four speculative tokens.
    checkpoint_slot, active_slot = 4, 2
    spec = layer.get_kv_cache_spec(config)
    detached = "mamba_prefill_checkpoints" in CommonAttentionMetadata.__dataclass_fields__
    table = [
        [1, 0, 0, 0, 0],
        [3, 0, 0, 0, 0],
        [NULL_BLOCK_ID if detached else checkpoint_slot, active_slot, 0, 0, 0],
    ]
    common = _common_metadata([1, 4, prefill_len], [65, 68, prefill_len], table, [False, False, True])
    if detached:
        # Main receives detached pages from the scheduler; the release builder
        # selects its checkpoint page directly from the untrimmed block table.
        common.mamba_prefill_checkpoints = {2: (boundary, checkpoint_slot)}
    builder_cls = layer.get_attn_backend().get_builder_cls()
    builder = builder_cls(spec, [layer.prefix], config, torch.device("cpu"))
    metadata = builder.build(
        0,
        common,
        num_accepted_tokens=torch.ones(3, dtype=torch.int32),
        num_decode_draft_tokens_cpu=torch.tensor([-1, 3, -1], dtype=torch.int32),
    )
    assert metadata.checkpoint is not None
    assert metadata.checkpoint.checkpoint_offsets.tolist() == [0, boundary]
    assert metadata.checkpoint.state_indices.tolist() == [NULL_BLOCK_ID, checkpoint_slot]
    assert metadata.non_spec_token_indx.tolist() == [0, *range(prefill_start, prefill_start + prefill_len)]
    assert metadata.state_indices_tensor.tolist() == [1, active_slot]

    inputs = torch.randn(prefill_start + prefill_len, channels, device="npu", dtype=torch.bfloat16)
    residual = torch.zeros_like(inputs)
    weights = torch.randn(channels, 4, device="npu", dtype=inputs.dtype)
    layer.conv1d = SimpleNamespace(weight=weights.unsqueeze(1))
    # Real cache pages may include trailing capacity and padded page strides.
    backing = torch.zeros(6, 14 * channels + 16, device="npu", dtype=inputs.dtype)
    state = backing[:, : 14 * channels].view(6, 14, channels)
    layer.kv_cache = (state,)
    layer_metadata = {layer.prefix: _metadata_to_npu(metadata)}
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: SimpleNamespace(attn_metadata=layer_metadata))
    layer._short_conv(inputs, residual, None)

    checkpoint_end = prefill_start + boundary
    conv_state = state[:, -12:, :]
    history = inputs[checkpoint_end - layer.conv_state_len : checkpoint_end]
    torch.testing.assert_close(conv_state[checkpoint_slot, : layer.conv_state_len], history, atol=0, rtol=0)
    assert torch.count_nonzero(conv_state[checkpoint_slot, layer.conv_state_len :]).item() == 0
    assert torch.count_nonzero(state[NULL_BLOCK_ID]).item() == 0

    tail = inputs[checkpoint_end:]
    resumed = torch.zeros_like(tail)
    # Model the worker handing the cached prefix state to a writable slot.
    resumed_slot = 5
    state[resumed_slot].copy_(state[checkpoint_slot])
    hit = _common_metadata([tail.shape[0]], [prefill_len], [[NULL_BLOCK_ID, resumed_slot, 0, 0, 0]], [True])
    hit_metadata = builder.build(0, hit)
    assert hit_metadata.checkpoint is None
    assert hit_metadata.has_initial_states_p.tolist() == [True]
    assert hit_metadata.state_indices_tensor.tolist() == [resumed_slot]
    layer_metadata[layer.prefix] = _metadata_to_npu(hit_metadata)
    layer._short_conv(tail, resumed, None)
    torch.testing.assert_close(resumed, residual[checkpoint_end:], atol=0, rtol=0)
    torch.testing.assert_close(conv_state[checkpoint_slot, : layer.conv_state_len], history, atol=0, rtol=0)
    torch.testing.assert_close(
        conv_state[resumed_slot, : layer.conv_state_len],
        conv_state[active_slot, : layer.conv_state_len],
        atol=0,
        rtol=0,
    )


def test_decode_batch_sizes():
    torch.manual_seed(104)
    channels, dilation = 10240, 3
    for tokens in (1, 10, 50, 100, 104, 200):
        for dtype in (torch.bfloat16, torch.float16):
            # Keep both dtypes at the endpoints and pair the middle batch sizes.
            if tokens in (10, 100, 104) and dtype != torch.bfloat16:
                continue
            if tokens == 50 and dtype != torch.float16:
                continue
            inputs = torch.randn(tokens, channels, device="npu", dtype=dtype)
            weights = torch.randn(channels, 4, device="npu", dtype=dtype)
            # Ascend kernels use the SD layout [slots, window, channels].
            state = torch.randn(tokens + 1, 12, channels, device="npu", dtype=dtype)
            residual = torch.randn_like(inputs)
            outer_residual = torch.randn_like(inputs)
            kwargs = dict(
                inputs=inputs,
                conv_weights=weights,
                state_indices=torch.arange(1, tokens + 1, device="npu", dtype=torch.int32),
                outer_residual=outer_residual,
                mode="decode",
                dilation=dilation,
                has_initial_states=None if tokens == 1 else torch.ones(tokens, device="npu", dtype=torch.bool),
            )
            expected, actual = residual.clone(), residual.clone()
            expected_state, actual_state = state.clone(), state.clone()
            upstream_ple_conv(**kwargs, residual=expected, conv_state=expected_state.transpose(1, 2))
            _ple_conv_ascend(**kwargs, residual=actual, conv_state=actual_state)
            torch.npu.synchronize()
            assert torch.equal(expected, actual)
            assert torch.equal(expected_state, actual_state)


def test_modes_and_token_mapping():
    torch.manual_seed(29)
    for mode in ("decode", "spec", "prefill"):
        for dtype in (torch.bfloat16, torch.float16):
            for outer_enabled in (False, True):
                # Cover each mode with both dtypes and outer-residual choices.
                if (mode, dtype, outer_enabled) not in (
                    ("decode", torch.bfloat16, False),
                    ("decode", torch.float16, True),
                    ("spec", torch.bfloat16, True),
                    ("spec", torch.float16, False),
                    ("prefill", torch.bfloat16, False),
                    ("prefill", torch.float16, True),
                ):
                    continue
                requests = 14
                tokens = requests if mode == "decode" else (3 * requests if mode == "spec" else 64)
                channels, dilation, spec_len = 10240, 3, 3
                state_width = 12
                x = torch.randn(tokens, channels, device="npu", dtype=dtype)
                weights = torch.randn(channels, 4, device="npu", dtype=dtype)
                # Ascend kernels use the SD layout [slots, window, channels].
                state = torch.randn(requests + 1, state_width, channels, device="npu", dtype=dtype)
                residual = torch.randn_like(x)
                outer = torch.randn_like(x) if outer_enabled else None
                slots = torch.arange(1, requests + 1, device="npu", dtype=torch.int32)
                slots[-1] = NULL_BLOCK_ID
                if mode == "decode":
                    qsl = None
                elif mode == "spec":
                    qsl = torch.arange(0, tokens + 1, 3, device="npu", dtype=torch.int32)
                else:
                    lengths = [64 // requests] * requests
                    for request in range(64 % requests):
                        lengths[request] += 1
                    qsl = torch.tensor([0, *accumulate(lengths)], device="npu", dtype=torch.int32)
                kwargs = dict(
                    inputs=x,
                    conv_weights=weights,
                    state_indices=slots,
                    outer_residual=outer,
                    mode=mode,
                    dilation=dilation,
                    query_start_loc=qsl,
                    num_accepted_tokens=(
                        torch.tensor([r % spec_len + 1 for r in range(requests)], device="npu", dtype=torch.int32)
                        if mode == "spec"
                        else None
                    ),
                    has_initial_states=(
                        torch.tensor([r % 2 == 0 for r in range(requests)], device="npu") if mode != "spec" else None
                    ),
                    spec_query_len=spec_len,
                    token_indices=torch.arange(tokens - 1, -1, -1, device="npu", dtype=torch.int32),
                )
                if mode == "prefill":
                    kwargs.pop("num_accepted_tokens")
                    kwargs.pop("spec_query_len")
                expected, actual = residual.clone(), residual.clone()
                expected_state, actual_state = state.clone(), state.clone()
                upstream_ple_conv(**kwargs, residual=expected, conv_state=expected_state.transpose(1, 2))
                _ple_conv_ascend(**kwargs, residual=actual, conv_state=actual_state)
                torch.npu.synchronize()
                pass_ratio, max_abs = _check_output_accuracy(expected, actual)
                state_exact = torch.equal(expected_state, actual_state)
                print(
                    f"CASE mode={mode} dtype={dtype} outer={outer_enabled} "
                    f"pass_ratio={pass_ratio:.6%} max_abs={max_abs:.6f} state_exact={state_exact}",
                    flush=True,
                )
                assert state_exact


def test_prefill_one_request():
    torch.manual_seed(37)
    for dtype in (torch.bfloat16, torch.float16):
        for tokens in (256, 8192):
            channels = 10240
            x = torch.randn(tokens, channels, device="npu", dtype=dtype)
            weights = torch.randn(channels, 4, device="npu", dtype=dtype)
            # Both cases use the SD layout [slot, window, channel]. The long
            # prefill uses the model's channel-contiguous view; the short case
            # also covers a transposed window-contiguous view.
            if tokens == 8192:
                original_state = torch.randn(2, 12, channels, device="npu", dtype=dtype)
                assert original_state.stride(2) == 1
            else:
                original_state = torch.randn(2, channels, 12, device="npu", dtype=dtype).transpose(1, 2)
            original_output = torch.randn_like(x)
            for initialized in (True, False):
                for null_slot in (False, True):
                    for outer_enabled in (False, True):
                        # Keep the long shape to the common valid-state path.
                        if tokens == 8192 and (not initialized or null_slot):
                            continue
                        # Keep pairwise state, slot and outer coverage for each dtype.
                        if tokens == 256 and (initialized, null_slot, outer_enabled) not in (
                            (True, False, False),
                            (True, True, True),
                            (False, False, True),
                            (False, True, False),
                        ):
                            continue
                        # Retain both dtypes and outer modes on the long prefill.
                        if tokens == 8192 and outer_enabled != (dtype == torch.bfloat16):
                            continue
                        expected_state = original_state.clone()
                        actual_state = original_state.clone()
                        expected_output = original_output.clone()
                        actual_output = original_output.clone()
                        outer = torch.randn_like(x) if outer_enabled else None
                        kwargs = dict(
                            inputs=x,
                            conv_weights=weights,
                            state_indices=torch.tensor(
                                [NULL_BLOCK_ID if null_slot else 1], device="npu", dtype=torch.int32
                            ),
                            outer_residual=outer,
                            mode="prefill",
                            dilation=3,
                            query_start_loc=torch.tensor([0, tokens], device="npu", dtype=torch.int32),
                            has_initial_states=torch.tensor([initialized], device="npu"),
                        )
                        upstream_ple_conv(
                            **kwargs,
                            residual=expected_output,
                            conv_state=expected_state.transpose(1, 2),
                        )
                        _ple_conv_ascend(**kwargs, residual=actual_output, conv_state=actual_state)
                        torch.npu.synchronize()
                        pass_ratio, max_abs = _check_output_accuracy(expected_output, actual_output)
                        state_exact = torch.equal(expected_state, actual_state)
                        print(
                            f"PREFILL dtype={dtype} T={tokens} initial={initialized} null={null_slot} "
                            f"outer={outer_enabled} pass_ratio={pass_ratio:.6%} max_abs={max_abs:.6f} "
                            f"state_exact={state_exact}",
                            flush=True,
                        )
                        assert state_exact


def test_prefill_multiple_requests_across_token_chunks():
    torch.manual_seed(41)
    tokens, channels = 1031, 256
    query_start_loc = torch.tensor([0, 1, 1023, 1024, tokens], device="npu", dtype=torch.int32)
    state_indices = torch.tensor([1, 2, 3, NULL_BLOCK_ID], device="npu", dtype=torch.int32)
    has_initial_states = torch.tensor([True, False, True, True], device="npu")
    for dtype in (torch.bfloat16, torch.float16):
        inputs = torch.randn(tokens, channels, device="npu", dtype=dtype)
        weights = torch.randn(channels, 4, device="npu", dtype=dtype)
        # Ascend kernels use the SD layout [slots, window, channels].
        state = torch.randn(4, 12, channels, device="npu", dtype=dtype)
        residual = torch.randn_like(inputs)
        outer_residual = torch.randn_like(inputs)
        kwargs = dict(
            inputs=inputs,
            conv_weights=weights,
            state_indices=state_indices,
            outer_residual=outer_residual,
            mode="prefill",
            dilation=3,
            query_start_loc=query_start_loc,
            has_initial_states=has_initial_states,
        )
        expected, actual = residual.clone(), residual.clone()
        expected_state, actual_state = state.clone(), state.clone()
        upstream_ple_conv(**kwargs, residual=expected, conv_state=expected_state.transpose(1, 2))
        _ple_conv_ascend(**kwargs, residual=actual, conv_state=actual_state)
        torch.npu.synchronize()
        _check_output_accuracy(expected, actual)
        assert torch.equal(expected_state, actual_state)
