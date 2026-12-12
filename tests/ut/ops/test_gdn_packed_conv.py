# SPDX-License-Identifier: Apache-2.0

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm_ascend.ops.triton.mamba import gdn_packed_conv


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="requires TRITON_INTERPRET=1")
@pytest.mark.parametrize("row_padding", [0, 3072])
@pytest.mark.parametrize(
    ("max_query_len", "starts", "accepted"),
    [(1, [0, 1, 2, 2, 3], None), (4, [0, 4, 5, 5, 8], [4, 1, 0, 2])],
)
def test_packed_decode_matches_convolution_and_history(max_query_len, starts, accepted, row_padding):
    # Use the reported [112, 5120] allocation, but mark the last request as
    # a null block and leave the graph-padding suffix outside the live ranges.
    generator = torch.Generator().manual_seed(42)
    x = torch.randn(112, 5120 + row_padding, generator=generator, dtype=torch.bfloat16)[:, :5120]
    weights = torch.randn(4, 5120, generator=generator, dtype=torch.bfloat16)
    bias = torch.randn(5120, generator=generator, dtype=torch.bfloat16)
    state = torch.randn(5, 6, 5120, generator=generator, dtype=torch.bfloat16)
    expected_state = state.clone()
    slots = [3, 1, 4, 0]
    expected_rows = []
    for request, (start, end) in enumerate(zip(starts, starts[1:])):
        slot = slots[request]
        if slot == 0 or start == end:
            continue
        cursor = 0 if accepted is None else accepted[request] - 1
        sequence = torch.cat((state[slot, cursor : cursor + 3], x[start:end]))
        expected_rows.extend(
            torch.nn.functional.silu((sequence[i : i + 4].float() * weights.float()).sum(0) + bias.float())
            for i in range(end - start)
        )
        if accepted is None:
            expected_state[slot, :3] = sequence[-3:]
        else:
            expected_state[slot, : end - start + 2] = sequence[1:]

    qkv = gdn_packed_conv.causal_conv1d_update_qkv(
        x,
        state,
        weights,
        bias=bias,
        activation="silu",
        conv_state_indices=torch.tensor(slots, dtype=torch.int32),
        num_accepted_tokens=None if accepted is None else torch.tensor(accepted, dtype=torch.int32),
        query_start_loc=torch.tensor(starts, dtype=torch.int32),
        max_query_len=max_query_len,
        key_dim=1024,
        value_dim=3072,
        head_k_dim=128,
        head_v_dim=128,
    )

    assert [part.shape for part in qkv] == [(1, 112, 8, 128), (1, 112, 8, 128), (1, 112, 24, 128)]
    assert all(part.is_contiguous() for part in qkv)
    expected_qkv = torch.stack(expected_rows).to(x.dtype).split((1024, 1024, 3072), dim=1)
    for actual, expected in zip(qkv, expected_qkv):
        # BF16 permits a final ULP for the independently summed convolution.
        torch.testing.assert_close(actual[0, : len(expected_rows)].flatten(1), expected, rtol=2**-7, atol=2**-10)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("layout", "eligible"),
    [
        ("dense", True),
        ("qkv_view", True),
        ("offset_view", True),
        ("broadcast", False),
        ("overlap", False),
        ("channels", False),
    ],
)
def test_packed_decode_checks_token_row_layout(monkeypatch, layout, eligible):
    key_dim, value_dim = 256, 512
    width = 2 * key_dim + value_dim
    inputs = {
        "dense": torch.empty((3, width), dtype=torch.bfloat16),
        "qkv_view": torch.empty((3, width + value_dim), dtype=torch.bfloat16)[:, :width],
        "offset_view": torch.empty((3, width + 64), dtype=torch.bfloat16)[:, 32 : 32 + width],
        "broadcast": torch.empty((1, width), dtype=torch.bfloat16).expand(3, -1),
        "overlap": torch.empty(2 * width, dtype=torch.bfloat16).as_strided((3, width), (width // 2, 1)),
        "channels": torch.empty((3, width * 2), dtype=torch.bfloat16)[:, ::2],
    }
    x = inputs[layout]
    launch = MagicMock()
    kernel = MagicMock()
    kernel.__getitem__.return_value = launch
    monkeypatch.setattr(gdn_packed_conv, "_causal_conv1d_update_qkv_kernel", kernel)
    qkv = gdn_packed_conv.causal_conv1d_update_qkv(
        x,
        torch.zeros((4, 3, width), dtype=torch.bfloat16),
        torch.zeros((4, width), dtype=torch.bfloat16),
        bias=None,
        activation=None,
        conv_state_indices=torch.arange(1, 4, dtype=torch.int32),
        num_accepted_tokens=None,
        query_start_loc=torch.arange(4, dtype=torch.int32),
        max_query_len=1,
        key_dim=key_dim,
        value_dim=value_dim,
        head_k_dim=128,
        head_v_dim=128,
    )

    if eligible:
        assert qkv is not None
        launch.assert_called_once()
        assert launch.call_args.args[0] is x
        assert launch.call_args.kwargs["x_token_stride"] == x.stride(0)
    else:
        assert qkv is None
        launch.assert_not_called()


def test_packed_decode_declines_single_token_without_mutating_state():
    state = torch.ones(2, 3, 5120, dtype=torch.bfloat16)
    qkv = gdn_packed_conv.causal_conv1d_update_qkv(
        torch.zeros(1, 5120, dtype=torch.bfloat16),
        state,
        torch.ones(4, 5120, dtype=torch.bfloat16),
        bias=None,
        activation=None,
        conv_state_indices=torch.tensor([1], dtype=torch.int32),
        num_accepted_tokens=None,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        max_query_len=1,
        key_dim=1024,
        value_dim=3072,
        head_k_dim=128,
        head_v_dim=128,
    )

    assert qkv is None
    torch.testing.assert_close(state, torch.ones_like(state), rtol=0, atol=0)


def test_packed_decode_declines_invalid_head_dims_and_overlapping_state():
    key_dim, value_dim = 256, 512
    width = 2 * key_dim + value_dim
    x = torch.zeros((3, width), dtype=torch.bfloat16)
    weight = torch.zeros((4, width), dtype=torch.bfloat16)
    indices = torch.arange(1, 4, dtype=torch.int32)
    qsl = torch.arange(4, dtype=torch.int32)
    valid_state = torch.zeros((4, 3, width), dtype=torch.bfloat16)

    for head_k_dim, head_v_dim in [(0, 128), (128, 0), (-128, 128)]:
        assert (
            gdn_packed_conv.causal_conv1d_update_qkv(
                x,
                valid_state,
                weight,
                bias=None,
                activation=None,
                conv_state_indices=indices,
                num_accepted_tokens=None,
                query_start_loc=qsl,
                max_query_len=1,
                key_dim=key_dim,
                value_dim=value_dim,
                head_k_dim=head_k_dim,
                head_v_dim=head_v_dim,
            )
            is None
        )

    overlap_tap = torch.zeros(4 * 3 * width, dtype=torch.bfloat16).as_strided((4, 3, width), (3 * width, width // 2, 1))
    overlap_slot = torch.zeros(4 * 3 * width, dtype=torch.bfloat16).as_strided((4, 3, width), (2 * width, width, 1))
    for bad_state in (overlap_tap, overlap_slot):
        assert (
            gdn_packed_conv.causal_conv1d_update_qkv(
                x,
                bad_state,
                weight,
                bias=None,
                activation=None,
                conv_state_indices=indices,
                num_accepted_tokens=None,
                query_start_loc=qsl,
                max_query_len=1,
                key_dim=key_dim,
                value_dim=value_dim,
                head_k_dim=128,
                head_v_dim=128,
            )
            is None
        )


@pytest.mark.parametrize("allow_strided", [False, True])
@pytest.mark.parametrize("use_upstream_conv", [False, True])
def test_decode_conv_qkv_routing_and_allow_strided_fallback(monkeypatch, allow_strided, use_upstream_conv):
    from vllm_ascend.attention import gdn
    from vllm_ascend.device.hardware_profile import HardwareCapability

    key_dim, value_dim = 256, 512
    width = 2 * key_dim + value_dim
    layer = SimpleNamespace(
        key_dim=key_dim,
        value_dim=value_dim,
        tp_size=1,
        head_k_dim=128,
        head_v_dim=128,
        activation=True,
        conv1d=SimpleNamespace(bias=None),
    )
    x = torch.zeros((3, width), dtype=torch.bfloat16)
    conv_state = torch.zeros((4, 3, width), dtype=torch.bfloat16)
    weight = torch.zeros((4, width), dtype=torch.bfloat16)
    cache_indices = torch.arange(1, 4, dtype=torch.int32)
    qsl = torch.arange(4, dtype=torch.int32)

    packed_sentinel = (
        torch.empty((1, 3, 2, 128), dtype=torch.bfloat16),
        torch.empty((1, 3, 2, 128), dtype=torch.bfloat16),
        torch.empty((1, 3, 4, 128), dtype=torch.bfloat16),
    )
    packed_mock = MagicMock(return_value=packed_sentinel)
    update_mock = MagicMock(side_effect=lambda *args, **kwargs: kwargs["out"])
    varlen_mock = MagicMock(side_effect=lambda *args, **kwargs: kwargs["out"])
    rearrange_calls: list[bool] = []
    orig_rearrange = gdn._rearrange_decode_qkv

    def _spy_rearrange(*args, **kwargs):
        rearrange_calls.append(kwargs.get("allow_strided", False))
        return orig_rearrange(*args, **kwargs)

    monkeypatch.setattr(gdn, "causal_conv1d_update_qkv", packed_mock)
    monkeypatch.setattr(gdn, "causal_conv1d_update", update_mock)
    monkeypatch.setattr(gdn, "causal_conv1d_update_varlen", varlen_mock)
    monkeypatch.setattr(gdn, "_rearrange_decode_qkv", _spy_rearrange)
    monkeypatch.setattr(
        gdn,
        "get_current_hardware_profile",
        lambda: SimpleNamespace(supports=lambda cap: cap == HardwareCapability.GDN_PACKED_DECODE_CONV),
    )

    out = gdn._decode_conv_qkv(
        layer,
        x,
        conv_state,
        weight,
        cache_indices=cache_indices,
        query_start_loc=qsl,
        use_upstream_conv=use_upstream_conv,
        allow_strided=allow_strided,
    )
    if not use_upstream_conv:
        assert out is packed_sentinel
        packed_mock.assert_called_once()
        assert not rearrange_calls
    else:
        packed_mock.assert_not_called()
        varlen_mock.assert_called_once()
        assert rearrange_calls == [allow_strided]

    # When packed path declines (returns None), fallback must forward allow_strided cleanly.
    packed_mock.reset_mock()
    packed_mock.return_value = None
    update_mock.reset_mock()
    varlen_mock.reset_mock()
    rearrange_calls.clear()
    gdn._decode_conv_qkv(
        layer,
        x,
        conv_state,
        weight,
        cache_indices=cache_indices,
        query_start_loc=qsl,
        use_upstream_conv=use_upstream_conv,
        allow_strided=allow_strided,
    )
    assert rearrange_calls == [allow_strided]
    if use_upstream_conv:
        varlen_mock.assert_called_once()
        update_mock.assert_not_called()
    else:
        update_mock.assert_called_once()
        varlen_mock.assert_not_called()
