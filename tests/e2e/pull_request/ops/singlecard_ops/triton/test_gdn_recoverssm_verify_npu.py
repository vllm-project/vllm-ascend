# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-operator GDN RecoverSSM verify tests."""

import math
from itertools import accumulate

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.e2e.pull_request.ops.singlecard_ops.triton.gdn_recoverssm_test_utils import (  # noqa: E402
    WINDOW_CASES,
    ascendc_reference,
    check_accuracy,
    check_records,
    cpu_reference,
    model_inputs,
    npu_device,
    packed_layer,
    padded_layer,
    trace_launches,
    verify,
)
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile  # noqa: E402
from vllm_ascend.ops.triton.gdn import gdn_recoverssm_verify as gdn  # noqa: E402

npu = pytest.fixture(npu_device, name="npu")


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_accuracy_gates(dtype, record_property):
    expected = torch.zeros(100, dtype=torch.float64)
    actual = torch.zeros(100, dtype=dtype)
    actual[:1] = 0.005 if dtype == torch.float32 else 0.05
    check_accuracy(actual, expected, record_property, "99_percent")
    actual[:2] = 0.005 if dtype == torch.float32 else 0.05
    with pytest.raises(AssertionError, match="mixed tolerance"):
        check_accuracy(actual, expected, record_property, "98_percent")
    actual.zero_()
    actual[-1] = 4
    with pytest.raises(AssertionError, match="maximum error"):
        check_accuracy(actual, expected, record_property, "outlier")


def test_verify_preserves_head_padding(npu, record_property):
    hk, hv, key, value, spec_query_len = 4, 8, 128, 128, 3
    layer, checkpoint_storage, replay_storage = padded_layer(npu, hv, key, value, spec_query_len)
    _, checkpoint, replay = layer.kv_cache
    indices = torch.tensor([1, 0], dtype=torch.int32, device=npu)[::2]
    offsets = torch.tensor([0, spec_query_len], dtype=torch.int32, device=npu)
    inputs = model_inputs(npu, spec_query_len, hk, hv, key, value)
    expected, _, records = cpu_reference(inputs, checkpoint, [0, spec_query_len], [1])
    before = checkpoint_storage.clone()
    output = verify(inputs, layer, offsets, indices, spec_query_len)
    check_accuracy(output, expected, record_property, "head_padding_verify")
    check_records(replay, records, value, record_property, "head_padding_records")
    torch.testing.assert_close(checkpoint_storage, before, atol=0, rtol=0)
    assert (replay_storage[..., -16:] == -7).all()


@pytest.mark.parametrize(
    "key,value,amplitude,normalize",
    [
        (7, 5, 1, False),
        (7, 8, 1, True),
        (8, 5, 1, True),
        (128, 128, 1e-3, True),
        (128, 128, 1e-8, True),
        (128, 128, 0, True),
    ],
)
def test_verify_ragged_tiles_and_small_norms(npu, record_property, key, value, amplitude, normalize):
    hk, hv, spec_query_len = 2, 6, 4
    layer, _ = packed_layer(npu, 3, hk, hv, key, value, spec_query_len, torch.float32, False)
    _, state, replay = layer.kv_cache
    a_log, a, b, bias, q, k, v = model_inputs(npu, spec_query_len, hk, hv, key, value)
    a[0], a[1] = -8, 8
    inputs = (a_log, a, b, bias, q * amplitude, k * amplitude, v)
    offsets = torch.tensor([0, -1, spec_query_len], device=npu, dtype=torch.int64)[::2]
    pages = torch.tensor([1], device=npu, dtype=torch.int64)
    expected, _, records = cpu_reference(
        inputs,
        state,
        [0, spec_query_len],
        [1],
        normalize=normalize,
        sp_beta=0.5,
        threshold=2.0,
        scale=0.25,
    )
    before = state.clone()
    out = torch.empty(1, spec_query_len * 2, hv, value, dtype=v.dtype, device=npu)[:, ::2]
    actual = verify(
        inputs,
        layer,
        offsets,
        pages,
        spec_query_len,
        out=out,
        scale=0.25,
        softplus_beta=0.5,
        softplus_threshold=2.0,
        use_qk_l2norm_in_kernel=normalize,
    )
    assert actual is out
    check_accuracy(actual, expected, record_property, "ragged_or_small_norm")
    check_records(replay, records, value, record_property, "replay")
    torch.testing.assert_close(state, before, atol=0, rtol=0)


@pytest.mark.parametrize("amplitude", [1.0, 1e-3, 1e-8, 0.0])
def test_verify_small_norms_against_ascendc(npu, record_property, amplitude):
    inputs, layer, span, page, expected, _ = ascendc_reference(npu, amplitude)
    actual = verify(inputs, layer, span, page, layer.kv_cache[2].shape[2], use_qk_l2norm_in_kernel=False)
    check_accuracy(actual, expected, record_property, "ascendc_verify")


@pytest.mark.parametrize("offsets,pages", [([0], []), ([0, 3], [0]), ([0, 3], [-1])])
def test_verify_empty_and_null_rows(npu, offsets, pages):
    layer, backing = packed_layer(npu, 3, 2, 4, 16, 16, 3, torch.float32, True)
    before = backing.clone()
    inputs = model_inputs(npu, offsets[-1], 2, 4, 16, 16)
    starts = torch.tensor(offsets, dtype=torch.int32, device=npu)
    indices = torch.tensor(pages, dtype=torch.int32, device=npu)
    out = verify(inputs, layer, starts, indices, 3)
    torch.testing.assert_close(out, torch.zeros_like(inputs[-1]), atol=0, rtol=0)
    torch.testing.assert_close(backing, before, atol=0, rtol=0)


@pytest.mark.parametrize(
    "hk,hv,key,value,spec_query_len,state_dtype",
    [case[:6] for case in WINDOW_CASES],
)
def test_verify_configured_window_dispatch(
    npu, monkeypatch, record_property, hk, hv, key, value, spec_query_len, state_dtype
):
    # Exercise the 128-wide value tiles on 950 using the production shapes.
    min_large_tile_programs = 96
    batch = max(3, math.ceil(min_large_tile_programs / hv)) if key == value == 128 and hv % 2 == 0 else 3
    layer, _ = packed_layer(npu, batch + 1, hk, hv, key, value, spec_query_len, state_dtype, True)
    _, state, _ = layer.kv_cache
    pages = list(range(1, batch + 1))
    offsets = [row * spec_query_len for row in range(batch + 1)]
    starts = torch.tensor(offsets, dtype=torch.int32, device=npu)
    indices = torch.tensor(pages, dtype=torch.int32, device=npu)
    inputs = model_inputs(npu, offsets[-1], hk, hv, key, value)
    name = "_gdn_recoverssm_verify_kernel"
    launches = trace_launches(monkeypatch, gdn, name)
    golden, _, _ = cpu_reference(inputs, state, offsets, pages)
    actual = verify(inputs, layer, starts, indices, spec_query_len)
    check_accuracy(actual, golden, record_property, "dispatch_verify")

    [(selected, grid, args)] = launches
    assert selected == name
    wide_tiles = get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_WIDE_TILES)
    value_tile = 128 if wide_tiles and batch * hv >= min_large_tile_programs else 64
    assert args["BV"] == min(1 << (value - 1).bit_length(), value_tile)
    assert grid == (math.ceil(value / args["BV"]), hv, batch)


@pytest.mark.parametrize(
    "window,case",
    [(q, "fp32") for q in range(1, 18)] + [(4, "bf16"), (6, "strided_a"), (6, "strided_b")],
)
def test_verify_projected_window(npu, monkeypatch, record_property, window, case):
    hk, hv, dim = 16, 32, 128
    dtype = torch.bfloat16 if case == "bf16" else torch.float32
    layer, backing = packed_layer(npu, 4, hk, hv, dim, dim, window, dtype, True)
    _, state, replay = layer.kv_cache
    before = backing.clone()
    # Full window, null page, empty row and short tail. Keep the page IDs strided.
    offsets = [0, window, window + 1, window + 1, 2 * window]
    pages = [2, -1, 3, 1]
    starts = torch.tensor(offsets, dtype=torch.int32, device=npu)
    indices = torch.tensor(pages, dtype=torch.int32, device=npu).repeat_interleave(2)[::2]
    inputs = model_inputs(npu, offsets[-1], hk, hv, dim, dim)
    if case in ("strided_a", "strided_b"):
        a_log, a, b, *rest = inputs
        gates = torch.stack((a, b[0]), dim=-1)
        if case == "strided_a":
            a = gates[..., 0]
        else:
            b = gates[..., 1].unsqueeze(0)
        inputs = (a_log, a, b, *rest)
    out = torch.empty_like(inputs[-1], memory_format=torch.contiguous_format)
    launches = trace_launches(monkeypatch, gdn, "_project", "_solve", "_gdn_recoverssm_verify_kernel")

    def run():
        return verify(inputs, layer, starts, indices, window, out=out)

    assert run() is out
    a3 = get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_SHORT_WINDOW)
    projected = a3 and case == "fp32" and window <= 16
    expected_kernels = ["_project", "_solve"] if projected else ["_gdn_recoverssm_verify_kernel"]
    assert [name for name, *_ in launches] == expected_kernels
    if projected and window in (4, 6, 8, 16):
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            run()
        # Replay against remapped checkpoints and changed live lengths.
        pages[0], pages[-1] = pages[-1], pages[0]
        offsets = [0, window - 1, window, window, 2 * window]
        starts.copy_(torch.tensor(offsets, dtype=torch.int32, device=npu))
        indices.copy_(torch.tensor(pages, dtype=torch.int32, device=npu))
        replay.fill_(float("nan"))
        out.fill_(float("nan"))
        graph.replay()

    expected, _, records = cpu_reference(inputs, state, offsets, pages)
    check_accuracy(out, expected, record_property, "window_verify")
    check_records(replay, records, dim, record_property, "window_replay")
    assert (out[:, offsets[1] : offsets[2]] == 0).all()
    for page, record in records.items():
        replay[page, :, : record.shape[1]].fill_(float("nan"))
    # Only live replay records may change, including in the shared page padding.
    torch.testing.assert_close(backing, before, atol=0, rtol=0)


@pytest.mark.parametrize("hk,hv,window", [(8, 8, 2), (16, 32, 3), (8, 24, 4), (8, 32, 4)])
def test_verify_strided_gqa(npu, monkeypatch, record_property, hk, hv, window):
    head_dim = 128
    layer, _ = packed_layer(npu, 3, hk, hv, head_dim, head_dim, window, torch.bfloat16, False)
    _, state, replay = layer.kv_cache
    before = state.clone()
    # Full window, empty row, null page with a token, and a partial window.
    offsets = [0, window, window, window + 1, window + 2]
    pages = [1, 0, 0, 2]
    a_log, a, b, bias, q, k, v = model_inputs(npu, offsets[-1], hk, hv, head_dim, head_dim)
    a_log, bias = torch.stack((a_log, bias), dim=1).unbind(1)
    a, b = torch.stack((a.unsqueeze(0), b), dim=-1).unbind(-1)
    inputs = (a_log, a, b, bias, q, k, v)
    normalize = hv != hk
    expected, _, records = cpu_reference(inputs, state, offsets, pages, normalize=normalize, sp_beta=0.5)
    launches = trace_launches(monkeypatch, gdn, "_gdn_recoverssm_verify_kernel")
    actual = verify(
        inputs,
        layer,
        torch.tensor(offsets, device=npu),
        torch.tensor(pages, device=npu),
        window,
        use_qk_l2norm_in_kernel=normalize,
        softplus_beta=0.5,
    )
    assert len(launches) == 1
    check_accuracy(actual, expected, record_property, "strided_verify")
    check_records(replay, records, head_dim, record_property, "strided_replay")
    torch.testing.assert_close(state, before, atol=0, rtol=0)


@pytest.mark.parametrize(
    "batch,hk,hv,layout",
    [
        (1, 8, 24, "ragged"),
        (2, 16, 48, "full"),
        (6, 16, 48, "ragged"),
        (10, 16, 32, "full"),
        (16, 8, 16, "ragged"),
        (16, 8, 24, "sparse"),
        (32, 8, 24, "ragged"),
    ],
)
def test_verify_sigmoid_norm(npu, monkeypatch, record_property, batch, hk, hv, layout):
    if not get_current_hardware_profile().supports(HardwareCapability.GDN_RECOVERSSM_SHORT_WINDOW) or gdn.scope is None:
        pytest.skip("short-window MIX fused sigmoid RMSNorm")

    window, head_dim = 4, 128
    # Include empty rows, a null page and all four window lengths.
    ragged = [(i + 1) % (window + 1) for i in range(batch)]
    if layout == "sparse":
        ragged = [window if i % window == 0 else 0 for i in range(batch)]
    lengths = [window] * batch if layout == "full" else ragged
    offsets = list(accumulate(lengths, initial=0))
    pages = list(range(1, batch + 1))
    if batch > 1:
        pages[-1] = 0
    layer, _ = packed_layer(npu, batch + 1, hk, hv, head_dim, head_dim, window, torch.bfloat16, False)
    _, state, replay = layer.kv_cache
    before = state.clone()
    inputs = model_inputs(npu, offsets[-1], hk, hv, head_dim, head_dim)
    if layout == "full":
        # Exercise contiguous packing of non-unit gate head strides before MIX.
        a_log, a, b, *rest = inputs
        gates = torch.stack((a, b[0]), dim=-1)
        inputs = (a_log, gates[..., 0], gates[..., 1].unsqueeze(0), *rest)
    starts = torch.tensor(offsets, device=npu, dtype=torch.int32)
    indices = torch.tensor(pages, device=npu, dtype=torch.int32)
    # Z is the last slice of a packed Q/K/V/Z projection.
    projection_heads = 2 * hk + 2 * hv
    z = torch.randn(offsets[-1], projection_heads, head_dim, device=npu, dtype=torch.bfloat16)[:, -hv:]
    weight = torch.linspace(0.5, 1.5, head_dim, device=npu)
    eps = 1e-6
    launches = trace_launches(monkeypatch, gdn, "_gdn_verify_mix_kernel", "_gdn_recoverssm_verify_kernel")
    out = torch.empty_like(inputs[-1], memory_format=torch.contiguous_format)

    def launch(gate=z, **extra):
        return verify(inputs, layer, starts, indices, window, out=out, sigmoid_norm=(gate, weight, eps), **extra)

    def check(label):
        raw, _, records = cpu_reference(inputs, state, offsets, pages)
        x = raw.bfloat16().double()
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.cpu() * z.cpu().double().sigmoid()
        check_accuracy(out[:, : offsets[-1]], expected[:, : offsets[-1]], record_property, label)
        assert out[:, offsets[-1] :].isnan().all()
        check_records(replay, records, head_dim, record_property, label)
        torch.testing.assert_close(state, before, atol=0, rtol=0)

    if batch == 1:
        # Reject incompatible gate width or non-MIX scalar options before any writes.
        out.fill_(float("nan"))
        for bad_kwargs in ({"gate": z[..., :-1]}, {"use_qk_l2norm_in_kernel": False}):
            with pytest.raises(ValueError, match="Fused sigmoid RMSNorm"):
                launch(**bad_kwargs)
            assert not launches and replay.isnan().all() and out.isnan().all()
    assert launch() is out
    eager = out.clone()
    assert [name for name, _, _ in launches] == ["_gdn_verify_mix_kernel"]
    jobs = batch * hk
    waves = math.ceil(jobs / gdn.get_aicore_num())
    assert launches[0][1] == (math.ceil(jobs / waves),)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        launch()
    for step, live in enumerate((ragged[::-1], lengths)):
        pages.reverse()
        offsets = list(accumulate(live, initial=0))
        starts.copy_(torch.tensor(offsets, device=npu, dtype=torch.int32))
        indices.copy_(torch.tensor(pages, device=npu, dtype=torch.int32))
        out.fill_(float("nan"))
        replay.fill_(float("nan"))
        graph.replay()
        check(f"graph_{step}")
        untouched = torch.ones(batch + 1, window, dtype=torch.bool)
        for page, length in zip(pages, live):
            if page > 0:
                untouched[page, :length] = False
        assert replay.transpose(1, 2).cpu()[untouched].isnan().all()
    torch.testing.assert_close(out, eager, atol=0, rtol=0)
    if layout == "full" and hv == 2 * hk:
        # Separate Q/K/V allocations reject fused norm without writes, while unfused calls use general recurrence.
        inputs = (*inputs[:4], *(x.contiguous() for x in inputs[4:]))
        launches.clear()
        out.fill_(float("nan"))
        replay.fill_(float("nan"))
        with pytest.raises(ValueError, match="Fused sigmoid RMSNorm"):
            launch()
        assert not launches and replay.isnan().all() and out.isnan().all()
        assert verify(inputs, layer, starts, indices, window, out=out) is out
        assert [name for name, _, _ in launches] == ["_gdn_recoverssm_verify_kernel"]
        raw, _, records = cpu_reference(inputs, state, offsets, pages)
        check_accuracy(out, raw, record_property, "unpacked_fallback")
        check_records(replay, records, head_dim, record_property, "unpacked_fallback")
