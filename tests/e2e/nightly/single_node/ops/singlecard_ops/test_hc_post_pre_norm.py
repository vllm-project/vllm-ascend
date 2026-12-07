# SPDX-License-Identifier: Apache-2.0
"""Run with pytest -s -k latency to print median NPU event times in microseconds."""

import statistics

import pytest
import torch
import torch_npu

from vllm_ascend.utils import bootstrap_custom_op_env

bootstrap_custom_op_env()
import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: E402,F401

OPS = torch.ops._C_ascend
WIDTH = 5120
EPS = 1e-20
HC_EPS = 1e-6


@pytest.fixture(scope="module", autouse=True)
def require_supported_device():
    if not hasattr(OPS, "npu_hc_post_pre_norm") or torch.npu.get_device_properties().cube_core_num != 20:
        pytest.skip("Requires the A3 PTO kernel and 20 Cube cores")


def inputs(rows, seed, kind="normal"):
    rng = torch.Generator().manual_seed(seed)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    attention = rand(rows, WIDTH)
    residual = rand(rows, 4, WIDTH)
    pre = rand(rows, 4).sigmoid()
    if kind == "near_eps":
        attention *= 1e-10
        residual *= 1e-10
    elif kind == "zeros":
        attention[::2] = 0
        residual[::2] = 0
    elif kind == "outliers":
        attention[:, ::64] *= 32
        residual[:, :, ::64] *= 32
    elif kind == "onehot":
        pre = torch.nn.functional.one_hot(torch.arange(rows) % 4, 4).float()
    return tuple(
        tensor.npu()
        for tensor in (
            attention.bfloat16(),
            residual.bfloat16(),
            2 * rand(rows, 4).sigmoid(),
            rand(rows, 4, 4).softmax(-1),
            pre,
            rand(24, 4 * WIDTH) / (4 * WIDTH) ** 0.5,
            rand(3),
            rand(24) * 0.2,
            (1 + rand(WIDTH) * 0.15).bfloat16(),
        )
    )


def native(args):
    attention, residual, post, comb, pre, fn, scale, base, weight = args
    residual = OPS.npu_hc_post(attention[None], residual[None], post[None], comb[None]).squeeze(0)
    x, post, comb, pre = OPS.npu_hc_pre_v3(
        residual, fn, scale, base, pre, hc_mult=4, hc_sinkhorn_iters=20, norm_eps=EPS, hc_eps=HC_EPS
    )
    return residual, torch_npu.npu_rms_norm(x, weight, EPS)[0], post, comb, pre


def fused(args):
    return OPS.npu_hc_post_pre_norm(*args, EPS, HC_EPS)


def check_outputs(actual, expected):
    residual, normalized, *coefficients = actual
    torch.testing.assert_close(residual, expected[0], atol=0, rtol=0)
    # Reduction order can move a result across the BF16 rounding boundary.
    torch.testing.assert_close(normalized, expected[1], atol=1e-7, rtol=2**-7)
    for value, reference in zip(coefficients, expected[2:], strict=True):
        torch.testing.assert_close(value, reference, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "rows", [1, 15, 16, 31, 32, 33, 63, 65, 128, 511, 1023, 1024, 1025, 2047, 2048, 2049, 4095, 4096]
)
def test_hc_post_pre_norm(rows):
    args = inputs(rows, 341)
    check_outputs(fused(args), native(args))


@pytest.mark.parametrize("rows", [5121, 65536])
def test_large_local_rows(rows):
    args = inputs(rows, 341)
    actual, expected = fused(args), native(args)
    # Bound the comparison workspace while checking every element of all five outputs.
    for start in range(0, rows, 1024):
        chunk = slice(start, start + 1024)
        check_outputs([x[chunk] for x in actual], [x[chunk] for x in expected])


@pytest.mark.parametrize("kind", ["near_eps", "zeros", "onehot", "outliers"])
@pytest.mark.parametrize("rows", [127, 257, 1025, 2049, 4096])
def test_graph_replay_with_changed_inputs(kind, rows):
    args = inputs(rows, 342)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        outputs = fused(args)
    for seed in (343, 344):
        for static, fresh in zip(args, inputs(rows, seed, kind), strict=True):
            static.copy_(fresh)
        for output in outputs:
            output.fill_(float("nan"))
        graph.replay()
        check_outputs(outputs, native(args))


def test_meta_matches_device():
    args = inputs(33, 345)
    actual = fused(args)
    meta = fused(tuple(arg.to("meta") for arg in args))
    assert [(x.shape, x.dtype) for x in meta] == [(x.shape, x.dtype) for x in actual]


def test_invalid_input():
    attention, *rest = inputs(1, 341)
    with pytest.raises(RuntimeError, match="Unexpected HC input"):
        fused((attention[:, :-1], *rest))
    with pytest.raises(RuntimeError, match="65536 local rows"):
        fused((attention.expand(65537, -1), *rest))


def elapsed_us(call, repetitions):
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    for _ in range(repetitions):
        call()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000 / repetitions


@pytest.mark.parametrize(
    "rows",
    [1, *range(16, 34), 64, 65, 96, 128, 129, 192, 255, 256, 257, 384, 512, 768, 1024, 1148, 1536, 2048, 2049, 4096],
)
@pytest.mark.parametrize("mode", ["eager", "graph"])
@pytest.mark.parametrize("seed", [602, 603])
def test_operator_latency(rows, mode, seed):
    warm = inputs(rows, 601)
    for op in (native, fused):
        for _ in range(5):
            op(warm)
    torch.npu.synchronize()
    args = inputs(rows, seed)
    check_outputs(fused(args), native(args))
    ops_per_call = 8 if mode == "graph" else 1
    calls = []
    for op in (native, fused):
        if mode == "graph":
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                for _ in range(ops_per_call):
                    op(args)
            calls.append(graph.replay)
        else:
            calls.append(lambda op=op: op(args))
    for call in calls:
        for _ in range(5):
            call()
    torch.npu.synchronize()
    samples: list[list[float]] = [[], []]
    for index in range(9):
        for arm in (index % 2, 1 - index % 2):
            samples[arm].append(elapsed_us(calls[arm], 24 // ops_per_call) / ops_per_call)
    baseline, optimized = map(statistics.median, samples)
    print(
        f"T={rows} seed={seed} {mode} native={baseline:.2f} us fused={optimized:.2f} us "
        f"speedup={baseline / optimized:.3f}x"
    )
