# SPDX-License-Identifier: Apache-2.0
"""A2 differential experiment. Neither kernel is linked into the wheel."""

import ctypes
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median

import pytest

VOCAB = 248320


def _build(name: str, toolkit: Path, folder: Path) -> Path:
    """Build just the selected test kernel in pytest's temporary directory."""
    host = toolkit / f"{platform.machine()}-linux"
    api = host / "tikcpp/tikcfw"
    includes = [host / "asc", toolkit / "include", api, api / "impl", api / "interface", toolkit / "include/base"]
    source = Path(__file__).with_name("sampling_probe") / f"{name}.cpp"
    obj = folder / f"{name}.o"
    lib = obj.with_suffix(".so")
    subprocess.run(
        [
            str(toolkit / "tools/bisheng_compiler/bin/bisheng"),
            "-xcce",
            "-O2",
            "-std=c++17",
            "--cce-aicore-arch=dav-c220-vec",
            *(f"-I{path}" for path in includes),
            "-fPIC",
            "-c",
            str(source),
            "-o",
            str(obj),
        ],
        check=True,
        timeout=120,
    )
    subprocess.run(
        # CANN 9.3 launch stubs reference Msprof* directly.
        ["g++", "-shared", "-Wl,-z,defs", str(obj), f"-L{toolkit}/lib64", "-lruntime", "-lprofapi", "-o", str(lib)],
        check=True,
        timeout=30,
    )
    return lib


@pytest.mark.parametrize("name", ["moon32", "eclipse"])
def test_sampling_probe(name, tmp_path):
    # Direct runtime launches must share stream ordering with torch. Limit the
    # existing TorchNPU queue setting to this child, before importing torch.
    import torch
    import torch_npu  # noqa: F401

    from vllm_ascend import envs

    if "910B" not in torch.npu.get_device_name():
        pytest.skip("This diagnostic targets Ascend 910B")
    assert envs.ASCEND_HOME_PATH, "Requires the CANN toolkit"
    lib = _build(name, Path(envs.ASCEND_HOME_PATH), tmp_path)
    subprocess.run(
        [sys.executable, __file__, name, str(lib)],
        env={**os.environ, "TASK_QUEUE_ENABLE": "0"},
        check=True,
        timeout=180,
    )


def _moon_controls(k, p, verify):
    """Change per-row parameters in place after graph capture, then restore them."""
    import torch

    logits = torch.full((8, VOCAB), -100.0)
    # All 31 top scores are distinct. Put 24, 25, 26 or 31 on lane zero,
    # with the rest on lane one. Explicit p=1 keeps every positive weight.
    scores = -torch.arange(31, dtype=torch.float32) / 32
    for row, local in enumerate((24, 25, 26, 31)):
        logits[row, :local] = scores[:local]
        logits[row, 256 : 256 + 31 - local] = scores[local:]
    # The third score is sensitive to FP32 prefix arithmetic at p=.95.
    logits[4:7, :20] = torch.tensor([0.0, -0.9523125290870667, -2.618126630783081, *range(-30, -47, -1)])
    logits[7].fill_(-200)
    logits[7, :2] = torch.tensor([0.0, -104.0])
    k.copy_(torch.tensor([31, 31, 31, 31, 20, 20, 20, 2], dtype=torch.int32))
    p.copy_(torch.tensor([1.0, 1.0, 1.0, 1.0, 0.9499, 0.95, 0.9501, 1.0]))
    counts = verify(logits)
    assert counts[:4].tolist() == [31] * 4
    assert counts[4] == 2 and counts[6] == 3
    print("Moon32 concentrated / FP32 boundary / explicit p=1 counts:", counts.tolist(), flush=True)

    # Three distinct reasons to refuse: rank 32 ties, split level, and
    # an omitted ninth group whose peak equals the twentieth score.
    logits[:3].fill_(-100)
    logits[0, :32] = 0
    logits[1, [0, -1]] = 0
    logits[2, :12] = -torch.arange(12, dtype=torch.float32)
    for i in range(1, 9):
        logits[2, i * 8192] = -11 - i
    logits[2, 256] = -19
    k[:4].copy_(torch.tensor([31, 1, 20, 1], dtype=torch.int32))
    p[1] = 0.25
    counts = verify(logits, declines=3)
    assert counts[3] == 1
    k.fill_(20)
    p.fill_(0.95)


def _time_replays(graphs):
    import torch

    times = {key: [] for key in graphs}
    begin = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    names = list(graphs)
    for step in range(24):
        offset = step % len(names)
        for key in names[offset:] + names[:offset]:
            begin.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            if step >= 4:
                times[key].append(begin.elapsed_time(end) * 1000)
    return {key: median(samples) for key, samples in times.items()}


def _measure_repair(host, x, dst, status, candidate, stock, stream):
    """Cost of entering full-batch recovery, excluding the decision to enter it."""
    import torch

    def repair():
        fallback = stock(x.clone())
        dst.copy_(torch.where(status[:, :1] > 0, dst, fallback))

    def complete():
        candidate()
        repair()

    for _ in range(2):
        complete()
    stream.synchronize()
    graphs = {}
    for key, run in (("stock", lambda: stock(x)), ("repair_only", repair), ("moon32_plus_repair", complete)):
        graph = graphs[key] = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = run()
        if key == "stock":
            baseline = output

    for retries in (1, len(host)):
        batch = host.clone()
        batch[:retries].zero_()
        ref = stock(batch.npu()).cpu().view(torch.int32)
        x.copy_(batch)
        graphs["stock"].replay()
        assert torch.equal(baseline.cpu().view(torch.int32), ref)
        dst.fill_(torch.nan)
        candidate()
        flags = status.cpu()[:, 0]
        assert (flags[:retries] == 0).all() and (flags[retries:] > 0).all()
        assert dst[:retries].cpu().isnan().all()
        graphs["repair_only"].replay()
        assert torch.equal(dst.cpu().view(torch.int32), ref)
        dst.fill_(torch.nan)
        graphs["moon32_plus_repair"].replay()
        assert torch.equal(dst.cpu().view(torch.int32), ref)
        medians = _time_replays(graphs)
        assert torch.equal(dst.cpu().view(torch.int32), ref)
        assert torch.equal(x.cpu().view(torch.int32), batch.view(torch.int32))
        print(f"Moon32 B={len(host)} retries={retries} recovery body (no IF) median us:", medians, flush=True)


def _probe(name, lib, stream, rows):
    """Check stock and candidate on changing inputs before timing complete replays."""
    import torch
    import torch_npu

    # Deterministic controls, not model logits. Offset a few independent
    # maxima to exercise rows with different nucleus widths.
    host = torch.randn(rows, VOCAB, generator=torch.Generator().manual_seed(25107)) * 6
    host[::2, 777] = 32
    x = host.npu()
    dst = torch.empty_like(x)
    p = torch.full((rows,), 0.95, dtype=torch.float32, device="npu")
    combined = name == "moon32"
    k = torch.full((rows,), 20, dtype=torch.int32, device="npu") if combined else None
    ptr, u32 = ctypes.c_void_p, ctypes.c_uint32
    if combined:
        launch = lib.launch_moon32
        launch.argtypes = [ptr] * 5 + [u32, u32, ptr, u32]
        # Status [B,8] followed by 32 lanes of 32 pairs and eight bounds.
        workspace = torch.empty(rows * (8 + 2304), device="npu", dtype=torch.int32)
        status = workspace[: rows * 8].view(rows, 8)
    else:
        launch = lib.launch_eclipse
        launch.argtypes = [ptr] * 4 + [ctypes.c_int, ptr]
        workspace = torch.empty((rows, 8192), device="npu", dtype=torch.uint8)
        status = torch.empty((rows, 8), device="npu", dtype=torch.float32)
        ids = torch.arange(VOCAB, device="npu", dtype=torch.float32)
    launch.restype = None

    def stock(t):
        return torch_npu.npu_top_k_top_p(t, k=k, p=p) if combined else torch_npu.npu_top_k_top_p(t, p=p)

    def candidate():
        if combined:
            launch(
                x.data_ptr(),
                dst.data_ptr(),
                workspace.data_ptr(),
                k.data_ptr(),
                p.data_ptr(),
                rows,
                32,
                stream.npu_stream,
                VOCAB,
            )
        else:
            peak = x.amax(dim=1)
            launch(x.data_ptr(), peak.data_ptr(), workspace.data_ptr(), status.data_ptr(), rows, stream.npu_stream)
            first, score = status[:, :1], status[:, 1:2]
            keep = (x > score) | ((x == score) & (ids >= first))
            dst.copy_(torch.where(first >= 0, torch.where(keep, x, -torch.inf), dst))
        return dst

    for _ in range(3):
        stock(x)
        candidate()
    stream.synchronize()
    graphs, outputs = {}, {}
    for key, run in (("stock", lambda: stock(x)), (name, candidate)):
        graph = graphs[key] = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            outputs[key] = run()

    def verify(batch, declines=0):
        expected = stock(batch.npu()).cpu()
        x.copy_(batch)
        status.fill_(-2)
        dst.fill_(torch.nan)
        graphs["stock"].replay()
        assert torch.equal(outputs["stock"].cpu().view(torch.int32), expected.view(torch.int32))
        graphs[name].replay()
        assert torch.equal(x.cpu().view(torch.int32), batch.view(torch.int32))
        code = status.cpu()[:, 0]
        result = dst.cpu()
        if declines:
            assert (code[:declines] == (0 if combined else -1)).all()
            assert result[:declines].isnan().all()
        if combined:
            assert torch.equal(code[declines:].long(), torch.isfinite(expected[declines:]).sum(1))
        else:
            assert ((code[declines:] >= 0) & (code[declines:] < VOCAB)).all()
        assert torch.equal(result[declines:].view(torch.int32), expected[declines:].view(torch.int32))
        return code

    verify(host)
    if combined and rows == 8:
        _moon_controls(k, p, verify)
    if not combined:
        # 2047 non-maximum weights in [0.5, 1): the initial exponent
        # band overflows 1024 entries and must be refined before sorting.
        wide = host.clone()
        wide[0].fill_(-80)
        wide[0, :2048] = torch.linspace(-0.55, 0, 2048)
        verify(wide)
    overflow = host.clone()
    overflow[0].zero_()
    verify(overflow, declines=1)
    verify(host)
    medians = _time_replays(graphs)
    verify(host)
    print(
        f"{name} B={rows} V={VOCAB} p=.95 k={20 if combined else None} replay median us:",
        medians,
        flush=True,
    )
    if combined and rows in (8, 96):
        _measure_repair(host, x, dst, status, candidate, stock, stream)


if __name__ == "__main__":
    import torch
    import torch_npu

    print(torch.npu.get_device_name(), torch.__version__, torch_npu.__version__, flush=True)
    library = ctypes.CDLL(sys.argv[2])
    npu_stream = torch.npu.Stream()
    with torch.npu.stream(npu_stream):
        for batch in (1, 2, 4, 8, 16, 32, 64, 96, 128) if sys.argv[1] == "moon32" else (1, 8):
            _probe(sys.argv[1], library, npu_stream, batch)
