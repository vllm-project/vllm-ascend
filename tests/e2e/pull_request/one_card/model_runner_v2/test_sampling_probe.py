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
        ["g++", "-shared", "-Wl,-z,defs", str(obj), f"-L{toolkit}/lib64", "-lruntime", "-o", str(lib)],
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


def _probe(name, lib, stream, rows):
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

    def verify(batch, decline=False):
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
        start = int(decline)
        if decline:
            assert code[0] == (0 if combined else -1)
            assert result[0].isnan().all()
        if combined:
            assert torch.equal(code[start:].long(), torch.isfinite(expected[start:]).sum(1))
        else:
            assert ((code[start:] >= 0) & (code[start:] < VOCAB)).all()
        assert torch.equal(result[start:].view(torch.int32), expected[start:].view(torch.int32))

    verify(host)
    if not combined:
        # 2047 non-maximum weights in [0.5, 1): the initial exponent
        # band overflows 1024 entries and must be refined before sorting.
        wide = host.clone()
        wide[0].fill_(-80)
        wide[0, :2048] = torch.linspace(-0.55, 0, 2048)
        verify(wide)
    overflow = host.clone()
    overflow[0].zero_()
    verify(overflow, decline=True)
    verify(host)
    times = {key: [] for key in graphs}
    begin = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    for step in range(24):
        for key in (name, "stock") if step % 2 else ("stock", name):
            begin.record()
            graphs[key].replay()
            end.record()
            end.synchronize()
            if step >= 4:
                times[key].append(begin.elapsed_time(end) * 1000)
    verify(host)
    print(
        f"{name} B={rows} V={VOCAB} p=.95 k={20 if combined else None} replay median us:",
        {key: median(samples) for key, samples in times.items()},
        flush=True,
    )


if __name__ == "__main__":
    import torch
    import torch_npu

    print(torch.npu.get_device_name(), torch.__version__, torch_npu.__version__, flush=True)
    library = ctypes.CDLL(sys.argv[2])
    npu_stream = torch.npu.Stream()
    with torch.npu.stream(npu_stream):
        for batch in (1, 8):
            _probe(sys.argv[1], library, npu_stream, batch)
