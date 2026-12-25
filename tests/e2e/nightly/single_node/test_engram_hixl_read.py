# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Exercise a same-pod HIXL READ on two 910B NPUs using a synthetic checkpoint."""

import json
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch
import torch.multiprocessing as mp
import torch_npu  # noqa: F401
from safetensors.torch import save_file
from vllm.utils.network_utils import get_ip, get_open_ports_list

import vllm_ascend.ops  # noqa: F401
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.deepseek_v41.engram.shared_rdma import MIN_ROWS, RemoteReader


def _read_rows(_rank, model, endpoint, weights, explicit_close):
    torch.npu.set_device(1)
    table = SimpleNamespace(
        _checkpoint_key="layers.1.engram.embed.weight",
        num_embeddings=len(weights),
        head_start=0,
        part_n_hash_cols=1,
        vocab_start_idx=0,
        vocab_end_idx=len(weights),
    )
    ids = torch.tensor([[3], [0], [2], [3]])
    indices = ids.to("npu")
    out = torch.empty((len(ids), 1, 256), dtype=torch.bfloat16, device="npu")
    # Use the serving minimum. A tiny suballocation may not be page-aligned for HIXL.
    reader = RemoteReader(model, endpoint, capacity=MIN_ROWS)
    # A local shape error after the synchronous READ must retire this lease.
    with pytest.raises(ValueError, match="contiguous output rows"):
        reader.lookup(table, indices, out[..., :-1])
    assert reader.closed

    reader = RemoteReader(model, endpoint, capacity=MIN_ROWS)
    reader.lookup(table, indices, out)
    if explicit_close:
        reader.close()
    # Also cover worker exit without an explicit close. The parent checks that the owner drains.
    torch.testing.assert_close(out.cpu(), weights[ids].bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("listen_port", [False, True], ids=["default", "listen-port"])
def test_a2_same_pod_read(tmp_path, monkeypatch, listen_port):
    if get_ascend_device_type() != AscendDeviceType.A2 or torch.npu.device_count() < 2:
        pytest.skip("requires two 910B devices with device RoCE")
    for name in ("HCCL_INTRA_ROCE_ENABLE", "ASCEND_GLOBAL_RESOURCE_CONFIG", "ASCEND_LOCAL_COMM_RES"):
        monkeypatch.delenv(name, raising=False)

    config = dict(engram_head_dim=256, engram_layer_ids=[1], engram_num_embeddings=[4])
    (tmp_path / "config.json").write_text(json.dumps(config))
    key = "layers.1.engram.embed"
    weights = torch.arange(4 * 256).reshape(4, 256).remainder(127).to(torch.int8)
    tensors = {f"{key}.weight": weights, f"{key}.scale": torch.ones(4, 8)}
    save_file(tensors, tmp_path / "tiny.safetensors")
    index = {"weight_map": dict.fromkeys(tensors, "tiny.safetensors")}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))

    host = get_ip()
    control, engine, port = get_open_ports_list(3)
    endpoint = f"{host}:{control}"
    ready = tmp_path / "ready.json"
    cmd = [
        sys.executable,
        "-m",
        "vllm_ascend.shared_engram",
        "--backend",
        "a2",
        "--model",
        str(tmp_path),
        "--endpoint",
        endpoint,
        "--engine-endpoint",
        f"{host}:{engine}",
        "--device",
        "0",
        "--ready-file",
        str(ready),
    ]
    if listen_port:
        cmd.extend(["--listen-port", str(port)])

    with subprocess.Popen(cmd) as owner:
        try:
            deadline = time.monotonic() + 120
            while not ready.exists():
                assert owner.poll() is None, f"Engram owner exited with {owner.returncode}"
                assert time.monotonic() < deadline, "Engram owner did not become ready"
                time.sleep(0.1)

            # A failed READ retains its registration until process exit. Join the reader first.
            mp.spawn(_read_rows, args=(tmp_path, endpoint, weights, listen_port), nprocs=1)
        finally:
            owner.terminate()
            try:
                owner.wait(timeout=30)
            except subprocess.TimeoutExpired:
                owner.kill()
    assert owner.returncode == 0
