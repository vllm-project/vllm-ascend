# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file

from vllm_ascend.ascend_config import EngramSsdConfig, normalize_engram_config
from vllm_ascend.models.deepseek_v41.engram.ssd import EngramSsdPool, _connection, _table_offsets


@pytest.fixture
def config(tmp_path):
    tables = [dict(layer_id=k, rows=8, row_bytes=64, dtype="int8", offset_bytes=i * 512) for i, k in enumerate((1, 14))]
    manifest = dict(format="engram_raw_v1", state="verified", model_revision="rev", tables=tables)
    workers = [dict(tp_rank=i, physical_device=i, endpoint=f"worker-{i}") for i in range(2)]
    connections = dict(format="engram_ssd_connections_v1", data_bytes=4096, workers=workers)
    for name, data in (("manifest", manifest), ("connections", connections)):
        (tmp_path / name).write_text(json.dumps(data))
    return EngramSsdConfig(
        manifest=str(tmp_path / "manifest"), connection=str(tmp_path / "connections"), model_revision="rev"
    )


def test_ssd_config(monkeypatch):
    monkeypatch.setattr("vllm_ascend.ascend_config.is_950", lambda: True)
    opts = {"ssd": dict(manifest="tables", connection="connections", model_revision="rev")}
    vc = SimpleNamespace(
        engram_config=None,
        additional_config={"engram_config": opts},
        speculative_config=None,
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1, data_parallel_size=1, prefill_context_parallel_size=1, nnodes=1
        ),
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            hf_text_config=SimpleNamespace(engram_layer_ids=[1]),
            enable_sleep_mode=False,
        ),
        load_config=SimpleNamespace(load_format="auto", safetensors_load_strategy=None),
    )
    normalize_engram_config(vc)
    ssd = EngramSsdConfig(**vc.additional_config["shared_engram"])
    ssd.validate_runtime(vc)
    vc.parallel_config.data_parallel_size = 2
    with pytest.raises(ValueError, match="DP=PP=PCP"):
        ssd.validate_runtime(vc)
    vc.additional_config = {"engram_config": opts | {"embedded_pool": {}}}
    with pytest.raises(ValueError, match="only one"):
        normalize_engram_config(vc)


@pytest.mark.parametrize("field", ["endpoint", "physical_device", "tp_rank"])
def test_connection_rejects_duplicate_workers(config, tmp_path, field):
    path = tmp_path / "connections"
    data = json.loads(path.read_text())
    data["workers"][1][field] = data["workers"][0][field]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        _connection(config.connection, 1, 2)


@pytest.mark.parametrize("case", ["revision", "shape", "overlap", "overflow", "unverified", "dtype"])
def test_manifest_validation(config, tmp_path, case):
    path = tmp_path / "manifest"
    data = json.loads(path.read_text())
    if case == "revision":
        data["model_revision"] = "other"
    elif case == "unverified":
        data["state"] = "writing"
    else:
        data["tables"][1].update(
            {
                "shape": {"rows": 9},
                "overlap": {"offset_bytes": 64},
                "overflow": {"offset_bytes": 4000},
                "dtype": {"dtype": "bf16"},
            }[case]
        )
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        _table_offsets(config, [1, 14], [8, 8], 64, {1: torch.int8, 14: torch.int8}, 4096)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_rank_local_scales_and_global_ssd_rows(config, tmp_path, monkeypatch, dtype):
    session = Mock(device="cpu", capacity=3)
    factory = Mock(return_value=session)
    monkeypatch.setitem(sys.modules, "memfabric_hybrid.ssd_offload", SimpleNamespace(SsdSession=factory))
    npu = Mock()
    npu.is_current_stream_capturing.return_value = False
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    if dtype == torch.float8_e4m3fn:
        path = tmp_path / "manifest"
        data = json.loads(path.read_text())
        data["tables"][1]["dtype"] = "fp8_e4m3fn"
        path.write_text(json.dumps(data))
    codes = torch.arange(512).view(8, 64).to(torch.int8).to(dtype)
    scales = torch.tensor([[125, 129], [126, 128]] * 4, dtype=torch.uint8).view(torch.float8_e8m0fnu)
    key = "layers.14.engram.embed.weight"
    tensors = {key: codes, key.replace(".weight", ".scale"): scales}
    save_file(tensors, tmp_path / "shard")
    index = dict.fromkeys(tensors, "shard")
    table = session.table.return_value
    table.gather.side_effect = lambda ids: codes.view(torch.uint8)[ids]
    pool = EngramSsdPool(config, [1, 14], [8, 8], 64, {1: torch.int8, 14: dtype}, 1, 2)
    try:
        assert factory.call_args.args[0]["endpoint"] == "worker-1"
        assert pool.scale_lut[0].item() == 2.0**-127
        assert pool.scale_lut[255].isnan()
        session.table.assert_called_with(512, 8, 64)
        ids = torch.tensor([[0, 1, 4, 7], [2, 3, 7, -1], [0, 1, 8, 3], [0, 1, 6, 5]])
        out = torch.empty(4, 2, 64, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="not been loaded"):
            pool.lookup(1, ids, out, 2, 2, 4, 8)
        pool.load_scales(1, tmp_path, key, index, 4, 8, 3)
        with pytest.raises(RuntimeError, match="immutable"):
            pool.load_scales(1, tmp_path, key, index, 4, 8, 3)
        assert pool.scales[1].shape == (4, 2)
        pool.lookup(1, ids, out, 2, 2, 4, 8)
        assert [call.args[0].tolist() for call in table.gather.call_args_list] == [[4, 7, 7], [4, 4, 4], [6, 5]]
        ref = (codes.float() * scales.float().repeat_interleave(32, dim=1)).bfloat16()
        expected = ref[[4, 7, 7, 0, 0, 0, 6, 5]]
        expected[3:6].zero_()
        torch.testing.assert_close(out, expected.view_as(out), atol=0, rtol=0)
        table.ids = torch.empty(3, dtype=torch.long)
        table.count = torch.empty(1, dtype=torch.int32)
        table.output = torch.empty(3, 64, dtype=torch.uint8)

        def launch():
            n = int(table.count.item())
            table.output[:n].copy_(codes.view(torch.uint8)[table.ids[:n]])

        table.launch.side_effect = launch
        out.zero_()
        pool.prepare_step(lambda: pool.lookup(1, ids, out, 2, 2, 4, 8))
        torch.testing.assert_close(out, expected.view_as(out), atol=0, rtol=0)
        assert table.launch.call_count == 3
        session.check_async.assert_called_once()
        session.check_async.return_value.check.assert_not_called()
        with pytest.raises(RuntimeError, match="not retired"):
            pool.prepare_step(lambda: None)
        pool.finish_step()
        session.check_async.return_value.check.assert_called_once()
        session.check_async.reset_mock()
        npu.is_current_stream_capturing.return_value = True
        pool.lookup(1, ids, out, 2, 2, 4, 8)
        pool.finish_step()
        session.check_async.assert_not_called()
        npu.is_current_stream_capturing.return_value = False
        session.check_async.return_value.check.side_effect = RuntimeError("native SSD failure")
        with pytest.raises(RuntimeError, match="native SSD failure"):
            pool.finish_step()
    finally:
        pool.close()
        pool.close()
    session.close.assert_called_once()
