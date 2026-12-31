# SPDX-License-Identifier: Apache-2.0
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_ascend.ascend_config import AscendConfig, EngramSSDConfig
from vllm_ascend.model_loader.engram_ssd_prepare import prepare_ssd_config


def config(**options):
    return EngramSSDConfig(
        enabled=True,
        manifest="/ssd/manifest.json",
        artifact_version="example",
        table_paths=["/ssd/table.bin"],
        total_host_budget_bytes=2_000_000_000,
        **options,
    )


def launch_config(dp=1, pcp=8, tp=1):
    hf = SimpleNamespace(
        engram_layer_ids=[1, 14],
        engram_num_embeddings=[64, 128],
        engram_head_dim=256,
        engram_max_ngram_size=4,
        engram_n_heads=8,
    )
    return SimpleNamespace(
        additional_config={"engram_ssd": {"path": "/ssd", "host_memory_bytes": 2_000_000_000}},
        parallel_config=SimpleNamespace(
            pipeline_parallel_size=1,
            tensor_parallel_size=tp,
            decode_context_parallel_size=1,
            use_ubatching=False,
            data_parallel_size=dp,
            data_parallel_size_local=dp,
            prefill_context_parallel_size=pcp,
            enable_eplb=False,
            enable_elastic_ep=False,
        ),
        model_config=SimpleNamespace(
            model="model", architecture="DeepseekV41ForCausalLM", hf_text_config=hf, enable_sleep_mode=False
        ),
        engram_config=SimpleNamespace(
            cpu_offload=True, embedding_across_dp=False, use_thp=False, disk_offload=False, dp_shared_memory=True
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0),
        load_config=SimpleNamespace(load_format="auto"),
    )


@pytest.mark.parametrize(("dp", "pcp", "tp"), [(1, 1, 1), (1, 8, 1), (8, 1, 1), (2, 2, 2)])
def test_preparation_keeps_group_budget_and_does_not_repeat_packing(tmp_path, dp, pcp, tp):
    vc = launch_config(dp, pcp, tp)
    vc.additional_config["engram_ssd"].update(
        path=str(tmp_path), io_cpu_list=[], threads_per_disk=2, queue_depth=1024, force_full_read=True
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sources": [{"weight": {"dtype": "I8"}}] * 2}))
    artifact = dict(manifest=str(manifest), artifact_version="example", table_paths=["/ssd/table.bin"])
    with patch("vllm_ascend.model_loader.engram_ssd_prepare.prepare_artifact", return_value=artifact) as pack:
        prepare_ssd_config(vc)
        prepare_ssd_config(vc)
    pack.assert_called_once_with("model", str(tmp_path), {1: 64, 14: 128})
    assert vc.load_config.load_format == "ascend_engram_ssd"
    assert vc.engram_config.dp_shared_memory is False
    worker = EngramSSDConfig(**vc.additional_config["engram_ssd"])
    assert worker.total_host_budget_bytes == 2_000_000_000 // tp
    assert worker.cache_payload_bytes is None
    assert worker.force_full_read
    assert not (tmp_path / "io-calibration").exists()
    assert (worker.threads_per_disk, worker.queue_depth, worker.io_setup_events) == (2, 1024, 1024)
    owner = SimpleNamespace(shared_engram=None, engram_ssd=worker)
    assert AscendConfig._validate_engram_ssd_cross_config(owner, vc, vc.engram_config) == []


def test_cpu_pool_is_partitioned_by_local_rank_then_disk():
    assert config().io_cpus_for_rank(0, 8) == []
    worker = EngramSSDConfig(
        enabled=True,
        manifest="/ssd/manifest.json",
        table_paths=["/full", "/layer14"],
        artifact_version="test",
        total_host_budget_bytes=2_000_000_000,
        io_cpu_list=[8, 12, 10, 14, 18, 22, 24, 26],
    )
    assert worker.io_cpus_for_rank(0, 2) == [8, 12, 10, 14]
    assert worker.io_cpus_for_rank(1, 2) == [18, 22, 24, 26]
    with pytest.raises(ValueError, match="at least 12 CPU IDs"):
        worker.io_cpus_for_rank(0, 3)


@pytest.mark.parametrize(
    "options",
    [
        {"io_cpu_list": [5, 5]},
        {"io_cpu_list": [-1]},
        {"queue_depth": 257},
        {"layerwise_overlap": False},
        {"read_mode": "force_no_dedup"},
        {"rebuild_threshold": 20},
    ],
)
def test_unsafe_or_obsolete_explicit_options_are_rejected(options):
    with pytest.raises(ValueError):
        config(**options)
