# SPDX-License-Identifier: Apache-2.0
import json
from dataclasses import asdict, replace
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from vllm_ascend.ascend_config import EngramSSDConfig
from vllm_ascend.model_loader.engram_ssd_prepare import prepare_ssd_config


def launch(tmp_path, tp, host_bytes=None):
    source = {"rows": 256, "weight": {"dtype": "I8"}}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"sources": [source, source]}))
    artifact = dict(manifest=str(manifest), table_paths=[str(tmp_path / "table")], artifact_version="test")
    options = dict(
        path=str(tmp_path),
        threads_per_disk=2,
        queue_depth=64,
        io_cpu_list=list(range(2 * tp)),
    )
    if host_bytes is not None:
        options["host_memory_bytes"] = host_bytes
    hf = SimpleNamespace(
        engram_layer_ids=[1, 14],
        engram_num_embeddings=[256, 256],
        engram_head_dim=256,
        engram_max_ngram_size=4,
        engram_n_heads=8,
    )
    parallel = SimpleNamespace(
        data_parallel_size=8 // tp,
        data_parallel_size_local=8 // tp,
        tensor_parallel_size=tp,
        prefill_context_parallel_size=1,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        use_ubatching=False,
    )
    vc = SimpleNamespace(
        additional_config={"engram_ssd": options},
        parallel_config=parallel,
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM", hf_text_config=hf, model="model", enable_sleep_mode=False
        ),
        engram_config=SimpleNamespace(
            cpu_offload=True, embedding_across_dp=False, use_thp=False, disk_offload=False, dp_shared_memory=True
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=1024),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=0),
        load_config=SimpleNamespace(load_format="auto"),
    )
    return vc, artifact


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("host_bytes", [None, 96_000_000])
def test_eight_workers_share_node_budget(tmp_path, tp, host_bytes):
    vc, artifact = launch(tmp_path, tp, host_bytes)
    with patch("vllm_ascend.model_loader.engram_ssd_prepare.prepare_artifact", return_value=artifact):
        prepare_ssd_config(vc)
    cfg = EngramSSDConfig(**vc.additional_config["engram_ssd"])
    node_budget = host_bytes or 20_000_000_000
    assert cfg.total_host_budget_bytes == node_budget // tp
    assert cfg.cache_payload_bytes is None
    assert cfg.io_cpus_for_rank(tp - 1, tp) == [2 * tp - 2, 2 * tp - 1]
    layout = cfg.shared_layout(
        288, participants=8 // tp, rank_query_rows=24576 // tp, prefetch_query_rows=24576 if tp == 1 else 0
    )
    assert layout.peak_bytes * tp <= node_budget
    assert 0 <= node_budget // tp - layout.peak_bytes < 64 * (288 + 28) + 2 * 65536
    assert layout.regular_slots % 64 == 0
    assert layout.capacity - layout.regular_slots == 2 * layout.banks * layout.participants * layout.window_rows
    assert layout.resident_bytes == 288 * layout.regular_slots
    assert layout.directory_bytes >= 28 * layout.regular_slots
    assert layout.pinned_bytes >= 8 * (24576 // tp + (24576 if tp == 1 else 0)) * (8 // tp)
    if host_bytes is None:
        assert layout.resident_bytes * tp > 16_000_000_000
        assert layout.regular_slots & (layout.regular_slots - 1)


def test_shared_budget_charges_actual_reader_and_bank_shapes(tmp_path):
    _, artifact = launch(tmp_path, 1)
    cfg = EngramSSDConfig(enabled=True, **artifact, cache_mode="shared_wait_all", total_host_budget_bytes=2_000_000_000)
    sizes = dict(participants=8, rank_query_rows=6000, prefetch_query_rows=0)
    base = cfg.shared_layout(264, **sizes)
    assert replace(cfg, force_full_read=True).shared_layout(264, **sizes) == base
    assert replace(cfg, io_setup_events=100_000).shared_layout(264, **sizes).io_bytes > base.io_bytes
    assert replace(cfg, threads_per_disk=4).shared_layout(264, **sizes).io_bytes > base.io_bytes
    assert replace(cfg, queue_depth=200).shared_layout(264, **sizes).io_bytes > base.io_bytes
    extra = cfg.shared_layout(264, **dict(sizes, prefetch_query_rows=600))
    assert extra.regular_slots < base.regular_slots
    assert extra.pinned_bytes > base.pinned_bytes
    assert extra.directory_bytes - 28 * extra.regular_slots > base.directory_bytes - 28 * base.regular_slots
    limited = replace(cfg, cache_payload_bytes=64 << 20).shared_layout(264, **sizes)
    assert limited.capacity * 264 <= 64 << 20
    assert limited.regular_slots < base.regular_slots


@pytest.mark.parametrize("error", [FileNotFoundError, PermissionError])
def test_prepare_with_unavailable_meminfo(tmp_path, error):
    vc, artifact = launch(tmp_path, 1, 96_000_000)
    with (
        patch("vllm_ascend.model_loader.engram_ssd_prepare.Path") as path,
        patch("vllm_ascend.model_loader.engram_ssd_prepare.prepare_artifact", return_value=artifact),
    ):
        path.return_value.read_text.side_effect = error("/proc/meminfo")
        prepare_ssd_config(vc)
    assert vc.load_config.load_format == "ascend_engram_ssd"
    assert vc.additional_config["engram_ssd"]["total_host_budget_bytes"] == 96_000_000


def test_low_available_memory_rejects_layout_before_packing(tmp_path):
    vc, _ = launch(tmp_path, 1, 96_000_000)
    with (
        patch("vllm_ascend.model_loader.engram_ssd_prepare.Path") as path,
        patch("vllm_ascend.model_loader.engram_ssd_prepare.prepare_artifact") as packing,
    ):
        path.return_value.read_text.return_value = "MemAvailable: 1 kB\n"
        with pytest.raises(ValueError, match="Insufficient host DDR"):
            prepare_ssd_config(vc)
    packing.assert_not_called()


def test_shared_rejects_unusable_budget_before_packing(tmp_path):
    vc, artifact = launch(tmp_path, 1, 1024)
    with (
        patch("vllm_ascend.model_loader.engram_ssd_prepare.prepare_artifact", return_value=artifact) as packing,
        pytest.raises(ValueError, match="shared Engram SSD"),
    ):
        prepare_ssd_config(vc)
    packing.assert_not_called()


def test_cache_mode_defaults_to_wait_all_and_accepts_explicit_wait_all():
    assert EngramSSDConfig() == EngramSSDConfig(cache_mode="shared_wait_all")
    assert "cache_mode" not in asdict(EngramSSDConfig())


@pytest.mark.parametrize("mode", ["private", "shared", "earliest_owner"])
def test_unsupported_cache_mode_is_rejected_before_packing(tmp_path, mode):
    vc, _ = launch(tmp_path, 1)
    vc.additional_config["engram_ssd"]["cache_mode"] = mode
    with patch("vllm_ascend.model_loader.engram_ssd_prepare.prepare_artifact") as pack:
        with pytest.raises(ValueError, match="shared_wait_all"):
            prepare_ssd_config(vc)
        pack.assert_not_called()


@pytest.mark.parametrize("page", [4096, 16384, 65536])
def test_shared_directory_page_tables_scale_with_participants_and_native_pages(page):
    from vllm_ascend.model_loader.engram_ssd_budget import shared_cache_layout

    cfg = SimpleNamespace(
        total_host_budget_bytes=2_000_000_000,
        cache_payload_bytes=1_000_000_000,
        table_paths=["table"],
        queue_depth=16,
        io_setup_events=32,
        threads_per_disk=1,
    )
    with patch("vllm_ascend.model_loader.engram_ssd_budget._host_geometry", return_value=(page, 128)):
        layout = shared_cache_layout(cfg, 288, participants=8, rank_query_rows=576, prefetch_query_rows=0)

    # Each base page has an eight-byte descriptor. In a shared file mapping only
    # the backing is common; all participating processes still need page tables.
    bytes_per_leaf_table = (page // 8) * page
    min_leaf_tables = (layout.directory_bytes + bytes_per_leaf_table - 1) // bytes_per_leaf_table
    one_rank = layout.directory_page_table_bytes // layout.participants
    assert layout.directory_page_table_bytes == layout.participants * one_rank
    assert one_rank % page == 0
    assert min_leaf_tables * page <= one_rank <= (2 * min_leaf_tables + 9) * page
    assert layout.peak_bytes == sum(
        (
            layout.resident_bytes,
            layout.scratch_bytes,
            layout.plane_padding_bytes,
            layout.directory_bytes,
            layout.directory_page_table_bytes,
            layout.pinned_bytes,
            layout.planner_bytes,
            layout.merged_bytes,
            layout.io_bytes,
        )
    )
