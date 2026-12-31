# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the pull worker's heterogeneous layer routing."""

from types import SimpleNamespace

import pytest
import torch

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake import pull_worker


class _FakeConverter:
    key = "bf16_fp8"
    row_bytes = 1024

    def __init__(self) -> None:
        self.bound = None

    def staging_components(self) -> tuple[tuple[int, int], ...]:
        return ((0, 1024),)

    def bind(self, target_cache) -> None:
        self.bound = target_cache

    def convert(self, staging, rows, slots) -> None:  # pragma: no cover - not exercised here
        raise AssertionError("convert must not run while routing layers")


def make_thread(local_dtype=torch.bfloat16, local_rows: int = 4, staging: bool = True):
    thread = object.__new__(pull_worker.MooncakePullRecvingThread)
    thread.pd_he_staging = SimpleNamespace(max_rows=8) if staging else None
    thread.layer_names = ["layer.0"]
    thread.kv_caches = {"layer.0": torch.zeros(8, local_rows, 512, dtype=local_dtype)}
    thread.layer_block_sizes = [local_rows]
    thread.block_size_scales = [[1]]
    thread.block_lens = [[local_rows * 1024]]
    thread.block_strides = [[local_rows * 1024]]
    thread.block_shapes = [[(local_rows, 512)]]
    thread.group_indices = [0]
    thread.local_metadata = SimpleNamespace(layer_dcp_sizes=[1], num_blocks=8)
    thread.kv_cache_specs = [SimpleNamespace(tokens_per_state=2)]
    thread.spec_indices = [0]
    return thread


def make_remote(convert_key: str, rows: int = 4, dcp_size: int = 1, scale: int = 1):
    return SimpleNamespace(
        pd_he_convertKey=convert_key,
        layer_dcp_sizes=[dcp_size],
        block_size_scales=[[scale]],
        block_lens=[[rows * 1024]],
        block_strides=[[rows * 1024]],
        block_shapes=[[(rows, 512)]],
        layer_block_sizes=[rows],
        group_indices=[0],
        num_blocks=8,
    )


def build(thread, remote, tp_groups=None):
    return thread._build_heterogeneous_layers(
        SimpleNamespace(metadata_by_pp_rank={0: remote}),
        {0: [(0, 0)]},
        {0: {(0, 0): tp_groups or [[0]]}},
    )


def test_routing_is_disabled_without_a_staging_pool():
    thread = make_thread(staging=False)
    assert build(thread, make_remote("")) == {}


def test_routing_fails_fast_when_the_producer_publishes_no_convert_key():
    thread = make_thread()
    with pytest.raises(RuntimeError, match="pd_he_convertKey"):
        build(thread, make_remote(""))


def test_routing_fails_fast_when_a_layer_has_no_convert_key():
    thread = make_thread()
    with pytest.raises(RuntimeError, match="no convert key"):
        build(thread, make_remote("layer.1=bf16"))


def test_routing_fails_fast_when_no_converter_matches_the_row_formats():
    thread = make_thread()
    with pytest.raises(RuntimeError, match="No heterogeneous converter"):
        build(thread, make_remote("layer.0=fp32"))


def test_matching_format_and_geometry_keeps_the_homogeneous_path():
    thread = make_thread()
    assert build(thread, make_remote("layer.0=bf16")) == {0: {}}


def test_matching_format_with_another_page_geometry_uses_direct_spans():
    thread = make_thread()
    layers = build(thread, make_remote("layer.0=bf16", rows=8))
    layer = layers[0][(0, 0)]
    assert layer.converter is None
    assert layer.local_rows == 4
    assert layer.remote_rows == 8
    assert layer.ratio == 2


def test_differing_format_binds_a_converter_to_the_local_cache(monkeypatch):
    thread = make_thread(local_dtype=torch.float8_e4m3fn)
    converter = _FakeConverter()
    monkeypatch.setattr(pull_worker, "get_converter", lambda key, max_rows: converter)
    layers = build(thread, make_remote("layer.0=bf16"))
    assert layers[0][(0, 0)].converter is converter
    assert converter.bound is thread.kv_caches["layer.0"]


def test_routing_rejects_sharded_pages_and_multiple_candidate_groups():
    thread = make_thread()
    with pytest.raises(ValueError, match="candidate group"):
        build(thread, make_remote("layer.0=bf16", rows=8), tp_groups=[[0], [1]])
    with pytest.raises(ValueError, match="unsharded pages"):
        build(thread, make_remote("layer.0=bf16", rows=8, dcp_size=2))
    with pytest.raises(ValueError, match="unsharded pages"):
        build(thread, make_remote("layer.0=bf16", rows=8, scale=2))


def test_map_heterogeneous_pages_trims_to_the_shared_prefix():
    thread = make_thread()
    layer = pull_worker._HeterogeneousLayer(
        converter=None,
        local_components=((4, 1024, 4096),),
        remote_components=((4, 1024, 4096),),
        local_rows=4,
        remote_rows=4,
        ratio=2,
    )
    request = SimpleNamespace(
        local_block_ids=([5, 6],),
        remote_block_ids=([1, 2],),
        local_full_block_ids=([5, 6],),
        remote_num_prompt_tokens=8,
    )
    assert thread._map_heterogeneous_pages(request, (0, 0), make_remote("layer.0=bf16"), layer) == ([5, 6], [1, 2])


def test_map_heterogeneous_pages_skips_requests_without_local_pages():
    thread = make_thread()
    layer = pull_worker._HeterogeneousLayer(
        converter=None,
        local_components=((4, 1024, 4096),),
        remote_components=((4, 1024, 4096),),
        local_rows=4,
        remote_rows=4,
        ratio=2,
    )
    request = SimpleNamespace(
        local_block_ids=([],),
        remote_block_ids=([1],),
        local_full_block_ids=([],),
        remote_num_prompt_tokens=8,
    )
    assert thread._map_heterogeneous_pages(request, (0, 0), make_remote("layer.0=bf16"), layer) is None
