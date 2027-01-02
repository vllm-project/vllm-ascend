# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Regression coverage for MRV2 cache component filtering."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from tests.ut.worker.mxfp_utils import make_mxfp_layer
from vllm_ascend.attention.mxfp_v_scale import MXFPVScale
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers
from vllm_ascend.worker.v2 import utils as v2_utils
from vllm_ascend.worker.v2.attn_utils import _reshape_combined_mla_kv_cache


@pytest.mark.parametrize("capacity", [4, 6])
def test_dspark_zeroing_routes_overlapping_ids_to_their_pool(capacity, monkeypatch):
    from vllm_ascend.core.dspark_block_pool import DSparkWindowManager
    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    runner = NPUModelRunner.__new__(NPUModelRunner)
    runner.device = torch.device("cpu")
    # Two physical scale pages per target block. Keep the real refiller
    # and replace only the device upload and the clear kernel.
    monkeypatch.setattr("vllm_ascend.attention.mxfp_v_scale.async_tensor_h2d", torch.tensor)
    scales = torch.arange(8, dtype=torch.uint8) + 10
    layer = torch.nn.Module()
    layer.v_cache_scale = torch.tensor([42], dtype=torch.uint8)
    layer.kv_cache = (None, None, None, scales.view(8, 1, 1, 1, 1, 1))
    layer.mxfp_v_scale = MXFPVScale(layer)
    runner.compilation_config = SimpleNamespace(static_forward_context={"attn": layer})
    runner.kernel_block_sizes = [128, 128]
    runner.kv_cache_config = SimpleNamespace(
        num_blocks=4,
        num_blocks_per_group=lambda n: (n, capacity),
        kv_cache_groups=[SimpleNamespace(manager_cls=object), SimpleNamespace(manager_cls=DSparkWindowManager)],
    )
    target = SimpleNamespace(kv_cache_group_id=0)
    draft = SimpleNamespace(kv_cache_group_id=1)
    runner.attn_groups = [[target]]
    runner.speculator = SimpleNamespace(attn_groups=[[draft]])
    data = {0: torch.ones(4), 1: torch.ones(capacity)}

    def make_zeroer(device, *, attn_groups_iter, **kwargs):
        (group,) = attn_groups_iter
        tensor = data[group.kv_cache_group_id]
        assert kwargs["num_blocks"] == len(tensor)

        def clear(ids):
            tensor.index_fill_(0, torch.tensor(ids), 0)
            if group is target:
                scales.view(4, 2).index_fill_(0, torch.tensor(ids), 0)

        return SimpleNamespace(zero_block_ids=clear)

    with patch("vllm_ascend.worker.v2.model_runner.AscendV2KVBlockZeroer", side_effect=make_zeroer):
        runner._init_kv_zero_meta()
    base = runner.kv_cache_config.num_blocks
    runner.kv_block_zeroer.zero_block_ids([1, base + 2])
    assert scales.tolist() == [10, 11, 42, 42, 14, 15, 16, 17]
    assert data[0].tolist() == [1, 0, 1, 1]
    assert data[1][:4].tolist() == [1, 1, 0, 1]
    runner.kv_block_zeroer.zero_block_ids([0, 3, base + 3])
    assert data[0].tolist() == [0, 0, 1, 0]
    assert data[1][:4].tolist() == [0, 1, 0, 0]
    runner.kv_block_zeroer.zero_block_ids([base + capacity - 1])
    assert scales.tolist() == [42, 42, 42, 42, 14, 15, 42, 42]
    assert data[1][-1] == 0
    assert data[0].tolist() == [0, 0, 1, 0]
    for invalid in (-1, base, base + capacity):
        with pytest.raises(IndexError):
            runner.kv_block_zeroer.zero_block_ids([2, invalid])
        assert data[0][2] == 1


@pytest.fixture
def zeroer_factory():
    with patch.object(
        v2_utils, "KVBlockZeroer", side_effect=lambda *args, **kwargs: MagicMock(init_kwargs=kwargs)
    ) as parent:
        yield v2_utils.AscendV2KVBlockZeroer, parent


@pytest.mark.parametrize("container", [tuple, list])
@pytest.mark.parametrize("empty_position", [0, 1])
def test_empty_rope_component_does_not_create_zeroer(zeroer_factory, container, empty_position):
    cls, parent = zeroer_factory
    num_blocks, latent_width = 4, 8
    dtype = torch.float32
    page_bytes = latent_width * torch.empty((), dtype=dtype).element_size()
    full, empty = _reshape_combined_mla_kv_cache(
        torch.zeros(num_blocks * page_bytes, dtype=torch.uint8),
        (num_blocks, 1, 1, latent_width),
        (num_blocks, 1, 1, 0),
        dtype,
        page_bytes,
    )
    assert empty.numel() == 0
    assert empty.untyped_storage().data_ptr() == full.untyped_storage().data_ptr()
    parts = [full]
    parts.insert(empty_position, empty)
    group = _group(["layer"])
    zeroer = cls(torch.device("cpu"), [group], [1], {"layer": SimpleNamespace(kv_cache=container(parts))}, 4)
    parent.assert_called_once()
    assert parent.call_args.kwargs["static_forward_context"]["layer"].kv_cache is full
    assert group.layer_names == ["layer"]
    zeroer.zero_block_ids([0, 2])
    zeroer._zeroers[0].zero_block_ids.assert_called_once_with([0, 2])
    zeroer.warmup(4)
    zeroer._zeroers[0].warmup.assert_called_once_with(4)


@pytest.mark.parametrize("container", [lambda tensor: tensor, lambda tensor: (tensor,), lambda tensor: [tensor]])
def test_all_empty_components_are_noop(zeroer_factory, container):
    cls, parent = zeroer_factory
    binding = container(torch.empty(4, 1, 1, 0))
    zeroer = cls(torch.device("cpu"), [_group(["empty"])], [1], {"empty": SimpleNamespace(kv_cache=binding)}, 4)
    parent.assert_not_called()
    zeroer.zero_block_ids([0])
    zeroer.warmup(4)


def test_mixed_cache_zeroing_skips_only_static_v_scales(zeroer_factory):
    cls, parent = zeroer_factory
    target, alias = make_mxfp_layer(), make_mxfp_layer()
    alias.kv_sharing_target_layer_name = "target"
    caches = (torch.ones(4), torch.ones(4), torch.ones(4), torch.empty(4, 2, 4, 1, 16, 2, dtype=torch.uint8))
    other = SimpleNamespace(kv_cache=tuple(torch.ones(4) for _ in range(4)))
    context = {"target": target, "alias": alias, "other": other}
    bind_kv_cache_to_layers({"target": caches, "alias": caches}, context)
    excluded = {("other", 1)}
    cls(torch.device("cpu"), [_group(list(context))], [1], context, 4, excluded_cache_components=excluded)
    assert excluded == {("other", 1)}
    components = [call.kwargs["static_forward_context"] for call in parent.call_args_list]
    assert [set(component) for component in components] == [set(context), {"target", "alias"}, set(context), {"other"}]
    assert components[3]["other"].kv_cache is context["other"].kv_cache[3]


def test_static_components_keep_original_indices_alongside_offload_exclusions(zeroer_factory):
    cls, parent = zeroer_factory
    caches = tuple(torch.ones(4) for _ in range(4))
    layer = SimpleNamespace(kv_cache=caches, static_kv_cache_components=(1,))
    excluded = {("layer", 2)}
    cls(torch.device("cpu"), [_group(["layer"])], [1], {"layer": layer}, 4, excluded_cache_components=excluded)
    kept = [call.kwargs["static_forward_context"]["layer"].kv_cache for call in parent.call_args_list]
    assert len(kept) == 2 and kept[0] is caches[0] and kept[1] is caches[3]
    assert excluded == {("layer", 2)}


def test_nonempty_components_and_exclusions_are_preserved(zeroer_factory):
    cls, parent = zeroer_factory
    key, value = torch.ones(4, 1, 1, 8), torch.ones(4, 1, 1, 4)
    context = {"live": SimpleNamespace(kv_cache=(key, value)), "excluded": SimpleNamespace(kv_cache=key)}
    zeroer = cls(torch.device("cpu"), [_group(["live", "excluded"])], [1], context, 4, {"excluded"})
    assert len(zeroer._zeroers) == parent.call_count == 2
    for call, tensor in zip(parent.call_args_list, [key, value]):
        groups = call.kwargs["attn_groups_iter"]
        assert groups[0].layer_names == ["live"]
        assert call.kwargs["static_forward_context"]["live"].kv_cache is tensor


@pytest.mark.parametrize("container", [tuple, list])
@pytest.mark.parametrize("keep_device_kv", [False, True])
def test_topk_exclusion_preserves_paged_components(monkeypatch, container, keep_device_kv):
    class PagedZeroer:
        def __init__(self, device, *, static_forward_context, num_blocks, **kwargs):
            self.caches = [binding.kv_cache for binding in static_forward_context.values()]
            assert all(cache.shape[0] % num_blocks == 0 for cache in self.caches)

        def zero_block_ids(self, block_ids):
            for cache in self.caches:
                cache[block_ids] = 0

        def warmup(self, num_kv_blocks):
            pass

    monkeypatch.setattr(v2_utils, "KVBlockZeroer", PagedZeroer)
    num_blocks = 5856
    key, value = (torch.ones(num_blocks, 1, 1, 2) for _ in range(2))
    topk_key, topk_value = (torch.full((32, 4, 1, 2), 7.0) for _ in range(2))
    indexer = torch.ones(num_blocks, 1, 1, 2, dtype=torch.int8)
    # Empty host/device views do not need a zeroer. TopK components do not use
    # logical block IDs, even when device-resident paged K/V are also present.
    binding = container(
        (key if keep_device_kv else None, value if keep_device_kv else None, None, None, topk_key, topk_value)
    )
    context = {"main": SimpleNamespace(kv_cache=binding), "indexer": SimpleNamespace(kv_cache=(indexer,))}
    zeroer = v2_utils.AscendV2KVBlockZeroer(
        torch.device("cpu"),
        [_group(["main", "indexer"])],
        [1],
        context,
        num_blocks,
        excluded_cache_components={("main", 4), ("main", 5)},
    )
    zeroer.warmup(num_blocks)
    zeroer.zero_block_ids([0, num_blocks - 1])

    assert torch.all(indexer[[0, -1]] == 0)
    assert torch.all(indexer[1:-1] == 1)
    for cache in (key, value):
        assert torch.all(cache[[0, -1]] == (0 if keep_device_kv else 1))
        assert torch.all(cache[1:-1] == 1)
    assert torch.all(topk_key == 7)
    assert torch.all(topk_value == 7)
    assert len(zeroer._zeroers) == (2 if keep_device_kv else 1)


def _group(names):
    @dataclass
    class Group:
        kv_cache_spec: object
        layer_names: list[str]
        kv_cache_group_id: int

    return Group(object(), names, 0)
