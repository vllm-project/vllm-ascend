# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch

from tests.ut.worker.mxfp_utils import make_mxfp_layer
from vllm_ascend.attention.attention_c8_mxfp import mxfp_paged_cache_views
from vllm_ascend.attention.mxfp_v_scale import fill_mxfp_v_scale_cache
from vllm_ascend.patch.worker.patch_bind_kv_cache import bind_kv_cache_to_layers
from vllm_ascend.worker.v2.kv_connector import C8VScaleKVConnector
from vllm_ascend.worker.v2.model_runner import NPUModelRunner


def _packet(ratio: int = 3):
    """Use a padded, offset C8 packet to exercise the real V-scale layout."""
    heads, dim, block, num_blocks = 2, 64, 512, 2
    pitch = heads * block * (2 * dim + 2 * dim // 32) + 256
    raw = torch.full((128 + num_blocks * ratio * pitch + 128,), 37, dtype=torch.int8)
    views = mxfp_paged_cache_views(raw[128:-128], num_blocks * ratio, heads, dim, dim, block, page_stride_bytes=pitch)
    layer = make_mxfp_layer(heads, dim)
    scale = layer.v_cache_scale
    runner = NPUModelRunner.__new__(NPUModelRunner)
    group = SimpleNamespace(layer_names=["attn"])
    runner.kv_cache_config = SimpleNamespace(num_blocks=num_blocks, kv_cache_groups=[group])
    runner.compilation_config = SimpleNamespace(static_forward_context={"attn": layer})
    runner.vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(cache_dtype="mxfp8"), compilation_config=runner.compilation_config
    )
    bind_kv_cache_to_layers({"attn": views}, runner.compilation_config.static_forward_context)
    runner.kv_connector = C8VScaleKVConnector(
        MagicMock(), runner.kv_cache_config, runner.compilation_config.static_forward_context
    )
    return raw, views, scale, runner, pitch


def _output(*block_ids, zeroed=(), sync=False):
    return SimpleNamespace(
        has_sync_kv_loads=sync,
        scheduled_new_reqs=[SimpleNamespace(block_ids=blocks) for blocks in block_ids],
        new_block_ids_to_zero=list(zeroed),
    )


@pytest.mark.parametrize("is_consumer", [False, True])
def test_worker_wraps_nested_pull_consumer_after_cache_initialization(is_consumer):
    from vllm_ascend.worker.worker import NPUWorker

    _, _, _, runner, _ = _packet()
    delegate = MagicMock()
    runner.kv_connector = delegate

    def initialize(*_args, **_kwargs):
        assert runner.kv_connector is delegate

    runner.initialize_kv_cache = Mock(side_effect=initialize)
    runner.kv_cache_config.needs_kv_cache_zeroing = False
    runner.kv_cache_config.hash_block_size = 128
    runner.kv_cache_config.cache_hit_alignment_tokens = 128
    runner.kv_cache_config.kv_cache_layout = None
    worker = NPUWorker.__new__(NPUWorker)
    worker._kvpp_cache_allocation_plan = None
    worker.model_runner = runner
    worker.cache_config = SimpleNamespace(enable_extensible_kv_cache=False)
    worker.vllm_config = SimpleNamespace(
        speculative_config=None, kv_transfer_config=SimpleNamespace(is_kv_consumer=is_consumer)
    )
    worker._maybe_get_memory_pool_context = lambda tag: nullcontext()

    class Pull:
        pass

    group = SimpleNamespace(sub_connectors=[Pull()], get_mem_pool_context=lambda: None)
    with (
        patch("vllm_ascend.worker.worker.plan_layerwise_cache_reuse", return_value=None),
        patch("vllm.v1.worker.gpu_worker.ensure_kv_transfer_initialized"),
        patch("vllm.v1.worker.gpu_worker.has_kv_transfer_group", return_value=True),
        patch("vllm.v1.worker.gpu_worker.get_kv_transfer_group", return_value=group),
        patch("vllm.distributed.kv_transfer.has_kv_transfer_group", return_value=True),
        patch("vllm.distributed.kv_transfer.get_kv_transfer_group", return_value=group),
        patch("vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.connector.MooncakePullConnector", Pull),
    ):
        worker.initialize_from_config(runner.kv_cache_config)

    runner.initialize_kv_cache.assert_called_once()
    assert runner.initialize_kv_cache.call_args.args == (runner.kv_cache_config,)
    assert isinstance(runner.kv_connector, C8VScaleKVConnector) is is_consumer
    if is_consumer:
        assert runner.kv_connector._connector is delegate


@pytest.mark.parametrize("ratio", [3, 5])
@pytest.mark.parametrize("sync", [False, True])
def test_pull_restores_only_admitted_nonzeroed_group_page(ratio, sync):
    raw, _, scale, runner, pitch = _packet(ratio)
    raw[128 + ratio * pitch : 128 + 2 * ratio * pitch].fill_(73)
    poisoned = raw.clone()
    expected = raw.clone()
    expected_views = mxfp_paged_cache_views(expected[128:-128], 2 * ratio, 2, 64, 64, 512, page_stride_bytes=pitch)
    fill_mxfp_v_scale_cache(scale, expected_views[3][ratio : 2 * ratio])

    connector = runner.kv_connector
    connector._restore(_output(([], [1])))
    connector._restore(_output(([1],), zeroed=[1]))
    assert torch.equal(raw, poisoned)

    connector._restore(_output(([1],), ([0],), zeroed=[0], sync=sync))
    assert torch.equal(raw, expected)


def test_pull_refills_shared_pages_with_owner_calibration():
    _, views, _, runner, _ = _packet(ratio=1)
    expected = views[3][1].clone()
    layers = runner.compilation_config.static_forward_context
    alias = make_mxfp_layer()
    alias.v_cache_scale.fill_(42)
    alias.kv_sharing_target_layer_name = "attn"
    layers["alias"] = alias
    bind_kv_cache_to_layers({"alias": views}, layers)
    runner.kv_cache_config.kv_cache_groups[0].layer_names.append("alias")

    delegate = MagicMock()
    delegate.pre_forward.side_effect = lambda output: views[3][1].zero_()
    connector = C8VScaleKVConnector(delegate, runner.kv_cache_config, layers)
    output = _output(([1],))
    connector.pre_forward(output)

    delegate.pre_forward.assert_called_once_with(output)
    assert torch.equal(views[3][1], expected)
