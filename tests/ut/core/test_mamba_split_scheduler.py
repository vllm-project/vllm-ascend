# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
from vllm.config import KVTransferConfig, VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1
from vllm.v1.core.sched import scheduler as scheduler_module
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import KVCacheConfig
from vllm.v1.structured_output import StructuredOutputManager

from tests.ut.distributed.kv_transfer.kv_connector_utils import (
    create_model_runner_output,
    create_request,
    create_vllm_config,
)
from vllm_ascend.core.kv_cache_compat import (
    FullAttentionSpec,
    KVCacheGroupSpec,
    LegacyMambaSpec,
    register_all_kvcache_specs,
)
from vllm_ascend.core.kv_cache_interface import register_ascend_kv_cache_specs
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.layerwise.layerwise_cache_layout import (
    LAYERWISE_REUSE_BACKING_BYTES,
)


def _make_scheduler(
    monkeypatch,
    tmp_path,
    scheduler_cls,
    *,
    has_mamba,
    cache_mode,
    budget,
    role="kv_both",
    speculative_method=None,
    num_speculative_tokens=2,
    eagle_block_drop=True,
    checkpoint_alignment=None,
):
    def finalize_config(**kwargs):
        # Set fixture inputs before VllmConfig resolves connector capabilities
        # and speculative lookahead. Avoid mutating derived config afterwards.
        spec = kwargs["speculative_config"]
        if spec is not None:
            spec.draft_model_config.hf_config.num_nextn_predict_layers = 1
            spec.disable_eagle_block_drop = not eagle_block_drop
        kwargs["model_config"].max_model_len = 128
        scheduler_config = kwargs["scheduler_config"]
        scheduler_config.max_model_len = 128
        scheduler_config.max_num_batched_tokens = budget
        scheduler_config.async_scheduling = scheduler_cls is AsyncScheduler
        cache_config = kwargs["cache_config"]
        cache_config.enable_prefix_caching = not has_mamba or cache_mode == "align"
        cache_config.num_gpu_blocks = 128
        kwargs["kv_transfer_config"] = (
            None if role is None else KVTransferConfig(kv_connector="MooncakeConnector", kv_role=role)
        )
        # Keep BalanceScheduler runtime reporting off the read-only source.
        kwargs["additional_config"] = {
            "runtime_config_path": str(tmp_path / "runtime_config.json"),
            "runtime_report_dir": str(tmp_path / "report"),
            "runtime_config_hot_reload": False,
        }
        return VllmConfig(**kwargs)

    with patch("tests.ut.distributed.kv_transfer.kv_connector_utils.VllmConfig", new=finalize_config):
        config = create_vllm_config(
            max_num_batched_tokens=128,
            block_size=16,
            speculative_method=speculative_method,
            num_speculative_tokens=num_speculative_tokens,
        )
    connector = MagicMock(spec=KVConnectorBase_V1)
    connector.requires_kv_delivery = False
    connector.supports_divergent_local_hybrid_hits = False
    connector.get_num_new_matched_tokens.return_value = (0, False)
    connector.build_connector_meta.return_value = None
    connector.take_events.return_value = ()
    monkeypatch.setattr(scheduler_module.KVConnectorFactory, "create_connector", lambda **kwargs: connector)

    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    groups = [
        KVCacheGroupSpec(
            ["attention"], FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32)
        )
    ]
    if has_mamba:
        groups.append(
            KVCacheGroupSpec(
                ["state"],
                LegacyMambaSpec(
                    block_size=16,
                    shapes=((1,),),
                    dtypes=(torch.float32,),
                    mamba_cache_mode=cache_mode,
                    num_prefill_checkpoint_blocks=int(checkpoint_alignment is not None),
                    prefill_checkpoint_alignment=checkpoint_alignment,
                ),
            )
        )
    kv_cache_config = KVCacheConfig(num_blocks=128, kv_cache_tensors=[], kv_cache_groups=groups)
    return scheduler_cls(
        vllm_config=config,
        kv_cache_config=kv_cache_config,
        block_size=16,
        structured_output_manager=StructuredOutputManager(config),
    )


def _kpool_scheduler(
    monkeypatch, *, scheduler_cls=Scheduler, dcp=8, backend="memcache", reuse=True, kpool=True, apc=True
):
    register_all_kvcache_specs(None)
    register_ascend_kv_cache_specs()
    config = create_vllm_config(max_num_batched_tokens=34816, block_size=1152)
    config.parallel_config.decode_context_parallel_size = dcp
    config.cache_config.num_gpu_blocks = 128
    config.cache_config.enable_prefix_caching = apc
    store = {"backend": backend, "use_layerwise": True, "layerwise_num_shared_buffers": 3}
    extra = {"connectors": [{"kv_connector": "AscendStoreConnector", "kv_connector_extra_config": store}]}
    if reuse:
        extra[LAYERWISE_REUSE_BACKING_BYTES] = 4096
    config.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector", kv_role="kv_producer", kv_connector_extra_config=extra
    )
    monkeypatch.setattr(scheduler_module.KVConnectorFactory, "create_connector", lambda **kwargs: MagicMock())
    cache = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["attention"], FullAttentionSpec(block_size=1152, num_kv_heads=1, head_size=8, dtype=torch.bfloat16)
            ),
            KVCacheGroupSpec(
                ["state"],
                LegacyMambaSpec(block_size=1152, shapes=((1,),), dtypes=(torch.float32,), mamba_cache_mode="align"),
            ),
        ],
    )
    cache.kv_transfer_config = config.kv_transfer_config
    cache.dcp_pool_storage_formats = ("glm-kpool-dcp-sharded",) if kpool else ()
    return scheduler_cls(
        vllm_config=config,
        kv_cache_config=cache,
        block_size=1152 * dcp,
        hash_block_size=1152,
        structured_output_manager=StructuredOutputManager(config),
    )


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
@pytest.mark.parametrize("local, external", [(9216, 0), (0, 9216)])
def test_kpool_memcache_finishes_after_full_dcp_page(monkeypatch, scheduler_cls, local, external):
    scheduler = _kpool_scheduler(monkeypatch, scheduler_cls=scheduler_cls)
    request = SimpleNamespace(
        num_tokens=16395, num_prompt_tokens=16395, num_computed_tokens=0, shared_prefix_boundary=0
    )
    assert scheduler._mamba_block_aligned_split(request, 7179, local, external) == 7179
    assert scheduler.vllm_config.cache_config.block_size == scheduler.hash_block_size == 1152


@pytest.mark.parametrize(
    "length,budget,expected",
    [
        (29502, 34816, [27648, 29502]),
        (27648, 34816, [18432, 27648]),
        (8000, 34816, [8000]),
        (16395, 4096, [4096, 8192, 9216, 13312, 16395]),
        (65536, 34816, [27648, 55296, 64512, 65536]),
    ],
)
def test_kpool_memcache_keeps_last_reusable_dcp_page(monkeypatch, length, budget, expected):
    scheduler = _kpool_scheduler(monkeypatch)
    scheduler.max_num_scheduled_tokens = budget
    request = SimpleNamespace(
        num_tokens=length, num_prompt_tokens=length, num_computed_tokens=0, shared_prefix_boundary=0
    )
    for end in expected:
        request.num_computed_tokens += scheduler._mamba_block_aligned_split(
            request, min(budget, length - request.num_computed_tokens)
        )
        assert request.num_computed_tokens == end


@pytest.mark.parametrize(
    "opts", [{"dcp": 1}, {"reuse": False}, {"backend": "mooncake"}, {"kpool": False}, {"apc": False}]
)
def test_kpool_memcache_split_scope(monkeypatch, opts):
    scheduler = _kpool_scheduler(monkeypatch, **opts)
    assert scheduler.cache_config is scheduler.vllm_config.cache_config
    assert scheduler.cache_config.block_size == 1152


def _prefill_intervals(scheduler, request):
    scheduler.add_request(request)
    intervals: list[tuple[int, int]] = []
    while request.num_computed_tokens < request.num_prompt_tokens:
        start = request.num_computed_tokens
        output = scheduler.schedule()
        count = output.num_scheduled_tokens[request.request_id]
        end = request.num_computed_tokens
        assert 0 < count <= scheduler.max_num_scheduled_tokens
        assert end == start + count <= request.num_prompt_tokens
        assert not intervals or intervals[-1][1] == start
        intervals.append((start, end))
        if end < request.num_prompt_tokens:
            # Non-final prefills sample no token. Retire this CPU-simulated
            # forward before entering the real scheduler's running loop.
            feedback = create_model_runner_output([request])
            feedback.sampled_token_ids = [[]]
            scheduler.update_from_output(output, feedback)
    return intervals


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
@pytest.mark.parametrize("role", [None, "kv_producer", "kv_consumer", "kv_both"])
def test_generic_hybrid_scheduler_keeps_reusable_prefill_boundary(monkeypatch, tmp_path, scheduler_cls, role):
    scheduler = _make_scheduler(
        monkeypatch, tmp_path, scheduler_cls, has_mamba=True, cache_mode="align", budget=32, role=role
    )
    split = Mock(wraps=scheduler._mamba_block_aligned_split)
    monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", split)
    request = create_request(2, num_tokens=49, block_size=16)

    assert _prefill_intervals(scheduler, request) == [(0, 32), (32, 48), (48, 49)]
    assert split.call_count == 3


@pytest.mark.parametrize("checkpoint_alignment, expected", [(None, 32), (1, 33), (64, 32)])
def test_consumer_exports_only_aligned_internal_checkpoints(monkeypatch, tmp_path, checkpoint_alignment, expected):
    scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        Scheduler,
        has_mamba=True,
        cache_mode="align",
        budget=64,
        role="kv_consumer",
        checkpoint_alignment=checkpoint_alignment,
    )
    request = create_request(4, num_tokens=49, block_size=16)
    # After a 16-token hit the final query can include token 49 only if
    # the backend can export the checkpoint at token 48 inside that query.
    assert scheduler._mamba_block_aligned_split(request, 33, num_external_computed_tokens=16) == expected


@pytest.mark.parametrize("external_tokens, expected_width", [(30, 1), (32, 3)])
def test_mtp_consumer_never_advertises_a_clipped_window(monkeypatch, tmp_path, external_tokens, expected_width):
    scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        Scheduler,
        has_mamba=True,
        cache_mode="align",
        budget=32,
        role="kv_consumer",
        speculative_method="mtp",
        num_speculative_tokens=2,
    )
    scheduler.connector.get_num_new_matched_tokens.return_value = (external_tokens, False)
    request = create_request(5, num_tokens=external_tokens + 1, block_size=16)
    scheduler.add_request(request)

    output = scheduler.schedule()

    # A three-row verifier starting at 30 crosses the boundary at 32.
    # Drop its padding altogether, retaining both draft rows on an aligned hit.
    assert output.num_scheduled_tokens[request.request_id] == expected_width
    assert len(output.scheduled_spec_decode_tokens.get(request.request_id, [])) == expected_width - 1


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
def test_generic_hybrid_scheduler_keeps_chunks_without_an_alignment_stop(monkeypatch, tmp_path, scheduler_cls):
    scheduler = _make_scheduler(monkeypatch, tmp_path, scheduler_cls, has_mamba=True, cache_mode="align", budget=4)
    split = Mock(wraps=scheduler._mamba_block_aligned_split)
    monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", split)
    request = create_request(3, num_tokens=49, block_size=16)

    intervals = _prefill_intervals(scheduler, request)

    assert [end - start for start, end in intervals] == [4] * 12 + [1]
    assert intervals[1] == (4, 8)
    assert split.call_count == len(intervals)


@pytest.mark.parametrize("scheduler_cls", [Scheduler, AsyncScheduler])
@pytest.mark.parametrize("role", ["kv_consumer", "kv_both"])
@pytest.mark.parametrize("num_speculative_tokens", [1, 2, 4])
@pytest.mark.parametrize("eagle_block_drop", [False, True])
@pytest.mark.parametrize("budget", [16, 32])
def test_single_module_mtp_consumer_prefill_keeps_checkpoints_and_progress(
    monkeypatch, tmp_path, scheduler_cls, role, num_speculative_tokens, eagle_block_drop, budget
):
    scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        scheduler_cls,
        has_mamba=True,
        cache_mode="align",
        budget=budget,
        role=role,
        speculative_method="mtp",
        num_speculative_tokens=num_speculative_tokens,
        eagle_block_drop=eagle_block_drop,
    )
    assert scheduler.num_prefill_lookahead == 1
    split = Mock(wraps=scheduler._mamba_block_aligned_split)
    monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", split)
    request = create_request(401, num_tokens=49, block_size=16)

    intervals = _prefill_intervals(scheduler, request)

    assert intervals[-1][1] == 49
    assert split.call_count == len(intervals)
    assert all(end % 16 == 0 for _, end in intervals[:-1])
    # Without block drop, the final full checkpoint must be materialized.
    if not eagle_block_drop:
        assert intervals[-2][1] == 48
    assert all(49 - end >= 1 for _, end in intervals[:-1])


@pytest.mark.parametrize(
    "drafts, threshold, prompt_len, has_mamba, cache_mode, shared, boundary, expected",
    [
        (k, limit, length, True, "align", False, 0, 1 if limit == k else k + 1)
        for k in (1, 2, 3, 4, 8)
        for limit in (0, k, k + 1)
        for length in (29, 30, 31, 32, 33, 36)
    ]
    + [
        pytest.param(3, 0, 32, False, "none", False, 0, 4, id="attention-only"),
        pytest.param(3, 0, 32, True, "none", False, 0, 4, id="prefix-cache-disabled"),
        pytest.param(3, 0, 32, True, "align", True, 32, 1, id="mandatory-prompt-checkpoint"),
        pytest.param(3, 0, 32, True, "align", True, 16, 4, id="earlier-checkpoint"),
        pytest.param(3, 0, 32, True, "align", False, 32, 4, id="checkpoint-disabled"),
    ],
)
def test_cached_final_token_preserves_full_draft_width(
    monkeypatch, tmp_path, drafts, threshold, prompt_len, has_mamba, cache_mode, shared, boundary, expected
):
    from vllm_ascend.core.recompute_scheduler import RecomputeScheduler

    scheduler = _make_scheduler(
        monkeypatch,
        tmp_path,
        RecomputeScheduler,
        has_mamba=has_mamba,
        cache_mode=cache_mode,
        budget=32,
        role="kv_consumer",
        speculative_method="mtp",
        num_speculative_tokens=drafts,
    )
    if boundary:
        local_hit = scheduler._get_local_prefix_cache_hit

        def lookup(request, max_cache_hit_length):
            blocks, count, _, diverged = local_hit(request, max_cache_hit_length)
            return blocks, count, boundary, diverged

        monkeypatch.setattr(scheduler, "_get_local_prefix_cache_hit", lookup)
        monkeypatch.setattr(scheduler, "mamba_shared_prefix_checkpoint", shared)
    if not has_mamba or cache_mode != "align":
        monkeypatch.setattr(scheduler, "_mamba_block_aligned_split", Mock(side_effect=AssertionError))
    scheduler.scheduler_config.long_prefill_token_threshold = threshold
    # Use the generic fixture connector, without a Mooncake-specific type.
    scheduler.connector.get_num_new_matched_tokens.return_value = (prompt_len - 1, False)
    request = create_request(5, num_tokens=prompt_len, block_size=16)
    scheduler.add_request(request)
    output = scheduler.schedule()
    assert output.num_scheduled_tokens[request.request_id] == expected
    assert output.scheduled_spec_decode_tokens.get(request.request_id, []) == [-1] * (expected - 1)
