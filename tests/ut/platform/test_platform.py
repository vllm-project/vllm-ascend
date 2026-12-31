import argparse
import importlib
import logging
import os
from contextlib import nullcontext
from copy import deepcopy
from functools import cache, partial
from itertools import product
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
import torch
import vllm.envs as envs_vllm
from vllm.config import CacheConfig, CompilationConfig, KVTransferConfig, VllmConfig, set_current_vllm_config
from vllm.config.attention import AttentionConfig, HiSparseConfig
from vllm.config.compilation import CompilationMode, CUDAGraphMode
from vllm.platforms.interface import Platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import AttentionSelectorConfig  # type: ignore
from vllm.v1.core.kv_cache_planning import DefaultKVCacheConfigBuilder
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from tests.ut.base import TestBase
from tests.ut.graph_dispatch_fixture import CudagraphDispatcher
from vllm_ascend import platform
from vllm_ascend.ascend_config import EplbConfig, KVPPConfig
from vllm_ascend.ascend_forward_context import MoECommType, mrv2_draft_routing_context, override_mrv2_in_profile_run
from vllm_ascend.attention.context_parallel.generic_dcp import (
    _validate_initial_dcp_kv_interleave,
    adjust_dcp_kv_cache_interleave_size,
    validate_dcp_kv_interleave,
)
from vllm_ascend.core.kv_cache_config_builder import AscendKVCacheConfigBuilder
from vllm_ascend.core.kv_cache_dtype_handlers import INT8_SWA_BF16
from vllm_ascend.core.short_request_first_scheduler import ShortRequestFirstAsyncScheduler, ShortRequestFirstScheduler
from vllm_ascend.device.hardware_profile import get_hardware_profile
from vllm_ascend.feature_validation import (
    _validate_adaptive_verification_config,
    _validate_draft_decode_context_parallel_config,
    _validate_draft_early_exit_config,
    _validate_eplb_config,
    _validate_full_graph_ep_lora,
    _validate_kv_load_failure_policy,
    _validate_parallel_config,
    _validate_speculative_watermarking,
    _validate_target_dcp_config,
)
from vllm_ascend.models.config import (
    _normalize_mistral_large4_kv_cache_dtype,
    _validate_deepseek_v4_tp_config,
    _validate_indexer_pp_config,
    _validate_model_config,
    validate_model_config,
)
from vllm_ascend.patch.platform.patch_kimi_k31_config import KimiK31Config
from vllm_ascend.platform import (
    NPUPlatform,
    _fix_upstream_eplb_config,
    _force_fx_aot_cache,
    _install_device_id_narrowing,
    _narrow_visible_devices_to_device_ids,
    _normalize_sleep_backend,
    _setup_compile_backend,
)
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import (
    ASCEND_QUANTIZATION_METHOD,
    AscendDeviceType,
    dsv4_skips_indexer_topk,
    model_supports_dcp,
    vllm_version_is,
)


def test_int8_long_kv_accepts_pcp4_tp2_but_rejects_kv_transfer():
    config = TestNPUPlatform.mock_vllm_config()
    config.model_config.hf_config = SimpleNamespace(model_type="deepseek_v41")
    config.parallel_config.prefill_context_parallel_size = 4
    config.parallel_config.tensor_parallel_size = 2
    config.cache_config = CacheConfig(cache_dtype=INT8_SWA_BF16)
    with patch.object(platform, "get_ascend_device_type", return_value=AscendDeviceType.A3):
        platform._validate_int8_swa_bf16(config)
        config.kv_transfer_config = KVTransferConfig(kv_connector="ExampleConnector", kv_role="kv_both")
        with pytest.raises(ValueError, match="KV transfer"):
            platform._validate_int8_swa_bf16(config)


def test_int8_long_kv_rejects_unsupported_config():
    config = TestNPUPlatform.mock_vllm_config()
    config.model_config.hf_config = SimpleNamespace(model_type="deepseek_v4")
    config.cache_config = CacheConfig(cache_dtype=INT8_SWA_BF16)
    with pytest.raises(ValueError, match="requires a DeepSeek V4.1 model"):
        platform._validate_int8_swa_bf16(config)

    config.model_config.hf_config = SimpleNamespace(model_type="deepseek_v41")
    for device in (AscendDeviceType.A5, AscendDeviceType._310P):
        with (
            patch.object(platform, "get_ascend_device_type", return_value=device),
            pytest.raises(ValueError, match="requires an Ascend A2 or A3 device"),
        ):
            platform._validate_int8_swa_bf16(config)


def test_int8_long_kv_validates_effective_block_size():
    config = TestNPUPlatform.mock_vllm_config()
    config.model_config.hf_config = SimpleNamespace(model_type="deepseek_v41")
    ascend_config = TestNPUPlatform.mock_vllm_ascend_config()

    def resolve(block_size, *, prefix=False, chunked=False, cache_dtype=INT8_SWA_BF16):
        config.cache_config = CacheConfig(cache_dtype=cache_dtype, block_size=block_size, enable_prefix_caching=prefix)
        config.scheduler_config.enable_chunked_prefill = chunked
        platform._setup_worker_and_scheduler(config, ascend_config)
        return config.cache_config.block_size

    assert resolve(64, prefix=True) == 128
    assert resolve(16, chunked=True) == 128
    assert resolve(16, cache_dtype="auto") == 16
    for block_size in (32, 64, 96, 128):
        assert resolve(block_size) == block_size
    for block_size in (16, 48, 80, 112, 256):
        with pytest.raises(ValueError, match=rf"int8_swa_bf16 requires --block-size .*got {block_size}"):
            resolve(block_size)


def _dcp_kv_transfer_config(
    connector, *, block_size=None, interleave=None, legacy_interleave=1, dcp_size=8, role="kv_consumer"
):
    extra_config = {}
    if connector == "MultiConnector":
        extra_config["connectors"] = [
            {"kv_connector": "MooncakeConnectorV2", "kv_role": role},
            {"kv_connector": "AscendStoreConnector", "kv_role": role},
        ]
    return SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v3"), enable_sleep_mode=False, is_hybrid=False
        ),
        cache_config=CacheConfig(block_size=block_size),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=dcp_size,
            max_dcp_size=dcp_size,
            pipeline_parallel_size=1,
            cp_kv_cache_interleave_size=1 if interleave is None else interleave,
            dcp_kv_cache_interleave_size=legacy_interleave,
            _allow_auto_resolve_cp_interleave_size=interleave is None,
        ),
        kv_transfer_config=KVTransferConfig(
            kv_connector=connector, kv_role=role, kv_connector_extra_config=extra_config
        ),
    )


@pytest.mark.parametrize(
    "connector,draft_dcp_size",
    [
        ("AscendStoreConnector", 8),
        ("MooncakeConnectorV2", 8),
        ("MooncakeConnectorStoreV1", 1),
        ("MultiConnector", 1),
    ],
)
def test_dcp_kv_transfer_resolves_default_interleave_before_cache_initialization(connector, draft_dcp_size):
    from vllm_ascend.worker import worker as worker_module

    config = _dcp_kv_transfer_config(connector)
    _validate_initial_dcp_kv_interleave(config)
    assert config.cache_config.block_size == 64
    assert config.parallel_config.cp_kv_cache_interleave_size == 1

    worker = worker_module.NPUWorker.__new__(worker_module.NPUWorker)
    worker.vllm_config = deepcopy(config)
    worker.vllm_config.speculative_config = SimpleNamespace(method="mtp")
    worker.vllm_config.cache_config.block_size = 384
    draft_parallel_config = deepcopy(worker.vllm_config.parallel_config)
    draft_parallel_config.decode_context_parallel_size = draft_dcp_size
    draft_parallel_config.max_dcp_size = draft_dcp_size
    worker.model_runner = SimpleNamespace(
        speculator=SimpleNamespace(
            vllm_config=deepcopy(worker.vllm_config),
            draft_vllm_config=SimpleNamespace(parallel_config=draft_parallel_config),
        ),
        initialize_kv_cache=Mock(),
    )

    builder = AscendKVCacheConfigBuilder()
    layouts = [
        SimpleNamespace(block_size=1, prefix_cacheable=False),
        SimpleNamespace(block_size=768, prefix_cacheable=True),
        SimpleNamespace(block_size=384, prefix_cacheable=True),
    ]
    groups = layouts
    local_groups = [groups[1]]
    with patch.object(DefaultKVCacheConfigBuilder, "get_kv_cache_groups", side_effect=[groups, local_groups]):
        assert builder.get_kv_cache_groups(config, {}) is groups
        # A single rank can see a different block size from EngineCore.
        assert builder.get_kv_cache_groups(worker.vllm_config, {}, resolve_dcp_interleave=False) is local_groups
        assert worker.vllm_config.parallel_config.cp_kv_cache_interleave_size == 1

    VllmConfig.adjust_dcp_kv_cache_interleave_size(config, groups)
    assert config.parallel_config.cp_kv_cache_interleave_size == 384

    worker.set_kv_cache_layout("LBNHC", config.parallel_config.cp_kv_cache_interleave_size)
    assert worker.vllm_config.parallel_config.cp_kv_cache_interleave_size == 384
    assert worker.model_runner.speculator.vllm_config.parallel_config.cp_kv_cache_interleave_size == 384
    assert draft_parallel_config.cp_kv_cache_interleave_size == (384 if draft_dcp_size > 1 else 1)
    config.cache_config.block_size = 384
    VllmConfig.validate_block_size(config)

    def check_interleave_at_cache_initialization(*args, **kwargs):
        assert draft_parallel_config.cp_kv_cache_interleave_size == (384 if draft_dcp_size > 1 else 1)

    worker.model_runner.initialize_kv_cache.side_effect = check_interleave_at_cache_initialization
    worker.cache_config = config.cache_config
    worker._kvpp_cache_allocation_plan = None
    worker.cache_config.enable_extensible_kv_cache = False
    cache_config = SimpleNamespace(
        num_blocks=8,
        kv_cache_layout=None,
        needs_kv_cache_zeroing=False,
        hash_block_size=384,
        cache_hit_alignment_tokens=384,
    )
    with (
        patch("vllm.v1.worker.gpu_worker.ensure_kv_transfer_initialized"),
        patch("vllm.v1.worker.gpu_worker.has_kv_transfer_group", return_value=False),
    ):
        worker.initialize_from_config(cache_config)
    worker.model_runner.initialize_kv_cache.assert_called_once()


@pytest.mark.parametrize(
    "dcp_size,interleave,legacy_interleave,expected_interleave,error",
    [
        pytest.param(1, None, 384, 1, False, id="dcp-disabled"),
        pytest.param(8, 384, 1, 384, False, id="explicit-match"),
        pytest.param(8, 128, 1, 128, True, id="explicit-mismatch"),
        pytest.param(8, 1, 1, 1, True, id="explicit-one"),
        pytest.param(8, None, 384, 384, False, id="legacy-match"),
        pytest.param(8, None, 128, 128, True, id="legacy-mismatch"),
        pytest.param(8, 384, 128, 128, True, id="legacy-takes-precedence"),
    ],
)
def test_dcp_kv_transfer_validates_explicit_and_legacy_interleave(
    dcp_size, interleave, legacy_interleave, expected_interleave, error
):
    config = _dcp_kv_transfer_config(
        "AscendStoreConnector",
        block_size=384,
        dcp_size=dcp_size,
        interleave=interleave,
        legacy_interleave=legacy_interleave,
    )
    if error:
        with pytest.raises(ValueError, match=rf"Got interleave={expected_interleave}, block_size=384"):
            _validate_initial_dcp_kv_interleave(config)
    else:
        _validate_initial_dcp_kv_interleave(config)
    assert config.parallel_config.cp_kv_cache_interleave_size == expected_interleave


@pytest.mark.parametrize("block_size,interleave", [(768, 128), (768, 384), (768, 768), (1536, 768), (1536, 1536)])
def test_kimi_hybrid_pd_preserves_explicit_kernel_interleave(block_size, interleave):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=KimiK31Config()),
        cache_config=CacheConfig(block_size=block_size, cache_dtype="fp8"),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=interleave,
            dcp_kv_cache_interleave_size=1,
            _allow_auto_resolve_cp_interleave_size=False,
        ),
        kv_transfer_config=KVTransferConfig(kv_connector="MooncakeConnectorV2", kv_role="kv_consumer"),
    )
    _validate_initial_dcp_kv_interleave(config)
    assert config.parallel_config.cp_kv_cache_interleave_size == interleave


@pytest.mark.parametrize(
    "connector,backend,interleave,error",
    [
        ("MooncakeConnectorV2", "memcache", 128, None),
        ("MooncakeConnectorV2", "memcache", 64, "kernel block size"),
        ("MooncakeConnectorV2", "memcache", 640, "divide the KV cache block size"),
        ("MooncakeConnectorV2", "memcache", 0, "positive multiple"),
        ("MooncakeConnectorV2", "mooncake", 128, "match the KV cache block size"),
        ("PreemptOffloadConnector", "memcache", 128, "match the KV cache block size"),
    ],
)
def test_kimi_pooled_prefill_kernel_interleave(connector, backend, interleave, error):
    config = _dcp_kv_transfer_config("MultiConnector", block_size=1536, interleave=interleave, role="kv_producer")
    config.model_config.hf_config = KimiK31Config()
    config.cache_config.cache_dtype = "fp8"
    transport, store = config.kv_transfer_config.kv_connector_extra_config["connectors"]
    transport["kv_connector"] = connector
    store["kv_connector_extra_config"] = {"backend": backend}
    if error:
        with pytest.raises(ValueError, match=error):
            _validate_initial_dcp_kv_interleave(config)
    else:
        _validate_initial_dcp_kv_interleave(config)
        assert config.parallel_config.cp_kv_cache_interleave_size == interleave


@pytest.mark.parametrize(
    "hf_config,cache_dtype",
    [pytest.param(SimpleNamespace(), "fp8", id="no-capability"), pytest.param(KimiK31Config(), "int8", id="non-fp8")],
)
def test_dcp_kernel_interleave_requires_model_layout(hf_config, cache_dtype):
    config = _dcp_kv_transfer_config("MooncakeConnectorV2", block_size=768, interleave=128)
    config.model_config.architecture = "KimiK31ForConditionalGeneration"
    config.model_config.hf_config = hf_config
    config.cache_config.cache_dtype = cache_dtype
    with pytest.raises(ValueError, match="match the KV cache block size"):
        _validate_initial_dcp_kv_interleave(config)


def test_dcp_kernel_interleave_uses_declared_geometry():
    config = _dcp_kv_transfer_config("MooncakePullConnector", block_size=768, interleave=128)
    config.model_config.hf_config = SimpleNamespace(get_kv_transfer_kernel_block_size=Mock(return_value=256))
    with pytest.raises(ValueError, match="kernel_block_size=256"):
        _validate_initial_dcp_kv_interleave(config)
    config.parallel_config.cp_kv_cache_interleave_size = 256
    _validate_initial_dcp_kv_interleave(config)


@pytest.mark.parametrize(
    "cache_dtype,connector",
    [("fp8", "MooncakeConnectorV2"), ("int8", "MooncakeConnectorV2"), ("fp8", "AscendStoreConnector")],
)
def test_kimi_resolves_interleave_after_backend_sizing(cache_dtype, connector):
    import vllm_ascend.core.kv_cache_dtype_handlers  # noqa: F401

    cache_config = CacheConfig()
    # This test starts after Ascend's cache dtype registration and validation.
    cache_config.cache_dtype = cache_dtype
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="KimiK31ForConditionalGeneration", hf_config=SimpleNamespace(model_type="kimi_k31")
        ),
        cache_config=cache_config,
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=8,
            cp_kv_cache_interleave_size=1,
            dcp_kv_cache_interleave_size=1,
            _allow_auto_resolve_cp_interleave_size=True,
        ),
        kv_transfer_config=KVTransferConfig(kv_connector=connector, kv_role="kv_consumer"),
    )
    assert config.cache_config.block_size == 64
    layout = SimpleNamespace(block_size=768, prefix_cacheable=True)
    groups = [layout]
    grouping_method = "AscendKVCacheConfigBuilder._get_native_groups"
    with (
        patch(f"vllm_ascend.core.kv_cache_config_builder.{grouping_method}", return_value=groups),
    ):
        _validate_initial_dcp_kv_interleave(config)
        assert config.parallel_config.cp_kv_cache_interleave_size == 1

        assert AscendKVCacheConfigBuilder().get_kv_cache_groups(config, {}) is groups

    assert config.parallel_config.cp_kv_cache_interleave_size == 768


@pytest.mark.parametrize(
    "connector,interleave", [("MooncakeConnectorV2", 64), ("MooncakePullConnector", 192), ("MooncakePullConnector", 1)]
)
def test_kimi_hybrid_pd_rejects_sub_kernel_interleave(connector, interleave):
    config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=KimiK31Config()),
        cache_config=SimpleNamespace(block_size=768, cache_dtype="fp8"),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=2,
            cp_kv_cache_interleave_size=interleave,
            dcp_kv_cache_interleave_size=1,
            _allow_auto_resolve_cp_interleave_size=False,
        ),
        kv_transfer_config=KVTransferConfig(kv_connector=connector, kv_role="kv_consumer"),
    )
    with pytest.raises(ValueError, match="interleave.*kernel block size"):
        _validate_initial_dcp_kv_interleave(config)


@pytest.mark.parametrize(
    "partition",
    ["20,23", "19,24", "28,15", "20,8,15", "23,20", "21,22", "17,26", "20,4,19"],
)
def test_validate_v4_index_cache_pp_partition(partition):
    config = SimpleNamespace(
        num_hidden_layers=43,
        compress_ratios=[0, 0] + [4, 128] * 20 + [4] + [0, 0, 0],
        use_index_cache=True,
        index_topk_freq=4,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=config),
        parallel_config=SimpleNamespace(pipeline_parallel_size=len(partition.split(","))),
    )
    with patch("vllm.envs.VLLM_PP_LAYER_PARTITION", partition):
        _validate_indexer_pp_config(vllm_config)


@pytest.mark.parametrize("pattern", [None, "FFSFFS", "F"])
def test_v4_index_cache_schedule_uses_indexer_ordinals(pattern):
    config = SimpleNamespace(
        compress_ratios=[0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4],
        use_index_cache=True,
        index_topk_freq=4,
        index_topk_pattern=pattern,
    )
    recompute = [2, 4, 12] if pattern is None else ([2, 4, 8, 10] if pattern == "FFSFFS" else [2, 4, 6, 8, 10, 12])
    for layer_id, ratio in enumerate(config.compress_ratios):
        assert dsv4_skips_indexer_topk(config, layer_id) == (ratio == 4 and layer_id not in recompute)
        assert dsv4_skips_indexer_topk(config, layer_id, 0) == dsv4_skips_indexer_topk(config, layer_id)


def test_validate_v4_index_cache_pp_pattern():
    config = SimpleNamespace(
        num_hidden_layers=12,
        compress_ratios=[0, 0] + [4, 128] * 5,
        use_index_cache=True,
        index_topk_pattern="FFSFF",
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_text_config=config),
        parallel_config=SimpleNamespace(pipeline_parallel_size=2),
    )
    with patch("vllm.envs.VLLM_PP_LAYER_PARTITION", "5,7"):
        _validate_indexer_pp_config(vllm_config)
    with patch("vllm.envs.VLLM_PP_LAYER_PARTITION", "7,5"):
        _validate_indexer_pp_config(vllm_config)


@pytest.mark.parametrize("stage_start", [21, 22, 23, 24])
@pytest.mark.parametrize("pattern", [None, "F" + "S" * 20])
def test_v4_index_cache_recomputes_first_local_c4(stage_start, pattern):
    config = SimpleNamespace(
        compress_ratios=[0, 0] + [4, 128] * 20 + [4],
        use_index_cache=True,
        index_topk_freq=4,
        index_topk_pattern=pattern,
    )
    first_c4 = stage_start if stage_start % 2 == 0 else stage_start + 1
    assert dsv4_skips_indexer_topk(config, first_c4)
    assert not dsv4_skips_indexer_topk(config, first_c4, stage_start)
    for layer_id in range(first_c4 + 1, len(config.compress_ratios)):
        assert dsv4_skips_indexer_topk(config, layer_id, stage_start) == dsv4_skips_indexer_topk(config, layer_id)
    config.use_index_cache = False
    assert not dsv4_skips_indexer_topk(config, first_c4, stage_start)


@pytest.mark.parametrize(
    ("dp_size", "tp_size", "enable_ep", "all2all_backend", "expected"),
    [
        (1, 2, True, "allgather_reducescatter", True),
        (2, 2, True, "allgather_reducescatter", True),
        (1, 1, True, "allgather_reducescatter", False),
        (1, 2, False, "allgather_reducescatter", False),
        (1, 2, True, "flashinfer_all2allv", False),
    ],
)
def test_ascend_sequence_parallel_moe_supports_dp1(dp_size, tp_size, enable_ep, all2all_backend, expected):
    from vllm.config.parallel import ParallelConfig

    import vllm_ascend.patch.platform.patch_parallel_config  # noqa: F401

    config = ParallelConfig(
        data_parallel_size=dp_size,
        tensor_parallel_size=tp_size,
        enable_expert_parallel=enable_ep,
        all2all_backend=all2all_backend,
    )

    assert config.use_sequence_parallel_moe is expected


@pytest.mark.parametrize(
    ("model", "legacy", "env", "explicit_tp", "expected_tp", "fallback"),
    [
        ("sfa", True, None, None, 2, True),
        ("lora", None, True, None, 2, True),
        ("dense", True, None, None, 1, False),
        ("sfa", True, False, None, 2, False),
        ("sfa", None, None, 1, 1, False),
        ("sfa", True, None, 1, 1, False),
        ("lora", None, True, 1, 1, False),
        ("lora", True, None, 2, 2, False),
    ],
)
def test_legacy_dcp_q_replication_fallback(model, legacy, env, explicit_tp, expected_tp, fallback):
    from vllm.config import ParallelConfig

    if not hasattr(ParallelConfig, "apply_deprecated_dcp_q_replicate"):
        pytest.skip("This vLLM pin does not translate legacy DCP requests into TP groups")

    from vllm.config import ParallelGroup

    from vllm_ascend.patch.platform import patch_parallel_config

    parallel = ParallelConfig(tensor_parallel_size=2, decode_context_parallel_size=2, dcp_q_replicate=legacy)
    if explicit_tp is not None:
        parallel.tensor_parallel_group_sizes[ParallelGroup.Q_PROJ] = explicit_tp
    text = SimpleNamespace(model_type="deepseek_v3")
    if model == "sfa":
        text = SimpleNamespace(model_type="deepseek_v32", index_topk=2048)
    config = SimpleNamespace(
        parallel_config=parallel,
        model_config=SimpleNamespace(hf_text_config=text, use_mla=True, using_transformers_backend=lambda: False),
        lora_config=object() if model == "lora" else None,
    )
    with (
        patch.object(envs_vllm, "is_set", return_value=env is not None),
        patch.object(envs_vllm, "VLLM_DCP_Q_REPLICATE", env, create=True),
    ):
        parallel.apply_deprecated_dcp_q_replicate(config.model_config)
    with patch.object(patch_parallel_config.logger, "warning_once") as warn:
        patch_parallel_config.resolve_legacy_dcp_q_replicate(config)
        assert warn.called is fallback
    assert parallel.tensor_parallel_group_sizes[ParallelGroup.Q_PROJ] == expected_tp


@pytest.mark.parametrize(
    ("pcp_size", "lmhead_tp_size", "on_950", "error"),
    [
        (2, 1, True, "Set --prefill-context-parallel-size to 1"),
        (1, 2, True, r"Set finegrained_tp_config\.lmhead_tensor_parallel_size to 1"),
        (1, 1, False, "requires an Ascend 950DT NPU"),
    ],
)
def test_platform_rejects_unsupported_diffusion_gemma_config(pcp_size, lmhead_tp_size, on_950, error):
    from transformers import DiffusionGemmaConfig

    config = TestNPUPlatform.mock_vllm_config()
    config.model_config.hf_config = DiffusionGemmaConfig()
    config.parallel_config.prefill_context_parallel_size = pcp_size
    ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
    ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size = lmhead_tp_size
    with (
        patch.object(platform, "init_ascend_config", return_value=ascend_config),
        patch("vllm_ascend.models.config.is_950", return_value=on_950),
        pytest.raises(ValueError, match=error),
    ):
        NPUPlatform.check_and_update_config(config)


@pytest.fixture
def nano_model_config():
    return SimpleNamespace(architecture="Mistral5ForCausalLM", hf_text_config=SimpleNamespace(model_type="mistral5"))


@pytest.mark.parametrize(
    ("device_type", "max_model_len", "nano_topk", "expected"),
    [
        (AscendDeviceType.A5, 2049, 2048, nullcontext()),
        (AscendDeviceType.A3, 2048, 2048, nullcontext()),
        (AscendDeviceType.A3, 2049, 2048, pytest.raises(ValueError, match="only on Ascend 950")),
        (AscendDeviceType.A5, 2049, None, pytest.raises(ValueError, match="requires nano_topk")),
    ],
)
def test_validate_model_config_nano_sparse_hardware(nano_model_config, device_type, max_model_len, nano_topk, expected):
    nano_model_config.max_model_len, nano_model_config.hf_text_config.nano_topk = max_model_len, nano_topk
    with patch("vllm_ascend.device.device_config.get_ascend_device_type", return_value=device_type), expected:
        _validate_model_config(nano_model_config)


def test_validate_model_config_accepts_supported_diffusion_gemma():
    from transformers import DiffusionGemmaConfig

    config = TestNPUPlatform.mock_vllm_config()
    config.model_config.hf_config = DiffusionGemmaConfig()
    ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
    ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size = 1
    with patch("vllm_ascend.models.config.is_950", return_value=True):
        validate_model_config(config, ascend_config)


def test_diffusion_gemma_restrictions_skip_other_models():
    config = TestNPUPlatform.mock_vllm_config()
    config.model_config.hf_config = SimpleNamespace()
    config.parallel_config.prefill_context_parallel_size = 2
    validate_model_config(config, TestNPUPlatform.mock_vllm_ascend_config())


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="Host-pinned KV cache was introduced in vLLM #60843")
def test_platform_rejects_host_pinned_kv_cache():
    config = TestNPUPlatform.mock_vllm_config()
    config.cache_config.kv_cache_host_pinned = True
    with pytest.raises(ValueError, match="kv_cache_host_pinned"):
        NPUPlatform.check_and_update_config(config)


@pytest.mark.parametrize("method", ["dflash", "dspark", "eagle", "eagle3", "mtp"])
def test_platform_rejects_probabilistic_speculative_watermarking(method):
    config = TestNPUPlatform.mock_vllm_config()
    config.speculative_config = SimpleNamespace(
        method=method, draft_sample_method="probabilistic", prefill_context_kv_only=False, draft_model_config=None
    )
    config.watermark_config = SimpleNamespace(allow_target_only_watermarking=True)
    with (
        patch("vllm_ascend.platform.init_ascend_config", return_value=TestNPUPlatform.mock_vllm_ascend_config()),
        pytest.raises(ValueError, match="Watermarking with probabilistic speculative decoding.*--watermark-config"),
    ):
        NPUPlatform.check_and_update_config(config)


@pytest.mark.parametrize(
    "draft_method,watermark,kv_only",
    [(None, True, False), ("greedy", True, False), ("probabilistic", False, False), ("probabilistic", True, True)],
)
def test_speculative_watermarking_preserves_other_configs(draft_method, watermark, kv_only):
    spec = SimpleNamespace(draft_sample_method=draft_method, prefill_context_kv_only=kv_only) if draft_method else None
    config = SimpleNamespace(speculative_config=spec, watermark_config=object() if watermark else None)
    _validate_speculative_watermarking(config)


@pytest.mark.skipif(vllm_version_is("0.36.0"), reason="Draft early exit was introduced in vLLM #63030")
def test_validate_draft_early_exit_rejects_enabled():
    config = SimpleNamespace(speculative_config=SimpleNamespace(draft_early_exit=True))
    with pytest.raises(ValueError, match="draft_early_exit"):
        _validate_draft_early_exit_config(config)


@pytest.mark.parametrize("pcp_size,dcp_size", [(2, 1), (1, 2)])
def test_validate_adaptive_rejects_cp(pcp_size, dcp_size):
    config = SimpleNamespace(
        speculative_config=SimpleNamespace(enable_adaptive_verification=True),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=pcp_size, decode_context_parallel_size=dcp_size),
    )
    with pytest.raises(ValueError, match=rf"Adaptive verification.*PCP={pcp_size}, DCP={dcp_size}") as exc:
        _validate_adaptive_verification_config(config)
    assert "enable_adaptive_verification=false" in str(exc.value)
    assert "--prefill-context-parallel-size 1" in str(exc.value)
    assert "--decode-context-parallel-size 1" in str(exc.value)


@pytest.mark.parametrize("adaptive,cp_size", [(None, 2), (False, 2), (True, 1)])
def test_validate_adaptive_preserves_other_configs(adaptive, cp_size):
    config = SimpleNamespace(
        speculative_config=None if adaptive is None else SimpleNamespace(enable_adaptive_verification=adaptive),
        parallel_config=SimpleNamespace(prefill_context_parallel_size=cp_size, decode_context_parallel_size=cp_size),
    )
    _validate_adaptive_verification_config(config)


@pytest.mark.parametrize(
    "use_mla,pcp_size,dcp_size",
    [
        pytest.param(True, 2, 2, id="mla-equal"),
        pytest.param(False, 2, 1, id="pcp-only"),
        pytest.param(False, 1, 1, id="tp-only"),
    ],
)
def test_validate_target_dcp_config_accepts_supported_configs(use_mla, pcp_size, dcp_size):
    config = SimpleNamespace(
        model_config=SimpleNamespace(use_mla=use_mla),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
        ),
    )
    _validate_target_dcp_config(config)


def _layerwise_pd_transfer_config(
    *, pd=True, pool=True, layerwise=True, connector="MooncakeConnectorV2", role="kv_producer"
):
    connectors = []
    if pd:
        connectors.append(
            {
                "kv_connector": connector,
                "kv_role": role,
                "kv_connector_extra_config": {"use_layerwise": True},
            }
        )
    if pool:
        connectors.append(
            {
                "kv_connector": "AscendStoreConnector",
                "kv_role": role,
                "kv_connector_extra_config": {"use_layerwise": layerwise},
            }
        )
    if len(connectors) == 1:
        return KVTransferConfig(**connectors[0])
    return KVTransferConfig(
        kv_connector="MultiConnector", kv_role="kv_both", kv_connector_extra_config={"connectors": connectors}
    )


@pytest.mark.parametrize(
    "pp,eager,speculation,valid",
    [(1, True, False, True), (2, True, False, False), (1, False, False, True), (1, True, True, True)],
)
def test_validate_target_dcp_config_v41_producer(pp, eager, speculation, valid, monkeypatch):
    from vllm_ascend.models.deepseek_v41 import cache_config

    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: True)
    monkeypatch.setattr(envs_vllm, "VLLM_KV_CACHE_LAYOUT", None)
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            architecture="DeepseekV41ForCausalLM",
            hf_config=SimpleNamespace(model_type="deepseek_v41"),
            enforce_eager=eager,
        ),
        cache_config=CacheConfig(),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            prefill_context_parallel_size=2,
            decode_context_parallel_size=2,
            pipeline_parallel_size=pp,
        ),
        kv_transfer_config=_layerwise_pd_transfer_config(),
        attention_config=SimpleNamespace(backend=None),
        speculative_config=(
            SimpleNamespace(
                method="dspark", enable_adaptive_verification=False, num_speculative_tokens_per_batch_size=None
            )
            if speculation
            else None
        ),
    )
    if valid:
        _validate_target_dcp_config(config)
        _validate_adaptive_verification_config(config)
        _validate_draft_decode_context_parallel_config(config)
        assert config.cache_config.kv_cache_layout == "LBNHC"
    else:
        with pytest.raises(ValueError, match="V4.1 producer DCP requires PP=1"):
            _validate_target_dcp_config(config)


@pytest.mark.parametrize(
    "pcp,dcp,transfer,dispatch",
    [
        (2, 2, _layerwise_pd_transfer_config(), True),
        (2, 1, _layerwise_pd_transfer_config(), False),
        (2, 1, _layerwise_pd_transfer_config(role="kv_consumer"), False),
        (1, 2, _layerwise_pd_transfer_config(), False),
        (1, 2, None, False),
        (1, 2, _layerwise_pd_transfer_config(role="kv_consumer"), False),
        (1, 2, _layerwise_pd_transfer_config(role="kv_both"), False),
        (2, 2, None, False),
        (2, 2, _layerwise_pd_transfer_config(role="kv_consumer"), False),
        (2, 2, _layerwise_pd_transfer_config(role="kv_both"), False),
        (2, 2, _layerwise_pd_transfer_config(pd=False), False),
        (2, 2, _layerwise_pd_transfer_config(pool=False), False),
        (2, 2, _layerwise_pd_transfer_config(layerwise=False), False),
        (2, 2, _layerwise_pd_transfer_config(connector="MooncakeConnectorV1"), False),
    ],
)
def test_v41_producer_dcp_requires_pooled_pcp_producer(monkeypatch, pcp, dcp, transfer, dispatch):
    from vllm_ascend.models.deepseek_v41 import cache_config

    validate_model = Mock()
    monkeypatch.setattr(cache_config, "validate_producer_dcp_cache_layout", validate_model)
    config = SimpleNamespace(
        # A registered model must pass producer validation even if legacy MLA validation would accept it.
        model_config=SimpleNamespace(architecture="DeepseekV41ForCausalLM", use_mla=True),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp, decode_context_parallel_size=dcp, pipeline_parallel_size=1
        ),
        kv_transfer_config=transfer,
    )
    if dcp > 1 and not dispatch:
        with pytest.raises(ValueError, match="pure KV producer.*PCP > 1.*MooncakeConnectorV2.*layerwise"):
            _validate_target_dcp_config(config)
    else:
        _validate_target_dcp_config(config)
    if dispatch:
        validate_model.assert_called_once_with(config)
    else:
        validate_model.assert_not_called()


@pytest.mark.parametrize("dspark", [False, True])
def test_v41_producer_dcp_pool_identity_survives_worker_load(monkeypatch, dspark):
    from multiprocessing.reduction import ForkingPickler

    from transformers import PretrainedConfig
    from vllm.config import ModelConfig, SpeculativeConfig
    from vllm.config.utils import hash_config
    from vllm.v1.kv_cache_interface import KVCacheConfig

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.backend.layerwise_keys import (
        layerwise_cp_layout_digest,
    )
    from vllm_ascend.models.deepseek_v41 import cache_config
    from vllm_ascend.utils import normalize_deepseek_v41_config

    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: True)
    monkeypatch.setattr(ModelConfig, "get_total_num_hidden_layers", lambda self: 40)
    config = _dcp_kv_transfer_config("MooncakeConnectorV2", block_size=128, interleave=128, dcp_size=2)
    config.speculative_config = None
    config.parallel_config.tensor_parallel_size = 1
    config.kv_transfer_config = _layerwise_pd_transfer_config()
    config.parallel_config.prefill_context_parallel_size = 2
    config.attention_config.backend = None
    model = ModelConfig.__new__(ModelConfig)
    model._architecture = "DeepseekV41ForCausalLM"
    model.model = "v41"
    model.hf_config = PretrainedConfig(num_hidden_layers=40)
    model.multimodal_config = None
    model.quantization = None
    config.model_config = model
    if dspark:
        spec = SpeculativeConfig.__new__(SpeculativeConfig)
        spec.method = "dspark"
        spec.draft_tensor_parallel_size = 1
        spec.target_model_config = model
        spec.draft_model_config = deepcopy(model)
        spec.draft_model_config.hf_text_config = spec.draft_model_config.hf_config
        config.speculative_config = spec
    _validate_target_dcp_config(config)
    # Quantization is auto-detected after DCP validation.
    model.quantization = "ascend"
    identity = hash_config(model)
    kv_cache = KVCacheConfig(num_blocks=1, kv_cache_tensors=[], kv_cache_groups=[])
    scheduler_digest = layerwise_cp_layout_digest(config, kv_cache, [256])
    if dspark:
        other = deepcopy(config)
        other.speculative_config.draft_model_config.hf_text_config.n_routed_experts = 128
        cache_config.prepare_pool_model_identity(other)
        assert layerwise_cp_layout_digest(other, kv_cache, [256]) != scheduler_digest

    cache_config.prepare_pool_model_identity(config)
    assert layerwise_cp_layout_digest(config, kv_cache, [256]) == scheduler_digest

    worker = ForkingPickler.loads(ForkingPickler.dumps(config))
    worker.model_config.hf_config.worker_metadata = True
    assert hash_config(worker.model_config) != identity
    if dspark:
        draft = worker.speculative_config.draft_model_config
        normalize_deepseek_v41_config(draft.hf_text_config)
        assert hash_config(worker.speculative_config) != hash_config(config.speculative_config)
    cache_config.prepare_pool_model_identity(worker)
    assert layerwise_cp_layout_digest(worker, kv_cache, [256]) == scheduler_digest
    worker.model_config.code_revision = "another-revision"
    assert layerwise_cp_layout_digest(worker, kv_cache, [256]) != scheduler_digest


def test_v41_producer_dcp_requires_packed_cache(monkeypatch):
    from vllm_ascend.models.deepseek_v41 import cache_config

    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: False)
    with pytest.raises(ValueError, match="A5 packed"):
        cache_config.validate_producer_dcp_cache_layout(_dcp_kv_transfer_config("MooncakeConnectorV2"))


@pytest.mark.parametrize("interleave,valid", [(None, True), (1, False), (64, False), (128, True)])
def test_v41_dcp_interleave_checked_after_block_size_refresh(monkeypatch, interleave, valid):
    from vllm_ascend.attention.context_parallel.generic_dcp import adjust_dcp_kv_cache_interleave_size
    from vllm_ascend.models.deepseek_v41 import cache_config
    from vllm_ascend.utils import refresh_block_size

    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: True)
    monkeypatch.setattr(envs_vllm, "VLLM_KV_CACHE_LAYOUT", None)
    config = _dcp_kv_transfer_config("MooncakeConnectorV2", interleave=interleave)
    config.kv_transfer_config = _layerwise_pd_transfer_config()
    config.parallel_config.prefill_context_parallel_size = 2
    config.parallel_config.decode_context_parallel_size = 2
    config.model_config.architecture = "DeepseekV41ForCausalLM"
    config.model_config.hf_config.model_type = "deepseek_v41"
    config.attention_config.backend = None
    config.scheduler_config.enable_chunked_prefill = True
    config.speculative_config = None
    assert config.cache_config.block_size == 64
    _validate_target_dcp_config(config)
    refresh_block_size(config)
    assert config.cache_config.block_size == 128
    if not valid:
        with pytest.raises(ValueError, match="match the KV cache block size"):
            _validate_initial_dcp_kv_interleave(config)
        return
    _validate_initial_dcp_kv_interleave(config)
    layout = SimpleNamespace(block_size=128, prefix_cacheable=True)
    groups = [layout]
    adjust_dcp_kv_cache_interleave_size(config, groups)
    assert config.parallel_config.cp_kv_cache_interleave_size == 128
    _validate_initial_dcp_kv_interleave(config)


def test_v41_producer_dcp_rejects_explicit_flashmla(monkeypatch):
    from vllm_ascend.models.deepseek_v41 import cache_config

    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: True)
    config = _dcp_kv_transfer_config("MooncakeConnectorV2", block_size=128, interleave=128)
    config.attention_config.backend = AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41
    with pytest.raises(ValueError, match="incompatible with the FlashMLA backend"):
        cache_config.validate_producer_dcp_cache_layout(config)


@pytest.mark.parametrize(
    "preset,env_layout,expected,error_match",
    [
        (None, None, "LBNHC", None),
        (None, "NHD", "LBNHC", None),
        (None, "HND", "LBHNC", None),
        (None, "LBHNC", "LBHNC", None),
        ("LBHNC", "BLNHC", "LBHNC", None),
        (None, "BLNHC", None, "not supported for DeepSeek V4.1 producer DCP"),
        (None, "BLHNC", None, "not supported for DeepSeek V4.1 producer DCP"),
        ("BLNHC", None, "BLNHC", "not supported for DeepSeek V4.1 producer DCP"),
        (None, "INVALID", None, "Unknown KV cache layout"),
    ],
)
def test_v41_producer_dcp_resolves_and_validates_kv_cache_layout(
    monkeypatch, preset, env_layout, expected, error_match
):
    from vllm_ascend.models.deepseek_v41 import cache_config

    monkeypatch.setattr(cache_config, "uses_a5_packed_cache", lambda: True)
    monkeypatch.setattr(envs_vllm, "VLLM_KV_CACHE_LAYOUT", env_layout)
    config = _dcp_kv_transfer_config("MooncakeConnectorV2", block_size=128, interleave=128)
    config.attention_config.backend = None
    config.cache_config.kv_cache_layout = preset
    if error_match is not None:
        with pytest.raises(ValueError, match=error_match):
            cache_config.validate_producer_dcp_cache_layout(config)
        assert config.cache_config.kv_cache_layout == preset
    else:
        cache_config.validate_producer_dcp_cache_layout(config)
        assert config.cache_config.kv_cache_layout == expected


@pytest.mark.parametrize("pcp_size", [1, 2])
def test_validate_target_dcp_config_rejects_gqa_dcp(pcp_size):
    config = SimpleNamespace(
        model_config=SimpleNamespace(use_mla=False),
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=2,
        ),
    )
    with pytest.raises(ValueError, match="DCP.*not supported for GQA/MQA"):
        _validate_target_dcp_config(config)


@pytest.mark.parametrize(
    "architecture,layer_type,heads,supported",
    [
        ("Qwen4ExpForCausalLM", "indexed_attention", 8, True),
        ("Qwen4ExpForConditionalGeneration", "qwen_sparse_attention", 8, True),
        ("Qwen4ExpMTP", "indexed_attention", 8, True),
        ("Qwen4ExpForCausalLM", "indexed_attention", None, False),
        ("Qwen4ExpForCausalLM", "full_attention", 8, False),
        ("LlamaForCausalLM", "indexed_attention", 8, False),
    ],
)
def test_qsa_dcp_support(architecture, layer_type, heads, supported):
    text = SimpleNamespace(layer_types=[layer_type], indexer_n_heads=heads)
    model = SimpleNamespace(architecture=architecture, hf_text_config=text)
    assert model_supports_dcp(model) is supported


_PD_PRODUCER = {"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer"}
_POOL_EXTRA = {"use_layerwise": True, "backend": "memcache"}
_LAYERWISE_POOL = {
    "kv_connector": "AscendStoreConnector",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": _POOL_EXTRA,
}


def _qsa_dcp_config(interleave=None, *, dcp_size=2, connectors=(_PD_PRODUCER, _LAYERWISE_POOL)):
    config = _dcp_kv_transfer_config("MultiConnector", block_size=512, dcp_size=dcp_size, interleave=interleave)
    if connectors is None:
        config.kv_transfer_config = None
    else:
        config.kv_transfer_config.kv_role = "kv_both"
        config.kv_transfer_config.kv_connector_extra_config["connectors"] = list(deepcopy(connectors))
    config.parallel_config.prefill_context_parallel_size = dcp_size
    config.model_config = SimpleNamespace(
        architecture="Qwen4ExpForCausalLM",
        hf_text_config=SimpleNamespace(layer_types=["indexed_attention"], indexer_n_heads=8, indexer_compress_ratio=4),
    )
    return config


@pytest.mark.parametrize(
    ("dcp_size", "interleave", "valid"), [(1, 1, True), (2, 512, True), (2, 1, False), (2, 2, False)]
)
def test_qsa_dcp_interleave(dcp_size, interleave, valid):
    config = _qsa_dcp_config(interleave, dcp_size=dcp_size)
    if not valid:
        with pytest.raises(ValueError, match="divisible by compression ratio"):
            _validate_initial_dcp_kv_interleave(config)
    else:
        _validate_initial_dcp_kv_interleave(config)
    assert config.parallel_config.cp_kv_cache_interleave_size == interleave


@pytest.mark.parametrize(
    "pcp,connectors",
    [
        (1, (_PD_PRODUCER, _LAYERWISE_POOL)),
        (2, None),
        (2, ({**_PD_PRODUCER, "kv_role": "kv_consumer"}, {**_LAYERWISE_POOL, "kv_role": "kv_consumer"})),
        (2, ({**_PD_PRODUCER, "kv_role": "kv_consumer"}, _LAYERWISE_POOL)),
        pytest.param(2, ({**_PD_PRODUCER, "kv_connector": "MooncakeConnectorV1"}, _LAYERWISE_POOL), id="mooncake-v1"),
        (2, (_PD_PRODUCER, {**_LAYERWISE_POOL, "kv_connector_extra_config": _POOL_EXTRA | {"use_layerwise": False}})),
    ],
)
def test_qsa_dcp_requires_pooled_pd_producer_with_pcp(pcp, connectors):
    config = _qsa_dcp_config(connectors=connectors)
    config.parallel_config.prefill_context_parallel_size = pcp
    config.model_config.use_mla = True
    with pytest.raises(ValueError, match="pure KV producer with PCP > 1"):
        _validate_target_dcp_config(config)


@pytest.mark.parametrize("backend", [{}, {"backend": "mooncake"}], ids=["omitted", "mooncake"])
def test_qsa_dcp_requires_memcache_pool(backend):
    pool = {**_LAYERWISE_POOL, "kv_connector_extra_config": {"use_layerwise": True, **backend}}
    config = _qsa_dcp_config(connectors=(_PD_PRODUCER, pool))
    with pytest.raises(ValueError, match='backend="memcache"'):
        _validate_target_dcp_config(config)


def test_qsa_validates_auto_interleave_after_kv_grouping():
    config = _qsa_dcp_config()
    parallel = config.parallel_config
    parallel.decode_context_parallel_size = 4
    with pytest.raises(ValueError, match="PCP=2, DCP=4"):
        _validate_target_dcp_config(config)
    parallel.decode_context_parallel_size = 2
    _validate_target_dcp_config(config)
    _validate_initial_dcp_kv_interleave(config)
    assert parallel.cp_kv_cache_interleave_size == 1
    group = SimpleNamespace(block_size=126, prefix_cacheable=True)
    with pytest.raises(ValueError, match="divisible by compression ratio"):
        adjust_dcp_kv_cache_interleave_size(config, [group])
    group.block_size = 128
    adjust_dcp_kv_cache_interleave_size(config, [group])
    assert parallel.cp_kv_cache_interleave_size == 128


@pytest.mark.parametrize("pcp_size,dcp_size", [(1, 2), (2, 2), (2, 16)])
def test_parallel_config_preserves_upstream_pcp_dcp_sizes(pcp_size, dcp_size):
    from vllm.config.parallel import ParallelConfig

    import vllm_ascend.patch.platform.patch_parallel_config  # noqa: F401

    config = ParallelConfig(
        tensor_parallel_size=8,
        prefill_context_parallel_size=pcp_size,
        decode_context_parallel_size=dcp_size,
    )
    assert config.decode_context_parallel_size == dcp_size


@pytest.mark.parametrize(
    "pcp_size,dcp_size,error", [(1, 3, "divisible"), (2, 4, "valid DCP sizes"), (2, 8, "valid DCP sizes")]
)
def test_parallel_config_rejects_unsupported_dcp_groups(pcp_size, dcp_size, error):
    from vllm.config.parallel import ParallelConfig

    with pytest.raises(ValueError, match=error):
        ParallelConfig(
            tensor_parallel_size=8,
            prefill_context_parallel_size=pcp_size,
            decode_context_parallel_size=dcp_size,
        )


@pytest.mark.parametrize(
    "model_role,pcp_size,dcp_size,valid",
    [
        ("target", 1, 2, False),
        ("non_speculative", 1, 2, False),
        ("alias", 1, 2, False),
        ("draft", 1, 2, True),
        ("target", 1, 4, True),
        ("target", 2, 2, True),
        ("target", 2, 8, True),
    ],
)
def test_sfa_dcp_group_validation(model_role, pcp_size, dcp_size, valid):
    from vllm.config.parallel import ParallelConfig

    target = SimpleNamespace(hf_text_config=SimpleNamespace(index_topk=2048))
    draft = target if model_role == "alias" else deepcopy(target)
    spec = (
        None
        if model_role == "non_speculative"
        else SimpleNamespace(target_model_config=target, draft_model_config=draft)
    )
    config = SimpleNamespace(
        parallel_config=ParallelConfig(
            tensor_parallel_size=4, prefill_context_parallel_size=pcp_size, decode_context_parallel_size=dcp_size
        ),
        model_config=draft if model_role == "draft" else target,
        speculative_config=spec,
        additional_config={},
    )
    if valid:
        _validate_parallel_config(config, KVPPConfig())
    else:
        with pytest.raises(AssertionError, match="DCP for SFA"):
            _validate_parallel_config(config, KVPPConfig())


@pytest.mark.parametrize("device_type", [AscendDeviceType.A2, AscendDeviceType.A3, AscendDeviceType.A5])
@pytest.mark.parametrize("enable_sfa_c8", [False, True])
def test_sfa_dcp_c8_hardware_validation(device_type, enable_sfa_c8):
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            prefill_context_parallel_size=1, tensor_parallel_size=4, decode_context_parallel_size=4
        ),
        speculative_config=None,
        additional_config={
            "enable_sparse_sfa_c8": enable_sfa_c8,
        },
    )
    with (
        patch("vllm_ascend.feature_validation.enable_sfa_dcp", return_value=True),
        patch("vllm_ascend.platform.get_current_hardware_profile", return_value=get_hardware_profile(device_type)),
    ):
        _validate_parallel_config(config, KVPPConfig())


@pytest.mark.parametrize(
    "tp,dp,pcp,sp,placement,mixed,error",
    [
        (2, 1, 1, False, "linear", False, None),
        (1, 1, 1, False, "round_robin", False, None),
        (2, 2, 1, True, "linear", False, "enable_flashcomm1"),
        (1, 1, 2, False, "linear", False, "--prefill-context-parallel-size 1"),
        (1, 2, 1, False, "round_robin", False, "--expert-placement-strategy linear"),
        (2, 1, 1, False, "linear", True, "mix_placement"),
    ],
)
def test_full_graph_ep_lora_layout(tp, dp, pcp, sp, placement, mixed, error):
    config = SimpleNamespace(
        lora_config=SimpleNamespace(),
        model_config=SimpleNamespace(is_moe=True, enforce_eager=False),
        parallel_config=SimpleNamespace(
            enable_expert_parallel=True,
            tensor_parallel_size=tp,
            data_parallel_size=dp,
            prefill_context_parallel_size=pcp,
            use_sequence_parallel_moe=sp,
            expert_placement_strategy=placement,
        ),
        compilation_config=SimpleNamespace(),
    )
    ascend_config = SimpleNamespace(mix_placement=mixed)
    for mode in CUDAGraphMode:
        config.compilation_config.cudagraph_mode = mode
        if error and mode.has_full_cudagraphs():
            with pytest.raises(ValueError, match=error):
                _validate_full_graph_ep_lora(config, ascend_config)
        else:
            _validate_full_graph_ep_lora(config, ascend_config)


def test_visible_device_id_to_physical_device_id():
    with (
        patch("vllm_ascend.platform.bootstrap_custom_op_env"),
        patch("vllm_ascend.platform.import_module") as load_extension,
        patch.object(torch.ops, "_C_ascend") as ops,
    ):
        ops.get_physical_device_id.return_value = 6
        assert NPUPlatform.visible_device_id_to_physical_device_id(0) == 6
        ops.get_physical_device_id.assert_called_once_with(0)
        load_extension.assert_called_once_with("vllm_ascend.vllm_ascend_C")


@pytest.mark.parametrize(
    "mode",
    [
        CUDAGraphMode.PIECEWISE,
        CUDAGraphMode.FULL_AND_PIECEWISE,
    ],
)
def test_setup_compile_backend_keeps_static_kernel_flags_under_piecewise(mode):
    """Under PIECEWISE, npugraph_ex compiles each piece (force_eager) and can
    carry the static/super kernel passes, so the user's flags must survive."""
    compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=mode,
        splitting_ops=["vllm::mla_forward"],
        cudagraph_capture_sizes=[8, 16],
    )
    config = SimpleNamespace(
        compilation_config=compilation_config,
        additional_config={
            "ascend_compilation_config": {
                "enable_npugraph_ex": True,
                "enable_static_kernel": True,
                "enable_super_kernel": True,
            }
        },
        model_config=SimpleNamespace(enforce_eager=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=1,
            all2all_backend="allgather_reducescatter",
            use_sequence_parallel_moe=False,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        _set_cudagraph_sizes=lambda: None,
    )

    _setup_compile_backend(config, compile_backend="test_backend")

    assert compilation_config.splitting_ops.count("vllm::ascend_qsa_shared_dynamic_quant") == 1
    ascend_cfg = config.additional_config["ascend_compilation_config"]
    assert ascend_cfg["enable_npugraph_ex"] is True
    assert ascend_cfg["enable_static_kernel"] is True
    assert ascend_cfg["enable_super_kernel"] is True


def test_setup_compile_backend_disables_static_kernel_flags_without_cudagraph():
    """Without cudagraphs there is no capture context, so the static/super
    kernel flags must be force-disabled."""
    compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        cudagraph_mode=CUDAGraphMode.NONE,
        splitting_ops=["vllm::mla_forward"],
        cudagraph_capture_sizes=[8, 16],
    )
    config = SimpleNamespace(
        compilation_config=compilation_config,
        additional_config={
            "ascend_compilation_config": {
                "enable_npugraph_ex": True,
                "enable_static_kernel": True,
                "enable_super_kernel": True,
            }
        },
        model_config=SimpleNamespace(enforce_eager=False),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=1,
            all2all_backend="allgather_reducescatter",
            use_sequence_parallel_moe=False,
        ),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_scheduled_tokens=None),
        _set_cudagraph_sizes=lambda: None,
    )

    _setup_compile_backend(config, compile_backend="test_backend")

    ascend_cfg = config.additional_config["ascend_compilation_config"]
    assert ascend_cfg["enable_npugraph_ex"] is False
    assert ascend_cfg["enable_static_kernel"] is False
    assert ascend_cfg["enable_super_kernel"] is False


@pytest.mark.parametrize("use_custom_path", [True, False])
def test_platform_startup_log_directory(tmp_path, monkeypatch, use_custom_path):
    import vllm_ascend.ascend_config as ascend_config
    import vllm_ascend.logger as ascend_logger

    default_dir = tmp_path / "default"
    custom_dir = tmp_path / "custom"
    config = TestNPUPlatform.mock_vllm_config()
    config.additional_config = {"ascend_log_path": str(custom_dir)} if use_custom_path else {}
    config.model_config = None  # The platform logs a startup warning before full config initialization.

    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", None)
    monkeypatch.setattr(ascend_config, "_DEFAULT_ASCEND_LOG_PATH", str(default_dir))
    monkeypatch.setattr(ascend_logger, "_LOG_DIR", str(default_dir))
    monkeypatch.setattr(ascend_logger, "_file_logging_dir", "")
    monkeypatch.setattr(ascend_logger, "_file_handler", None)
    for name in ("vllm", "vllm_ascend"):
        monkeypatch.setattr(logging.getLogger(name), "handlers", [])
    try:
        NPUPlatform.check_and_update_config(config)
        expected_dir = custom_dir if use_custom_path else default_dir
        (log_file,) = expected_dir.glob("vllm_ascend_*.log")
        assert "Model config is missing" in log_file.read_text(encoding="utf-8")
        if use_custom_path:
            assert not default_dir.exists()
    finally:
        if ascend_logger._file_handler is not None:
            ascend_logger._file_handler.close()


class TestNPUPlatform(TestBase):
    @staticmethod
    def mock_vllm_config():
        mock_vllm_config = MagicMock()
        mock_vllm_config.compilation_config = MagicMock()
        mock_vllm_config.compilation_config.use_breakable_cudagraph = None
        mock_vllm_config.compilation_config.reduced_cg_cap = None
        mock_vllm_config.compilation_config.prefill_cudagraph_capture_token_sizes = None
        mock_vllm_config.compilation_config.max_prefill_cudagraph_capture_tokens = None
        mock_vllm_config.compilation_config.decode_cudagraph_capture_request_sizes = None
        mock_vllm_config.compilation_config.max_decode_cudagraph_capture_requests = None
        mock_vllm_config.compilation_config.max_decode_cudagraph_capture_tokens = None
        mock_vllm_config.model_config = MagicMock()
        mock_vllm_config.model_config.is_hybrid = False
        mock_vllm_config.model_config.is_encoder_decoder = False
        mock_vllm_config.model_config.enable_sleep_mode = False
        mock_vllm_config.model_config.sleep_mode_backend = "cumem"
        mock_vllm_config.device_config = MagicMock()
        mock_vllm_config.device_config.device_type = "npu"
        mock_vllm_config.parallel_config = MagicMock()
        mock_vllm_config.parallel_config.data_parallel_size = 1
        mock_vllm_config.parallel_config.prefill_context_parallel_size = 1
        mock_vllm_config.parallel_config.tensor_parallel_size = 1
        mock_vllm_config.parallel_config.pipeline_parallel_size = 1
        mock_vllm_config.parallel_config.context_parallel_size = 1
        mock_vllm_config.parallel_config.decode_context_parallel_size = 1
        mock_vllm_config.parallel_config.nnodes_within_dp = 1
        # vLLM main exposes aux_output_config; the release has no such field.
        mock_vllm_config.aux_output_config = MagicMock(enabled=False)
        mock_vllm_config.parallel_config.enable_eplb = False
        mock_vllm_config.offload_config.uva.cpu_offload_gb = 0
        mock_vllm_config.offload_config.prefetch.offload_group_size = 0
        mock_vllm_config.parallel_config.enable_elastic_ep = False
        mock_vllm_config.parallel_config.eplb_config = MagicMock(
            use_async=True,
            communicator=None,
        )
        mock_vllm_config.cache_config = MagicMock(kv_cache_host_pinned=False)
        mock_vllm_config.attention_config.hisparse_config = None
        mock_vllm_config.scheduler_config = MagicMock(
            max_num_batched_tokens=4096,
            max_num_scheduled_tokens=None,
        )
        mock_vllm_config.scheduler_config.max_num_seqs = None
        mock_vllm_config.scheduler_config.policy = "fcfs"
        mock_vllm_config.scheduler_config.async_scheduling = False
        mock_vllm_config.scheduler_config.scheduler_cls = None
        mock_vllm_config.diffusion_config = None
        mock_vllm_config.speculative_config = None
        mock_vllm_config.watermark_config = None
        mock_vllm_config.engram_config = None
        mock_vllm_config.kv_transfer_config = None
        mock_vllm_config.additional_config = {}
        mock_vllm_config.compilation_config.pass_config.enable_sp = False
        mock_vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        return mock_vllm_config

    @staticmethod
    def mock_vllm_ascend_config():
        mock_ascend_config = MagicMock()
        mock_ascend_config.kvpp_config = KVPPConfig()
        mock_ascend_config.xlite_graph_config.enabled = False
        mock_ascend_config.xlite_graph_config.full_mode = False
        mock_ascend_config.ascend_compilation_config.enable_npugraph_ex = False
        mock_ascend_config.ascend_fusion_config = None
        mock_ascend_config.scheduler_config.recompute_scheduler_enable = False
        from vllm_ascend.ascend_config import FinegrainedTPConfig

        mock_ascend_config.finegrained_tp_config = FinegrainedTPConfig()
        mock_ascend_config.finegrained_tp_config.oproj_tensor_parallel_size = 0
        mock_ascend_config.finegrained_tp_config.mlp_tensor_parallel_size = 0
        mock_ascend_config.finegrained_tp_config.shared_expert_tensor_parallel_size = 1
        mock_ascend_config.finegrained_tp_config.qkv_iproj_tensor_parallel_size = 1
        mock_ascend_config.finegrained_tp_config.gproj_tensor_parallel_size = 1
        mock_ascend_config.scheduler_config.batch_job_sched_config.enabled = False
        mock_ascend_config.mc2_comm_alg = ""
        mock_ascend_config.enable_fused_mc2 = False
        mock_ascend_config.enable_shared_expert_dp = False
        mock_ascend_config.scheduler_config.short_request_first_config.enabled = False
        mock_ascend_config.scheduler_config.dyntra_lb_config.enabled = False
        mock_ascend_config.scheduler_config.decoder_append_prefill_enable = False
        mock_ascend_config.update_compile_ranges_split_points = MagicMock()
        return mock_ascend_config

    def setUp(self):
        for module in ("utils", "feature_validation"):
            enable_sp_patch = patch(f"vllm_ascend.{module}.enable_sp", return_value=False)
            enable_sp_patch.start()
            self.addCleanup(enable_sp_patch.stop)
        self.platform = NPUPlatform()
        self.platform.supported_quantization[:] = ["ascend", "compressed-tensors"]

    def test_v41_producer_dcp_snapshots_after_quantization_detection(self):
        from vllm_ascend.models.deepseek_v41 import cache_config

        config = self.mock_vllm_config()
        config.model_config.architecture = "DeepseekV41ForCausalLM"
        config.model_config.quantization = None
        config.model_config.hf_text_config.engram_layer_ids = []
        config.parallel_config.prefill_context_parallel_size = 2
        config.parallel_config.decode_context_parallel_size = 2
        config.parallel_config.cp_kv_cache_interleave_size = 128
        config.parallel_config.dcp_kv_cache_interleave_size = 1
        config.cache_config = CacheConfig(block_size=128)
        config.cache_config.kv_cache_layout = "LBNHC"
        config.kv_transfer_config = _layerwise_pd_transfer_config()
        snapshots: list[str | None] = []

        def detect_quantization(cfg):
            cfg.model_config.quantization = ASCEND_QUANTIZATION_METHOD

        def record_snapshot(cfg):
            snapshots.append(cfg.model_config.quantization)

        with (
            patch.object(cache_config, "uses_a5_packed_cache", return_value=True),
            patch.object(cache_config, "prepare_pool_model_identity", side_effect=record_snapshot),
            patch("vllm_ascend.feature_validation.enable_sp", return_value=False),
            patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization", side_effect=detect_quantization),
            patch.object(platform, "init_ascend_config", return_value=self.mock_vllm_ascend_config()),
            patch.object(platform, "_fix_incompatible_config"),
        ):
            self.platform.check_and_update_config(config)

        self.assertEqual(snapshots, [ASCEND_QUANTIZATION_METHOD])

    def test_kimi_k3_gqa_dspark_uses_replicated_draft_dcp_config(self):
        target_parallel = SimpleNamespace(
            decode_context_parallel_size=8,
            tensor_parallel_size=8,
        )
        draft_parallel = SimpleNamespace(
            decode_context_parallel_size=1,
            tensor_parallel_size=8,
        )
        draft_model = SimpleNamespace(
            use_mla=False,
            hf_config=SimpleNamespace(
                model_type="qwen3",
                architectures=["DSparkDraftModel"],
            ),
        )
        config = SimpleNamespace(
            parallel_config=target_parallel,
            model_config=SimpleNamespace(
                architectures=["KimiLinearForCausalLM"],
                architecture="KimiK3ForConditionalGeneration",
                hf_config=SimpleNamespace(
                    architectures=["KimiK3ForConditionalGeneration"],
                    model_type="kimi_k3",
                ),
            ),
            speculative_config=SimpleNamespace(
                num_speculative_tokens_per_batch_size=None,
                draft_model_config=draft_model,
                draft_parallel_config=draft_parallel,
                use_dspark=lambda: True,
            ),
        )

        _validate_draft_decode_context_parallel_config(config)

        draft_parallel.tensor_parallel_size = 4
        _validate_draft_decode_context_parallel_config(config)

    @patch("vllm_ascend.utils.model_uses_sfa_sparse", return_value=True)
    def test_sfa_dcp_replicated_indexer_aligns_interleave_to_block_size(self, _mock_sparse):
        vllm_config = self.mock_vllm_config()
        vllm_config.parallel_config.decode_context_parallel_size = 8
        vllm_config.parallel_config.tensor_parallel_size = 8
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
        vllm_config.cache_config.block_size = 128

        with patch("vllm_ascend.platform.logger.warning_once") as mock_warning:
            _validate_initial_dcp_kv_interleave(vllm_config)

        self.assertEqual(
            vllm_config.parallel_config.cp_kv_cache_interleave_size,
            vllm_config.cache_config.block_size,
        )
        mock_warning.assert_called_once()
        self.assertIn(
            "Override cp_kv_cache_interleave_size to 128",
            mock_warning.call_args.args[0],
        )

    def test_glm_kpool_dcp_aligns_interleave_to_cache_page(self):
        config = SimpleNamespace(
            cache_config=SimpleNamespace(block_size=2176),
            model_config=SimpleNamespace(
                architecture="Glm5NextForConditionalGeneration",
                hf_text_config=SimpleNamespace(index_kpool=4, index_topk=2048),
            ),
            parallel_config=SimpleNamespace(decode_context_parallel_size=4, cp_kv_cache_interleave_size=1),
            kv_transfer_config=None,
        )

        validate_dcp_kv_interleave(config, config.cache_config.block_size)

        assert config.parallel_config.cp_kv_cache_interleave_size == 2176

    def test_validate_eplb_config_rejects_weight_offload(self):
        for cpu_gb, group_size in ((1, 0), (0, 2)):
            with self.subTest(cpu_gb=cpu_gb, group_size=group_size):
                config = self.mock_vllm_config()
                config.parallel_config.enable_eplb = True
                config.offload_config.uva.cpu_offload_gb = cpu_gb
                config.offload_config.prefetch.offload_group_size = group_size
                with self.assertRaisesRegex(ValueError, "incompatible with weight offload/prefetch"):
                    _validate_eplb_config(config)

    def test_weight_offload_allowed_without_eplb(self):
        config = self.mock_vllm_config()
        config.parallel_config.enable_eplb = False
        config.offload_config.uva.cpu_offload_gb = 1
        config.offload_config.prefetch.offload_group_size = 2
        with patch.dict("os.environ", {}, clear=True):
            _validate_eplb_config(config)

    def test_validate_eplb_config_leaves_additional_config_untouched(self):
        vllm_config = self.mock_vllm_config()
        vllm_config.parallel_config.enable_eplb = True
        vllm_config.additional_config = {"eplb_config": {"mode": "static", "unsupported_option": True}}
        vllm_config.parallel_config.eplb_config.use_async = False

        with patch("vllm_ascend.platform.logger.warning") as warning:
            _validate_eplb_config(vllm_config)

        warning.assert_not_called()
        self.assertEqual(
            vllm_config.additional_config,
            {"eplb_config": {"mode": "static", "unsupported_option": True}},
        )
        # Forcing asynchronous EPLB is derived from the Ascend EPLB mode, so it
        # belongs to AscendConfig.derive_and_validate and not to the platform checks.
        self.assertFalse(vllm_config.parallel_config.eplb_config.use_async)

    def test_fix_upstream_eplb_config_follows_the_ascend_mode(self):
        vllm_config = self.mock_vllm_config()
        vllm_config.parallel_config.enable_eplb = True
        vllm_config.parallel_config.eplb_config = MagicMock(use_async=False, communicator="torch_gloo")
        # The platform must take the mode from the AscendConfig, not from additional_config.
        additional_config = {"eplb_config": {"mode": "dynamic"}}
        vllm_config.additional_config = additional_config
        static_config = MagicMock(eplb_config=EplbConfig(mode="static", expert_placement_path="deployment.json"))

        with patch("vllm_ascend.platform.logger.warning") as warning:
            _fix_upstream_eplb_config(vllm_config, static_config)

        # Static EPLB keeps fixed expert routing and is never switched to asynchronous EPLB.
        self.assertFalse(vllm_config.parallel_config.eplb_config.use_async)
        self.assertEqual(vllm_config.additional_config, additional_config)
        warning.assert_not_called()

        with patch("vllm_ascend.platform.logger.warning") as warning:
            _fix_upstream_eplb_config(vllm_config, MagicMock(eplb_config=EplbConfig()))

        self.assertTrue(vllm_config.parallel_config.eplb_config.use_async)
        warning.assert_called_once()

    def test_fix_upstream_eplb_config_requires_rebalance_for_dynamic(self):
        vllm_config = self.mock_vllm_config()
        vllm_config.parallel_config.enable_eplb = True
        vllm_config.parallel_config.eplb_config = MagicMock(use_async=True, communicator=None, rebalance=False)
        dynamic_config = MagicMock(eplb_config=EplbConfig())

        with self.assertRaisesRegex(ValueError, "rebalance=True"):
            _fix_upstream_eplb_config(vllm_config, dynamic_config)

        vllm_config.parallel_config.eplb_config.rebalance = True
        _fix_upstream_eplb_config(vllm_config, dynamic_config)

        # Static EPLB keeps a fixed placement, so rebalance is not required there.
        static_config = MagicMock(eplb_config=EplbConfig(mode="static", expert_placement_path="deployment.json"))
        _fix_upstream_eplb_config(vllm_config, static_config)

    def test_validate_eplb_config_async_rejects_elastic_ep(self):
        vllm_config = self.mock_vllm_config()
        vllm_config.parallel_config.enable_eplb = True
        vllm_config.parallel_config.enable_elastic_ep = True
        vllm_config.parallel_config.eplb_config = MagicMock(
            use_async=True,
            communicator=None,
        )

        with patch.dict("os.environ", {}, clear=True), self.assertRaisesRegex(ValueError, "elastic EP"):
            _validate_eplb_config(vllm_config)

    def test_get_recompute_scheduler_cls(self):
        from vllm_ascend import platform

        cases = (
            (
                False,
                False,
                "vllm_ascend.core.recompute_scheduler.RecomputeScheduler",
            ),
            (
                True,
                False,
                "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler",
            ),
            (
                False,
                True,
                "vllm_ascend.core.recompute_scheduler.DyntraLBRecomputeScheduler",
            ),
            (
                True,
                True,
                "vllm_ascend.core.recompute_scheduler.AsyncDyntraLBRecomputeScheduler",
            ),
        )
        for async_scheduling, dyntra_lb_enabled, expected_scheduler_cls in cases:
            with self.subTest(
                async_scheduling=async_scheduling,
                dyntra_lb_enabled=dyntra_lb_enabled,
            ):
                self.assertEqual(
                    platform._get_recompute_scheduler_cls(
                        async_scheduling=async_scheduling,
                        dyntra_lb_enabled=dyntra_lb_enabled,
                    ),
                    expected_scheduler_cls,
                )

    def test_is_sleep_mode_available(self):
        self.assertTrue(self.platform.is_sleep_mode_available())

    @patch("vllm_ascend.utils.adapt_patch")
    @patch("vllm_ascend.quantization.configs.modelslim_config.AscendModelSlimConfig")
    def test_pre_register_and_update_with_parser(self, mock_quant_config, mock_adapt_patch):
        mock_parser = MagicMock()
        mock_action = MagicMock()
        mock_action.choices = ["awq", "gptq"]
        dtype_action = MagicMock()
        dtype_action.choices = ["auto"]
        mock_parser._option_string_actions = {
            "--quantization": mock_action,
            "--kv-cache-dtype": dtype_action,
        }

        self.platform.pre_register_and_update(mock_parser)

        mock_adapt_patch.assert_called_once_with(is_global_patch=True)

        self.assertTrue(ASCEND_QUANTIZATION_METHOD in mock_action.choices)
        self.assertEqual(len(mock_action.choices), 3)  # original 2 + ascend
        self.assertIn("int8", dtype_action.choices)
        self.assertIn("mxfp8", dtype_action.choices)
        self.assertEqual(dtype_action.choices.count("auto"), 1)

    @patch("vllm_ascend.utils.adapt_patch")
    @patch("vllm_ascend.quantization.configs.modelslim_config.AscendModelSlimConfig")
    def test_pre_register_and_update_without_parser(self, mock_quant_config, mock_adapt_patch):
        from vllm.model_executor.models.config import MODELS_CONFIG_MAP, GlmMoeDsaForCausalLM

        arch = "GlmMoeDsaForCausalLM"
        with patch.dict(MODELS_CONFIG_MAP, {arch: GlmMoeDsaForCausalLM}):
            self.platform.pre_register_and_update(None)
            if vllm_version_is("0.36.0"):
                self.assertIs(MODELS_CONFIG_MAP[arch], GlmMoeDsaForCausalLM)
            else:
                from vllm_ascend.models.glm_moe_dsa_config import AscendGlmMoeDsaConfig

                self.assertIs(MODELS_CONFIG_MAP[arch], AscendGlmMoeDsaConfig)

        mock_adapt_patch.assert_called_once_with(is_global_patch=True)

    @patch("vllm_ascend.utils.adapt_patch")
    @patch("vllm_ascend.quantization.configs.modelslim_config.AscendModelSlimConfig")
    def test_pre_register_and_update_with_parser_no_quant_action(self, mock_quant_config, mock_adapt_patch):
        mock_parser = MagicMock()
        mock_parser._option_string_actions = {}

        self.platform.pre_register_and_update(mock_parser)

        mock_adapt_patch.assert_called_once_with(is_global_patch=True)

    @patch("vllm_ascend.utils.adapt_patch")
    @patch("vllm_ascend.quantization.configs.modelslim_config.AscendModelSlimConfig")
    def test_pre_register_and_update_with_existing_ascend_quant(self, mock_quant_config, mock_adapt_patch):
        mock_parser = MagicMock()
        mock_action = MagicMock()
        mock_action.choices = ["awq", ASCEND_QUANTIZATION_METHOD]
        mock_parser._option_string_actions = {"--quantization": mock_action}

        self.platform.pre_register_and_update(mock_parser)

        mock_adapt_patch.assert_called_once_with(is_global_patch=True)
        self.assertEqual(len(mock_action.choices), 2)

    def test_apply_config_platform_defaults_sets_ascend_default_max(self):
        test_cases = [
            (40, 3, 160),
            (200, 3, 512),
        ]

        for max_num_seqs, num_speculative_tokens, expected_max in test_cases:
            with self.subTest(
                max_num_seqs=max_num_seqs,
                num_speculative_tokens=num_speculative_tokens,
                expected_max=expected_max,
            ):
                vllm_config = TestNPUPlatform.mock_vllm_config()
                vllm_config.scheduler_config.max_num_seqs = max_num_seqs
                vllm_config.speculative_config = MagicMock(num_speculative_tokens=num_speculative_tokens)
                vllm_config.compilation_config.max_cudagraph_capture_size = None
                vllm_config.compilation_config.cudagraph_capture_sizes = None

                self.platform.apply_config_platform_defaults(vllm_config)

                self.assertEqual(
                    vllm_config.compilation_config.max_cudagraph_capture_size,
                    expected_max,
                )

    def test_apply_config_platform_defaults_respects_explicit_max(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.compilation_config.max_cudagraph_capture_size = 456
        vllm_config.compilation_config.cudagraph_capture_sizes = None

        self.platform.apply_config_platform_defaults(vllm_config)

        self.assertEqual(vllm_config.compilation_config.max_cudagraph_capture_size, 456)

    def test_apply_config_platform_defaults_respects_explicit_sizes(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.compilation_config.max_cudagraph_capture_size = None
        vllm_config.compilation_config.cudagraph_capture_sizes = [1, 2, 4]

        self.platform.apply_config_platform_defaults(vllm_config)

        self.assertIsNone(vllm_config.compilation_config.max_cudagraph_capture_size)
        self.assertEqual(vllm_config.compilation_config.cudagraph_capture_sizes, [1, 2, 4])

    def test_apply_config_platform_defaults_respects_explicit_split_sizes(self):
        for name, value in (
            ("prefill_cudagraph_capture_token_sizes", [1, 3, 7]),
            ("max_prefill_cudagraph_capture_tokens", 7),
            ("decode_cudagraph_capture_request_sizes", [1, 3, 7]),
            ("max_decode_cudagraph_capture_requests", 7),
            ("max_decode_cudagraph_capture_tokens", 7),
        ):
            with self.subTest(name=name):
                config = TestNPUPlatform.mock_vllm_config()
                config.scheduler_config.max_num_seqs = 7
                config.compilation_config.max_cudagraph_capture_size = None
                config.compilation_config.cudagraph_capture_sizes = None
                setattr(config.compilation_config, name, value)
                self.platform.apply_config_platform_defaults(config)
                self.assertIsNone(config.compilation_config.max_cudagraph_capture_size)
                self.assertIsNone(config.compilation_config.reduced_cg_cap)
                self.assertEqual(getattr(config.compilation_config, name), value)

    def test_setup_compile_backend_restores_off_stride_split_sizes(self):
        for max_num_seqs in (7, 77):
            for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY):
                with self.subTest(max_num_seqs=max_num_seqs, mode=mode):
                    config = TestNPUPlatform.mock_vllm_config()
                    config.compilation_config = CompilationConfig(
                        mode=CompilationMode.VLLM_COMPILE, cudagraph_mode=mode
                    )
                    config.scheduler_config.max_num_seqs = max_num_seqs
                    config.scheduler_config.max_num_batched_tokens = 1024
                    config.uniform_decode_query_len = 1
                    config.performance_mode = "balanced"
                    config.model_config.enforce_eager = False
                    config.additional_config = {"ascend_compilation_config": {}}
                    config.get_decode_cudagraph_query_lens = lambda q, count=max_num_seqs: {q: count}
                    config.get_draft_decode_cudagraph_request_sizes = lambda: []
                    config._split_cudagraph_capture_sizes = partial(VllmConfig._split_cudagraph_capture_sizes, config)
                    config._set_cudagraph_sizes = partial(VllmConfig._set_cudagraph_sizes, config)
                    self.platform.apply_config_platform_defaults(config)
                    config._set_cudagraph_sizes()
                    _setup_compile_backend(config, compile_backend="test_backend")
                    self.assertIn(max_num_seqs, config.compilation_config.cudagraph_capture_sizes)
                    self.assertEqual(config.compilation_config.max_cudagraph_capture_size, max_num_seqs)
                    config._set_cudagraph_sizes()
                    self.assertIn(max_num_seqs, config.compilation_config.cudagraph_capture_sizes)

    def test_setup_compile_backend_keeps_split_decode_grid_after_tp_alignment(self):
        cases = (
            (1, 1, [4], [4], 1024),
            (4, 2, [16, 32], [16, 32], 1024),
            (4, 1, [1, 2, 4, 8], [4, 8], 1024),
            (15, 1, [15], [16], 15),
        )
        for max_num_seqs, query_len, sizes, expected_prefill_sizes, max_num_tokens in cases:
            for mode in (CUDAGraphMode.PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY):
                with self.subTest(seqs=max_num_seqs, query=query_len, mode=mode):
                    config = TestNPUPlatform.mock_vllm_config()
                    config.compilation_config = CompilationConfig(
                        mode=CompilationMode.VLLM_COMPILE,
                        cudagraph_mode=mode,
                        cudagraph_capture_sizes=list(sizes),
                    )
                    config.scheduler_config.max_num_seqs = max_num_seqs
                    config.scheduler_config.max_num_batched_tokens = max_num_tokens
                    config.scheduler_config.max_num_scheduled_tokens = None
                    config.parallel_config.tensor_parallel_size = 4
                    config.uniform_decode_query_len = query_len
                    config.performance_mode = "balanced"
                    config.speculative_config = None
                    config.model_config.enforce_eager = False
                    config.additional_config = {"ascend_compilation_config": {}}
                    config.get_decode_cudagraph_query_lens = lambda q, count=max_num_seqs: {q: count}
                    config.get_draft_decode_cudagraph_request_sizes = lambda: []
                    config._split_cudagraph_capture_sizes = partial(VllmConfig._split_cudagraph_capture_sizes, config)
                    config._set_cudagraph_sizes = partial(VllmConfig._set_cudagraph_sizes, config)
                    config._set_cudagraph_sizes()
                    decode_sizes = config.compilation_config.decode_cudagraph_capture_request_sizes
                    if decode_sizes is not None:
                        decode_sizes = list(decode_sizes)
                    with patch("vllm_ascend.utils.enable_sp", return_value=True):
                        _setup_compile_backend(config, compile_backend="test_backend")
                    if max_num_tokens == 15:
                        self.assertEqual(config.scheduler_config.max_num_scheduled_tokens, 15)
                        self.assertEqual(config.scheduler_config.max_num_batched_tokens, 16)
                    # Engine handshakes re-enter the native config resolver.
                    config._set_cudagraph_sizes()
                    config._set_cudagraph_sizes()
                    self.assertEqual(config.compilation_config.decode_cudagraph_capture_request_sizes, decode_sizes)
                    prefill_sizes = config.compilation_config.prefill_cudagraph_capture_token_sizes
                    self.assertEqual(prefill_sizes, expected_prefill_sizes)
                    if max_num_seqs == 1:
                        self.assertEqual(prefill_sizes, [4])
                        self.assertEqual(decode_sizes, [1])
                    self.assertEqual(config.compilation_config.cudagraph_mode, mode)

    def test_setup_compile_backend_expands_eager_sp_physical_capacity(self):
        config = TestNPUPlatform.mock_vllm_config()
        config.scheduler_config.max_num_batched_tokens = 15
        config.scheduler_config.max_num_scheduled_tokens = None
        config.parallel_config.tensor_parallel_size = 4
        config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        config.model_config.enforce_eager = True
        config.additional_config = {"ascend_compilation_config": {}}
        config._set_cudagraph_sizes = partial(VllmConfig._set_cudagraph_sizes, config)

        with patch("vllm_ascend.utils.enable_sp", return_value=True):
            _setup_compile_backend(config, compile_backend="test_backend")

        self.assertEqual(config.scheduler_config.max_num_scheduled_tokens, 15)
        self.assertEqual(config.scheduler_config.max_num_batched_tokens, 16)

    def test_apply_config_platform_defaults_sets_sp_threshold(self):
        for enabled_option in ("enable_sp", "fuse_gemm_comms"):
            with self.subTest(enabled_option=enabled_option):
                pass_config = SimpleNamespace(
                    enable_sp=False,
                    fuse_gemm_comms=False,
                    sp_min_token_num=None,
                )
                setattr(pass_config, enabled_option, True)
                vllm_config = SimpleNamespace(
                    compilation_config=SimpleNamespace(pass_config=pass_config, custom_ops=[]),
                )

                with patch("vllm_ascend.platform._get_reduced_cg_cap", return_value=None):
                    self.platform.apply_config_platform_defaults(vllm_config)
                # vLLM #60517 removed the PassConfig SP fields on main, so
                # the Ascend SP-threshold default no longer applies.
                self.assertIsNone(pass_config.sp_min_token_num)

                pass_config.sp_min_token_num = 512
                with patch("vllm_ascend.platform._get_reduced_cg_cap", return_value=None):
                    self.platform.apply_config_platform_defaults(vllm_config)

                self.assertEqual(pass_config.sp_min_token_num, 512)

    def test_check_ascend_config_rejects_combining_hisparse_and_sparse_offload(self):
        from vllm_ascend.feature_validation import _validate_hisparse_config

        vllm_config = self.mock_vllm_config()
        ascend_config = self.mock_vllm_ascend_config()
        vllm_config.attention_config = AttentionConfig(hisparse_config=HiSparseConfig())
        ascend_config.sparse_kv_offload_config.enabled = True

        with pytest.raises(ValueError, match="cannot be combined with HiSparse"):
            _validate_hisparse_config(vllm_config, ascend_config)

        ascend_config.sparse_kv_offload_config.enabled = False
        _validate_hisparse_config(vllm_config, ascend_config)
        vllm_config.attention_config = AttentionConfig()
        ascend_config.sparse_kv_offload_config.enabled = True
        _validate_hisparse_config(vllm_config, ascend_config)

    def _build_hisparse_auto_config(self, kv_transfer_config, *, pcp_size=1, enable_prefix_caching=True):
        build_hisparse = getattr(VllmConfig, "_build_hisparse_kv_transfer_config", None)
        if build_hisparse is None:
            self.skipTest("vLLM build does not provide VllmConfig._build_hisparse_kv_transfer_config")

        cfg = self.mock_vllm_config()
        cfg.model_config.is_moe = False
        cfg.attention_config = SimpleNamespace(
            hisparse_config=SimpleNamespace(auto_total_host_mem_gib=64.0),
            indexer_kv_dtype=None,
        )
        cfg.cache_config.kv_offloading_size = None
        cfg.cache_config.enable_prefix_caching = enable_prefix_caching
        cfg.parallel_config.prefill_context_parallel_size = pcp_size
        cfg.kv_transfer_config = kv_transfer_config
        build_hisparse(cfg)
        return cfg

    def test_hisparse_legacy_configs_bypass_auto_host_mem_guards(self):
        from vllm_ascend.hisparse.config import (
            reconcile_hisparse_auto_host_mem_config,
            validate_hisparse_auto_host_mem_config,
        )

        # Explicit HiSparseConnector + AscendStoreConnector passes when auto_total_host_mem_gib is unset.
        legacy_validate_cfg = self.mock_vllm_config()
        legacy_validate_cfg.attention_config = SimpleNamespace(hisparse_config=SimpleNamespace())
        legacy_validate_cfg.parallel_config.prefill_context_parallel_size = 2
        legacy_validate_cfg.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "connectors": [
                    {"kv_connector": "HiSparseConnector", "kv_role": "kv_both"},
                    {"kv_connector": "AscendStoreConnector", "kv_role": "kv_both"},
                ]
            },
        )
        validate_hisparse_auto_host_mem_config(legacy_validate_cfg)

        # Manual MemFabric order is left untouched when auto_total_host_mem_gib is unset.
        legacy_order_cfg = self.mock_vllm_config()
        legacy_order_cfg.attention_config = SimpleNamespace(hisparse_config=SimpleNamespace())
        legacy_order_cfg.kv_transfer_config = KVTransferConfig(
            kv_connector="MultiConnector",
            kv_role="kv_consumer",
            kv_connector_extra_config={
                "connectors": [
                    {
                        "kv_connector": "MooncakeConnectorV2",
                        "kv_role": "kv_consumer",
                        "kv_connector_extra_config": {"transfer_backend": "memfabric"},
                    },
                    {
                        "kv_connector": "HiSparseConnector",
                        "kv_role": "kv_both",
                        "kv_connector_extra_config": {"host_pool_gib": 64.0},
                    },
                    {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
                ]
            },
        )
        reconcile_hisparse_auto_host_mem_config(legacy_order_cfg)
        extra = legacy_order_cfg.kv_transfer_config.kv_connector_extra_config
        names = [c["kv_connector"] for c in extra["connectors"]]
        self.assertEqual(names, ["MooncakeConnectorV2", "HiSparseConnector", "OffloadingConnector"])

    def test_hisparse_auto_host_mem_rejects_registered_store_and_offload_aliases(self):
        from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory
        from vllm.v1.kv_offload.factory import OffloadingSpecFactory

        from vllm_ascend.distributed.kv_transfer import register_connector
        from vllm_ascend.feature_validation import validate_features

        target_classes = {"AscendStoreConnector", "UCMConnectorV1", "AscendOffloadingConnector"}
        recorded: list[tuple[str, str]] = []
        original_register = KVConnectorFactory.register_connector

        def record_register(name, module_path, class_name):
            recorded.append((name, class_name))
            return original_register(name, module_path, class_name)

        with (
            patch.dict(KVConnectorFactory._registry, {}, clear=True),
            patch.dict(OffloadingSpecFactory._registry, {}, clear=True),
            patch.object(KVConnectorFactory, "register_connector", side_effect=record_register),
        ):
            register_connector()

        aliased_names = sorted(
            {name for name, class_name in recorded if class_name in target_classes and name != "OffloadingConnector"}
        )
        self.assertIn("UCMConnectorV1", aliased_names)
        self.assertIn("AscendOffloadingConnector", aliased_names)

        ascend_config = self.mock_vllm_ascend_config()
        ascend_config.sparse_kv_offload_config.enabled = False
        for name in aliased_names:
            with self.subTest(connector_name=name):
                cfg = self._build_hisparse_auto_config(KVTransferConfig(kv_connector=name, kv_role="kv_both"))
                with pytest.raises(ValueError) as exc_info:
                    validate_features(cfg, ascend_config)
                msg = str(exc_info.value)
                if name == "AscendStoreConnector":
                    self.assertIn(
                        "configure HiSparseConnector and AscendStoreConnector explicitly in MultiConnector",
                        msg,
                    )
                elif name in ("MooncakeConnectorStoreV1", "UCMConnector", "UCMConnectorV1"):
                    self.assertIn(f"HiSparseConnector is not supported with {name}", msg)
                    self.assertNotIn("explicitly in MultiConnector", msg)
                elif name == "AscendOffloadingConnector":
                    self.assertIn("cannot be combined with AscendOffloadingConnector", msg)

    def test_hisparse_auto_host_mem_pcp_prefix_caching_validation(self):
        from vllm_ascend.hisparse.config import validate_hisparse_auto_host_mem_config

        for pcp_size, enable_prefix_caching, should_fail in (
            (1, True, False),
            (2, False, False),
            (2, True, True),
        ):
            with self.subTest(pcp_size=pcp_size, enable_prefix_caching=enable_prefix_caching):
                cfg = self._build_hisparse_auto_config(
                    None,
                    pcp_size=pcp_size,
                    enable_prefix_caching=enable_prefix_caching,
                )
                if should_fail:
                    with pytest.raises(ValueError, match="prefill_context_parallel_size > 1"):
                        validate_hisparse_auto_host_mem_config(cfg)
                else:
                    validate_hisparse_auto_host_mem_config(cfg)

    def test_hisparse_auto_host_mem_reorders_memfabric_pd_in_check_and_update_config(self):
        from vllm_ascend.hisparse.host_pool import validate_hisparse_pd_order

        ascend_config = self.mock_vllm_ascend_config()
        ascend_config.sparse_kv_offload_config.enabled = False
        for transfer_backend, enable_prefix_caching, expected_names in (
            ("memfabric", True, ["HiSparseConnector", "OffloadingConnector", "MooncakeConnectorV2"]),
            ("memfabric", False, ["HiSparseConnector", "MooncakeConnectorV2"]),
            ("ascend", True, ["MooncakeConnectorV2", "HiSparseConnector", "OffloadingConnector"]),
        ):
            with self.subTest(transfer_backend=transfer_backend, enable_prefix_caching=enable_prefix_caching):
                pd_cfg = self._build_hisparse_auto_config(
                    KVTransferConfig(
                        kv_connector="MooncakeConnectorV2",
                        kv_role="kv_consumer",
                        kv_connector_extra_config={"transfer_backend": transfer_backend},
                    ),
                    enable_prefix_caching=enable_prefix_caching,
                )
                with (
                    patch.object(platform, "init_ascend_config", return_value=ascend_config),
                    patch.object(platform, "_fix_incompatible_config"),
                    patch("vllm_ascend.feature_validation.enable_sp", return_value=False),
                ):
                    self.platform.check_and_update_config(pd_cfg)
                    self.platform.check_and_update_config(pd_cfg)

                extra = pd_cfg.kv_transfer_config.kv_connector_extra_config
                names = [c["kv_connector"] for c in extra["connectors"]]
                self.assertEqual(names, expected_names)
                if transfer_backend == "memfabric":
                    validate_hisparse_pd_order(pd_cfg)

    def test_check_ascend_config_finegrained_tp_requires_offload_connector(self):
        from vllm_ascend.feature_validation import _validate_finegrained_tp_config

        for field in (
            "oproj_tensor_parallel_size",
            "mlp_tensor_parallel_size",
            "shared_expert_tensor_parallel_size",
            "qkv_iproj_tensor_parallel_size",
            "gproj_tensor_parallel_size",
        ):
            with self.subTest(field=field):
                vllm_config = TestNPUPlatform.mock_vllm_config()
                ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                if field == "qkv_iproj_tensor_parallel_size":
                    vllm_config.model_config.hf_text_config = SimpleNamespace(
                        model_type="kimi_linear", linear_attn_config={"num_heads": 4}
                    )
                setattr(ascend_config.finegrained_tp_config, field, 2)

                # No connector: every real DP-axis split must fail closed.
                with pytest.raises(AssertionError, match="PreemptOffloadConnector"):
                    _validate_finegrained_tp_config(vllm_config, ascend_config)

                # Size 1 exchanges nothing across ranks and stays exempt.
                setattr(ascend_config.finegrained_tp_config, field, 1)
                _validate_finegrained_tp_config(vllm_config, ascend_config)

    def test_glm_qkv_tp_does_not_require_graph_offload(self):
        from vllm_ascend.feature_validation import _validate_finegrained_tp_config

        vc = self.mock_vllm_config()
        vc.model_config.hf_text_config = SimpleNamespace(model_type="glm5_next")
        ascend = self.mock_vllm_ascend_config()
        ascend.finegrained_tp_config.qkv_iproj_tensor_parallel_size = 2
        _validate_finegrained_tp_config(vc, ascend)

    def test_apply_config_platform_defaults_skips_when_scheduler_max_num_seqs_is_missing(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.compilation_config.max_cudagraph_capture_size = None
        vllm_config.compilation_config.cudagraph_capture_sizes = None

        self.platform.apply_config_platform_defaults(vllm_config)

        self.assertIsNone(vllm_config.compilation_config.max_cudagraph_capture_size)

    @patch("vllm_ascend.platform.refresh_block_size")
    @patch("vllm_ascend.platform.get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A3))
    @patch("vllm_ascend.feature_validation.enable_sp", return_value=False)
    @patch("vllm_ascend.platform.init_ascend_config")
    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    def test_check_and_update_config_preserves_platform_default_max_input(
        self,
        mock_auto_detect,
        mock_init_ascend,
        _mock_enable_sp,
        _mock_device_type,
        _mock_refresh_block_size,
    ):
        ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
        mock_init_ascend.return_value = ascend_config
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.additional_config = {}
        vllm_config.scheduler_config.max_num_seqs = 77
        vllm_config.scheduler_config.max_num_batched_tokens = 1024
        vllm_config.compilation_config = CompilationConfig(
            mode=CompilationMode.DYNAMO_TRACE_ONCE,
            cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY,
        )
        vllm_config.uniform_decode_query_len = 1
        vllm_config.num_speculative_tokens = 0
        vllm_config.lora_config = None
        vllm_config.model_config.enforce_eager = False
        vllm_config.model_config.enable_sleep_mode = True
        vllm_config.model_config.is_encoder_decoder = False
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        vllm_config.parallel_config.worker_cls = "manual"
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
        vllm_config.cache_config.block_size = 1

        self.platform.apply_config_platform_defaults(vllm_config)
        vllm_config._set_cudagraph_sizes = lambda: VllmConfig._set_cudagraph_sizes(vllm_config)
        vllm_config._set_cudagraph_sizes()

        with patch("vllm_ascend.platform._setup_compile_backend", wraps=_setup_compile_backend):
            self.platform.check_and_update_config(vllm_config)

        self.assertEqual(
            vllm_config.compilation_config.cudagraph_capture_sizes,
            [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 72, 77],
        )
        self.assertEqual(vllm_config.compilation_config.max_cudagraph_capture_size, 77)
        dispatcher = CudagraphDispatcher(vllm_config)
        dispatcher.initialize_cudagraph_keys(CUDAGraphMode.FULL_DECODE_ONLY)
        self.assertEqual(dispatcher.dispatch(77, uniform_decode=True)[0], CUDAGraphMode.FULL)

    @patch("vllm_ascend.platform.refresh_block_size")
    @patch("vllm_ascend.platform.get_current_hardware_profile", return_value=get_hardware_profile(AscendDeviceType.A3))
    @patch("vllm_ascend.feature_validation.enable_sp", return_value=True)
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    def test_check_and_update_config_skips_sp_capture_sizes_without_cudagraph(
        self,
        mock_auto_detect,
        mock_init_ascend,
        _mock_enable_sp,
        _mock_device_type,
        _mock_refresh_block_size,
    ):
        mock_init_ascend.return_value = TestNPUPlatform.mock_vllm_ascend_config()
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.compilation_config.mode = CompilationMode.NONE
        vllm_config.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        vllm_config.compilation_config.cudagraph_capture_sizes = []
        vllm_config.compilation_config.custom_ops = []
        vllm_config.compilation_config.splitting_ops = []
        vllm_config.model_config.enforce_eager = False
        vllm_config.model_config.enable_sleep_mode = True
        vllm_config.model_config.is_encoder_decoder = False
        vllm_config.parallel_config.tensor_parallel_size = 16
        vllm_config.parallel_config.worker_cls = "manual"
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
        vllm_config.cache_config.block_size = 1
        vllm_config._set_cudagraph_sizes = MagicMock()
        vllm_config.update_sizes_for_sequence_parallelism = MagicMock(return_value=[])

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        self.platform.check_and_update_config(vllm_config)

        vllm_config.update_sizes_for_sequence_parallelism.assert_not_called()

    def test_setup_compile_backend_preserves_static_kernel_with_breakable_graphs(self):
        cases = [
            (True, CUDAGraphMode.FULL_AND_PIECEWISE, CompilationMode.NONE, True),
            (True, CUDAGraphMode.NONE, CompilationMode.NONE, False),
            (False, CUDAGraphMode.FULL_DECODE_ONLY, CompilationMode.NONE, True),
        ]
        for breakable, graph_mode, mode, expected_static in cases:
            with self.subTest(breakable=breakable, graph_mode=graph_mode):
                config = self.mock_vllm_config()
                config.compilation_config.mode = mode
                config.compilation_config.cudagraph_mode = graph_mode
                config.compilation_config.use_breakable_cudagraph = breakable
                config.model_config.enforce_eager = False
                config.additional_config = {
                    "ascend_compilation_config": {
                        "enable_npugraph_ex": not breakable,
                        "enable_static_kernel": True,
                        "enable_super_kernel": True,
                    }
                }

                with (
                    patch("vllm.envs.VLLM_USE_BREAKABLE_CUDAGRAPH", breakable),
                    patch("vllm_ascend.platform.logger.warning_once") as mock_warning_once,
                ):
                    _setup_compile_backend(config, compile_backend="test_backend")

                resolved = config.additional_config["ascend_compilation_config"]
                self.assertEqual(config.compilation_config.mode, mode)
                self.assertEqual(resolved["enable_static_kernel"], expected_static)
                self.assertEqual(resolved["enable_super_kernel"], expected_static)
                mock_warning_once.assert_not_called()

    def test_get_device_capability(self):
        self.assertIsNone(self.platform.get_device_capability(device_id=0))

    def test_get_device_total_memory_before_npu_init(self):
        mock_npu = MagicMock()
        mock_npu.is_initialized.return_value = False
        with (
            patch.object(torch, "npu", mock_npu, create=True),
            pytest.raises(NotImplementedError),
        ):
            self.platform.get_device_total_memory(device_id=0)
        mock_npu.is_initialized.assert_called_once_with()
        mock_npu.mem_get_info.assert_not_called()

    def test_get_device_total_memory_after_npu_init(self):
        mock_npu = MagicMock()
        mock_npu.is_initialized.return_value = True
        mock_npu.mem_get_info.return_value = (8 << 30, 16 << 30)
        with patch.object(torch, "npu", mock_npu, create=True):
            total_memory = self.platform.get_device_total_memory(device_id=1)
        self.assertEqual(total_memory, 16 << 30)
        mock_npu.is_initialized.assert_called_once_with()
        mock_npu.mem_get_info.assert_called_once_with(1)

    def test_set_additional_forward_context_v2_includes_required_moe_fields(self):
        from vllm_ascend.ops.fused_moe.moe_comm_method import FusedMC2CommImpl
        from vllm_ascend.ops.fused_moe.token_dispatcher import TokenDispatcherWithMC2

        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.parallel_config.prefill_context_parallel_size = 2
        dummy_comm_method = object.__new__(FusedMC2CommImpl)
        dummy_comm_method.enable_fused_mc2 = 1
        dummy_comm_method.token_dispatcher = object.__new__(TokenDispatcherWithMC2)
        output = torch.empty(1)
        dummy_comm_method._apply_cann_mega_moe = MagicMock(return_value=(output, None))

        with (
            patch("vllm_ascend.platform.envs_vllm.VLLM_USE_V2_MODEL_RUNNER", True, create=True),
            patch("vllm_ascend.platform.is_moe_model", return_value=True),
            patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=4),
            patch("vllm.distributed.get_dp_group", return_value=MagicMock(world_size=1)),
            patch("vllm_ascend.ascend_forward_context.select_moe_comm_method", return_value=MoECommType.FUSED_MC2),
            patch("vllm_ascend.ascend_forward_context.should_run_megamoe_for_batch", return_value=True),
            patch("vllm_ascend.ascend_forward_context._is_decode_only_node", return_value=False),
            patch("vllm_ascend.ascend_forward_context.get_mc2_mask", return_value=None),
            patch("vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method", return_value=dummy_comm_method),
        ):
            kwargs = self.platform.set_additional_forward_context(
                attn_metadata=None,
                vllm_config=vllm_config,
                dp_metadata=None,
                num_tokens=5,
            )

        self.assertFalse(kwargs["in_profile_run"])
        self.assertEqual(kwargs["padded_num_tokens"], 8)
        self.assertEqual(kwargs["max_tokens_across_pcp"], 5)
        self.assertIs(kwargs["moe_comm_method"], dummy_comm_method)
        self.assertEqual(kwargs["dynamic_mx_quant_scale_alg"], 0)

        # Missing V2 extras previously sent MXFP weights to the legacy INT
        # dispatch/FFN/combine branch, which requires scale-bias tensors.
        fused_input = SimpleNamespace(weights=SimpleNamespace(w1_scale_bias=None, w2_scale_bias=None))
        with (
            patch(
                "vllm_ascend.ascend_forward_context.get_forward_context",
                return_value=SimpleNamespace(additional_kwargs=kwargs),
            ),
        ):
            result = dummy_comm_method.fused_experts(fused_input)
        self.assertIs(result.routed_out, output)
        dummy_comm_method._apply_cann_mega_moe.assert_called_once_with(
            fused_input, fused_input.weights, is_decode_only_node=False
        )

    def test_v2_draft_context_selects_moe_route_from_dp_max_and_draft_quantization(self):
        from vllm_ascend.device.hardware_profile import MoECommPolicy

        target_config = TestNPUPlatform.mock_vllm_config()
        target_config.model_config.hf_config = None
        target_config.parallel_config.prefill_context_parallel_size = 1
        target_config.parallel_config.tensor_parallel_size = 2
        target_config.parallel_config.enable_expert_parallel = True
        target_config.lora_config = None
        draft_model = SimpleNamespace(hf_text_config=SimpleNamespace(num_experts_per_tok=4))
        draft_config = SimpleNamespace(
            speculative_config=SimpleNamespace(draft_model_config=draft_model),
            parallel_config=SimpleNamespace(
                tensor_parallel_size=1, enable_expert_parallel=True, world_size_across_dp=8, pipeline_parallel_size=1
            ),
        )
        comm_methods = {route: object() for route in MoECommType}

        def build_context(dp_max):
            return self.platform.set_additional_forward_context(
                attn_metadata=None,
                vllm_config=target_config,
                dp_metadata=SimpleNamespace(num_tokens_across_dp_cpu=torch.tensor([8, dp_max])),
                num_tokens=8,
            )

        with (
            patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=2),
            patch("vllm.distributed.get_dp_group", return_value=SimpleNamespace(world_size=2)),
            patch("vllm_ascend.platform.is_moe_model", return_value=True),
            patch("vllm_ascend.ascend_forward_context.is_moe_model", return_value=True),
            patch("vllm_ascend.ascend_forward_context.is_drafter_moe_model", return_value=True),
            patch("vllm_ascend.ascend_forward_context.get_ep_group", return_value=SimpleNamespace(world_size=8)),
            patch(
                "vllm_ascend.ascend_forward_context.get_ascend_config", return_value=SimpleNamespace(enable_fused_mc2=1)
            ),
            patch("vllm_ascend.ascend_forward_context.get_ascend_device_type", return_value=AscendDeviceType.A5),
            patch(
                "vllm_ascend.ascend_forward_context.get_current_hardware_profile",
                return_value=SimpleNamespace(
                    moe_comm_policy=MoECommPolicy.CAPACITY_AND_WORLD_SIZE, supports=lambda _: True
                ),
            ),
            patch("vllm_ascend.ascend_forward_context.is_mega_moe_supported", return_value=True),
            patch("vllm_ascend.ascend_forward_context._mc2_tokens_capacity", 1024),
            patch("vllm_ascend.ascend_forward_context.get_mc2_mask", return_value=None),
            patch("vllm_ascend.ascend_forward_context.use_cann_megamoe", return_value=True),
            patch("vllm_ascend.quantization.utils.get_dynamic_mx_quant_scale_alg", return_value=0),
            patch(
                "vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method", side_effect=comm_methods.__getitem__
            ),
        ):
            target_context = build_context(513)
            self.assertIs(target_context["moe_comm_type"], MoECommType.FUSED_MC2)
            self.assertNotIn("draft_moe_comm_types", target_context)
            with mrv2_draft_routing_context(draft_config):
                for quant_type, dp_max, expected in (
                    (QuantType.NONE, 512, MoECommType.MC2),
                    (QuantType.NONE, 513, MoECommType.ALLTOALL),
                    (QuantType.W8A8MXFP, 513, MoECommType.FUSED_MC2),
                ):
                    with self.subTest(quant_type=quant_type, dp_max=dp_max):
                        draft_model.draft_moe_quant_type = quant_type
                        context = build_context(dp_max)
                        self.assertIs(context["moe_comm_type"], expected)
                        self.assertIs(context["moe_comm_method"], comm_methods[expected])
                        self.assertNotIn("draft_moe_comm_types", context)
                draft_model.draft_moe_quant_types = {"quantized": QuantType.W8A8MXFP, "bf16": QuantType.NONE}
                self.assertEqual(
                    build_context(513)["draft_moe_comm_types"],
                    {"quantized": MoECommType.FUSED_MC2, "bf16": MoECommType.ALLTOALL},
                )
            self.assertIs(build_context(513)["moe_comm_type"], MoECommType.FUSED_MC2)

    def test_set_additional_forward_context_v2_without_tp_falls_back(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()

        with (
            patch(
                "vllm_ascend.quantization.utils.get_dynamic_mx_quant_scale_alg",
                return_value=1,
            ),
            patch(
                "vllm.distributed.get_tensor_model_parallel_world_size",
                side_effect=AssertionError("tensor model parallel group is not initialized"),
            ),
        ):
            kwargs = self.platform.set_additional_forward_context(
                attn_metadata=None,
                vllm_config=vllm_config,
                dp_metadata=None,
                num_tokens=5,
            )

        self.assertEqual(kwargs, {"dynamic_mx_quant_scale_alg": 1})

    def test_set_additional_forward_context_v1_includes_dynamic_mx_scale_alg(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()

        with patch(
            "vllm_ascend.quantization.utils.get_dynamic_mx_quant_scale_alg",
            return_value=1,
        ):
            kwargs = self.platform.set_additional_forward_context(
                attn_metadata=None,
                vllm_config=vllm_config,
                dp_metadata=None,
                num_tokens=5,
            )

        self.assertEqual(kwargs, {"dynamic_mx_quant_scale_alg": 1})

    def test_set_additional_forward_context_reads_v2_profile_override(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()

        with (
            patch("vllm_ascend.platform.envs_vllm.VLLM_USE_V2_MODEL_RUNNER", True, create=True),
            patch("vllm_ascend.platform.is_moe_model", return_value=True),
            patch("vllm.distributed.get_tensor_model_parallel_world_size", return_value=2),
            patch("vllm.distributed.get_dp_group", return_value=MagicMock(world_size=1)),
            patch("vllm_ascend.ascend_forward_context.select_moe_comm_method", return_value=MoECommType.ALLGATHER),
            patch("vllm_ascend.ascend_forward_context.get_mc2_mask", return_value=None),
            patch("vllm_ascend.ascend_forward_context.use_cann_megamoe", return_value=False),
            patch("vllm_ascend.ascend_forward_context._is_decode_only_node", return_value=False),
            patch("vllm_ascend.ops.fused_moe.moe_comm_method.get_moe_comm_method", return_value=object()),
            override_mrv2_in_profile_run(True),
        ):
            kwargs = self.platform.set_additional_forward_context(
                attn_metadata=None,
                vllm_config=vllm_config,
                dp_metadata=None,
                num_tokens=4,
            )

        self.assertTrue(kwargs["in_profile_run"])

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_enforce_eager_mode(
        self, mock_init_recompute, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_init_ascend.return_value = TestNPUPlatform.mock_vllm_ascend_config()
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.model_config.enforce_eager = True
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        mock_init_recompute.return_value = MagicMock()

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        with (
            self.assertLogs(logger="vllm", level="INFO") as cm,
            patch.object(platform, "_fix_incompatible_config"),
        ):
            self.platform.check_and_update_config(vllm_config)

        self.assertTrue(
            any("Compilation disabled, using eager mode by default" in log for log in cm.output),
            cm.output,
        )

        self.assertEqual(
            vllm_config.compilation_config.mode,
            CompilationMode.NONE,
        )

        self.assertEqual(
            vllm_config.compilation_config.cudagraph_mode,
            CUDAGraphMode.NONE,
        )

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_unsupported_compilation_level(
        self, mock_init_recompute, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_init_ascend.return_value = TestNPUPlatform.mock_vllm_ascend_config()
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.model_config.enforce_eager = False
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        mock_init_recompute.return_value = MagicMock()

        vllm_config.compilation_config.mode = CompilationMode.DYNAMO_TRACE_ONCE

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        with (
            self.assertLogs(logger="vllm", level="WARNING") as cm,
            patch.object(platform, "_fix_incompatible_config"),
        ):
            self.platform.check_and_update_config(vllm_config)

            self.assertTrue("NPU does not support" in cm.output[0])

            self.assertEqual(
                vllm_config.compilation_config.mode,
                CompilationMode.NONE,
            )
            self.assertEqual(
                vllm_config.compilation_config.cudagraph_mode,
                CUDAGraphMode.NONE,
            )

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_cache_config_block_size(
        self, mock_init_recompute, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_init_ascend.return_value = TestNPUPlatform.mock_vllm_ascend_config()
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.cache_config.block_size = None
        vllm_config.cache_config.enable_prefix_caching = True
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        mock_init_recompute.return_value = MagicMock()

        from vllm_ascend import platform

        importlib.reload(platform)

        self.platform.check_and_update_config(vllm_config)

        self.assertEqual(vllm_config.cache_config.block_size, 128)

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_recompute_scheduler_rejects_pd_mixed_no_kv_transfer(
        self, mock_init_recompute, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
        mock_ascend_config.scheduler_config.recompute_scheduler_enable = True
        mock_init_ascend.return_value = mock_ascend_config

        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.kv_transfer_config = None
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        mock_init_recompute.return_value = MagicMock()

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        with (
            pytest.raises(ValueError, match=r"recompute_scheduler_enable.*PD-disaggregated.*PD-mixed"),
            patch.object(platform, "_fix_incompatible_config"),
        ):
            self.platform.check_and_update_config(vllm_config)

        mock_init_recompute.assert_not_called()

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_recompute_scheduler_rejects_pd_mixed_kv_both(
        self, mock_init_recompute, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
        mock_ascend_config.scheduler_config.recompute_scheduler_enable = True
        mock_init_ascend.return_value = mock_ascend_config

        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.kv_transfer_config = MagicMock(kv_role="kv_both", engine_id="engine0")
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        mock_init_recompute.return_value = MagicMock()

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        with (
            pytest.raises(ValueError, match=r"recompute_scheduler_enable.*PD-disaggregated.*PD-mixed"),
            patch.object(platform, "_fix_incompatible_config"),
        ):
            self.platform.check_and_update_config(vllm_config)

        mock_init_recompute.assert_not_called()

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_recompute_scheduler_warns_and_disables_kv_producer(
        self, mock_init_recompute, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
        mock_ascend_config.scheduler_config.recompute_scheduler_enable = True
        mock_init_ascend.return_value = mock_ascend_config

        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.kv_transfer_config = MagicMock(kv_role="kv_producer", engine_id="engine0")
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        scheduler_config = MagicMock(max_num_batched_tokens=4096, max_num_scheduled_tokens=None)
        vllm_config.scheduler_config = scheduler_config
        mock_init_recompute.return_value = MagicMock()

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        with (
            patch.object(platform, "_fix_incompatible_config"),
            patch.object(platform.logger, "warning") as mock_warning,
        ):
            self.platform.check_and_update_config(vllm_config)

        mock_init_recompute.assert_not_called()
        self.assertFalse(vllm_config.additional_config["scheduler_config"]["recompute_scheduler_enable"])
        self.assertIs(vllm_config.scheduler_config, scheduler_config)
        mock_warning.assert_called_once()
        self.assertIn(
            "recompute_scheduler_enable is ignored on PD-disaggregated P nodes",
            mock_warning.call_args.args[0],
        )

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_recompute_scheduler_accepts_kv_consumer(
        self, mock_init_recompute, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
        mock_ascend_config.scheduler_config.recompute_scheduler_enable = True
        mock_init_ascend.return_value = mock_ascend_config

        recompute_scheduler_config = MagicMock(max_num_batched_tokens=4096, max_num_scheduled_tokens=None)
        mock_init_recompute.return_value = recompute_scheduler_config

        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.kv_transfer_config = MagicMock(kv_role="kv_consumer", engine_id="engine0")
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
        vllm_config.cache_config.block_size = 1
        vllm_config.scheduler_config.async_scheduling = False

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        with patch.object(platform, "_fix_incompatible_config"):
            self.platform.check_and_update_config(vllm_config)

        mock_init_recompute.assert_called_once_with(vllm_config)
        self.assertIs(vllm_config.scheduler_config, recompute_scheduler_config)
        self.assertEqual(
            recompute_scheduler_config.scheduler_cls,
            "vllm_ascend.core.recompute_scheduler.RecomputeScheduler",
        )

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch("vllm_ascend.utils.get_ascend_device_type", return_value=AscendDeviceType.A3)
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_selects_dyntra_lb_recompute_scheduler(
        self,
        mock_init_recompute,
        mock_init_ascend,
        mock_soc_version,
        mock_auto_detect,
    ):
        cases = (
            (
                False,
                "vllm_ascend.core.recompute_scheduler.DyntraLBRecomputeScheduler",
            ),
            (
                True,
                "vllm_ascend.core.recompute_scheduler.AsyncDyntraLBRecomputeScheduler",
            ),
        )
        for async_scheduling, expected_scheduler_cls in cases:
            with self.subTest(async_scheduling=async_scheduling):
                mock_init_recompute.reset_mock()
                mock_init_ascend.reset_mock()

                mock_ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                mock_ascend_config.scheduler_config.recompute_scheduler_enable = True
                mock_ascend_config.scheduler_config.dyntra_lb_config.enabled = True
                mock_init_ascend.return_value = mock_ascend_config

                recompute_scheduler_config = MagicMock(max_num_batched_tokens=4096, max_num_scheduled_tokens=None)
                mock_init_recompute.return_value = recompute_scheduler_config

                vllm_config = TestNPUPlatform.mock_vllm_config()
                vllm_config.scheduler_config.async_scheduling = async_scheduling
                vllm_config.kv_transfer_config = MagicMock(kv_role="kv_consumer", engine_id="engine0")
                vllm_config.parallel_config.data_parallel_size = 2
                vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
                vllm_config.cache_config.block_size = 1

                from vllm_ascend import platform

                importlib.reload(platform)
                self.platform = platform.NPUPlatform()

                with patch.object(platform, "_fix_incompatible_config"):
                    self.platform.check_and_update_config(vllm_config)

                mock_init_recompute.assert_called_once_with(vllm_config)
                self.assertIs(vllm_config.scheduler_config, recompute_scheduler_config)
                self.assertEqual(recompute_scheduler_config.scheduler_cls, expected_scheduler_cls)
                self.assertTrue(mock_ascend_config.scheduler_config.recompute_scheduler_enable)
                self.assertTrue(mock_ascend_config.scheduler_config.dyntra_lb_config.enabled)

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    def test_check_and_update_config_short_request_first_rejects_unsupported_combinations(
        self, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        cases = [
            (
                "priority",
                lambda config, ascend: setattr(config.scheduler_config, "policy", "priority"),
                "policy='fcfs'",
            ),
            (
                "batch_job",
                lambda config, ascend: setattr(ascend.scheduler_config.batch_job_sched_config, "enabled", True),
                "batch_job_sched_config",
            ),
            (
                "kv_consumer",
                lambda config, ascend: setattr(
                    config, "kv_transfer_config", MagicMock(kv_role="kv_consumer", engine_id="engine0")
                ),
                "PD-disaggregated D nodes",
            ),
        ]
        for name, configure, message in cases:
            with self.subTest(name=name):
                ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                ascend_config.scheduler_config.short_request_first_config.enabled = True
                vllm_config = TestNPUPlatform.mock_vllm_config()
                vllm_config.kv_transfer_config = None
                configure(vllm_config, ascend_config)
                mock_init_ascend.return_value = ascend_config

                with (
                    pytest.raises(ValueError, match=message),
                    patch.object(platform, "_fix_incompatible_config"),
                ):
                    self.platform.check_and_update_config(vllm_config)

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    def test_check_and_update_config_short_request_first_selects_sync_scheduler(
        self, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        for kv_role in (None, "kv_producer", "kv_both"):
            with self.subTest(kv_role=kv_role):
                ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                ascend_config.scheduler_config.short_request_first_config.enabled = True
                mock_init_ascend.return_value = ascend_config
                vllm_config = TestNPUPlatform.mock_vllm_config()
                vllm_config.kv_transfer_config = (
                    None if kv_role is None else MagicMock(kv_role=kv_role, engine_id="engine0")
                )

                with patch.object(platform, "_fix_incompatible_config"):
                    self.platform.check_and_update_config(vllm_config)

                self.assertEqual(
                    vllm_config.scheduler_config.scheduler_cls,
                    "vllm_ascend.core.short_request_first_scheduler.ShortRequestFirstScheduler",
                )

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    def test_check_and_update_config_short_request_first_accepts_default_scheduler_classes(
        self, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()
        for async_scheduling, default_cls, srf_cls in (
            (False, Scheduler, ShortRequestFirstScheduler),
            (True, AsyncScheduler, ShortRequestFirstAsyncScheduler),
        ):
            expected_scheduler_cls = f"{srf_cls.__module__}.{srf_cls.__qualname__}"
            default_path = f"{default_cls.__module__}.{default_cls.__qualname__}"
            for scheduler_cls in (None, default_path, default_cls, expected_scheduler_cls, srf_cls):
                with self.subTest(async_scheduling=async_scheduling, scheduler_cls=scheduler_cls):
                    ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                    ascend_config.scheduler_config.short_request_first_config.enabled = True
                    mock_init_ascend.return_value = ascend_config
                    vllm_config = TestNPUPlatform.mock_vllm_config()
                    vllm_config.scheduler_config.async_scheduling = async_scheduling
                    vllm_config.scheduler_config.scheduler_cls = scheduler_cls
                    vllm_config.kv_transfer_config = None

                    with patch.object(platform, "_fix_incompatible_config"):
                        self.platform.check_and_update_config(vllm_config)
                        self.platform.check_and_update_config(vllm_config)

                    self.assertEqual(vllm_config.scheduler_config.scheduler_cls, expected_scheduler_cls)

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    def test_check_and_update_config_short_request_first_rejects_custom_scheduler_without_overwriting(
        self, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        from vllm_ascend import platform

        class CustomScheduler:
            pass

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()
        for scheduler_cls in ("custom.CustomScheduler", CustomScheduler):
            for async_scheduling, enabled in product((False, True), repeat=2):
                with self.subTest(scheduler_cls=scheduler_cls, async_scheduling=async_scheduling, enabled=enabled):
                    ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                    ascend_config.scheduler_config.short_request_first_config.enabled = enabled
                    mock_init_ascend.return_value = ascend_config
                    vllm_config = TestNPUPlatform.mock_vllm_config()
                    vllm_config.scheduler_config.async_scheduling = async_scheduling
                    vllm_config.scheduler_config.scheduler_cls = scheduler_cls
                    vllm_config.kv_transfer_config = None

                    with patch.object(platform, "_fix_incompatible_config"):
                        if enabled:
                            with pytest.raises(ValueError, match="ShortRequestFirst.*custom scheduler_cls"):
                                self.platform.check_and_update_config(vllm_config)
                        else:
                            self.platform.check_and_update_config(vllm_config)

                    self.assertIs(vllm_config.scheduler_config.scheduler_cls, scheduler_cls)

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    def test_check_and_update_config_short_request_first_preserves_diffusion_scheduler_selection(
        self, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()
        for async_scheduling, enabled in product((False, True), repeat=2):
            with self.subTest(async_scheduling=async_scheduling, enabled=enabled):
                ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                ascend_config.scheduler_config.short_request_first_config.enabled = enabled
                mock_init_ascend.return_value = ascend_config
                vllm_config = TestNPUPlatform.mock_vllm_config()
                vllm_config.scheduler_config.async_scheduling = async_scheduling
                vllm_config.diffusion_config = SimpleNamespace()
                vllm_config.kv_transfer_config = None

                with patch.object(platform, "_fix_incompatible_config"):
                    if enabled:
                        with pytest.raises(ValueError, match="ShortRequestFirst.*diffusion_config"):
                            self.platform.check_and_update_config(vllm_config)
                    else:
                        self.platform.check_and_update_config(vllm_config)

                # Upstream selects the diffusion scheduler after this platform hook.
                self.assertIsNone(vllm_config.scheduler_config.scheduler_cls)

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    def test_check_and_update_config_short_request_first_selects_async_scheduler(
        self, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        for kv_role in (None, "kv_producer", "kv_both"):
            with self.subTest(kv_role=kv_role):
                ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                ascend_config.scheduler_config.short_request_first_config.enabled = True
                mock_init_ascend.return_value = ascend_config
                vllm_config = TestNPUPlatform.mock_vllm_config()
                vllm_config.scheduler_config.async_scheduling = True
                vllm_config.kv_transfer_config = (
                    None if kv_role is None else MagicMock(kv_role=kv_role, engine_id="engine0")
                )

                with patch.object(platform, "_fix_incompatible_config"):
                    self.platform.check_and_update_config(vllm_config)

                self.assertEqual(
                    vllm_config.scheduler_config.scheduler_cls,
                    "vllm_ascend.core.short_request_first_scheduler.ShortRequestFirstAsyncScheduler",
                )

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_short_request_first_survives_p_recompute_disable(
        self, mock_init_recompute, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()
        cases = [
            (False, "vllm_ascend.core.short_request_first_scheduler.ShortRequestFirstScheduler"),
            (True, "vllm_ascend.core.short_request_first_scheduler.ShortRequestFirstAsyncScheduler"),
        ]
        for async_scheduling, expected_scheduler_cls in cases:
            with self.subTest(async_scheduling=async_scheduling):
                ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                ascend_config.scheduler_config.short_request_first_config.enabled = True
                ascend_config.scheduler_config.recompute_scheduler_enable = True
                mock_init_ascend.return_value = ascend_config
                vllm_config = TestNPUPlatform.mock_vllm_config()
                vllm_config.scheduler_config.async_scheduling = async_scheduling
                vllm_config.kv_transfer_config = MagicMock(kv_role="kv_producer", engine_id="engine0")

                with (
                    patch.object(platform, "_fix_incompatible_config"),
                    patch.object(platform.logger, "warning") as mock_warning,
                ):
                    self.platform.check_and_update_config(vllm_config)

                mock_init_recompute.assert_not_called()
                self.assertFalse(vllm_config.additional_config["scheduler_config"]["recompute_scheduler_enable"])
                self.assertTrue(ascend_config.scheduler_config.short_request_first_config.enabled)
                self.assertEqual(vllm_config.scheduler_config.scheduler_cls, expected_scheduler_cls)
                self.assertIn("recompute_scheduler_enable is ignored", mock_warning.call_args.args[0])

    def test_validate_kv_load_failure_policy_rejects_hybrid_recompute(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.model_config.is_hybrid = True
        vllm_config.kv_transfer_config = MagicMock(kv_load_failure_policy="recompute")

        with pytest.raises(AssertionError, match="Hybrid models do not support recompute mode kv load failure policy"):
            _validate_kv_load_failure_policy(vllm_config)

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    def test_check_and_update_config_selects_dyntra_lb_scheduler(
        self, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
        mock_ascend_config.scheduler_config.dyntra_lb_config.enabled = True
        mock_init_ascend.return_value = mock_ascend_config

        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.kv_transfer_config = MagicMock(kv_role="kv_consumer", engine_id="engine0")
        vllm_config.parallel_config.data_parallel_size = 2
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
        vllm_config.cache_config.block_size = 1
        vllm_config.scheduler_config.async_scheduling = False

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        with (
            patch.object(platform, "_fix_incompatible_config"),
            patch("vllm_ascend.logger.configure_ascend_file_logging"),
        ):
            self.platform.check_and_update_config(vllm_config)

        self.assertEqual(
            vllm_config.scheduler_config.scheduler_cls,
            "vllm_ascend.core.dyntra_lb_scheduler.DyntraLBScheduler",
        )

    def test_get_dyntra_lb_scheduler_cls(self):
        from vllm_ascend import platform

        cases = (
            (
                False,
                "vllm_ascend.core.dyntra_lb_scheduler.DyntraLBScheduler",
            ),
            (
                True,
                "vllm_ascend.core.dyntra_lb_scheduler.AsyncDyntraLBScheduler",
            ),
        )
        for async_scheduling, expected_scheduler_cls in cases:
            with self.subTest(async_scheduling=async_scheduling):
                self.assertEqual(
                    platform._get_dyntra_lb_scheduler_cls(async_scheduling=async_scheduling),
                    expected_scheduler_cls,
                )

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch("vllm_ascend.utils.get_ascend_device_type", return_value=AscendDeviceType.A3)
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    def test_check_and_update_config_rejects_dyntra_lb_outside_disaggregated_d_node(
        self, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        for kv_role in (None, "kv_both", "kv_producer"):
            with self.subTest(kv_role=kv_role):
                mock_init_ascend.reset_mock()

                mock_ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
                mock_ascend_config.scheduler_config.dyntra_lb_config.enabled = True
                mock_init_ascend.return_value = mock_ascend_config

                vllm_config = TestNPUPlatform.mock_vllm_config()
                vllm_config.kv_transfer_config = (
                    None if kv_role is None else MagicMock(kv_role=kv_role, engine_id="engine0")
                )
                vllm_config.parallel_config.data_parallel_size = 2
                vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
                vllm_config.cache_config.block_size = 1

                from vllm_ascend import platform

                importlib.reload(platform)
                self.platform = platform.NPUPlatform()

                with (
                    pytest.raises(
                        ValueError,
                        match=r"DyntraLB is only supported on PD-disaggregated D nodes",
                    ),
                    patch.object(platform, "_fix_incompatible_config"),
                ):
                    self.platform.check_and_update_config(vllm_config)

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch("vllm_ascend.utils.get_ascend_device_type", return_value=AscendDeviceType.A3)
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    def test_check_and_update_config_rejects_multinode_dyntra_lb_decoder(
        self, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
        mock_ascend_config.scheduler_config.dyntra_lb_config.enabled = True
        mock_init_ascend.return_value = mock_ascend_config

        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.kv_transfer_config = MagicMock(kv_role="kv_consumer", engine_id="engine0")
        vllm_config.parallel_config.data_parallel_size = 2
        vllm_config.parallel_config.nnodes_within_dp = 2
        vllm_config.parallel_config.cp_kv_cache_interleave_size = 1
        vllm_config.cache_config.block_size = 1

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform = platform.NPUPlatform()

        with (
            pytest.raises(
                ValueError,
                match=r"DyntraLB only supports decoder instances.*single node",
            ),
            patch.object(platform, "_fix_incompatible_config"),
        ):
            self.platform.check_and_update_config(vllm_config)

    def test_update_block_size_for_backend_preserves_hybrid_block_size(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.model_config.is_hybrid = True
        vllm_config.cache_config.block_size = 1024
        vllm_config.cache_config.user_specified_block_size = False

        self.platform.update_block_size_for_backend(vllm_config)

        self.assertEqual(vllm_config.cache_config.block_size, 1024)

    def test_update_block_size_for_backend_preserves_user_block_size(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.model_config.is_hybrid = False
        vllm_config.cache_config.block_size = 512
        vllm_config.cache_config.user_specified_block_size = True

        self.platform.update_block_size_for_backend(vllm_config)

        self.assertEqual(vllm_config.cache_config.block_size, 512)

    def _run_hook_with_derived_size(self, model_type: str, block_size: int, derived: int):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.model_config.hf_config.model_type = model_type
        vllm_config.cache_config.block_size = block_size
        vllm_config.cache_config.enable_prefix_caching = True

        def write_derived_size(cls, config):
            config.cache_config.block_size = derived

        with patch.object(Platform, "update_block_size_for_backend", classmethod(write_derived_size)):
            self.platform.update_block_size_for_backend(vllm_config)

        return vllm_config.cache_config.block_size

    def test_update_block_size_for_backend_leaves_dsv4_alone(self):
        for block_size in (32, 64, 128):
            with self.subTest(block_size=block_size):
                vllm_config = TestNPUPlatform.mock_vllm_config()
                vllm_config.model_config.hf_config.model_type = "deepseek_v4"
                vllm_config.cache_config.block_size = block_size

                with patch.object(Platform, "update_block_size_for_backend") as parent_hook:
                    self.platform.update_block_size_for_backend(vllm_config)

                parent_hook.assert_not_called()
                self.assertEqual(vllm_config.cache_config.block_size, block_size)

    def test_update_block_size_for_backend_leaves_dsv41_alone(self):
        """DeepSeek V4.1 must keep the block size its cache was built with.

        The V4.1 cache backend does not override
        get_supported_kernel_block_sizes(), so the parent's Phase 1 would replace
        the size settled before the model was constructed with the default 16,
        while the allocated cache keeps the settled size.
        AscendDSAV41MetadataBuilder then rebuilds the V4.1 MLA spec from the
        worker's current cache_config.block_size, so the metadata would describe
        a different page geometry than the cache it is applied to.
        """
        for model_type in ("deepseek_v41", "deepseek_v41_text", "deepseek_v4.1", "deepseek_v4.1_text"):
            for block_size in (32, 64, 128):
                with self.subTest(model_type=model_type, block_size=block_size):
                    vllm_config = TestNPUPlatform.mock_vllm_config()
                    vllm_config.model_config.hf_config.model_type = model_type
                    vllm_config.cache_config.block_size = block_size

                    with patch.object(Platform, "update_block_size_for_backend") as parent_hook:
                        self.platform.update_block_size_for_backend(vllm_config)

                    parent_hook.assert_not_called()
                    self.assertEqual(vllm_config.cache_config.block_size, block_size)

    def test_update_block_size_for_backend_keeps_the_settled_size_for_dsv41(self):
        """A parent that would derive another size must not reach DeepSeek V4.1."""
        self.assertEqual(self._run_hook_with_derived_size("deepseek_v41", 128, 16), 128)

    def test_update_block_size_for_backend_keeps_the_parent_value_for_other_models(self):
        self.assertEqual(self._run_hook_with_derived_size("qwen3_moe", 32, 4096), 4096)

    def test_update_block_size_for_backend_does_not_reach_the_real_derivation(self):
        """The parent would settle on a logical size; the hook must not reach it.

        The full Ascend backend set derives 4096 (the logical page); a stage carrying only
        SWA and C4 layers derives 128, which collides with a physical table key.
        """
        from vllm_ascend.attention.dsa_v1 import (
            AscendDSAC4Backend,
            AscendDSAC128Backend,
            AscendDSASWABackend,
        )

        cases = (
            ([AscendDSASWABackend, AscendDSAC4Backend, AscendDSAC128Backend], 4096),
            ([AscendDSASWABackend, AscendDSAC4Backend], 128),
        )
        for backends, expected_derived in cases:
            for block_size in (32, 64, 128):
                with self.subTest(backends=[b.get_name() for b in backends], block_size=block_size):
                    vllm_config = TestNPUPlatform.mock_vllm_config()
                    vllm_config.model_config.hf_config.model_type = "deepseek_v4"
                    vllm_config.cache_config.block_size = block_size
                    vllm_config.cache_config.user_specified_block_size = False
                    vllm_config.cache_config.kv_cache_dtype_skip_layers = []
                    vllm_config.cache_config.enable_prefix_caching = True

                    # What the parent would settle on, before the restore runs.
                    self.assertEqual(
                        Platform._preferred_block_size_for_backends(backends, 16, vllm_config),
                        expected_derived,
                    )

                    with patch.object(Platform, "_find_non_ssm_backends", return_value=backends):
                        self.platform.update_block_size_for_backend(vllm_config)

                    self.assertEqual(vllm_config.cache_config.block_size, block_size)

    def test_refresh_block_size_then_the_hook_keeps_the_physical_size(self):
        """The whole chain: default 16 settles to 32, the parent derives 4096, 32 survives."""
        from vllm_ascend import utils as vllm_ascend_utils
        from vllm_ascend.attention.dsa_v1 import (
            AscendDSAC4Backend,
            AscendDSAC128Backend,
            AscendDSASWABackend,
        )

        backends = [AscendDSASWABackend, AscendDSAC4Backend, AscendDSAC128Backend]
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.model_config.hf_config.model_type = "deepseek_v4"
        vllm_config.cache_config.block_size = 16
        vllm_config.cache_config.user_specified_block_size = False
        vllm_config.cache_config.kv_cache_dtype_skip_layers = []
        vllm_config.cache_config.enable_prefix_caching = True
        vllm_config.cache_config.mamba_cache_mode = None
        vllm_config.speculative_config = None

        with patch.object(vllm_ascend_utils, "is_c8_mxfp_kv_quant", return_value=False):
            vllm_ascend_utils.refresh_block_size(vllm_config)
        self.assertEqual(vllm_config.cache_config.block_size, 32)

        with patch.object(Platform, "_find_non_ssm_backends", return_value=backends):
            self.platform.update_block_size_for_backend(vllm_config)
        self.assertEqual(vllm_config.cache_config.block_size, 32)

    def test_validate_parallel_config_defers_pcp_validation_to_model_runner_v2(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.parallel_config.prefill_context_parallel_size = 2

        _validate_parallel_config(vllm_config, KVPPConfig())

        # Exercise Pydantic construction, not just the patched Python method.
        from vllm.config.parallel import ParallelConfig

        import vllm_ascend.patch.platform.patch_parallel_config  # noqa: F401

        parallel = ParallelConfig(
            tensor_parallel_size=1,
            prefill_context_parallel_size=2,
            data_parallel_size=2,
            data_parallel_size_local=1,
        )
        assert parallel.prefill_context_parallel_size == 2
        assert parallel.data_parallel_size == 2
        from vllm.config import VllmConfig

        # Exercise nested Pydantic validation without initializing model/runtime
        # configuration in this CPU test.
        with patch.object(VllmConfig, "__post_init__", return_value=None):
            config = VllmConfig(parallel_config=parallel)
        assert config.parallel_config is parallel
        with pytest.raises(ValueError, match="valid DCP sizes"):
            ParallelConfig(
                tensor_parallel_size=1,
                prefill_context_parallel_size=2,
                data_parallel_size=2,
                data_parallel_size_local=1,
                decode_context_parallel_size=3,
            )

    def test_validate_parallel_config_accepts_dp_only(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.parallel_config.data_parallel_size = 2
        vllm_config.parallel_config.prefill_context_parallel_size = 1

        _validate_parallel_config(vllm_config, KVPPConfig())

    def test_validate_parallel_config_accepts_neither(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.parallel_config.data_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1

        _validate_parallel_config(vllm_config, KVPPConfig())

    def test_validate_deepseek_v4_tp_config_limits_are_hardware_independent(self):
        cases = (
            ("deepseek_v4", 256, "V4 Flash", 8),
            ("deepseek_v4", 384, "V4 Pro", 16),
            ("deepseek_v4.1", 384, "V4.1", 8),
            ("deepseek_v41", 384, "V4.1", 8),
        )
        for model_type, num_experts, variant, max_tp_size in cases:
            for device_type in AscendDeviceType:
                with self.subTest(
                    model_type=model_type,
                    device_type=device_type,
                ):
                    vllm_config = self.mock_vllm_config()
                    vllm_config.model_config.hf_config = SimpleNamespace(
                        model_type=model_type,
                        n_routed_experts=num_experts,
                    )
                    vllm_config.model_config.hf_text_config = None

                    with patch(
                        "vllm_ascend.models.config.get_current_hardware_profile",
                        return_value=get_hardware_profile(device_type),
                    ) as mock_get_hardware_profile:
                        for tp_size in (1, 2, max_tp_size):
                            vllm_config.parallel_config.tensor_parallel_size = tp_size
                            _validate_deepseek_v4_tp_config(vllm_config)

                        vllm_config.parallel_config.tensor_parallel_size = max_tp_size + 1
                        with pytest.raises(ValueError, match=rf"{variant} supports at most TP{max_tp_size}"):
                            _validate_deepseek_v4_tp_config(vllm_config)

                    mock_get_hardware_profile.assert_not_called()

    def test_validate_deepseek_v41_tp_config_reads_text_config(self):
        cases = (
            ("deepseek_v4.1", "deepseek_v4.1_text"),
            ("deepseek_v41", "deepseek_v41_text"),
        )
        for root_model_type, text_model_type in cases:
            with self.subTest(root_model_type=root_model_type):
                vllm_config = self.mock_vllm_config()
                vllm_config.model_config.hf_config = SimpleNamespace(model_type=root_model_type)
                vllm_config.model_config.hf_text_config = SimpleNamespace(
                    model_type=text_model_type,
                    n_routed_experts=384,
                )
                vllm_config.parallel_config.tensor_parallel_size = 9

                with (
                    patch(
                        "vllm_ascend.models.config.get_current_hardware_profile",
                        return_value=get_hardware_profile(AscendDeviceType.A3),
                    ),
                    pytest.raises(ValueError, match=r"V4\.1 supports at most TP8"),
                ):
                    _validate_deepseek_v4_tp_config(vllm_config)

    def test_validate_deepseek_v4_tp_config_ignores_unrelated_models(self):
        for model_type, num_experts in (("deepseek_v4", 128), ("deepseek_v3", 256)):
            with self.subTest(model_type=model_type, num_experts=num_experts):
                vllm_config = self.mock_vllm_config()
                vllm_config.model_config.hf_config = SimpleNamespace(
                    model_type=model_type,
                    n_routed_experts=num_experts,
                )
                vllm_config.model_config.hf_text_config = None
                vllm_config.parallel_config.tensor_parallel_size = 32

                with patch("vllm_ascend.models.config.get_current_hardware_profile") as mock_get_hardware_profile:
                    _validate_deepseek_v4_tp_config(vllm_config)

                mock_get_hardware_profile.assert_not_called()

    @patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization")
    @patch(
        "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
        return_value=get_hardware_profile(AscendDeviceType.A3),
    )
    @patch("vllm_ascend.ascend_config.init_ascend_config")
    @patch("vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config")
    def test_check_and_update_config_v1_worker_class_selection(
        self, mock_init_recompute, mock_init_ascend, mock_soc_version, mock_auto_detect
    ):
        mock_init_ascend.return_value = TestNPUPlatform.mock_vllm_ascend_config()
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.parallel_config.worker_cls = "auto"
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        mock_init_recompute.return_value = MagicMock()

        from vllm_ascend import platform

        importlib.reload(platform)
        self.platform.check_and_update_config(vllm_config)

        self.assertEqual(
            vllm_config.parallel_config.worker_cls,
            "vllm_ascend.worker.worker.NPUWorker",
        )

        test_ascend_config = TestNPUPlatform.mock_vllm_ascend_config()
        test_ascend_config.xlite_graph_config.enabled = True
        mock_init_ascend.return_value = test_ascend_config
        vllm_config.parallel_config.worker_cls = "auto"
        self.platform.check_and_update_config(vllm_config)
        self.assertEqual(
            vllm_config.parallel_config.worker_cls,
            "vllm_ascend.xlite.xlite_worker.XliteWorker",
        )

    def test_check_and_update_config_310p_no_custom_ops(self):
        vllm_config = TestNPUPlatform.mock_vllm_config()
        vllm_config.compilation_config.custom_ops = []
        vllm_config.parallel_config.decode_context_parallel_size = 1
        vllm_config.parallel_config.prefill_context_parallel_size = 1
        vllm_config.parallel_config.tensor_parallel_size = 1
        from vllm_ascend import platform

        with (
            patch("vllm_ascend.quantization.utils.maybe_auto_detect_quantization"),
            patch("vllm_ascend.ascend_config.init_ascend_config") as mock_init_ascend,
            patch(
                "vllm_ascend.device.hardware_profile.get_current_hardware_profile",
                return_value=get_hardware_profile(AscendDeviceType._310P),
            ),
            patch(
                "vllm_ascend.core.recompute_scheduler.RecomputeSchedulerConfig.initialize_from_config"
            ) as mock_init_recompute,
        ):
            mock_init_ascend.return_value = TestNPUPlatform.mock_vllm_ascend_config()
            mock_init_recompute.return_value = MagicMock(
                max_num_batched_tokens=4096,
                max_num_scheduled_tokens=None,
            )
            importlib.reload(platform)

            self.platform.check_and_update_config(vllm_config)
            self.assertEqual(vllm_config.compilation_config.custom_ops, [])
        # The reload above rebound platform's by-value imports to the mocks.
        # Reload once more with the patches unwound so later tests in this
        # worker see the real functions again (otherwise e.g. the 310P
        # hardware profile leaks into get_attn_backend_cls selections).
        importlib.reload(platform)

    @patch("vllm_ascend.attention.backend_selector.get_ascend_config")
    def test_get_attn_backend_cls_selects_cp_backend(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.rl_config.enabled = False
        mock_get_ascend_config.return_value.rl_config.enable_training_consistency = False
        cases = (
            (
                True,
                True,
                False,
                "vllm_ascend.attention.mla_v1.AscendMLABackend",
            ),
            (
                False,
                True,
                False,
                "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
            ),
            (
                True,
                False,
                True,
                "vllm_ascend.attention.mla_v1.AscendMLABackend",
            ),
            (
                False,
                False,
                True,
                "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
            ),
            (
                True,
                False,
                False,
                "vllm_ascend.attention.mla_v1.AscendMLABackend",
            ),
            (
                False,
                False,
                False,
                "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
            ),
        )
        for use_mla, use_pcp, use_dcp, expected_backend in cases:
            with self.subTest(use_mla=use_mla, use_pcp=use_pcp, use_dcp=use_dcp):
                attn_selector_config = AttentionSelectorConfig(
                    dtype=torch.float16,
                    head_size=0,
                    kv_cache_dtype=None,
                    block_size=128,
                    use_mla=use_mla,
                    use_sparse=False,
                    use_pcp=use_pcp,
                    use_dcp=use_dcp,
                )
                result = self.platform.get_attn_backend_cls("ascend", attn_selector_config)
                self.assertEqual(result, expected_backend)

    def test_get_attn_backend_cls_supports_legacy_config_without_use_dcp(self):
        attn_selector_config = SimpleNamespace(
            use_mla=True,
            use_sparse=True,
            use_pcp=True,
        )

        config = self.mock_vllm_config()
        config.model_config.hf_text_config = SimpleNamespace(index_topk=2048)
        config.model_config.hf_config = config.model_config.hf_text_config
        with set_current_vllm_config(config):
            result = self.platform.get_attn_backend_cls("ascend", attn_selector_config)

        self.assertEqual(result, "vllm_ascend.attention.sfa_v1.AscendSFABackend")

    def test_get_attn_backend_cls_selects_sfa_pcp_backend(self):
        attn_selector_config = AttentionSelectorConfig(
            dtype=torch.float16,
            head_size=0,
            kv_cache_dtype=None,
            block_size=128,
            use_mla=True,
            use_sparse=True,
            use_pcp=True,
        )
        config = self.mock_vllm_config()
        config.model_config.hf_text_config = SimpleNamespace(index_topk=2048)
        config.model_config.hf_config = config.model_config.hf_text_config
        with set_current_vllm_config(config):
            result = self.platform.get_attn_backend_cls("ascend", attn_selector_config)
        self.assertEqual(result, "vllm_ascend.attention.sfa_v1.AscendSFABackend")

    def test_get_attn_backend_cls_rejects_unsupported_pcp_backend(self):
        attn_selector_config = AttentionSelectorConfig(
            dtype=torch.float16,
            head_size=0,
            kv_cache_dtype=None,
            block_size=128,
            use_mla=False,
            use_sparse=True,
            use_pcp=True,
        )
        with self.assertRaisesRegex(NotImplementedError, "PCP does not support attention backend"):
            self.platform.get_attn_backend_cls("ascend", attn_selector_config)

    @patch("vllm_ascend.attention.backend_selector.import_module")
    @patch("vllm_ascend.attention.backend_selector.util.find_spec", return_value=object())
    @patch("vllm_ascend.attention.backend_selector.get_ascend_config")
    def test_get_attn_backend_cls_fa3_uses_training_consistency_without_selected_backend(
        self, mock_get_ascend_config, mock_find_spec, mock_import_module
    ):
        mock_get_ascend_config.return_value.rl_config.enabled = True
        mock_get_ascend_config.return_value.rl_config.enable_training_consistency = True
        mock_import_module.return_value.flash_attn_with_kvcache = MagicMock()
        attn_selector_config = AttentionSelectorConfig(
            dtype=torch.float16,
            head_size=0,
            kv_cache_dtype=None,
            block_size=128,
            use_mla=False,
            use_sparse=False,
        )

        result = self.platform.get_attn_backend_cls(None, attn_selector_config)

        self.assertEqual(result, "vllm_ascend.attention.fa3_v1.AscendFABackend")
        mock_find_spec.assert_called_once_with("flash_attn_npu_v3")

    @patch("vllm_ascend.attention.backend_selector.get_ascend_config")
    def test_get_attn_backend_cls_fa3_disabled_without_training_consistency(self, mock_get_ascend_config):
        mock_get_ascend_config.return_value.rl_config.enabled = True
        mock_get_ascend_config.return_value.rl_config.enable_training_consistency = False
        attn_selector_config = AttentionSelectorConfig(
            dtype=torch.float16,
            head_size=0,
            kv_cache_dtype=None,
            block_size=128,
            use_mla=False,
            use_sparse=False,
            use_batch_invariant=True,
        )

        result = self.platform.get_attn_backend_cls(AttentionBackendEnum.FLASH_ATTN, attn_selector_config)

        self.assertEqual(result, "vllm_ascend.attention.attention_v1.AscendAttentionBackend")

    def test_get_punica_wrapper(self):
        result = self.platform.get_punica_wrapper()

        self.assertEqual(result, "vllm_ascend.lora.punica_npu.PunicaWrapperNPU")

    @patch("vllm_ascend.platform.torch.npu.reset_peak_memory_stats")
    @patch("vllm_ascend.platform.torch.npu.max_memory_allocated")
    def test_get_current_memory_usage_forwards_device(self, mock_max_memory, mock_reset_stats):
        max_memory_allocated_result = 1024.0
        mock_max_memory.return_value = max_memory_allocated_result
        # Avoid constructing torch.device("npu:0") on CPU-only runners.
        test_device = MagicMock(name="npu:0")

        for device in (test_device, None):
            with self.subTest(device=device):
                result = self.platform.get_current_memory_usage(device=device)
                self.assertEqual(result, max_memory_allocated_result)
                mock_reset_stats.assert_called_once_with(device)
                mock_max_memory.assert_called_once_with(device)
                mock_reset_stats.reset_mock()
                mock_max_memory.reset_mock()


@pytest.mark.parametrize(
    "architecture, text_model_type, cache_dtype, expected",
    [
        ("MistralLarge4ForCausalLM", "mistral_large4", "fp8_ds_mla", "fp8"),
        ("PixtralForConditionalGeneration", "mistral_large_4", "fp8_ds_mla", "fp8"),
        ("PixtralForConditionalGeneration", "mistral", "fp8_ds_mla", "fp8_ds_mla"),
        ("MistralLarge4ForCausalLM", "mistral_large_4", "auto", "auto"),
    ],
)
def test_normalize_mistral_large4_kv_cache_dtype(architecture, text_model_type, cache_dtype, expected):
    config = TestNPUPlatform.mock_vllm_config()
    config.model_config.architecture = architecture
    config.model_config.hf_text_config.model_type = text_model_type
    config.cache_config.cache_dtype = cache_dtype

    _normalize_mistral_large4_kv_cache_dtype(config)

    assert config.cache_config.cache_dtype == expected


@pytest.mark.parametrize(
    "enable_sleep_mode, backend, expected",
    [
        (True, "cumem", "camem"),
        (True, "camem", "camem"),
        (False, "cumem", "cumem"),
        (False, "third_party", "third_party"),
    ],
)
def test_normalize_sleep_backend(enable_sleep_mode, backend, expected):
    model_config = SimpleNamespace(
        enable_sleep_mode=enable_sleep_mode,
        sleep_mode_backend=backend,
    )

    _normalize_sleep_backend(model_config)

    assert model_config.sleep_mode_backend == expected


def test_normalize_sleep_backend_rejects_third_party():
    model_config = SimpleNamespace(
        enable_sleep_mode=True,
        sleep_mode_backend="third_party",
    )

    with pytest.raises(ValueError, match="Only the in-tree camem backend"):
        _normalize_sleep_backend(model_config)


class TestNarrowVisibleDevices(TestBase):
    def _namespace(self, device_ids, backend=None, data_parallel_backend="mp"):
        return SimpleNamespace(
            device_ids=device_ids,
            distributed_executor_backend=backend,
            data_parallel_backend=data_parallel_backend,
        )

    def _visible_devices_env(self, value):
        if value is None:
            env = {key: val for key, val in os.environ.items() if key != "ASCEND_RT_VISIBLE_DEVICES"}
            return patch.dict(os.environ, env, clear=True)
        return patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": value}, clear=False)

    def test_narrows_and_renumbers_device_ids(self):
        args = self._namespace([1])
        with self._visible_devices_env("4,5"):
            _narrow_visible_devices_to_device_ids(args)
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "5")
        self.assertEqual(args.device_ids, [0])

    def test_treats_ids_as_physical_when_visibility_is_unset(self):
        args = self._namespace([1, 3])
        with self._visible_devices_env(None):
            _narrow_visible_devices_to_device_ids(args)
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "1,3")
            self.assertEqual(args.device_ids, [0, 1])

    def test_leaves_out_of_range_ids_for_vllm_to_reject(self):
        args = self._namespace([2])
        with self._visible_devices_env("4,5"):
            _narrow_visible_devices_to_device_ids(args)
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(args.device_ids, [2])

    def test_leaves_duplicate_ids_for_vllm_to_reject(self):
        args = self._namespace([1, 1])
        with self._visible_devices_env("4,5"):
            _narrow_visible_devices_to_device_ids(args)
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(args.device_ids, [1, 1])

    def test_skips_ray_backend(self):
        args = self._namespace([1], backend="ray")
        with self._visible_devices_env("4,5"):
            _narrow_visible_devices_to_device_ids(args)
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(args.device_ids, [1])

    def test_skips_implicit_ray_without_explicit_executor(self):
        # --data-parallel-backend ray with --distributed-executor-backend left
        # unset: vLLM only resolves the Ray default inside
        # ParallelConfig.__post_init__, which runs after this parse-time hook, so
        # the hook must not narrow.
        args = self._namespace([1], data_parallel_backend="ray")
        with self._visible_devices_env("4,5"):
            _narrow_visible_devices_to_device_ids(args)
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(args.device_ids, [1])

    def test_skips_uuid_device_ids(self):
        args = self._namespace(["0000:00:00.0"])
        with self._visible_devices_env("4,5"):
            _narrow_visible_devices_to_device_ids(args)
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(args.device_ids, ["0000:00:00.0"])

    def test_keeps_already_narrowed_visibility(self):
        args = self._namespace([0])
        with self._visible_devices_env("5"):
            _narrow_visible_devices_to_device_ids(args)
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "5")
        self.assertEqual(args.device_ids, [0])

    def test_parser_wrapper_narrows_after_parse(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--device-ids", type=lambda value: [int(item) for item in value.split(",")])
        _install_device_id_narrowing(parser)
        with self._visible_devices_env("4,5"):
            args = parser.parse_args(["--device-ids", "1"])
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "5")
        self.assertEqual(args.device_ids, [0])

    def test_parser_wrapper_handles_parse_known_args(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--device-ids", type=lambda value: [int(item) for item in value.split(",")])
        _install_device_id_narrowing(parser)
        with self._visible_devices_env("4,5"):
            args, extras = parser.parse_known_args(["--device-ids", "0"])
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "4")
            self.assertEqual(extras, [])
        self.assertEqual(args.device_ids, [0])

    def test_parser_wrapper_skips_implicit_ray(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--device-ids", type=lambda value: [int(item) for item in value.split(",")])
        parser.add_argument("--data-parallel-backend", default="mp")
        _install_device_id_narrowing(parser)
        with self._visible_devices_env("4,5"):
            args = parser.parse_args(["--device-ids", "1", "--data-parallel-backend", "ray"])
            self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "4,5")
        self.assertEqual(args.device_ids, [1])


# ---- mxfp8 block-size resolution (moved from test_utils.py: these drive
# NPUPlatform.update_block_size_for_backend, so they live with the platform) ----

_QFA = "vllm_ascend.attention.attention_c8_mxfp.AscendC8MXFPAttentionBackend"
_QSA = "vllm_ascend.models.qwen4_exp.qsa.AscendQSABackend"


def _resolve_mxfp_size(backends, size=None, *, hybrid=False):
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.utils.import_utils import resolve_obj_by_qualname

    from vllm_ascend import utils
    from vllm_ascend.platform import NPUPlatform

    layers = {}
    for name in backends:
        layer = Mock(spec=AttentionLayerBase)
        layer.get_attn_backend.return_value = resolve_obj_by_qualname(name)
        layers[name] = layer
    cache = CacheConfig(block_size=size)
    cache.cache_dtype = "mxfp8"
    config = SimpleNamespace(
        compilation_config=SimpleNamespace(static_forward_context=layers),
        cache_config=cache,
        model_config=SimpleNamespace(is_hybrid=hybrid, hf_config=SimpleNamespace(model_type="test")),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=True),
        speculative_config=None,
        kv_transfer_config=None,
    )
    utils.refresh_block_size(config)
    with patch("vllm.config.vllm.set_current_vllm_config"):
        NPUPlatform.update_block_size_for_backend(config)
    return config.cache_config.block_size


@pytest.mark.parametrize(
    ("backends", "size", "expected"),
    [
        ((_QFA,), None, 512),
        ((_QSA,), None, 128),
        ((_QSA, _QFA), None, 512),
        ((_QFA,), 3072, 3072),
        ((_QSA,), 1792, 1792),
    ],
)
def test_mxfp_block_size(backends, size, expected):
    assert _resolve_mxfp_size(backends, size) == expected


@pytest.mark.parametrize(
    ("backends", "size", "unsupported"),
    [((_QSA, _QFA), 1792, _QFA), ((_QSA,), 1793, _QSA)],
)
def test_mxfp_rejects_invalid_size_before_hybrid_alignment(backends, size, unsupported):
    with pytest.raises(ValueError, match=f"{unsupported.split('.')[-1]} does not support --block-size {size}"):
        _resolve_mxfp_size(backends, size, hybrid=True)


MEGA_AOT_ENV = "VLLM_USE_MEGA_AOT_ARTIFACT"


@pytest.fixture
def _mega_aot_env(monkeypatch):
    monkeypatch.setenv(MEGA_AOT_ENV, "1")
    envs_vllm.disable_envs_cache()
    yield


def test_explicit_enable_is_overridden(_mega_aot_env):
    assert envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT is True
    _force_fx_aot_cache()
    assert os.environ[MEGA_AOT_ENV] == "0"
    assert envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT is False


def test_cached_getter_is_invalidated(_mega_aot_env, monkeypatch):
    cached = cache(envs_vllm.__getattr__)
    monkeypatch.setattr(envs_vllm, "__getattr__", cached, raising=False)
    assert envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT is True
    _force_fx_aot_cache()
    assert envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT is False


def test_other_compilation_controls_are_untouched(_mega_aot_env, monkeypatch):
    monkeypatch.setenv("VLLM_USE_AOT_COMPILE", "1")
    _force_fx_aot_cache()
    assert envs_vllm.VLLM_USE_AOT_COMPILE is True


def test_stale_value_surviving_the_override_warns(_mega_aot_env, monkeypatch):
    monkeypatch.setitem(vars(envs_vllm), MEGA_AOT_ENV, True)
    warned: list[str] = []
    monkeypatch.setattr(platform.logger, "warning_once", warned.append)

    _force_fx_aot_cache()

    assert warned and MEGA_AOT_ENV in warned[0]


@pytest.mark.parametrize(
    ("cfg", "expected_key", "expected_cls"),
    [
        (
            SimpleNamespace(compilation_config=SimpleNamespace(backend="inductor")),
            "post_grad_custom_post_pass",
            "vllm_ascend.compilation.ascend_post_grad_pass_manager.AscendPostGradPassManager",
        ),
        (
            SimpleNamespace(compilation_config=SimpleNamespace(backend="")),
            "graph_fusion_manager",
            "vllm_ascend.compilation.graph_fusion_pass_manager.GraphFusionPassManager",
        ),
        (
            None,
            "graph_fusion_manager",
            "vllm_ascend.compilation.graph_fusion_pass_manager.GraphFusionPassManager",
        ),
    ],
)
def test_inductor_backend_pass_key_and_manager_selection(cfg, expected_key, expected_cls):
    with patch("vllm.config.vllm.get_current_vllm_config_or_none", return_value=cfg):
        assert NPUPlatform().pass_key == expected_key
        assert NPUPlatform.get_pass_manager_cls() == expected_cls


@pytest.mark.parametrize(
    ("initial_custom_ops", "expected_custom_ops"),
    [
        ([], ["all"]),
        (["+rms_norm"], ["all", "+rms_norm"]),
        (["all"], ["all"]),
        (["none"], ["none"]),
    ],
)
def test_apply_inductor_backend_defaults_custom_ops(initial_custom_ops, expected_custom_ops):
    cc = SimpleNamespace(backend="inductor", custom_ops=list(initial_custom_ops))
    NPUPlatform._apply_inductor_backend_defaults(SimpleNamespace(compilation_config=cc))
    assert cc.custom_ops == expected_custom_ops


def test_apply_inductor_backend_defaults_passes_and_guards():
    # Omit enable_sp to verify hasattr guarding does not create missing attrs.
    expected_flags = (
        "fuse_norm_quant",
        "fuse_act_quant",
        "fuse_attn_quant",
        "fuse_gemm_comms",
        "fuse_allreduce_rms",
        "enable_qk_norm_rope_fusion",
        "fuse_rope_kvcache_cat_mla",
        "fuse_act_padding",
        "fuse_mla_dual_rms_norm",
        "fuse_rope_kvcache",
        "fuse_qk_norm_rope_kvcache",
    )
    cc = SimpleNamespace(
        backend="inductor",
        custom_ops=[],
        pass_config=SimpleNamespace(**{flag: True for flag in expected_flags}),
        inductor_compile_config={"combo_kernels": True, "benchmark_combo_kernel": True},
    )
    NPUPlatform._apply_inductor_backend_defaults(
        SimpleNamespace(device_config=SimpleNamespace(device_type="npu"), compilation_config=cc)
    )
    for flag in expected_flags:
        assert getattr(cc.pass_config, flag) is False
    assert not hasattr(cc.pass_config, "enable_sp")
    assert cc.inductor_compile_config == {"combo_kernels": False, "benchmark_combo_kernel": False}

    # Non-inductor or non-NPU configs must remain untouched.
    for backend, device_type in (("", "npu"), ("inductor", "cuda")):
        other_cc = SimpleNamespace(
            backend=backend,
            custom_ops=[],
            pass_config=SimpleNamespace(fuse_norm_quant=True),
            inductor_compile_config={"combo_kernels": True},
        )
        NPUPlatform._apply_inductor_backend_defaults(
            SimpleNamespace(device_config=SimpleNamespace(device_type=device_type), compilation_config=other_cc)
        )
        assert other_cc.custom_ops == []
        assert other_cc.pass_config.fuse_norm_quant is True
        assert other_cc.inductor_compile_config["combo_kernels"] is True


def test_setup_inductor_backend_envs_defaults_and_user_overrides(monkeypatch):
    inductor_env_vars = (
        "TORCHINDUCTOR_NPU_BACKEND",
        "TORCH_COMPILE_DISABLE",
        "VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE",
        "VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING",
    )
    with patch.dict(os.environ, {}, clear=False):
        for var in inductor_env_vars:
            os.environ.pop(var, None)
        monkeypatch.setattr(envs_vllm, "VLLM_USE_BREAKABLE_CUDAGRAPH", False)

        # Non-inductor / None configs must not mutate os.environ.
        for cfg in (None, SimpleNamespace(compilation_config=SimpleNamespace(backend=""))):
            NPUPlatform._setup_inductor_backend_envs(cfg)
        for var in inductor_env_vars:
            assert var not in os.environ

        vllm_config = SimpleNamespace(compilation_config=SimpleNamespace(backend="inductor"))
        NPUPlatform._setup_inductor_backend_envs(vllm_config)
        assert os.environ["TORCHINDUCTOR_NPU_BACKEND"] == "triton_experimental"
        assert os.environ["VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE"] == "0"
        assert os.environ["VLLM_ENABLE_INDUCTOR_COORDINATE_DESCENT_TUNING"] == "0"

        # Explicit user overrides are preserved when compilation is active.
        os.environ["TORCHINDUCTOR_NPU_BACKEND"] = "default"
        os.environ["VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE"] = "1"
        warnings: list[str] = []
        warnings_once: list[str] = []
        monkeypatch.setattr(platform.logger, "warning", lambda msg, *a, **kw: warnings.append(msg % a if a else msg))
        monkeypatch.setattr(
            platform.logger, "warning_once", lambda msg, *a, **kw: warnings_once.append(msg % a if a else msg)
        )
        NPUPlatform._setup_inductor_backend_envs(vllm_config)
        assert os.environ["TORCHINDUCTOR_NPU_BACKEND"] == "default"
        assert os.environ["VLLM_ENABLE_INDUCTOR_MAX_AUTOTUNE"] == "1"
        assert any("TORCHINDUCTOR_NPU_BACKEND" in msg for msg in warnings)

        # Disabled/conflicting paths warn without mutating os.environ.
        for var in inductor_env_vars:
            os.environ.pop(var, None)
        os.environ["TORCH_COMPILE_DISABLE"] = "1"
        monkeypatch.setattr(envs_vllm, "VLLM_USE_BREAKABLE_CUDAGRAPH", True)
        NPUPlatform._setup_inductor_backend_envs(vllm_config)
        breakable_warning = next(msg for msg in warnings_once if "Breakable cudagraph" in msg)
        assert "VLLM_USE_BREAKABLE_CUDAGRAPH=0" in breakable_warning
        assert "use_breakable_cudagraph=False" not in breakable_warning
        assert any("TORCH_COMPILE_DISABLE" in msg for msg in warnings_once)
        assert "TORCHINDUCTOR_NPU_BACKEND" not in os.environ

        os.environ.pop("TORCH_COMPILE_DISABLE", None)
        monkeypatch.setattr(envs_vllm, "VLLM_USE_BREAKABLE_CUDAGRAPH", False)
        NPUPlatform._setup_inductor_backend_envs(
            SimpleNamespace(compilation_config=SimpleNamespace(backend="inductor", mode=CompilationMode.NONE))
        )
        assert "TORCHINDUCTOR_NPU_BACKEND" not in os.environ

        # Resolved use_breakable_cudagraph takes precedence over the env var.
        for env_val, resolved_val, expect_warn in ((False, True, True), (True, False, False)):
            warnings_once.clear()
            monkeypatch.setattr(envs_vllm, "VLLM_USE_BREAKABLE_CUDAGRAPH", env_val)
            cfg = SimpleNamespace(
                compilation_config=SimpleNamespace(backend="inductor", use_breakable_cudagraph=resolved_val)
            )
            NPUPlatform._setup_inductor_backend_envs(cfg)
            assert any("Breakable cudagraph" in msg for msg in warnings_once) is expect_warn


@pytest.mark.parametrize(
    ("backend", "expected_mode"),
    [
        ("inductor", CompilationMode.VLLM_COMPILE),
        ("", CompilationMode.NONE),
    ],
)
def test_setup_compile_backend_cudagraph_none_preserves_inductor_compile(backend, expected_mode):
    config = TestNPUPlatform.mock_vllm_config()
    config.compilation_config = CompilationConfig(
        mode=CompilationMode.VLLM_COMPILE,
        backend=backend,
        cudagraph_mode=CUDAGraphMode.NONE,
    )
    config.additional_config = {
        "ascend_compilation_config": {
            "enable_npugraph_ex": True,
            "enable_static_kernel": True,
            "enable_super_kernel": True,
        }
    }
    config.model_config.enforce_eager = False
    config.parallel_config.all2all_backend = "allgather_reducescatter"
    config.parallel_config.use_sequence_parallel_moe = False

    _setup_compile_backend(
        config,
        compile_backend="vllm_ascend.compilation.compiler_interface.AscendCompiler",
        enable_shared_expert_dp=False,
    )

    assert config.compilation_config.mode == expected_mode
    ascend_cfg = config.additional_config["ascend_compilation_config"]
    assert ascend_cfg["enable_npugraph_ex"] is False
    assert ascend_cfg["enable_static_kernel"] is False
    assert ascend_cfg["enable_super_kernel"] is False
