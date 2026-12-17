# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter

from vllm_ascend.ascend_config import AscendConfig, ExpertOffloadConfig
from vllm_ascend.device.hardware_profile import DeviceAdaptorFamily
from vllm_ascend.distributed.expert_transfer.expert_offload_config import (
    validate_expert_offload_config,
    validate_expert_offload_layer,
)


@pytest.fixture(autouse=True)
def a5_hardware(monkeypatch):
    profile = SimpleNamespace(device_adaptor_family=DeviceAdaptorFamily.FP8_OPTIMIZED)
    monkeypatch.setattr(
        "vllm_ascend.distributed.expert_transfer.expert_offload_config.get_current_hardware_profile", lambda: profile
    )


def make_configs():
    vc = SimpleNamespace(
        model_config=SimpleNamespace(
            model="/models/target",
            enforce_eager=True,
            enable_sleep_mode=False,
            hf_text_config=SimpleNamespace(model_type="other_moe"),
        ),
        scheduler_config=SimpleNamespace(async_scheduling=False, max_num_seqs=4),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            data_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
        ),
        lora_config=None,
        speculative_config=None,
        kv_transfer_config=None,
        offload_config=SimpleNamespace(
            uva=SimpleNamespace(cpu_offload_gb=0), prefetch=SimpleNamespace(offload_group_size=0)
        ),
        load_config=SimpleNamespace(load_format="auto"),
    )
    ac = SimpleNamespace(
        mix_placement=False,
        enable_force_eplb=False,
        enable_fused_mc2=0,
        multistream_overlap_shared_expert=False,
        rl_config=SimpleNamespace(enabled=False),
    )
    return vc, ac


@pytest.mark.parametrize(
    "options", [{"enabled": True, "num_device_experts": 4}, {"enabled": "true", "num_device_experts": "4"}]
)
def test_default_off_and_explicit_enable(options):
    disabled = ExpertOffloadConfig()
    assert not disabled.enabled and disabled.num_device_experts is None
    validate_expert_offload_config(disabled, None, None)
    config = TypeAdapter(ExpertOffloadConfig).validate_python(options)
    assert config.enabled is True and config.num_device_experts == 4
    assert not config.wrap_prefetch
    validate_expert_offload_config(config, *make_configs())
    validate_expert_offload_layer(config, 8, 2)


@pytest.mark.parametrize(
    "method,async_scheduling", [(None, True), ("dspark", True), ("mtp", True), ("deepseek_mtp", False)]
)
def test_async_multi_request_and_checkpoint_drafting(method, async_scheduling):
    vc, ac = make_configs()
    vc.scheduler_config.async_scheduling = async_scheduling
    if method is not None:
        dspark = method == "dspark"
        vc.model_config.hf_text_config.model_type = "deepseek_v4" if dspark else "glm5_next_text"
        vc.speculative_config = SimpleNamespace(
            method=method,
            enforce_eager=True,
            enable_adaptive_verification=False,
            draft_model_config=SimpleNamespace(
                model=vc.model_config.model,
                hf_config=SimpleNamespace(
                    model_type="deepseek_v4" if dspark else "glm5_next_mtp",
                    architectures=["DSparkDraftModel" if dspark else "Glm5NextMTPModel"],
                ),
            ),
        )
    validate_expert_offload_config(ExpertOffloadConfig(enabled=True, num_device_experts=68), vc, ac)


def test_full_decode_graph_configuration():
    from vllm.config.compilation import CompilationMode, CUDAGraphMode

    vc, ac = make_configs()
    vc.model_config.enforce_eager = False
    vc.compilation_config = SimpleNamespace(mode=CompilationMode.NONE, cudagraph_mode=CUDAGraphMode.FULL_DECODE_ONLY)
    validate_expert_offload_config(ExpertOffloadConfig(enabled=True, num_device_experts=68), vc, ac)


def make_pool_configs(protected=2, suffix=2, *, method="dspark", draft_tokens=5):
    vc, ac = make_configs()
    if method is not None:
        dspark = method == "dspark"
        vc.model_config.hf_text_config.model_type = "deepseek_v4" if dspark else "glm5_next_text"
        vc.speculative_config = SimpleNamespace(
            method=method,
            num_speculative_tokens=draft_tokens,
            enforce_eager=True,
            enable_adaptive_verification=False,
            draft_model_config=SimpleNamespace(
                model=vc.model_config.model,
                hf_config=SimpleNamespace(
                    model_type="deepseek_v4" if dspark else "glm5_next_mtp",
                    architectures=["DSparkDraftModel" if dspark else "Glm5NextMTPModel"],
                ),
            ),
        )
    config = ExpertOffloadConfig(
        enabled=True,
        num_device_experts=84,
        protected_positions=protected,
        suffix_experts=suffix,
    )
    ac.expert_offload_config = config
    return config, vc, ac


@pytest.mark.parametrize("suffix", [0, 2])
def test_pool_validation_rejects_enabled_pool_before_disabled_offload_returns(suffix):
    config = TypeAdapter(ExpertOffloadConfig).validate_python(
        {"enabled": False, "protected_positions": 2, "suffix_experts": suffix}
    )
    with pytest.raises(ValueError, match="requires enabled expert offload"):
        validate_expert_offload_config(config, None, None)


@pytest.mark.parametrize("protected,suffix", [(None, 0), (None, 2), (2, None)])
@pytest.mark.parametrize("offload_enabled", [False, True])
def test_pool_validation_requires_both_parameters_before_any_early_return(protected, suffix, offload_enabled):
    config = ExpertOffloadConfig(
        enabled=offload_enabled,
        num_device_experts=84 if offload_enabled else None,
        protected_positions=protected,
        suffix_experts=suffix,
    )
    with pytest.raises(ValueError, match="protected_positions and.*suffix_experts.*together"):
        validate_expert_offload_config(config, None, None)


@pytest.mark.parametrize("protected,suffix", [(0, 2), (7, 2), (2, -1), (2, 7)])
def test_pool_validation_rejects_out_of_range_parameters(protected, suffix):
    config, vc, ac = make_pool_configs(protected, suffix)
    with pytest.raises(ValueError, match="protected_positions|suffix_experts"):
        validate_expert_offload_config(config, vc, ac)


@pytest.mark.parametrize("protected,suffix", [(1, 0), (1, 6), (6, 0), (6, 6)])
def test_pool_validation_accepts_inclusive_parameter_boundaries(protected, suffix):
    validate_expert_offload_config(*make_pool_configs(protected, suffix))


@pytest.mark.parametrize(
    "method,draft_tokens",
    [(None, 5), ("mtp", 5), ("deepseek_mtp", 5), ("dspark", None), ("dspark", 0), ("dspark", -1)],
)
@pytest.mark.parametrize("suffix", [0, 2])
def test_pool_validation_requires_dspark_with_positive_draft_tokens(method, draft_tokens, suffix):
    config, vc, ac = make_pool_configs(suffix=suffix, method=method, draft_tokens=draft_tokens)
    with pytest.raises(ValueError, match="requires DSpark with a positive number of speculative tokens"):
        validate_expert_offload_config(config, vc, ac)


@pytest.mark.parametrize("offload_enabled", [False, True])
@pytest.mark.parametrize("explicit_nulls", [False, True])
def test_pool_validation_keeps_native_routing_when_parameters_are_omitted(offload_enabled, explicit_nulls):
    options = {"protected_positions": None, "suffix_experts": None} if explicit_nulls else {}
    config = ExpertOffloadConfig(
        enabled=offload_enabled,
        num_device_experts=84 if offload_enabled else None,
        **options,
    )
    assert config.protected_positions is None and config.suffix_experts is None
    validate_expert_offload_config(config, *make_configs())


def test_pool_validation_runs_during_config_derivation():
    _, vc, ac = make_pool_configs(protected=0)
    with pytest.raises(ValueError, match="protected_positions"):
        AscendConfig.derive_and_validate(ac, vc)


@pytest.mark.parametrize(
    "field,value",
    [
        ("cache_recent_window", 32),
        ("cache_ema_beta", 0.9),
        ("cache_recent_weight", 1.0),
        ("cache_ema_weight", 0.5),
        ("cache_router_weight", 0.3),
        ("cache_age_weight", 0.01),
        ("cache_stats_log_interval", 0),
    ],
)
def test_cache_tuning_is_not_public_config(field, value):
    with pytest.raises(ValueError, match=field):
        TypeAdapter(ExpertOffloadConfig).validate_python({field: value})


@pytest.mark.parametrize(
    "allocator,backend",
    [("torch", "acl"), ("va0", "acl"), ("linux_hugetlb_2m", "acl"), ("memfabric", "acl"), ("memfabric", "memfabric")],
)
def test_static_local_capacity_and_native_ep(allocator, backend):
    vc, ac = make_configs()
    vc.parallel_config.enable_expert_parallel = True
    vc.parallel_config.pipeline_parallel_size = 2
    vc.parallel_config.prefill_context_parallel_size = 8
    vc.load_config.load_format = "k31_full_stream"
    cfg = ExpertOffloadConfig(
        enabled=True,
        residency_policy="static",
        num_device_experts=1,
        host_allocator=allocator,
        host_numa_nodes=(2, 2, 0, 1, 0, 1, 3, 3) if allocator == "linux_hugetlb_2m" else None,
        transfer_backend=backend,
        memfabric_pool_size_gb=64 if allocator == "memfabric" else None,
    )
    validate_expert_offload_config(cfg, vc, ac)
    validate_expert_offload_layer(cfg, 112, 8)
    with pytest.raises(ValueError, match="local_num_experts"):
        validate_expert_offload_layer(cfg, 1, 8)
    vc.model_config.enable_sleep_mode = True
    with pytest.raises(ValueError, match="fixed weights"):
        validate_expert_offload_config(cfg, vc, ac)


@pytest.mark.parametrize(
    "options",
    [
        {"transfer_backend": "memfabric"},
        {"host_allocator": "va0", "transfer_backend": "memfabric"},
        {"host_allocator": "va0", "host_numa_nodes": [0]},
        {"host_allocator": "linux_hugetlb_2m"},
        {"host_allocator": "linux_hugetlb_2m", "host_numa_nodes": []},
        {"host_allocator": "linux_hugetlb_2m", "host_numa_nodes": [-1]},
        {"host_allocator": "linux_hugetlb_2m", "host_numa_nodes": [64]},
        {"host_allocator": "linux_hugetlb_2m", "host_numa_nodes": [True]},
        {"host_allocator": "linux_hugetlb_2m", "host_numa_nodes": [0], "transfer_backend": "memfabric"},
        {"host_allocator": "memfabric"},
        {"host_allocator": "memfabric", "memfabric_pool_size_gb": 0.0001},
        {"memfabric_pool_size_gb": 32},
        {"wrap_prefetch": True, "num_layer_buffers": 4},
        {"wrap_prefetch": True, "prefetch_enabled": False},
        {"protected_positions": 2, "suffix_experts": 0},
        {"residency_policy": "dynamic", "host_allocator": "va0"},
        {"residency_policy": "dynamic", "prefetch_enabled": False},
    ],
)
def test_reject_unsupported_placement_combinations(options):
    with pytest.raises(ValueError):
        ExpertOffloadConfig(enabled=True, num_device_experts=4, **{"residency_policy": "static", **options})


def test_static_rejects_incompatible_mc2_and_placement():
    from vllm_ascend.distributed.expert_transfer.expert_offload_config import validate_static_execution

    vc = SimpleNamespace(
        parallel_config=SimpleNamespace(enable_eplb=False),
        load_config=SimpleNamespace(load_format="k31_full_stream"),
        lora_config=None,
        model_config=SimpleNamespace(enforce_eager=True),
        compilation_config=SimpleNamespace(cudagraph_mode=None),
        additional_config={"enable_fused_mc2": 2},
    )
    validate_static_execution(vc, fused_mc2=1, megamoe_supported=True)
    for mode, eplb, supported, error in (
        (1, False, True, "K31"),
        (2, True, True, "EPLB"),
        (2, False, False, "K31"),
        (3, False, True, "K31"),
    ):
        vc.additional_config["enable_fused_mc2"] = mode
        vc.parallel_config.enable_eplb = eplb
        with pytest.raises(ValueError, match=error):
            validate_static_execution(vc, fused_mc2=1, megamoe_supported=supported)
    vc.model_config.enforce_eager = False
    with pytest.raises(ValueError, match="eager"):
        validate_static_execution(vc, fused_mc2=0, megamoe_supported=False)
