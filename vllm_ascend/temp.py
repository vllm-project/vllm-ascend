"""Key-feature platform-specific helpers (EPLB, scheduler, compilation, DCP, attention)."""

from __future__ import annotations

import os
from importlib import import_module, util
from typing import TYPE_CHECKING

import torch
import vllm.envs as envs_vllm
from vllm.logger import logger

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.context_parallel.generic_dcp import get_producer_dcp_validator
from vllm_ascend.device.hardware_profile import (
    AttentionBackendFamily,
    FlashAttentionNpu3Model,
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.feature_validation import _validate_kv_load_failure_policy, _validate_mooncake_connector_v1_role
from vllm_ascend.models.config import _MINIMAX_M3_ARCHITECTURES
from vllm_ascend.utils import (
    is_decoder_append_prefill_scheduler,
    model_uses_sfa_sparse,
    pad_num_tokens,
    update_cudagraph_capture_sizes,
    uses_ascend_store_memcache,
    vllm_version_is,
)

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheGroup

    from vllm_ascend.ascend_config import AscendConfig

QWEN_FA3_TARGETS = frozenset(
    {
        "Qwen3NextForCausalLM",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    }
)


def _force_fx_aot_cache() -> None:
    """Keep vLLM on the FX-based AOT cache instead of mega artifacts."""
    # Mega AOT artifacts require Inductor's serialize()/deserialize() contract.
    # AscendCompiler returns other callables, which vLLM silently omits when
    # saving such an artifact; reload then binds the missing subgraphs to None.
    os.environ["VLLM_USE_MEGA_AOT_ARTIFACT"] = "0"
    # The cache is normally still off here, since enable_envs_cache() runs later
    # in the engine core; only a getter that already cached a value needs it.
    cache_clear = getattr(getattr(envs_vllm, "__getattr__", None), "cache_clear", None)
    if cache_clear is not None:
        cache_clear()
    # Compare against what vLLM reads rather than how the cache is implemented,
    # so a cached value that outlives the override stays visible.
    if envs_vllm.VLLM_USE_MEGA_AOT_ARTIFACT:
        logger.warning_once(
            "VLLM_USE_MEGA_AOT_ARTIFACT is still enabled after being set to 0, so "
            "mega artifacts may drop the subgraphs AscendCompiler returns."
        )


def _validate_eplb_config(vllm_config: VllmConfig) -> None:
    """Validate the upstream EPLB switches that do not depend on ``additional_config``.

    The settings under ``additional_config.eplb_config`` are validated and derived
    in ``AscendConfig.derive_and_validate``. The upstream fixes that depend on the
    EPLB mode run in ``_fix_upstream_eplb_config``, once the ``AscendConfig`` exists.
    """
    if not vllm_config.parallel_config.enable_eplb:
        return
    offload = vllm_config.offload_config
    if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
        raise ValueError(
            "EPLB is incompatible with weight offload/prefetch on Ascend. "
            "Set cpu_offload_gb=0 and offload_group_size=0, or disable EPLB."
        )
    if vllm_config.parallel_config.enable_elastic_ep:
        raise ValueError("EPLB is not supported with elastic EP on Ascend.")


def _fix_upstream_eplb_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    """Fix the upstream ``eplb_config`` for the configured Ascend EPLB mode.

    ``ascend_config`` is the config that ``init_ascend_config`` returned for this
    ``vllm_config``. The mode is read from that typed config, so
    ``additional_config`` is neither read nor modified here.
    """
    if not vllm_config.parallel_config.enable_eplb:
        return
    upstream_eplb_config = vllm_config.parallel_config.eplb_config
    if ascend_config.eplb_config.mode == "static":
        upstream_eplb_config.__dict__.pop("_vllm_ascend_eplb_auto_selected", None)
        load_format = getattr(getattr(vllm_config, "load_config", None), "load_format", None)
        if load_format in ("sharded_state", "runai_streamer_sharded", "tensorizer", "ipc_cache", "bigtensorloader"):
            raise ValueError(f"Static EPLB does not support load_format={load_format!r}.")
        return
    if not vllm_version_is("0.35.0") and not upstream_eplb_config.rebalance:
        raise ValueError(
            "Dynamic EPLB on Ascend requires eplb_config.rebalance=True. "
            "For fixed placement, set additional_config.eplb_config.mode='static' "
            "and provide additional_config.eplb_config.expert_placement_path."
        )
    if upstream_eplb_config.communicator not in (None, "torch_gloo", "hixl"):
        raise ValueError(
            "Async EPLB on Ascend requires the torch_gloo or hixl communicator "
            f"but got {upstream_eplb_config.communicator!r}. "
            "Set eplb_config.communicator to 'torch_gloo' or 'hixl'."
        )
    if not upstream_eplb_config.use_async:
        logger.warning(
            "Synchronous EPLB is not supported on Ascend; "
            "parameter=eplb_config.use_async, value=False, "
            "action: forcing asynchronous EPLB."
        )
        upstream_eplb_config.use_async = True


def _check_ascend_config(vllm_config: VllmConfig, ascend_config) -> None:
    """Validate Ascend-specific options.

    Covers the scheduler extension policies (enable_balance_scheduling / short_request_first_config /
    dyntra_lb_config / decoder_append_prefill_enable / recompute_scheduler_enable).
    Reads from the AscendConfig singleton
    initialized from vllm_config; env fallbacks are handled inside AscendConfig.
    """
    # Validate scheduler extension policies (read ascend_config.scheduler_config)
    from vllm_ascend.core.recompute_scheduler import RecomputeSchedulerConfig

    attention_config = getattr(vllm_config, "attention_config", None)
    if (
        getattr(attention_config, "hisparse_config", None) is not None
        and ascend_config.sparse_kv_offload_config.enabled
    ):
        raise ValueError("Sparse KV offload cannot be combined with HiSparse")

    additional_config = vllm_config.additional_config
    if additional_config is None:
        vllm_config.additional_config = {}
        additional_config = vllm_config.additional_config
    scheduler_extension_config = ascend_config.scheduler_config
    decoder_append_enabled = scheduler_extension_config.decoder_append_prefill_enable
    decoder_append = decoder_append_enabled or is_decoder_append_prefill_scheduler(
        vllm_config.scheduler_config.scheduler_cls
    )
    if decoder_append:
        # Fail before Ascend policy selection can overwrite cache admission.
        _validate_decoder_append_prefill_policies(vllm_config, scheduler_extension_config)

    # enable_balance_scheduling: only supported in PD-mixed mode
    if scheduler_extension_config.enable_balance_scheduling:
        kv_transfer_config = vllm_config.kv_transfer_config
        kv_role = getattr(kv_transfer_config, "kv_role", None)
        if kv_transfer_config is not None and kv_role != "kv_both":
            raise ValueError(
                "enable_balance_scheduling only supports PD-mixed mode "
                "(kv_role='kv_both' or no kv_transfer_config), and is not supported in "
                "PD-disaggregated mode (kv_role='kv_producer'/'kv_consumer')."
            )

    _validate_kv_load_failure_policy(vllm_config)
    _validate_mooncake_connector_v1_role(vllm_config)

    # short_request_first_config requires FCFS and excludes batch-job and
    # kv-consumer paths. When profiling-chunk is also enabled, the profiling
    # chunk scheduler installs the SRF waiting queue itself.
    if scheduler_extension_config.short_request_first_config.enabled:
        kv_transfer_config = vllm_config.kv_transfer_config
        kv_role = getattr(kv_transfer_config, "kv_role", None)
        if vllm_config.scheduler_config.policy != "fcfs":
            raise ValueError(
                "ShortRequestFirst scheduling requires scheduler_config.policy='fcfs', "
                f"but got {vllm_config.scheduler_config.policy!r}."
            )
        if scheduler_extension_config.batch_job_sched_config.enabled:
            raise ValueError(
                "ShortRequestFirst scheduling cannot be enabled with batch_job_sched_config. "
                "Please disable one of them."
            )
        if kv_role == "kv_consumer":
            raise ValueError(
                "ShortRequestFirst scheduling is supported only on prefill or PD-mixed nodes, "
                "not PD-disaggregated D nodes (kv_role='kv_consumer')."
            )
        if vllm_config.scheduler_config.async_scheduling:
            vllm_config.scheduler_config.scheduler_cls = (
                "vllm_ascend.core.short_request_first_scheduler.ShortRequestFirstAsyncScheduler"
            )

    dyntra_lb_config = scheduler_extension_config.dyntra_lb_config
    if dyntra_lb_config.enabled:
        # DyntraLB targets decoder-only inference on the decode side of a
        # PD-disaggregated deployment. It balances attention KV-cache load
        # across multiple data-parallel ranks within one node.
        # It is not available on prefill or PD-mixed nodes, across multiple
        # DP nodes, or together with the other scheduling modes rejected
        # below.
        # Verified models: Qwen3-30B, Qwen3.5-35B
        if scheduler_extension_config.enable_balance_scheduling:
            raise ValueError("DyntraLB cannot be used with enable_balance_scheduling.")
        kv_transfer_config = vllm_config.kv_transfer_config
        kv_role = getattr(kv_transfer_config, "kv_role", None)
        if kv_transfer_config is None or kv_role != "kv_consumer":
            raise ValueError(
                "DyntraLB is only supported on PD-disaggregated D nodes "
                f"(kv_role='kv_consumer', but got kv_role={kv_role!r})."
            )
        parallel_config = vllm_config.parallel_config
        if parallel_config.data_parallel_size <= 1:
            raise ValueError("DyntraLB requires data_parallel_size > 1.")
        if parallel_config.nnodes_within_dp > 1:
            raise ValueError(
                "DyntraLB only supports decoder instances that run on a "
                "single node; got "
                f"nnodes_within_dp={parallel_config.nnodes_within_dp}."
            )

    # recompute_scheduler_enable: only supported on PD-disaggregated D nodes
    if scheduler_extension_config.recompute_scheduler_enable:
        kv_transfer_config = vllm_config.kv_transfer_config
        kv_role = getattr(kv_transfer_config, "kv_role", None)
        if kv_role == "kv_producer":
            logger.warning(
                "recompute_scheduler_enable is ignored on PD-disaggregated P nodes "
                "(kv_role='kv_producer') and will be deprecated on P nodes in a future release. "
                "Please remove it from P-node configs and keep it only on PD-disaggregated D nodes "
                "(kv_role='kv_consumer')."
            )
            # Write the fix back into vllm_config.additional_config so worker
            # processes (which re-create AscendConfig) observe recompute disabled.
            additional_scheduler_config = additional_config.get("scheduler_config")
            if additional_scheduler_config is None:
                additional_scheduler_config = {}
                additional_config["scheduler_config"] = additional_scheduler_config
            additional_scheduler_config["recompute_scheduler_enable"] = False
        elif kv_transfer_config is None or kv_role != "kv_consumer":
            raise ValueError(
                "recompute_scheduler_enable can only be enabled on PD-disaggregated D nodes "
                f"(kv_role='kv_consumer', but got kv_role={kv_role!r}), and is not supported in PD-mixed mode."
            )
        else:
            async_scheduling = vllm_config.scheduler_config.async_scheduling
            recompute_scheduler_config = RecomputeSchedulerConfig.initialize_from_config(vllm_config)
            recompute_scheduler_config.scheduler_cls = _get_recompute_scheduler_cls(
                async_scheduling=async_scheduling,
                dyntra_lb_enabled=dyntra_lb_config.enabled,
                decoder_append_prefill=decoder_append,
            )
            vllm_config.scheduler_config = recompute_scheduler_config

    # Checked here, not in AscendConfig: MultiConnector children re-validate the config
    # with per-child copies that cannot see sibling connectors.
    kv_transfer_config = vllm_config.kv_transfer_config
    offload_missing = kv_transfer_config is None or not kv_transfer_config.has_connector("PreemptOffloadConnector")
    # Only a real split (size > 1) needs the offload guarantee, mirroring the runner gate.
    ftpc = ascend_config.finegrained_tp_config
    if offload_missing and ftpc.requires_graph(vllm_config):
        raise AssertionError(
            "Fine-grained projection / MLP TP require PreemptOffloadConnector "
            "(via MultiConnector): a preempted request must not return to the prefill node, "
            "whose recomputed KV loses precision."
        )


def _update_compilation_modes(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    """Update compilation / cudagraph modes.

    Syncs the Ascend compilation config into additional_config, then derives
    CompilationMode / CUDAGraphMode from enforce_eager and the xlite graph config.
    """
    from vllm.config import CompilationMode
    from vllm.config.compilation import CUDAGraphMode

    compilation_config = vllm_config.compilation_config
    model_config = vllm_config.model_config
    additional_config = vllm_config.additional_config
    if additional_config is None:
        vllm_config.additional_config = {}
        additional_config = vllm_config.additional_config

    # Sync ascend compilation config and derived cache settings
    ascend_compilation_config = ascend_config.ascend_compilation_config
    if ascend_compilation_config:
        additional_config.setdefault("ascend_compilation_config", {}).update(
            vars(ascend_compilation_config)
            if not isinstance(ascend_compilation_config, dict)
            else ascend_compilation_config
        )

    # Update compilation mode in some cases
    enforce_eager: bool = getattr(model_config, "enforce_eager", False)

    # Update cudagraph_mode in some cases (read ascend_config.xlite_graph_config)
    if (xlite_config := ascend_config.xlite_graph_config).enabled:
        spec_config = vllm_config.speculative_config
        mixed_mode = CUDAGraphMode.NONE if xlite_config.full_mode else compilation_config.cudagraph_mode.mixed_mode()
        # TODO(SijieFu): properly resolve cudagraph_mode when xlite is enabled
        # V2 always uses NONE for the decode graph mode in this path.
        decode_mode = CUDAGraphMode.NONE
        if not decode_mode or mixed_mode == decode_mode:
            compilation_config.cudagraph_mode = cudagraph_mode = mixed_mode
        else:
            compilation_config.cudagraph_mode = cudagraph_mode = CUDAGraphMode((decode_mode.value, mixed_mode.value))
        if spec_config and spec_config.enforce_eager is None and cudagraph_mode:
            spec_config.enforce_eager = enforce_eager
        enforce_eager = enforce_eager or not cudagraph_mode or xlite_config.full_mode or not cudagraph_mode.mixed_mode()
        model_config.enforce_eager = enforce_eager
        logger.info_once(
            "Xlite graph enabled; falling back `compilation_config.cudagraph_mode` to %s (enforce_eager: %s)",
            compilation_config.cudagraph_mode,
            enforce_eager,
        )

    if enforce_eager:
        logger.info("Compilation disabled, using eager mode by default")
        compilation_config.mode = CompilationMode.NONE
        if compilation_config.splitting_ops is None:
            compilation_config.splitting_ops = []

    if compilation_config.mode not in [CompilationMode.NONE, CompilationMode.VLLM_COMPILE]:
        logger.warning(
            "NPU does not support compilation mode. mode=%s, action: setting CUDAGraphMode to NONE.",
            compilation_config.mode,
        )
        compilation_config.mode = CompilationMode.NONE

    # Encoder-decoder models currently only support PIECEWISE mode
    # TODO(Jian Li): Confirm this behavior and explain why
    if (
        model_config
        and model_config.is_encoder_decoder
        and compilation_config.cudagraph_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
    ):
        cudagraph_mode = (
            CUDAGraphMode.PIECEWISE if compilation_config.mode == CompilationMode.VLLM_COMPILE else CUDAGraphMode.NONE
        )
        logger.info_once(
            "Encoder-decoder models don't support %s, fallback to %s.",
            compilation_config.cudagraph_mode,
            cudagraph_mode,
        )
        compilation_config.cudagraph_mode = cudagraph_mode


def _setup_compile_backend(
    vllm_config: VllmConfig,
    compile_backend: str,
    *,
    enable_shared_expert_dp: bool = False,
) -> None:
    """Recompute cudagraph sizes and setup the compile backend.

    Recomputes cudagraph capture sizes (TP token-layout-aware), then configures
    the oot compiler and disables npugraph_ex / static kernel when the
    cudagraph mode does not support them. Writes back into additional_config
    for workers.
    """
    from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
    from vllm.config import CompilationMode
    from vllm.config.compilation import CUDAGraphMode

    compilation_config = vllm_config.compilation_config
    additional_config = vllm_config.additional_config
    if additional_config is None:
        vllm_config.additional_config = {}
        additional_config = vllm_config.additional_config

    reduced_cg_cap = getattr(compilation_config, "reduced_cg_cap", None)
    if reduced_cg_cap is not None:
        # Add the off-stride default before upstream rebuilds and truncates the list.
        reduced_cg_cap = min(reduced_cg_cap, vllm_config.scheduler_config.max_num_batched_tokens)
        compilation_config.cudagraph_capture_sizes = sorted(
            set(compilation_config.cudagraph_capture_sizes or []) | {reduced_cg_cap}
        )
        compilation_config.max_cudagraph_capture_size = None
        # Upstream resolves separate prefill/decode sizes on the first pass.
        # They were derived from the truncated grid, so regenerate them
        # alongside the restored off-stride default rather than mixing two
        # size sets. Explicit split sizes never receive reduced_cg_cap (see
        # below).
        for name in (
            "prefill_cudagraph_capture_token_sizes",
            "max_prefill_cudagraph_capture_tokens",
            "decode_cudagraph_capture_request_sizes",
            "max_decode_cudagraph_capture_requests",
        ):
            setattr(compilation_config, name, None)
        delattr(compilation_config, "reduced_cg_cap")

    # Recompute cudagraph sizes before extending splitting_ops (honors the
    # current max / size inputs after the mode adjustments above).
    scheduler_config = vllm_config.scheduler_config
    logical_max_num_tokens = scheduler_config.max_num_batched_tokens
    max_num_tokens = pad_num_tokens(logical_max_num_tokens, vllm_config, enable_shared_expert_dp)
    if max_num_tokens > logical_max_num_tokens:
        if scheduler_config.max_num_scheduled_tokens is None:
            scheduler_config.max_num_scheduled_tokens = logical_max_num_tokens
        scheduler_config.max_num_batched_tokens = max_num_tokens

    compilation_config.cudagraph_num_of_warmups = 1
    vllm_config._set_cudagraph_sizes()
    if compilation_config.cudagraph_mode != CUDAGraphMode.NONE and not vllm_config.model_config.enforce_eager:
        prefill_sizes = compilation_config.prefill_cudagraph_capture_token_sizes
        original_sizes = list(
            prefill_sizes if prefill_sizes is not None else compilation_config.cudagraph_capture_sizes or []
        )
        padded_sizes = [pad_num_tokens(size, vllm_config, enable_shared_expert_dp) for size in original_sizes]
        if padded_sizes != original_sizes:
            capture_sizes = sorted({size for size in padded_sizes if size <= max_num_tokens})
            if not capture_sizes:
                raise AssertionError(
                    f"cudagraph_capture_sizes {original_sizes} cannot be aligned "
                    f"to tp_size {vllm_config.parallel_config.tensor_parallel_size}"
                )

            if prefill_sizes is not None:
                compilation_config.prefill_cudagraph_capture_token_sizes = capture_sizes
                compilation_config.max_prefill_cudagraph_capture_tokens = capture_sizes[-1]
                vllm_config._split_cudagraph_capture_sizes(
                    False,
                    vllm_config.get_decode_cudagraph_query_lens(vllm_config.uniform_decode_query_len),
                )
                compilation_config.post_init_cudagraph_sizes()
            else:
                compilation_config.cudagraph_capture_sizes = capture_sizes
                compilation_config.max_cudagraph_capture_size = capture_sizes[-1]
                update_cudagraph_capture_sizes(vllm_config, capture_sizes)

    # Get custom compile backend for graph fusion
    compilation_config.oot_compiler = compile_backend
    compilation_config.use_inductor = False
    graph_mode = compilation_config.cudagraph_mode
    if graph_mode == CUDAGraphMode.NONE:
        compilation_config.mode = CompilationMode.NONE
        additional_config["ascend_compilation_config"]["enable_npugraph_ex"] = False
        additional_config["ascend_compilation_config"]["enable_static_kernel"] = False
        additional_config["ascend_compilation_config"]["enable_super_kernel"] = False
    elif is_breakable_cudagraph_enabled(compilation_config):
        # Breakable splits graphs at runtime, so only the compiled path configures FX splits.
        return
    elif graph_mode.requires_piecewise_compilation():
        # Our is_cuda_alike is False so we cannot reuse the assertion of upstream
        if compilation_config.mode != CompilationMode.VLLM_COMPILE:
            raise AssertionError(
                "Compilation mode should be CompilationMode.VLLM_COMPILE "
                "when cudagraph_mode piecewise cudagraphs is used, "
                "cudagraph_mode=%s",
                graph_mode,
            )
        compilation_config.set_splitting_ops_for_v1(
            all2all_backend=vllm_config.parallel_config.all2all_backend,
            data_parallel_size=vllm_config.parallel_config.data_parallel_size,
        )
        # NOTE: Theoretically, we should also add this in the attention ops; the
        # class attribute may still hold the pre-modification value after spawn.
        compilation_config.splitting_ops.extend(
            [
                "vllm::mla_forward",
                "vllm::minimax_m3_sparse_forward",
                "vllm::minimax_m3_fused_sparse_forward",
                "vllm::qwen_gdn_attention_core_norm_with_output",
                "vllm::qwen_gdn_packed_attention_core_norm_scatter_with_output",
                "vllm::qwen_gdn_packed_attention_core_norm_with_output",
                "vllm::step5_sparse_attention_forward",
            ]
        )
        # npugraph_ex compiles each piece (force_eager) and runs the static/
        # super kernel passes per piece; keep the user's
        # ascend_compilation_config flags untouched for PIECEWISE.
    elif graph_mode.has_full_cudagraphs():
        # Don't split the FX graph for static kernel; it would compile multiple times.
        compilation_config.splitting_ops = []
    else:
        logger.info("cudagraph_mode %s is unsupported on NPU; falling back to NONE.", graph_mode)
        compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        compilation_config.mode = CompilationMode.NONE
        additional_config["ascend_compilation_config"]["enable_npugraph_ex"] = False
        additional_config["ascend_compilation_config"]["enable_static_kernel"] = False
        additional_config["ascend_compilation_config"]["enable_super_kernel"] = False

    if compilation_config.mode == CompilationMode.VLLM_COMPILE:
        logger.warning_once(
            "The torch.compile model compilation path and all compiler fusion passes in vLLM Ascend "
            "are deprecated and planned for removal in the next vLLM Ascend release. "
            "See RFC #21081 for the removal plan at https://github.com/vllm-project/vllm-ascend/issues/21081"
        )


def _swa_bounded_replay_unsupported_mode(ascend_config) -> str | None:
    """Name the Ascend mode that cannot honor SWA bounded replay.

    Upstream implements the rewind inside ``Scheduler.schedule()``. Four Ascend
    modes replace that method with a verbatim copy of an older upstream body, so
    they neither rewind a prefix hit nor realize that the chunk they scheduled
    is a replay; activating any of them therefore has to turn the switch off.

    The other two modes reach upstream's ``schedule()`` and inherit the rewind:
    ``batch_job_aware_scheduler`` calls ``super()``, and
    ``short_request_first_scheduler`` does not override ``schedule()`` at all --
    it only installs a request queue. Note that ``enable_balance_scheduling`` is
    a fork despite being a monkeypatch rather than a ``scheduler_cls``, and that
    its ``super().schedule()`` fallback only applies while balancing is off.

    """
    scheduler_config = ascend_config.scheduler_config
    if scheduler_config.recompute_scheduler_enable:
        return "recompute_scheduler_enable"
    if scheduler_config.dyntra_lb_config.enabled:
        return "dyntra_lb_config"
    if scheduler_config.enable_balance_scheduling:
        return "enable_balance_scheduling"
    return None


def _downgrade_swa_bounded_replay(vllm_config: VllmConfig, ascend_config) -> None:
    """Turn the SWA bounded replay switch off where this backend cannot honor it.

    The switch defaults to on and is only read by a model the feature was
    written for, so turning it off is invisible everywhere else: such a model's
    sliding-window group then stays prefix-cacheable, which is the behavior from
    before the feature. A downgrade rather than an error, because the switch
    defaults to on while each of the modes below is an explicit user opt-in.
    """
    cache_config = vllm_config.cache_config
    if cache_config is None or not cache_config.swa_bounded_replay:
        return

    mode = _swa_bounded_replay_unsupported_mode(ascend_config)
    if mode is None:
        return

    cache_config.swa_bounded_replay = False

    from vllm_ascend.core.kv_cache_interface import supports_bounded_replay

    if not supports_bounded_replay(vllm_config.model_config):
        # Nothing would have replayed: the feature belongs to the DeepSeek-V4.1
        # tree, and a V4 model never reads the switch. Warning here would tell
        # the user a feature they never had is off.
        return

    logger.warning_once(
        "SWA bounded replay is disabled: %s schedules with a pinned copy of the "
        "scheduler, which cannot rewind a prefix hit.",
        mode,
    )


def _get_kv_transfer_kernel_block_size(vllm_config: VllmConfig, block_size: int) -> int | None:
    """Use kernel blocks only when both the model and the transfer path support them."""
    transfer_config = vllm_config.kv_transfer_config
    hf_config = getattr(vllm_config.model_config, "hf_config", None)
    get_kernel_size = getattr(hf_config, "get_kv_transfer_kernel_block_size", None)
    if transfer_config is None or not callable(get_kernel_size):
        return None

    # Memcache pooling preserves Mooncake V2's kernel-block transfers.
    if transfer_config.kv_connector in ("MooncakeConnectorV2", "MooncakePullConnector") or (
        transfer_config.kv_connector == "MultiConnector"
        and transfer_config.has_connector("MooncakeConnectorV2")
        and uses_ascend_store_memcache(transfer_config)
    ):
        return get_kernel_size(vllm_config.cache_config.cache_dtype, block_size)
    return None


def _apply_legacy_dcp_kv_interleave(vllm_config: VllmConfig) -> None:
    # TODO: When upstream removes --dcp-kv-cache-interleave-size, remove this
    # helper and the legacy field check in allows_dcp_kv_interleave_auto_resolution().
    parallel_config = vllm_config.parallel_config
    kv_transfer_config = vllm_config.kv_transfer_config
    if (
        parallel_config.decode_context_parallel_size <= 1
        or kv_transfer_config is None
        or not kv_transfer_config.is_kv_transfer_instance
    ):
        return

    # Match EngineCore's precedence for an explicitly set legacy value.
    legacy_interleave = parallel_config.dcp_kv_cache_interleave_size
    if legacy_interleave > 1 and legacy_interleave != parallel_config.cp_kv_cache_interleave_size:
        parallel_config.cp_kv_cache_interleave_size = legacy_interleave
        logger.warning_once(
            "cp_kv_cache_interleave_size is overridden by dcp_kv_cache"
            "_interleave_size. And dcp-kv-cache-interleave-size will be "
            "deprecated when PCP is fully supported."
        )


def validate_dcp_kv_interleave(vllm_config: VllmConfig, block_size: int) -> None:
    _apply_legacy_dcp_kv_interleave(vllm_config)
    parallel_config = vllm_config.parallel_config
    kv_transfer_config = vllm_config.kv_transfer_config

    if parallel_config.decode_context_parallel_size <= 1:
        return

    # Consecutive KV tokens assigned to one DCP rank before switching ranks.
    cp_kv_cache_interleave_size = parallel_config.cp_kv_cache_interleave_size
    validator = get_producer_dcp_validator(vllm_config.model_config)
    if validator is not None:
        validator.validate_kv_interleave(vllm_config.model_config, cp_kv_cache_interleave_size)
    interleave_hint = (
        "Set --cp-kv-cache-interleave-size to the final KV cache block size "
        "or omit it to use that size automatically. "
        "Remove the legacy --dcp-kv-cache-interleave-size if set."
    )

    kernel_block_size = _get_kv_transfer_kernel_block_size(vllm_config, block_size)
    if kernel_block_size is not None:
        if (
            cp_kv_cache_interleave_size <= 0
            or block_size % cp_kv_cache_interleave_size
            or cp_kv_cache_interleave_size % kernel_block_size
        ):
            raise ValueError(
                "Mooncake DCP requires the interleave size to divide the KV cache block size "
                "and be a positive multiple of the kernel block size. "
                f"Got interleave={cp_kv_cache_interleave_size}, block_size={block_size}, "
                f"kernel_block_size={kernel_block_size}. {interleave_hint}"
            )
        return

    if block_size == cp_kv_cache_interleave_size:
        return
    if kv_transfer_config is not None:
        raise ValueError(
            "DCP with P/D disaggregation or KV pooling requires the interleave size "
            "to match the KV cache block size. "
            f"Got interleave={cp_kv_cache_interleave_size}, block_size={block_size}. {interleave_hint}"
        )

    if model_uses_sfa_sparse(vllm_config.model_config, include_kpool=True):
        logger.warning_once(
            "The current SFA decode-context-parallel implementation requires "
            f"cp_kv_cache_interleave_size({cp_kv_cache_interleave_size})"
            f" == block_size({block_size}). "
            f"Override cp_kv_cache_interleave_size to {block_size}."
        )
        parallel_config.cp_kv_cache_interleave_size = block_size


def allows_dcp_kv_interleave_auto_resolution(vllm_config: VllmConfig) -> bool:
    """Return whether this configuration allows automatic DCP interleave resolution.

    This stays true after the interleave is resolved so workers can sync the
    final value to draft configs. The legacy setting must be at its default.
    """
    transfer_config = getattr(vllm_config, "kv_transfer_config", None)
    if transfer_config is None or not transfer_config.is_kv_transfer_instance:
        return False

    parallel_config = vllm_config.parallel_config
    return (
        parallel_config.decode_context_parallel_size > 1
        and parallel_config._allow_auto_resolve_cp_interleave_size
        and parallel_config.dcp_kv_cache_interleave_size == 1
    )


def adjust_dcp_kv_cache_interleave_size(
    vllm_config: VllmConfig,
    kv_cache_groups: list[KVCacheGroup],
) -> None:
    """Fill the default DCP KV cache interleave from the global cache groups."""
    if (
        not kv_cache_groups
        or not allows_dcp_kv_interleave_auto_resolution(vllm_config)
        or vllm_config.parallel_config.cp_kv_cache_interleave_size != 1
    ):
        return

    # Prefer groups that participate in prefix caching.
    block_sizes = [group.block_size for group in kv_cache_groups if group.prefix_cacheable]
    block_size = min(block_sizes or [group.block_size for group in kv_cache_groups])
    validator = get_producer_dcp_validator(vllm_config.model_config)
    if validator is not None:
        validator.validate_kv_interleave(vllm_config.model_config, block_size)
    if block_size != 1:
        logger.info_once(
            "KV transfer with DCP adjusts cp_kv_cache_interleave_size from 1 to block_size %d.",
            block_size,
        )
    vllm_config.parallel_config.cp_kv_cache_interleave_size = block_size


def _validate_initial_dcp_kv_interleave(vllm_config: VllmConfig) -> None:
    # KV cache grouping fills the omitted interleave from the final block size.
    skip_initial_validation = (
        vllm_config.parallel_config.cp_kv_cache_interleave_size == 1
        and allows_dcp_kv_interleave_auto_resolution(vllm_config)
    )
    if not skip_initial_validation:
        validate_dcp_kv_interleave(vllm_config, vllm_config.cache_config.block_size)


def _is_supported_flash_attn_draft(spec: SpeculativeConfig, model_tag: str | None) -> bool:
    """Match supported target/draft pairs against the live loader tag."""
    # V2 keeps the target model_config while loading the draft. Match the live
    # loader tag so the target and other auxiliary models retain their backend.
    target = spec.target_model_config
    if spec.method == "dflash":
        target_text_config = getattr(target, "hf_text_config", None)
        return (
            model_tag == "dflash_head"
            and target_text_config is not None
            and target_text_config.model_type in ("glm_moe_dsa", "glm5_next_text", "qwen4_exp", "qwen4_exp_text")
            and "DFlash2DraftModel" in (spec.draft_model_config.architectures or ())
        )
    if spec.method == "dspark":
        supported_target_architectures = _MINIMAX_M3_ARCHITECTURES | {"GlmMoeDsaForCausalLM"}
        target_config = getattr(target, "hf_config", None)
        target_architectures = getattr(target_config, "architectures", None) or ()
        supports_device_lengths = getattr(target_config, "supports_dspark_device_length_flash_attn", False) is True
        return (
            model_tag == "dspark_head"
            and (supports_device_lengths or not supported_target_architectures.isdisjoint(target_architectures))
            and "Qwen3DSparkModel" in (spec.draft_model_config.architectures or ())
        )
    return False


def _validate_flash_attn_backend(backend_key, selector) -> bool:
    """Select CANN FlashAttn for eligible A5 target/draft pairs."""
    # backend_key is (use_mla, use_sparse, use_compress).
    if backend_key != (False, False, False) or not get_current_hardware_profile().supports(
        HardwareCapability.DEVICE_LENGTH_FLASH_ATTN
    ):
        return False

    from vllm.compilation import backends
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    spec = config.speculative_config if config is not None else None
    if spec is None or spec.draft_model_config is None:
        return False
    model_tag = getattr(backends, "model_tag", None)
    if model_tag == "backbone" and getattr(getattr(config, "quant_config", None), "enable_c8_quant", False):
        return False
    if model_tag == "dspark_head" and {
        "MiniMaxM31FlashA3DSparkModel",
        "DSparkMiniMaxDraftModel",
    }.intersection(spec.draft_model_config.architectures or ()):
        return _validate_minimax_dspark_flash_attn(config, selector)
    if "Qwen3ForCausalLM" not in (
        config.model_config.hf_config.architectures or ()
    ) and not _is_supported_flash_attn_draft(spec, model_tag):
        return False

    from vllm_ascend.attention.fa_v1 import AscendFlashAttentionBackend

    return (
        selector.head_size in AscendFlashAttentionBackend.get_supported_head_sizes()
        # CANN FlashAttn requires FP16/BF16 Q and unquantized KV.
        and selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        # These features require additional metadata or batch-invariance guarantees.
        and not (
            selector.use_dcp
            or selector.use_mm_prefix
            or selector.use_rswa
            or selector.use_batch_invariant
            or selector.use_per_head_quant_scales
        )
    )


def _validate_minimax_dspark_flash_attn(config, selector) -> bool:
    """Keep the Flash checkpoint's eager-only guards separate from M3 drafts."""
    from vllm.v1.attention.backend import AttentionType

    spec = config.speculative_config
    if spec.method != "dspark":
        return False
    if spec.target_model_config.hf_text_config.model_type not in ("minimax_m3_text", "minimax_m3_vl_text"):
        return False
    parallel = config.parallel_config
    return (
        parallel.pipeline_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not getattr(spec, "enable_adaptive_verification", False)
        and selector.attn_type == AttentionType.DECODER
        and selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        and not (
            getattr(selector, "use_pcp", False)
            or selector.use_dcp
            or selector.use_mm_prefix
            or selector.use_per_head_quant_scales
            or selector.use_batch_invariant
            or getattr(selector, "use_rswa", False)
            or getattr(selector, "use_adaptive_verification", False)
        )
    )


def _validate_fa3_common_constraints(config, selector) -> bool:
    """Validate the selected layer's attention properties and FA3 availability."""
    from vllm.v1.attention.backend import AttentionType

    return (
        selector.attn_type == AttentionType.DECODER
        and selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        and not any(
            getattr(selector, flag, False)
            for flag in (
                "has_sink",
                "use_dcp",
                "use_mm_prefix",
                "use_per_head_quant_scales",
                "use_batch_invariant",
                "use_adaptive_verification",
                "use_rswa",
            )
        )
        and not getattr(config.speculative_config, "enable_adaptive_verification", False)
        and util.find_spec("flash_attn_npu_3") is not None
    )


def _validate_fa3_global_constraints(config, *, allow_local_draft: bool) -> bool:
    """Validate target-global constraints unless a local draft explicitly owns FA3."""
    if allow_local_draft:
        return True
    parallel = config.parallel_config
    return (
        parallel.pipeline_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and not getattr(config.quant_config, "enable_c8_quant", False)
    )


def _validate_flash_attn_npu_3(backend_key, selector) -> bool:
    """Select the optional FA3 backend for compatible target and draft layers."""
    profile = get_current_hardware_profile()
    if backend_key != (False, False, False) or not profile.supports(HardwareCapability.FLASH_ATTN_NPU_3):
        return False

    # Model configuration imports platforms during initialization.
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None or config.model_config is None:
        return False
    spec = config.speculative_config
    if spec is None or spec.draft_model_config is None:
        return False
    from vllm.compilation import backends

    model_tag = getattr(backends, "model_tag", None)
    target_hf_config = getattr(getattr(spec, "target_model_config", None), "hf_config", None)
    if (
        model_tag == "dspark_head"
        and getattr(target_hf_config, "supports_dspark_device_length_flash_attn", False) is True
    ):
        from vllm_ascend.device.device_config import get_ascend_device_type
        from vllm_ascend.device.hardware import AscendDeviceType

        if get_ascend_device_type() is AscendDeviceType.A3:
            # Validate the draft layer independently of the target's C8 cache.
            return _validate_fa3_common_constraints(config, selector)

    local_glm_dflash = (
        spec.method == "dflash"
        and _is_supported_flash_attn_draft(spec, model_tag)
        and not getattr(selector, "use_pcp", False)
    )
    if not (local_glm_dflash or _uses_minimax_fa3(config) or _uses_step5_fa3(config) or _uses_qwen_fa3(config)):
        return False
    return (
        config.cache_config.cache_dtype in ("auto", "float16", "bfloat16")
        and _validate_fa3_common_constraints(config, selector)
        and _validate_fa3_global_constraints(config, allow_local_draft=local_glm_dflash)
    )


def _uses_step5_fa3(config) -> bool:
    """Select Step5 attention on hardware profiles that enable this model family."""
    architectures = config.model_config.hf_config.architectures or ()
    return FlashAttentionNpu3Model.STEP5 in get_current_hardware_profile().flash_attn_npu_3_models and bool(
        {"Step5ForCausalLM", "Step5ForConditionalGeneration", "Step5MTP"}.intersection(architectures)
    )


def _uses_minimax_fa3(config) -> bool:
    """Keep unrelated models and drafts on their configured attention backend."""
    architectures = config.model_config.hf_config.architectures or ()
    spec = config.speculative_config
    target = getattr(spec, "target_model_config", None)
    target_hf = getattr(target, "hf_config", None)
    draft_architectures = {
        "DSparkMiniMaxDraftModel",
        "MiniMaxM31FlashA3DSparkModel",
        "Qwen3DSparkModel",
        "Qwen3OmniDSparkModel",
    }
    return (
        FlashAttentionNpu3Model.MINIMAX in get_current_hardware_profile().flash_attn_npu_3_models
        and getattr(spec, "method", None) in ("dspark",)
        and bool(draft_architectures.intersection(architectures))
        and bool(_MINIMAX_M3_ARCHITECTURES.intersection(getattr(target_hf, "architectures", None) or ()))
    )


def _uses_qwen_fa3(config: VllmConfig) -> bool:
    from vllm.compilation import backends

    architectures = config.model_config.hf_config.architectures or ()
    models = get_current_hardware_profile().flash_attn_npu_3_models
    if FlashAttentionNpu3Model.QWEN3 in models and "Qwen3ForCausalLM" in architectures:
        return True
    if FlashAttentionNpu3Model.QWEN not in models or QWEN_FA3_TARGETS.isdisjoint(architectures):
        return False
    # DFlash keeps the target model config while loading the draft.
    spec = config.speculative_config
    return (
        backends.model_tag in ("backbone", "dflash_head")
        and spec.method == "dflash"
        and "DFlash2DraftModel" in (spec.draft_model_config.architectures or ())
    )


def _validate_fa3_backend(key, _attn_selector_config):
    rl_config = get_ascend_config().rl_config
    if not (rl_config.enabled and rl_config.enable_training_consistency):
        logger.info(
            "FA3 will not be enabled when rl_config.enable_training_consistency is false. "
            "Note that Ascend NPU will use its registered plugin backend instead."
        )
        return False
    if key != (False, False):
        raise ValueError("FA3 backend does not support MLA and SFA.")
    if util.find_spec("flash_attn_npu_v3") is None:
        raise ValueError(
            "flash_attn_npu_v3 is not installed but FA3 backend is requested. "
            "Please install flash_attn_npu_v3 to enable FA3."
        )
    mod = import_module("flash_attn_npu_v3")
    if not hasattr(mod, "flash_attn_with_kvcache"):
        raise ValueError(
            "flash_attn_npu_v3 is installed but does not provide "
            "flash_attn_with_kvcache. Please check flash_attn_npu_v3 "
            "whether it supports flash_attn_with_kvcache."
        )
    logger.info(
        "In training-inference consistency scenario, FA3 will be enabled, which may cause performance degradation."
    )
    return True


def _get_reduced_cg_cap(vllm_config: VllmConfig) -> int | None:
    """Return Ascend's reduced capture cap, or None to preserve explicit settings.

    This helper corresponds to the upstream block under
    "determine the initial max_cudagraph_capture_size" when
    `compilation_config.max_cudagraph_capture_size is None`.

    Ascend injects this default earlier via `apply_config_platform_defaults()`
    so the rest of `_set_cudagraph_sizes()` can keep using upstream logic for
    size-list generation, token-cap clipping, SP filtering, and later
    post-processing. The only intentional difference from upstream is removing
    the CUDA-oriented trailing `* 2`: Ascend wants the default capture upper
    bound to track `max_num_seqs * decode_query_len`, capped at 512.

    Returning `None` means the platform should not inject a default. This
    covers the cases where the user has already provided either
    `max_cudagraph_capture_size` or `cudagraph_capture_sizes`.
    """
    compilation_config = vllm_config.compilation_config
    if compilation_config.max_cudagraph_capture_size is not None:
        return None
    if compilation_config.cudagraph_capture_sizes is not None:
        return None
    if any(
        getattr(compilation_config, name) is not None
        for name in (
            "prefill_cudagraph_capture_token_sizes",
            "max_prefill_cudagraph_capture_tokens",
            "decode_cudagraph_capture_request_sizes",
            "max_decode_cudagraph_capture_requests",
            "max_decode_cudagraph_capture_tokens",
        )
    ):
        return None

    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    max_num_seqs = getattr(scheduler_config, "max_num_seqs", None)
    if max_num_seqs is None:
        return None

    decode_query_len = 1
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config and speculative_config.num_speculative_tokens:
        decode_query_len += speculative_config.num_speculative_tokens

    return min(max_num_seqs * decode_query_len, 512)


def _validate_decoder_append_prefill_policies(vllm_config, config) -> None:
    """Reject unimplemented policy combinations, not standalone scheduler use.

    This feature targets long-input, short-output agentic requests on
    PD-disaggregated Decoders. These are current support boundaries, not
    restrictions on all agentic workloads or on using a proxy in general.
    """
    unsupported = (
        # Balance has no PD-disaggregated P/D implementation.
        (config.enable_balance_scheduling, "balance", "only supports PD-mixed deployments"),
        # Append-prefill violates DyntraLB's decode-only execution contract.
        (
            config.dyntra_lb_config.enabled,
            "dyntra_lb",
            "DyntraLB is currently unsupported: it requires decode-only Decoder instances",
        ),
        # P nodes may still use ShortRequestFirst independently.
        (
            config.short_request_first_config.enabled,
            "short_request_first",
            "supports prefill or PD-mixed nodes, not PD-disaggregated Decoders",
        ),
        # BatchJobAware targets throughput-first job grouping, with no
        # starvation prevention. Defer composition for this agentic workload;
        # it is not inherently incompatible with online APIs or proxies.
        (
            config.batch_job_sched_config.enabled,
            "batch_job",
            "BatchJobAware composition is deferred: this feature targets long-input, short-output agentic requests, "
            "rather than throughput-first batch jobs with job-level decode-length prioritization",
        ),
    )
    conflicts = [f"{name}: {reason}" for enabled, name, reason in unsupported if enabled]
    if conflicts:
        raise ValueError(
            "Decoder append-prefill is incompatible with these currently unsupported policies: " + "; ".join(conflicts)
        )
    # The feature flag and an explicit append-prefill scheduler require the same role.
    kv_transfer_config = vllm_config.kv_transfer_config
    kv_role = getattr(kv_transfer_config, "kv_role", None)
    if kv_transfer_config is None or kv_role != "kv_consumer":
        raise ValueError(
            "Decoder append-prefill is only supported on PD-disaggregated D nodes "
            f"(kv_role='kv_consumer', but got kv_role={kv_role!r})."
        )
    if not vllm_config.cache_config.enable_prefix_caching:
        raise ValueError("Decoder append-prefill requires --enable-prefix-caching on the Decoder.")
    selected = vllm_config.scheduler_config.scheduler_cls
    if not is_decoder_append_prefill_scheduler(selected):
        return
    name = selected.__name__ if isinstance(selected, type) else selected.rsplit(".", 1)[-1]
    if "Recompute" in name and not config.recompute_scheduler_enable:
        raise ValueError("The combined scheduler requires recompute_scheduler_enable.")
    if bool(vllm_config.scheduler_config.async_scheduling) != name.startswith("Async"):
        raise ValueError("Select the decoder cache admission class matching async_scheduling.")


def _get_recompute_scheduler_cls(
    *,
    async_scheduling: bool,
    dyntra_lb_enabled: bool,
    decoder_append_prefill: bool = False,
) -> str:
    if decoder_append_prefill:
        module = "vllm_ascend.core.decoder_append_prefill_scheduler"
        name = (
            "AsyncDecoderAppendPrefillRecomputeScheduler"
            if async_scheduling
            else "DecoderAppendPrefillRecomputeScheduler"
        )
        return f"{module}.{name}"
    if dyntra_lb_enabled:
        if async_scheduling:
            return "vllm_ascend.core.recompute_scheduler.AsyncDyntraLBRecomputeScheduler"
        return "vllm_ascend.core.recompute_scheduler.DyntraLBRecomputeScheduler"
    if async_scheduling:
        return "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler"
    return "vllm_ascend.core.recompute_scheduler.RecomputeScheduler"


def _get_decoder_append_prefill_scheduler_cls(*, async_scheduling: bool) -> str:
    if async_scheduling:
        return "vllm_ascend.core.decoder_append_prefill_scheduler.AsyncDecoderAppendPrefillScheduler"
    return "vllm_ascend.core.decoder_append_prefill_scheduler.DecoderAppendPrefillScheduler"


def _get_dyntra_lb_scheduler_cls(*, async_scheduling: bool) -> str:
    if async_scheduling:
        return "vllm_ascend.core.dyntra_lb_scheduler.AsyncDyntraLBScheduler"
    return "vllm_ascend.core.dyntra_lb_scheduler.DyntraLBScheduler"


def _select_attn_backend_cls(attn_selector_config) -> str:
    use_compress = getattr(attn_selector_config, "use_compress", False)
    use_mla = attn_selector_config.use_mla
    use_sparse = attn_selector_config.use_sparse
    key = (use_mla, use_sparse)
    backend_key = (*key, use_compress)

    if not attn_selector_config.use_pcp and _validate_fa3_backend(key, attn_selector_config):
        return "vllm_ascend.attention.fa3_v1.AscendFABackend"

    if _validate_flash_attn_backend(backend_key, attn_selector_config):
        # vLLM resolves this import path to the backend class.
        return "vllm_ascend.attention.fa_v1.AscendFlashAttentionBackend"

    if _validate_flash_attn_npu_3(backend_key, attn_selector_config):
        return "vllm_ascend.attention.flash_attention_v3.AscendFlashAttentionBackend"

    backend_map = {
        (True, False, False): "vllm_ascend.attention.mla_v1.AscendMLABackend",
        (False, False, False): "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
        (True, True, False): "vllm_ascend.attention.sfa_v1.AscendSFABackend",
        (True, False, True): "vllm_ascend.attention.dsa_v1.AscendDSABackend",
    }
    compatibility_backend_map = {
        (
            False,
            False,
        ): "vllm_ascend._310p.attention.attention_v1.AscendAttentionBackend310",
        # TODO If MLA/SFA is supported in the future, consider implementing the logic described in these comments.
        # (True, False): "...AscendMLABackend310",
        # (True, True):  "...AscendSFABackend310",
    }

    if get_current_hardware_profile().attention_backend_family is AttentionBackendFamily.COMPATIBILITY:
        return compatibility_backend_map.get(key, compatibility_backend_map[(False, False)])

    if attn_selector_config.use_pcp:
        pcp_backend_map = {
            (True, False, False): "vllm_ascend.attention.mla_v1.AscendMLABackend",
            (False, False, False): "vllm_ascend.attention.attention_v1.AscendAttentionBackend",
            (True, True, False): "vllm_ascend.attention.sfa_v1.AscendSFABackend",
            (True, False, True): "vllm_ascend.attention.dsa_v1.AscendDSABackend",
        }
        pcp_backend = pcp_backend_map.get(backend_key)
        if pcp_backend is None:
            raise NotImplementedError(f"Ascend MRV2 PCP does not support attention backend {backend_key}.")
        return pcp_backend

    return backend_map[backend_key]
