#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# This file is a part of the vllm-ascend project.
#


from __future__ import annotations

import math
import os
from importlib import import_module
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import torch
import vllm.envs as envs_vllm
from vllm.logger import logger
from vllm.platforms import Platform, PlatformEnum

# todo: please remove it when solve cuda hard code in vllm
os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"

from vllm_ascend.ascend_config import KVPPConfig, get_ascend_config, init_ascend_config
from vllm_ascend.attention.context_parallel.generic_dcp import (
    ProducerDCPValidator,
    get_producer_dcp_validator,
    is_pooled_pcp_producer,
    validate_producer_dcp_config,
)
from vllm_ascend.device.device_config import is_950
from vllm_ascend.device.hardware_profile import (
    AttentionBackendFamily,
    DeviceAdaptorFamily,
    HardwareCapability,
    QuantizationBackendFamily,
    get_current_hardware_profile,
)
from vllm_ascend.temp import (
    _MINIMAX_M3_ARCHITECTURES,
    _check_ascend_config,
    _downgrade_swa_bounded_replay,
    _fix_upstream_eplb_config,
    _force_fx_aot_cache,
    _get_decoder_append_prefill_scheduler_cls,
    _get_dyntra_lb_scheduler_cls,
    _get_reduced_cg_cap,
    _setup_compile_backend,
    _update_compilation_modes,
    _validate_eplb_config,
    _validate_fa3_backend,
    _validate_flash_attn_backend,
    _validate_flash_attn_npu_3,
    _validate_initial_dcp_kv_interleave,
)

# isort: off
from vllm_ascend.utils import (
    ASCEND_QUANTIZATION_METHOD,
    COMPILATION_PASS_KEY,
    COMPRESSED_TENSORS_METHOD,
    FP8_METHOD,
    dsv4_skips_indexer_topk,
    get_dsv4_compress_ratio,
    bootstrap_custom_op_env,
    bootstrap_flashinfer_op_env,
    check_kv_extra_config,
    enable_sfa_dcp,
    is_c8_mxfp_kv_quant,
    is_moe_model,
    model_supports_dcp,
    model_uses_kpool_indexer,
    refresh_block_size,
    enable_sp,
    vllm_version_is,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig
    from vllm.utils import FlexibleArgumentParser
    from vllm.v1.attention.backends.mla.prefill.base import MLAPrefillBackend
    from vllm.v1.attention.backends.mla.prefill.selector import MLAPrefillSelectorConfig
    from vllm_ascend.ascend_config import AscendConfig
else:
    ModelConfig = None
    VllmConfig = None
    FlexibleArgumentParser = None
    MLAPrefillBackend = None
    MLAPrefillSelectorConfig = None
    AscendConfig = None


_CUSTOM_OP_REGISTERED = False
# TODO: Temporary Ascend allowlist overriding the upstream breakable-graph
# Remove once all models finish breakable-graph migration.
_ASCEND_BREAKABLE_CUDAGRAPH_ARCHITECTURES: frozenset[str] = frozenset(
    {
        "Glm5NextForConditionalGeneration",
        "DeepseekV4ForCausalLM",
        "DeepseekV4ForConditionalGeneration",
        "DeepSeekV4MTPModel",
        "DeepseekV41ForCausalLM",
    }
)
_DEVICE_VISIBILITY_ENV_VAR = "ASCEND_RT_VISIBLE_DEVICES"


def apply_ascend_breakable_cudagraph_allowlist() -> None:
    """Apply Ascend's breakable-graph allowlist in the current process."""
    from vllm.config import vllm as _vllm_config

    _vllm_config.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = _ASCEND_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    _vllm_config.default_breakable_cudagraph_architectures.cache_clear()


def _split_visible_devices(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _is_ray_backend(value: Any) -> bool:
    if value is None:
        return False
    return value == "ray" or getattr(value, "value", None) == "ray"


def _is_ray_deployment(engine_args) -> bool:
    """Whether this launch will resolve to the Ray executor.

    ``--distributed-executor-backend`` is the explicit switch, but vLLM also
    selects Ray when ``--data-parallel-backend ray`` is set without an explicit
    executor: ``ParallelConfig.__post_init__`` applies that default *after*
    ``parse_args``. This parse-time hook must therefore inspect both fields,
    otherwise it rewrites ``ASCEND_RT_VISIBLE_DEVICES`` for a launch that ends up
    on Ray even though vLLM ignores ``device_ids`` there.
    """
    if _is_ray_backend(getattr(engine_args, "distributed_executor_backend", None)):
        return True
    return getattr(engine_args, "data_parallel_backend", None) == "ray"


def _narrow_visible_devices_to_device_ids(engine_args) -> None:
    """Restrict ``ASCEND_RT_VISIBLE_DEVICES`` to the chips named by ``device_ids``.

    ``--device-ids`` only renumbers the device a worker eventually binds; it never
    restricts what the process can see. vLLM resolves the model architecture while
    it builds the engine config, and that import path reaches
    ``vllm.third_party.flash_linear_attention.ops.utils.get_all_max_shared_mem()``,
    which queries every device in ``device_count()``. torch_npu creates an ACL
    context per query, so ``ASCEND_RT_VISIBLE_DEVICES=4,5 --device-ids 1``
    initializes chip 4 as well and npu-smi reports a process on both cards.

    Narrowing the environment before that import keeps every other chip untouched.
    The ids are renumbered to ``0..N-1`` so the worker-side two-stage mapping
    (local_rank -> assigned id -> visible ordinal) resolves the same physical
    chips, and child processes inherit the narrowed set.
    """
    device_ids = getattr(engine_args, "device_ids", None)
    if not device_ids:
        return

    # Ray selects devices through placement groups; --device-ids is ignored and
    # vLLM already warns about it. ``--data-parallel-backend ray`` selects Ray
    # implicitly (ParallelConfig.__post_init__), so check that path too.
    if _is_ray_deployment(engine_args):
        return

    # UUIDs need the CANN-side translation, which already resolves them to the
    # physical chip; rewriting the environment would break that mapping.
    if any(not isinstance(device_id, int) for device_id in device_ids):
        return

    current_env = os.environ.get(_DEVICE_VISIBILITY_ENV_VAR, "")
    visible = _split_visible_devices(current_env)
    if not visible:
        # Nothing restricts us today: the ids are already physical chip ids.
        physical = [str(device_id) for device_id in device_ids]
    else:
        # Integer ids are zero-based indices into the visible list. Leave an
        # out-of-range value alone so vLLM reports it with its own message.
        if any(device_id < 0 or device_id >= len(visible) for device_id in device_ids):
            return
        physical = [visible[device_id] for device_id in device_ids]

    if len(set(physical)) != len(physical):
        # vLLM rejects duplicate ids later; keep the error path untouched.
        return

    new_env = ",".join(physical)
    if new_env == current_env:
        return

    os.environ[_DEVICE_VISIBILITY_ENV_VAR] = new_env
    engine_args.device_ids = list(range(len(physical)))
    logger.info(
        "Narrowed %s from %s to %s for device ids %s; no other NPU will be initialized.",
        _DEVICE_VISIBILITY_ENV_VAR,
        current_env or "<unset>",
        new_env,
        engine_args.device_ids,
    )


def _install_device_id_narrowing(parser) -> None:
    """Narrow the visible NPU set as soon as the CLI arguments are parsed.

    ``pre_register_and_update`` runs while vLLM assembles the argument parser,
    which is before ``parse_args`` and long before ``EngineArgs`` resolves the
    model architecture. Wrapping the parser keeps the hook inside the public
    platform API: no vLLM object is replaced, and the wrapper only affects the
    parser instance handed to the platform.
    """

    if getattr(parser, "_ascend_device_id_narrowing_installed", False):
        return
    parser._ascend_device_id_narrowing_installed = True

    for name in ("parse_args", "parse_known_args"):
        original = getattr(parser, name, None)
        if original is None:
            continue

        def wrapper(*args, _original=original, **kwargs):
            result = _original(*args, **kwargs)
            namespace = result[0] if isinstance(result, tuple) else result
            _narrow_visible_devices_to_device_ids(namespace)
            return result

        setattr(parser, name, wrapper)


class NPUPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name: str = "npu"
    device_type: str = "npu"
    simple_compile_backend: str = "eager"  # Disable torch.compile()
    ray_device_key: str = "NPU"
    device_control_env_var: str = "ASCEND_RT_VISIBLE_DEVICES"
    ray_noset_device_env_vars: list[str] = [
        "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES",
    ]
    dispatch_key: str = "PrivateUse1"

    supported_quantization: list[str] = [
        ASCEND_QUANTIZATION_METHOD,
        COMPRESSED_TENSORS_METHOD,
        FP8_METHOD,
        "deepseek_v4_fp8",
        "inkling2",
        "modelopt_mxfp8",
        "mxfp8",
    ]

    @classmethod
    def supports_eplb(cls) -> bool:
        return True

    @classmethod
    def check_and_update_eplb_config(cls, parallel_config: ParallelConfig) -> None:
        from vllm_ascend.patch.platform.patch_eplb import select_provisional_eplb_communicator

        config = parallel_config.eplb_config
        if config.policy is None:
            config.policy = "stair"
        if config.policy not in ("default", "stair"):
            raise ValueError(f"Unknown Ascend EPLB policy: {config.policy!r}")
        if config.communicator is None:
            select_provisional_eplb_communicator(config)
        elif config.communicator not in ("hixl", "torch_gloo"):
            raise ValueError(f"Ascend EPLB requires the torch_gloo or hixl communicator, got {config.communicator!r}.")

    @classmethod
    def get_kv_cache_config_builder_cls(cls, vllm_config: VllmConfig) -> str:
        return "vllm_ascend.core.kv_cache_config_builder.AscendKVCacheConfigBuilder"

    @property
    def pass_key(self) -> str:
        """
        Inductor config key for the PassManager custom pass, for example 'post_grad_custom_post_pass'.
        It is a parameter of inductor_config used to register custom passes.
        Currently, we only use Inductor's 'pattern matcher' functionality, so we define our own pass_key.
        """
        return COMPILATION_PASS_KEY

    @classmethod
    def manual_seed_all(cls, seed: int) -> None:
        pass

    @classmethod
    def register_triton_kernel_overrides(cls) -> None:
        # 310P (the compatibility adaptor family) runs its own MRV1-aligned
        # sampler post-processing instead of the Triton dispatcher table;
        # register that path and stop there.
        if get_current_hardware_profile().device_adaptor_family is DeviceAdaptorFamily.COMPATIBILITY:
            from vllm_ascend._310p.worker.v2.sample.dispatch import register_sampling_kernel_overrides

            register_sampling_kernel_overrides()
            return

        # Upstream platform hook (called from init_worker before any Triton
        # kernel launch). Installs the NPU kernel overrides through the
        # official dispatcher, replacing the retired
        # patch/worker/patch_triton.py monkey patch. The HAS_TRITON guard
        # mirrors the old import guard in patch/worker/__init__.py.
        from vllm.triton_utils import HAS_TRITON

        if not HAS_TRITON:
            return

        from vllm_ascend.triton_kernel_overrides import register_triton_kernels

        register_triton_kernels()

    @classmethod
    def visible_device_id_to_physical_device_id(cls, device_id: int) -> int:
        """Resolve a bound runtime device ordinal to its host physical NPU ID.

        Call after torch.npu.set_device. CANN resolves visibility reordering
        and container remapping; device_id is not a vLLM local rank.
        """
        # Keep runtime initialization lazy and independent of compute-op flags.
        bootstrap_custom_op_env()
        bootstrap_flashinfer_op_env()
        import_module("vllm_ascend.vllm_ascend_C")
        return torch.ops._C_ascend.get_physical_device_id(device_id)

    def is_sleep_mode_available(self) -> bool:
        return True

    def is_cumem_allocator_available(self) -> bool:
        # vLLM main gates sleep mode on the platform reporting a
        # usable cumem allocator. NPU provides its own ``CaMemAllocator``
        # (vllm_ascend.device_allocator.camem), so report availability here.
        # ModelConfig validation runs before custom-op init, so avoid importing
        # the extension and just declare support.
        return True

    @classmethod
    def is_pin_memory_available(cls):
        return True

    @classmethod
    def get_moe_backends(cls) -> dict[str, type[Any]]:
        from vllm_ascend.ops.fused_moe.deepgemm_mega_moe import DEEPGEMM_MEGA_MOE_OPT_BACKEND, DeepGemmExperts

        return {
            DEEPGEMM_MEGA_MOE_OPT_BACKEND: DeepGemmExperts,
        }

    @classmethod
    def get_accelerator_view_from_cpu_tensor(cls, cpu_tensor: torch.Tensor) -> torch.Tensor:
        if not cpu_tensor.is_pinned():
            raise RuntimeError("NPU UVA requires pinned host memory")

        import vllm_ascend.vllm_ascend_C  # type: ignore[import-untyped]  # noqa: F401

        view = torch.ops._C_ascend.get_npu_view_from_cpu_tensor(cpu_tensor)
        if view is None:
            raise RuntimeError("NPU UVA requires PYTORCH_NPU_ALLOC_CONF=pinned_mem_register:True")
        return view

    @classmethod
    def get_hisparse_backend_cls(cls) -> str:
        from vllm_ascend.hisparse.host_pool import share_host_pool_for_planning

        # Core resolves this name on each lookup and caches instances by class name.
        if share_host_pool_for_planning.get():
            return "vllm_ascend.hisparse.backend.AscendSharedHostHiSparseBackend"
        return "vllm_ascend.hisparse.backend.AscendHiSparseBackend"

    @classmethod
    def opaque_attention_op(cls) -> bool:
        return True

    @classmethod
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    def support_static_graph_mode(cls) -> bool:
        return True

    @classmethod
    def use_custom_op_collectives(cls) -> bool:
        return True

    @classmethod
    def get_device_capability(cls, device_id: int = 0):
        return None

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return torch.npu.get_device_name(device_id)

    @classmethod
    def inference_mode(cls):
        return torch.inference_mode()

    @classmethod
    def set_device(cls, device: torch.device):
        torch.npu.set_device(device)

    @classmethod
    def get_pass_manager_cls(cls) -> str:
        """
        Get the pass manager class for this platform.
        It will be registered as a custom pass under the current_platform.pass_key.
        """
        return "vllm_ascend.compilation.graph_fusion_pass_manager.GraphFusionPassManager"

    @classmethod
    def get_compile_backend(self) -> str:
        """
        Get the custom compile backend. Previously, we used EagerAdaptor by default.
        To use graph fusion operations, we defined our own backend compiler.
        """
        return "vllm_ascend.compilation.compiler_interface.AscendCompiler"

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm_ascend.lora.punica_npu.PunicaWrapperNPU"

    @classmethod
    def get_current_memory_usage(cls, device: torch.types.Device | None = None) -> float:
        torch.npu.reset_peak_memory_stats(device)
        return torch.npu.max_memory_allocated(device)

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return "vllm_ascend.distributed.device_communicators.npu_communicator.NPUCommunicator"

    @classmethod
    def get_static_graph_wrapper_cls(cls) -> str:
        """
        Get piecewise backend class for piecewise graph.
        """
        return "vllm_ascend.compilation.acl_graph.ACLGraphWrapper"  # noqa

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        device_props = torch.npu.get_device_properties(device_id)
        if not hasattr(device_props, "uuid") or device_props.uuid is None:
            raise RuntimeError(f"Device {device_id} does not have a valid UUID.")
        return device_props.uuid

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        """
        Get the total memory of an initialized NPU device in bytes.

        vLLM may query this method while resolving argument defaults, before
        the worker initializes torch_npu. Keep the existing early-startup
        behavior in that case, but allow runtime features such as StartPlan
        to fingerprint an already initialized device safely.
        """
        if not hasattr(torch, "npu") or not torch.npu.is_initialized():
            raise NotImplementedError("NPU total memory is unavailable before torch_npu initialization")
        _, total_memory = torch.npu.mem_get_info(device_id)
        return total_memory

    @classmethod
    def get_attn_backend_cls(cls, selected_backend, attn_selector_config, num_heads: int | None = None):
        backend = cls._select_attn_backend_cls(attn_selector_config)
        # Upstream rejects a dtype the selected backend cannot store from
        # get_valid_backends, which get_attn_backend_cls calls
        # (vllm/platforms/rocm.py:594). Ascend selects its backend with a lookup
        # table instead, so the same questions are asked here, against the backend
        # the table just returned.
        from vllm.utils.import_utils import resolve_obj_by_qualname

        try:
            backend_cls = resolve_obj_by_qualname(backend)
        except ImportError:
            # The backend's own module can need a package this install may not have:
            # the FA3 backend imports ``flash_attn_npu_v3``. A backend that cannot be
            # imported declares nothing, and selecting it will report the missing
            # package far more clearly than a dtype check could.
            return backend
        # Only a backend that states the set itself is checked. The inherited
        # upstream default is a CUDA-oriented one that would reject configurations
        # working today, so a backend that stays silent must not be judged by it.
        # The DeepSeek sparse subclasses do not state it either, but they pick their
        # backend in the layer and ask there, so nothing is lost by looking only at
        # this class. This runs before anything is read off the selector config,
        # which not every caller fills in.
        if "supported_kv_cache_dtypes" not in backend_cls.__dict__:
            return backend

        # Only the kv cache dtype is acted on: the selection table above already
        # decided every other axis, so the backend's own answer to that one question
        # is all this needs. ``validate_configuration`` would answer for all 22 axes
        # and needs the whole selector config through ``_asdict()``, which is not
        # guaranteed here -- ``use_compress`` is not a field of
        # ``AttentionSelectorConfig``, so callers that set it build a
        # ``SimpleNamespace`` instead (tests/ut/attention/test_flash_attn.py).
        cache_dtype = attn_selector_config.kv_cache_dtype
        if not backend_cls.supports_kv_cache_dtype(cache_dtype):
            # List what this backend accepts *here*: the device narrows the declared
            # set, and naming a dtype that was just refused would contradict it.
            supported = sorted(
                dtype for dtype in backend_cls.supported_kv_cache_dtypes if backend_cls.supports_kv_cache_dtype(dtype)
            )
            hint = f" Supported kv_cache_dtype values: {', '.join(supported)}." if supported else ""
            raise ValueError(
                f"KV cache dtype {cache_dtype!r} is not supported by the attention backend "
                f"{backend_cls.__name__}. Reasons: kv_cache_dtype not supported.{hint}"
            )
        return backend

    @classmethod
    def _select_attn_backend_cls(cls, attn_selector_config) -> str:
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

    @classmethod
    def import_kernels(cls) -> None:
        # Directly importing vllm_ascend_C prevents ASCEND_RT_VISIBLE_DEVICES
        # from being applied during runtime initialization, which causes bugs
        # in the RL module. Therefore, we currently use lazy initialization
        # to avoid this issue. See https://github.com/vllm-project/vllm-ascend/pull/884.
        # TODO: when the above issue is fixed, we can uncomment the following lines.
        # from vllm_ascend.utils import enable_custom_op
        # enable_custom_op()
        # set custom ops path
        global _CUSTOM_OP_REGISTERED
        if _CUSTOM_OP_REGISTERED:
            return
        bootstrap_custom_op_env()
        bootstrap_flashinfer_op_env()
        _CUSTOM_OP_REGISTERED = True

    @classmethod
    def pre_register_and_update(cls, parser: FlexibleArgumentParser | None = None) -> None:
        # Adapt the global patch here.
        from vllm_ascend.utils import adapt_patch

        adapt_patch(is_global_patch=True)
        apply_ascend_breakable_cudagraph_allowlist()
        # Eager side-effect import: registers the Ascend KV-cache dtype
        # handlers (fp8 -> torch.float8_e4m3fn, int8, mxfp8) via vLLM's
        # register_kv_cache_dtype mechanism. This runs in the launcher
        # process, so CacheConfig._validate_cache_dtype sees the registered
        # dtypes. Worker processes re-run the registration through the eager
        # import in vllm_ascend/worker/worker.py.
        from vllm_ascend.core import kv_cache_dtype_handlers  # noqa: F401

        # For online serving, "ascend" quantization method is not a choice natively,
        # so we need to add "ascend" quantization method to quantization methods list
        # and the user can enable quantization using "vllm serve --quantization ascend".
        if parser is not None:
            # Resolve ``--device-ids`` before vLLM imports the model: that
            # import path probes every visible NPU and would initialize the
            # chips the user did not select.
            _install_device_id_narrowing(parser)

            quant_action = parser._option_string_actions.get("--quantization")
            if quant_action and hasattr(quant_action, "choices") and quant_action.choices:
                if ASCEND_QUANTIZATION_METHOD not in quant_action.choices:
                    quant_action.choices.append(ASCEND_QUANTIZATION_METHOD)
            # Same pattern for --kv-cache-dtype: the argparse choices were
            # built before the Ascend handlers were registered, so append
            # every registered dtype here (including int8/mxfp8).
            dtype_action = parser._option_string_actions.get("--kv-cache-dtype")
            if dtype_action and hasattr(dtype_action, "choices") and dtype_action.choices:
                from vllm.config.cache import KV_CACHE_DTYPES

                for dtype in KV_CACHE_DTYPES:
                    if dtype not in dtype_action.choices:
                        dtype_action.choices.append(dtype)

        if get_current_hardware_profile().quantization_backend_family is QuantizationBackendFamily.STANDARD:
            from vllm_ascend.quantization import (  # noqa: F401
                AscendCompressedTensorsConfig,
                AscendFp8Config,
                AscendModelOptMxFp8Config,
                AscendModelSlimConfig,
            )
        else:
            from vllm_ascend._310p.quantization import AscendModelSlimConfig310  # noqa: F401

        _config_deprecated_logging()

    @classmethod
    def apply_config_platform_defaults(cls, vllm_config: VllmConfig) -> None:
        """Apply Ascend-specific defaults."""

        if get_current_hardware_profile().supports(HardwareCapability.AUTO_ENABLE_CUSTOM_OPS):
            compilation_config = vllm_config.compilation_config
            custom_ops = compilation_config.custom_ops
            if "all" not in custom_ops and "none" not in custom_ops:
                compilation_config.custom_ops = ["all", *custom_ops]

        # TODO: Remove this memory-saving capture-size override and its ceiling
        # restoration once MC2 is no longer used.
        reduced_cg_cap = _get_reduced_cg_cap(vllm_config)
        if reduced_cg_cap is not None:
            vllm_config.compilation_config.max_cudagraph_capture_size = reduced_cg_cap
            vllm_config.compilation_config.reduced_cg_cap = reduced_cg_cap

    @classmethod
    def apply_fault_tolerance_comm_settings(cls, parallel_config) -> None:
        """Apply the HCCL environment overrides fault tolerance requires."""
        # Model Runner V2 hangs with the task queue under FT; force it off.
        os.environ["TASK_QUEUE_ENABLE"] = "0"
        logger.warning(
            "Fault tolerance with Model Runner V2 does not support the "
            "task queue (TASK_QUEUE_ENABLE); forcing TASK_QUEUE_ENABLE=0."
        )

        if parallel_config.tensor_parallel_size > 1:
            # TP>1 uses collective HCCL; disable async error handling so HCCL
            # cannot abort the process during fault-tolerance recovery.
            os.environ["TORCH_HCCL_ASYNC_ERROR_HANDLING"] = "0"

        npu_op_timeout_seconds = get_ascend_config().npu_op_timeout_seconds
        env_timeouts = {
            name: os.environ[name] for name in ("HCCL_EXEC_TIMEOUT", "HCCL_EVENT_TIMEOUT") if name in os.environ
        }
        if env_timeouts:
            logger.warning(
                "Fault tolerance: overriding HCCL timeout environment variables "
                "%s with npu_op_timeout_seconds=%s s "
                "(HCCL_EXEC_TIMEOUT=%s s, HCCL_EVENT_TIMEOUT=%s s).",
                env_timeouts,
                npu_op_timeout_seconds,
                npu_op_timeout_seconds,
                npu_op_timeout_seconds + 1,
            )
        # Keep the inner HCCL timeout lower than the outer EVENT_WAIT timeout.
        os.environ["HCCL_EXEC_TIMEOUT"] = str(npu_op_timeout_seconds)
        os.environ["HCCL_EVENT_TIMEOUT"] = str(npu_op_timeout_seconds + 1)

    def num_compute_units(cls, device_id: int = 0) -> int:
        """Return the number of Cube Cores on the NPU device.
        This is the NPU equivalent of CUDA's ``multi_processor_count``
        (SM count).  On Ascend hardware the closest concept is
        ``cube_core_num`` exposed by ``torch.npu.get_device_properties``,
        which represents the matrix-compute units (analogous to CUDA SMs).
        This value is consumed by vLLM's
        ``layernorm_guard.calc_rows_per_block`` to size the Triton kernel
        launch grid.  Note that the result is clamped to 4 by that
        function, so the exact value has minimal impact on correctness;
        it only affects kernel occupancy heuristics.
        """
        props = torch.npu.get_device_properties(device_id)
        # cube_core_num is the matrix-compute unit count, semantically
        # closest to CUDA's multi_processor_count (SM count).
        cube_core_num = getattr(props, "cube_core_num", None)
        if cube_core_num is not None and cube_core_num > 0:
            return int(cube_core_num)
        # Fallback for older torch-npu versions that may not expose cube_core_num
        vector_core_num = getattr(props, "vector_core_num", None)
        if vector_core_num is not None and vector_core_num > 0:
            return int(vector_core_num)
        return 24  # safe default (24 Cube Cores)

    @classmethod
    def _align_hybrid_block_size(cls, vllm_config: VllmConfig, backend_cls) -> None:
        if (
            vllm_config.model_config.use_mla
            and vllm_config.cache_config.cache_dtype in ("int8", "fp8")
            and model_uses_kpool_indexer(vllm_config.model_config)
        ):
            from vllm.model_executor.models.config import HybridAttentionMambaModelConfig

            # Reuse Ascend's packed C8 geometry, including scale bytes and
            # compressed indexer alignment, after the backend selects its block size.
            HybridAttentionMambaModelConfig.verify_and_update_config(vllm_config)
            return

        super()._align_hybrid_block_size(vllm_config, backend_cls)

        if vllm_config.model_config.use_mla and vllm_config.model_config.hf_config.model_type == "kimi_k31":
            from vllm_ascend.attention.utils import get_sfa_qsfa_packed_head_dim, get_tq_fused_slot_bytes
            from vllm_ascend.quantization.methods.kv_cache.turboquant import TURBOQUANT_CACHE_DTYPE

            # Keep the upstream token/checkpoint block sizes. K3.1's packed
            # main page includes RoPE and scale bytes that the generic MLA
            # page calculation above does not account for.
            # Recurrent states overlay this page; the indexer and draft keep
            # their independently sized physical regions.
            cache_config = vllm_config.cache_config
            text_config = vllm_config.model_config.hf_text_config
            if cache_config.cache_dtype in ("int8", "fp8"):
                token_bytes = get_sfa_qsfa_packed_head_dim(text_config.kv_lora_rank, text_config.qk_rope_head_dim)
            elif cache_config.cache_dtype == TURBOQUANT_CACHE_DTYPE:
                token_bytes = get_tq_fused_slot_bytes(text_config.kv_lora_rank, text_config.qk_rope_head_dim)
            else:
                return
            cache_config.mamba_page_size_padded = cache_config.block_size * token_bytes

    @classmethod
    def get_mla_prefill_backend_cls(cls, mla_selector_config: MLAPrefillSelectorConfig) -> type[MLAPrefillBackend]:
        # Ascend's AscendSFAImpl/AscendMLAImpl handles the full MLA forward
        # pass (including prefill) via impl.forward(), so return the no-op
        # Ascend backend instead of the CUDA capability-based selection.
        from vllm_ascend.attention.mla_prefill import AscendMLAPrefillBackend

        return AscendMLAPrefillBackend

    @staticmethod
    def _validate_explicit_mxfp_block_size(vllm_config: VllmConfig) -> None:
        """MXFP8 layers can bind backends outside the attention selector. Validate
        explicit sizes here before upstream skips selection or aligns hybrid pages.
        """
        from vllm.config.vllm import get_layers_from_vllm_config, set_current_vllm_config
        from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase

        block_size = vllm_config.cache_config.block_size
        with set_current_vllm_config(vllm_config):
            layers = get_layers_from_vllm_config(vllm_config, AttentionLayerBase)
            for backend in dict.fromkeys(layer.get_attn_backend() for layer in layers.values()):
                if not backend.is_ssm() and not backend.supports_block_size(block_size):
                    raise ValueError(
                        f"{backend.__name__} does not support --block-size {block_size}. "
                        f"Supported kernel block sizes: {backend.get_supported_kernel_block_sizes()}."
                    )

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if model_config is None:
            return

        # DeepSeek V4 keys its page-padding tables on the physical block size, which
        # check_and_update_config has already settled, and nothing this hook would do
        # applies to it. The parent's Phase 1 would replace that size with one derived from
        # get_supported_kernel_block_sizes(), and the compressed cache backends answer that
        # in logical units -- AscendDSAC128Backend reports 4096 for the same physical page.
        # Phase 2 is for hybrid models, Phase 3 for mixed KV dtypes, and the mamba handling
        # below is gated on mamba_cache_mode; none of those is a DeepSeek V4 configuration.
        if model_config.hf_config.model_type == "deepseek_v4":
            return

        # DeepSeek V4.1 keys its page geometry on the physical block size as well, and
        # its cache specs are built with the size refresh_block_size() settled before
        # the model is constructed. The parent's Phase 1 would replace that size with
        # one derived from get_supported_kernel_block_sizes(); the V4.1 cache backend
        # does not override that call, so it answers with the default 16 while the
        # allocated cache keeps the settled size. AscendDSAV41MetadataBuilder then
        # rebuilds the V4.1 MLA spec from the worker's *current* cache_config.block_size,
        # so the metadata would describe a different page geometry (rows per page and
        # the resulting sparse coordinates) than the cache it is applied to.
        # Phase 2 is for hybrid models, Phase 3 for mixed KV dtypes, and the mamba
        # handling below is gated on mamba_cache_mode; none of those is a DeepSeek V4.1
        # configuration either. Keep the settled size, exactly as for DeepSeek V4.
        if _get_deepseek_v4_variant(model_config) == "V4.1":
            return

        if getattr(cache_config, "user_specified_block_size", False) and is_c8_mxfp_kv_quant(vllm_config):
            cls._validate_explicit_mxfp_block_size(vllm_config)

        super().update_block_size_for_backend(vllm_config)

    @classmethod
    def _validate_indexer_pp_config(cls, vllm_config: VllmConfig) -> None:
        pp_size = vllm_config.parallel_config.pipeline_parallel_size
        if pp_size <= 1:
            return

        config = getattr(vllm_config.model_config, "hf_text_config", None)
        if config is None:
            return

        indexer_types = getattr(config, "indexer_types", None)
        use_index_cache = getattr(config, "use_index_cache", False)
        if indexer_types is None and not use_index_cache:
            return

        num_hidden_layers = getattr(config, "num_hidden_layers", None)
        if not isinstance(num_hidden_layers, int):
            return

        from vllm.distributed.utils import get_pp_indices

        for pp_rank in range(pp_size):
            start_layer, end_layer = get_pp_indices(
                num_hidden_layers,
                pp_rank,
                pp_size,
            )
            if start_layer >= end_layer:
                continue

            if use_index_cache and getattr(config, "compress_ratios", None) is not None:
                # V4 counts only c4 Indexers, not transformer layers. Dense
                # and c128 layers do not populate the shared Top-K buffer.
                has_topk = False
                for layer_id in range(start_layer, end_layer):
                    if get_dsv4_compress_ratio(config, layer_id) != 4:
                        continue
                    if dsv4_skips_indexer_topk(config, layer_id, start_layer):
                        if not has_topk:
                            raise ValueError(
                                "Index cache dependency crosses a pipeline-parallel stage boundary: "
                                f"PP rank {pp_rank}/{pp_size} owns layers [{start_layer}, {end_layer}), "
                                f"but layer {layer_id} skips Top-K computation without a preceding "
                                "Top-K recomputation in the same PP stage. "
                                "Cross-PP Top-K index propagation is not supported."
                            )
                    else:
                        has_topk = True

    @staticmethod
    def validate_model_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
        """Check model-specific hardware and parallelism constraints before worker startup."""
        from transformers import DiffusionGemmaConfig

        if isinstance(vllm_config.model_config.hf_config, DiffusionGemmaConfig):
            if vllm_config.parallel_config.prefill_context_parallel_size > 1:
                raise ValueError(
                    "DiffusionGemma on Ascend does not support prefill context parallelism. "
                    "Set --prefill-context-parallel-size to 1."
                )
            if ascend_config.finegrained_tp_config.lmhead_tensor_parallel_size > 1:
                raise ValueError(
                    "DiffusionGemma on Ascend does not support fine-grained LM-head tensor parallelism. "
                    "Set finegrained_tp_config.lmhead_tensor_parallel_size to 1 or omit it."
                )
            if not is_950():
                raise ValueError("DiffusionGemma on Ascend requires an Ascend 950DT NPU.")

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        # Lazy import vllm/vllm-ascend to avoid circular import
        from vllm_ascend.quantization.utils import maybe_auto_detect_quantization
        from vllm_ascend.logger import configure_ascend_file_logging, configure_ascend_logging

        # 1.Configure logging
        additional_config = vllm_config.additional_config or {}
        configure_ascend_file_logging(additional_config.get("ascend_log_path"))
        configure_ascend_logging()

        # 2.Early exit checks and validate parallel config
        device_config = getattr(vllm_config, "device_config", None)
        if device_config is not None and getattr(device_config, "device_type", cls.device_type) != cls.device_type:
            logger.debug("Skipping Ascend-specific config updates for device type %s.", device_config.device_type)
            return

        if vllm_config.model_config is None:
            logger.warning("Model config is missing. Skipping Ascend-specific config updates.")
            return

        if not vllm_version_is("0.35.0") and vllm_config.cache_config.kv_cache_host_pinned:
            raise ValueError("kv_cache_host_pinned is not supported on Ascend.")

        _validate_model_config(vllm_config.model_config)
        _validate_speculative_watermarking(vllm_config)
        _normalize_sleep_backend(vllm_config.model_config)

        # vLLM #61392 folds `compress_ratios` into `layer_types`/`compress_rates`.
        # Restore the legacy field before any runner/model/cache component reads
        # it (e.g. NPUModelRunner.__init__ setting `use_compress`).
        from vllm.transformers_utils.deepseek_v4_utils import get_compress_ratios

        seen: set[int] = set()
        for config in (
            getattr(vllm_config.model_config, "hf_config", None),
            getattr(vllm_config.model_config, "hf_text_config", None),
        ):
            if config is None or id(config) in seen:
                continue
            seen.add(id(config))
            if getattr(config, "compress_ratios", None) is None:
                ratios = get_compress_ratios(config)
                if ratios:
                    config.compress_ratios = list(ratios)

        cls._validate_indexer_pp_config(vllm_config)

        producer_dcp = _validate_target_dcp_config(vllm_config)
        _validate_draft_early_exit_config(vllm_config)
        _validate_adaptive_verification_config(vllm_config)
        _validate_draft_decode_context_parallel_config(vllm_config)
        _validate_parallel_config(vllm_config)
        _validate_engram_config(vllm_config)

        # 3.Auto detect quantization method and verify cache dtype
        _normalize_mistral_large4_kv_cache_dtype(vllm_config)
        maybe_auto_detect_quantization(vllm_config)
        from vllm_ascend.quantization.methods.kv_cache.turboquant.config import validate_turboquant

        validate_turboquant(vllm_config)
        if vllm_config.cache_config.cache_dtype == "fp8" or vllm_config.attention_config.indexer_kv_dtype == "fp8":
            assert get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)

        # 4.Make sure the config is compatible with Ascend
        _fix_incompatible_config(vllm_config)

        # 5.Initialize Ascend config and validate Ascend-specific options
        # (fused MC2 exclusivity + scheduler extension policies)
        # ascend_config is only used for verification, this object must NOT be modified here
        ascend_config = init_ascend_config(vllm_config)
        cls.validate_model_config(vllm_config, ascend_config)
        _fix_upstream_eplb_config(vllm_config, ascend_config)
        _validate_deepseek_v4_tp_config(vllm_config)
        _validate_direct_reload_config(vllm_config, ascend_config)
        _check_ascend_config(vllm_config, ascend_config)

        # 6.Update compilation / cudagraph modes (ascend_config -> vllm_config).
        _update_compilation_modes(vllm_config, ascend_config)

        # 7.Recompute cudagraph sizes and setup compile backend (vllm_config).
        _setup_compile_backend(
            vllm_config,
            compile_backend=cls.get_compile_backend(),
            enable_shared_expert_dp=ascend_config.enable_shared_expert_dp,
        )

        # 8.Setup worker class and scheduler (ascend_config -> vllm_config).
        _setup_worker_and_scheduler(vllm_config, ascend_config)

        # 9.Validate parallel layouts after resolving the graph mode.
        _validate_initial_dcp_kv_interleave(vllm_config)
        _validate_sequence_parallelism(vllm_config)
        _validate_full_graph_ep_lora(vllm_config, ascend_config)

        # 10.Set pytorch NPU allocator env (vllm_config)
        _set_pytorch_npu_alloc_env(vllm_config)

        # Resolve any model-owned transfer view before scheduler and worker configs diverge.
        if vllm_config.kv_transfer_config is not None:
            from vllm_ascend.models import configure_kv_transfer

            configure_kv_transfer(vllm_config)

        # Capture the pool identity after quantization detection and before worker startup.
        if prepare_identity := getattr(producer_dcp, "prepare_pool_model_identity", None):
            prepare_identity(vllm_config)

    @classmethod
    def set_additional_forward_context(
        cls,
        attn_metadata: dict[str, Any],
        vllm_config: VllmConfig,
        dp_metadata,
        num_tokens: int = 0,
        num_tokens_across_dp: torch.Tensor | None = None,
        cudagraph_runtime_mode=None,
        batch_descriptor=None,
        ubatch_slices=None,
    ) -> dict[str, Any]:
        """set additional forward context for ascend npus.

        Args:
            attn_metadata (dict[str, Any]): attention metadata for all layers.
            vllm_config (VllmConfig): configuration of vllm.
            dp_metadata (Dpmetadata): metadata for data parallelism.
                lack of typehint because of circular import.
            num_tokens (int | None, optional): number of tokens. Defaults to None.
            num_tokens_across_dp (torch.Tensor | None, optional): number of tokens
                across data parallelism.Defaults to None.
            cudagraph_runtime_mode (CUDAGraphMode, optional): mode of cudagraph runtime.
                Defaults to None.lack of typehint because of circular import.
            batch_descriptor (BatchDescriptor, optional): descriptor of batch.
                Defaults to None.
            ubatch_slices (UBatchSlices, optional): slice info for dual batch.
                Defaults to None. lack of typehint because of circular import

        Returns:
            dict[str, Any]: _description_
        """
        # NOTE(Ronald1995): avoid circular import.
        from vllm_ascend.ascend_forward_context import (
            _is_decode_only_node,
            get_mc2_mask,
            get_mrv2_draft_routing_config,
            get_mrv2_in_profile_run,
            select_draft_moe_comm_routes,
            select_moe_comm_method,
            should_run_megamoe_for_batch,
        )
        from vllm_ascend.ops.fused_moe.moe_comm_method import get_moe_comm_method
        from vllm_ascend.quantization.utils import get_dynamic_mx_quant_scale_alg
        from vllm.distributed import get_dp_group, get_tensor_model_parallel_world_size

        # NOTE(Ronald1995): avoid circular import, cudagraph_runtime_mode is
        # CUDAGraphMode.NONE in vllm, but we can't set CUDAGraphMode.NONE in
        # argument default value, so we set it to None first, then set it to
        # CUDAGraphMode.NONE here.
        from vllm.config import CUDAGraphMode

        if cudagraph_runtime_mode is None:
            cudagraph_runtime_mode = CUDAGraphMode.NONE
        # V2's forward context carries the additional fields (is_draft_model,
        # prefetch flags, ...) consumed by the FIA/MoE graph paths.
        dynamic_mx_quant_scale_alg = get_dynamic_mx_quant_scale_alg(vllm_config)

        # is_draft_model will be removed later, so we set it to False temporarily.
        is_draft_model = False
        # v2 has 2 graphs in eager, one for prefill, the other for decodes, this flag is aimed to distinguish them.
        is_draft_model_prefill = False
        in_profile_run = get_mrv2_in_profile_run()

        try:
            tp_world_size = get_tensor_model_parallel_world_size()
        except AssertionError:
            # Kernel / precision tests call set_forward_context without
            # initializing TP. Keep the minimal extras there.
            return {"dynamic_mx_quant_scale_alg": dynamic_mx_quant_scale_alg}

        # NOTE: This cannot be set using set_forward_context
        # due to multiple warmups before actual capturing.
        capturing = False

        mmrs_fusion = True
        if is_moe_model(vllm_config):
            mmrs_fusion = False
        padded_length = None

        if num_tokens is None and attn_metadata is not None:
            num_tokens = list(attn_metadata.values())[0].num_actual_tokens
        pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        max_tokens_across_pcp = num_tokens if pcp_size > 1 else 0
        dp_world_size = get_dp_group().world_size
        if dp_world_size > 1 and dp_metadata is not None:
            max_tokens_across_dp = dp_metadata.num_tokens_across_dp_cpu.max().item()
            padded_length = (max_tokens_across_dp + tp_world_size - 1) // tp_world_size * tp_world_size
        else:
            max_tokens_across_dp = num_tokens

        # NOTE: Must use max_tokens_across_dp instead of num_tokens for MoE comm method selection
        # to ensure consistent communication method across all DP ranks
        draft_routing_config = get_mrv2_draft_routing_config()
        draft_moe_comm_types = None
        if draft_routing_config is None:
            moe_comm_type = select_moe_comm_method(
                max_tokens_across_dp, vllm_config, cudagraph_runtime_mode=cudagraph_runtime_mode
            )
        else:
            moe_comm_type, draft_moe_comm_types = select_draft_moe_comm_routes(
                max_tokens_across_dp, draft_routing_config, cudagraph_runtime_mode=cudagraph_runtime_mode
            )
        moe_comm_method = get_moe_comm_method(moe_comm_type)

        mc2_mask = None
        padded_num_tokens = None
        if num_tokens is not None:
            num_actual_tokens = num_tokens
            # NOTE: token num which need to pad to when mc2
            padded_num_tokens = math.ceil(max_tokens_across_dp / tp_world_size) * tp_world_size
            reserved_mc2_mask = get_mc2_mask()
            if reserved_mc2_mask is not None:
                mc2_mask = reserved_mc2_mask[:padded_num_tokens]
                mc2_mask[:num_actual_tokens] = True
                mc2_mask[num_actual_tokens:] = False
        extras = {
            "moe_comm_type": moe_comm_type,
            "moe_comm_method": moe_comm_method,
            "use_mega_moe": should_run_megamoe_for_batch(max_tokens_across_dp, vllm_config),
            "is_decode_only_node": _is_decode_only_node(vllm_config),
            "capturing": capturing,
            "mmrs_fusion": mmrs_fusion,
            "num_tokens": num_tokens,
            "padded_length": padded_length,
            "max_tokens_across_dp": max_tokens_across_dp,
            "max_tokens_across_pcp": max_tokens_across_pcp,
            "mc2_mask": mc2_mask,
            "is_draft_model": is_draft_model,
            "is_draft_model_prefill": is_draft_model_prefill,
            "in_profile_run": in_profile_run,
            "padded_num_tokens": padded_num_tokens,
            "dynamic_mx_quant_scale_alg": dynamic_mx_quant_scale_alg,
        }
        if draft_moe_comm_types:
            extras["draft_moe_comm_types"] = draft_moe_comm_types
        return extras


def _configure_minimax_m3_a5_mixed_kv_cache(vllm_config: VllmConfig) -> None:
    """Keep MiniMax-M3 GQA KV cache in BF16 on the A5 FP8 path."""
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    if (
        model_config is None
        or cache_config is None
        or cache_config.cache_dtype not in ("fp8", "fp8_e4m3")
        or not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION)
    ):
        return

    # ModelConfig.architecture is populated later in vLLM initialization. Read
    # the source-of-truth HF architectures here because this hook runs early.
    hf_config = getattr(model_config, "hf_config", None)
    architectures = getattr(hf_config, "architectures", None) or ()
    if not _MINIMAX_M3_ARCHITECTURES.intersection(architectures):
        return

    text_config = getattr(model_config, "hf_text_config", None)
    if text_config is None:
        return
    num_hidden_layers = getattr(text_config, "num_hidden_layers", None)
    if not isinstance(num_hidden_layers, int):
        return

    sparse_config = getattr(text_config, "sparse_attention_config", None) or {}
    if sparse_config:
        sparse_freq = sparse_config.get("sparse_attention_freq") or []
        sparse_layer_ids = {layer_idx for layer_idx, freq in enumerate(sparse_freq) if freq != 0}
    else:
        layer_types = getattr(text_config, "layer_types", None) or ()
        sparse_layer_ids = {i for i, layer_type in enumerate(layer_types) if layer_type == "minimax_m3_sparse"}
    gqa_layer_ids = [str(layer_idx) for layer_idx in range(num_hidden_layers) if layer_idx not in sparse_layer_ids]
    if not gqa_layer_ids:
        return

    skip_layers = list(dict.fromkeys(str(layer) for layer in (cache_config.kv_cache_dtype_skip_layers or [])))
    known_skip_layers = set(skip_layers)
    skip_layers.extend(layer for layer in gqa_layer_ids if layer not in known_skip_layers)
    cache_config.kv_cache_dtype_skip_layers = skip_layers
    logger.info_once(
        "Using BF16 KV cache for MiniMax-M3 GQA layers %s on Ascend A5; other layers retain the configured %s policy.",
        ", ".join(gqa_layer_ids),
        cache_config.cache_dtype,
    )


def _validate_model_config(model_config: ModelConfig) -> None:
    is_mistral_large4 = model_config.architecture == "MistralLarge4ForCausalLM" or (
        model_config.architecture == "PixtralForConditionalGeneration"
        and getattr(model_config.hf_text_config, "model_type", None) == "mistral_large_4"
    )
    if is_mistral_large4 and not get_current_hardware_profile().supports(HardwareCapability.FP8_ATTENTION):
        raise ValueError("Mistral Large 4 is currently supported only on Ascend 950 (A5).")


def _normalize_mistral_large4_kv_cache_dtype(vllm_config: VllmConfig) -> None:
    """Use Ascend's native FP8 SFA cache for the format selected by upstream Mistral Large 4."""
    # TODO: Upstream Mistral Large 4 should select "fp8" instead of
    # "fp8_ds_mla" when running on NPU. Remove this workaround once
    # upstream supports NPU-specific KV cache dtype selection.
    cache_config = vllm_config.cache_config
    if cache_config.cache_dtype != "fp8_ds_mla":
        return

    model_config = vllm_config.model_config
    if model_config.architecture == "MistralLarge4ForCausalLM" or (
        model_config.architecture == "PixtralForConditionalGeneration"
        and getattr(model_config.hf_text_config, "model_type", None) == "mistral_large_4"
    ):
        cache_config.cache_dtype = "fp8"


def _normalize_sleep_backend(model_config) -> None:
    if not model_config.enable_sleep_mode:
        return

    if model_config.sleep_mode_backend == "cumem":
        model_config.sleep_mode_backend = "camem"
        logger.info_once("Using Ascend sleep-mode backend 'camem' for the default 'cumem' name.")
    elif model_config.sleep_mode_backend != "camem":
        raise ValueError(
            "Only the in-tree camem backend is supported on Ascend; third-party backends are not supported yet."
        )


def _fix_incompatible_config(vllm_config: VllmConfig) -> None:
    """
    Check and correct parameters in VllmConfig that are incompatible with Ascend NPU.
    If GPU-specific or currently unsupported parameters are set by the user,
    log a warning and reset them to safe values.

    ``additional_config`` is not modified here. It is validated and derived on the
    typed config by ``AscendConfig.derive_and_validate``, which runs after this step.
    """
    _validate_eplb_config(vllm_config)
    model_config = vllm_config.model_config
    # ==================== 1. Model Config ====================
    if model_config:
        # Disable Cascade Attention (GPU feature)
        if getattr(model_config, "disable_cascade_attn", False):
            logger.warning(
                "GPU-specific parameter is not supported on Ascend. "
                "parameter=disable_cascade_attn, value=True, action: resetting to False."
            )
            model_config.disable_cascade_attn = False

    # ==================== 2. Cache Config ====================
    if vllm_config.cache_config:
        # Check and reset cpu_kvcache_space_bytes
        if getattr(vllm_config.cache_config, "cpu_kvcache_space_bytes", False):
            logger.warning(
                "Parameter is tied to incompatible backend. "
                "parameter=cpu_kvcache_space_bytes, action: resetting to None for Ascend."
            )
            vllm_config.cache_config.cpu_kvcache_space_bytes = None

        if getattr(vllm_config.cache_config, "calculate_kv_scales", False):
            logger.warning(
                "Parameter is not supported on Ascend NPU. parameter=calculate_kv_scales, action: resetting to False."
            )
            vllm_config.cache_config.calculate_kv_scales = False

        _configure_minimax_m3_a5_mixed_kv_cache(vllm_config)

    # ==================== 3. MultiModal Config ====================
    multimodal_config = getattr(model_config, "multimodal_config", None) if model_config else None
    if multimodal_config:
        # Ascend uses a different mechanism for Multi-Modal attention
        if getattr(multimodal_config, "mm_encoder_attn_backend", None) is not None:
            logger.warning(
                "Parameter is set but Ascend uses different mechanism. "
                "parameter=mm_encoder_attn_backend, action: resetting to None."
            )
            multimodal_config.mm_encoder_attn_backend = None

    # ==================== 4. Observability Config ====================
    if vllm_config.observability_config:
        # NVTX tracing is NVIDIA specific
        if getattr(vllm_config.observability_config, "enable_layerwise_nvtx_tracing", False):
            logger.warning(
                "Parameter relies on NVIDIA-specific tools. "
                "parameter=enable_layerwise_nvtx_tracing, action: resetting to False."
            )
            vllm_config.observability_config.enable_layerwise_nvtx_tracing = False

    # ==================== 5. Scheduler Config ====================
    if vllm_config.scheduler_config:
        # Partial prefills are specific to ROCm optimization
        if getattr(vllm_config.scheduler_config, "max_num_partial_prefills", 1) != 1:
            logger.warning(
                "Parameter is optimized for incompatible platform. "
                "parameter=max_num_partial_prefills, action: resetting to default (1). "
            )
            vllm_config.scheduler_config.max_num_partial_prefills = 1

    # ==================== 6. Speculative Config ====================
    if vllm_config.speculative_config:
        # Ascend automatically inherits main model quantization
        if getattr(vllm_config.speculative_config, "quantization", None) is not None:
            logger.warning(
                "Speculative quantization is set but Ascend automatically uses "
                "the main model's quantization method. "
                "parameter=quantization, action: resetting to None. "
            )
            vllm_config.speculative_config.quantization = None

    # ==================== 7. KV Transfer Config ====================
    if vllm_config.kv_transfer_config:
        # Buffer size is primarily tied to NCCL (GPU) backends
        current_buffer_size = getattr(vllm_config.kv_transfer_config, "kv_buffer_size", 1e9)
        if current_buffer_size != 1e9:
            logger.warning(
                "Parameter is optimized for incompatible backend. "
                "parameter=kv_buffer_size, value=%s, action: resetting to default (1e9). ",
                current_buffer_size,
            )
            # Use setattr to safely assign the value
            vllm_config.kv_transfer_config.kv_buffer_size = 1e9

        # Check and reset enable_permute_local_kv
        if getattr(vllm_config.kv_transfer_config, "enable_permute_local_kv", False):
            logger.warning(
                "Parameter is tied to incompatible backend. "
                "parameter=enable_permute_local_kv, action: resetting to False. "
            )
            vllm_config.kv_transfer_config.enable_permute_local_kv = False

        # Validate KV transfer parallelism (tp/dp) and make engine_id unique so
        # P/D nodes or restarts never collide; _engine_id_patched keeps it idempotent.
        check_kv_extra_config(vllm_config)
        if not getattr(vllm_config.kv_transfer_config, "_engine_id_patched", False):
            vllm_config.kv_transfer_config.engine_id = f"{vllm_config.kv_transfer_config.engine_id}-{uuid4().hex}"
            vllm_config.kv_transfer_config._engine_id_patched = True

    # ==================== 8. Attention Config ====================
    if vllm_config.attention_config:
        att_config = vllm_config.attention_config

        # Boolean flags that must be False on Ascend (typically NVIDIA-specific)
        force_false_flags = [
            "use_prefill_decode_attention",
            "use_cudnn_prefill",
            "use_trtllm_ragged_deepseek_prefill",
            "use_trtllm_attention",
            "disable_flashinfer_prefill",
            "disable_flashinfer_q_quantization",
        ]
        for flag in force_false_flags:
            if getattr(att_config, flag, False):
                logger.warning(
                    "Ignored GPU-specific parameter. parameter=%s, action: resetting to False. ",
                    flag,
                )
                setattr(att_config, flag, False)

        # Reset specific values to None as Ascend uses its own internal logic
        if getattr(att_config, "flash_attn_version", None) is not None:
            logger.warning(
                "Ignored parameter. Ascend uses its own attention backend. "
                "parameter=flash_attn_version, action: resetting to None. "
            )
            att_config.flash_attn_version = None

        # Notify the user that the backend will be managed by Ascend plugins.
        # FA3 is selected directly in get_attn_backend_cls when RL training
        # consistency is enabled, so it does not depend on this field.
        from vllm.v1.attention.backends.registry import AttentionBackendEnum

        if getattr(att_config, "backend", None) not in (None, AttentionBackendEnum.FLASHMLA_MEGA_ATTN_DSV41):
            logger.info(
                "User specified attention backend '%s'. Note that Ascend NPU "
                "will use its registered plugin backend instead. Resetting to None.",
                att_config.backend,
            )
            att_config.backend = None

        # CUDA Graph specific split points are not applicable
        if getattr(att_config, "flash_attn_max_num_splits_for_cuda_graph", 32) != 32:
            logger.warning(
                "Parameter is ignored on Ascend. "
                "parameter=flash_attn_max_num_splits_for_cuda_graph, action: resetting to default (32). "
            )
            att_config.flash_attn_max_num_splits_for_cuda_graph = 32

    # ==================== 9. Parallel Config ====================
    if vllm_config.parallel_config:
        # ray_workers_use_nsight requires NVIDIA Nsight which is not
        # available on Ascend NPU
        if getattr(vllm_config.parallel_config, "ray_workers_use_nsight", False):
            logger.warning(
                "Parameter requires NVIDIA-specific tools. "
                "parameter=ray_workers_use_nsight, action: resetting to False. "
            )
            vllm_config.parallel_config.ray_workers_use_nsight = False

        # --numa-bind relies on GPU-to-NUMA topology detection which is
        # not supported on Ascend NPU.  Seamlessly replace with the
        # Ascend-native CPU binding via additional_config.
        # --numa-bind-nodes and --numa-bind-cpus are also ignored because
        # the Ascend NPU implementation performs automatic topo-affinity
        # CPU binding internally.
        if getattr(vllm_config.parallel_config, "numa_bind", False):
            vllm_config.parallel_config.numa_bind = False
            if vllm_config.additional_config is None:
                vllm_config.additional_config = {}
            vllm_config.additional_config.setdefault("enable_cpu_binding", True)
            logger.info(
                "'--numa-bind' is not supported on Ascend NPU (GPU-to-"
                "NUMA topology detection unavailable). Automatically "
                "converted to --additional-config "
                "'{\"enable_cpu_binding\": true}' for Ascend-native "
                "CPU-core binding."
            )

        if getattr(vllm_config.parallel_config, "numa_bind_nodes", None):
            logger.info(
                "'--numa-bind-nodes' is ignored on Ascend NPU. The "
                "Ascend-native CPU binding automatically performs "
                "topo-affinity core allocation."
            )
            vllm_config.parallel_config.numa_bind_nodes = None

        if getattr(vllm_config.parallel_config, "numa_bind_cpus", None):
            logger.info(
                "'--numa-bind-cpus' is ignored on Ascend NPU. The "
                "Ascend-native CPU binding automatically performs "
                "topo-affinity core allocation."
            )
            vllm_config.parallel_config.numa_bind_cpus = None

        if getattr(vllm_config.parallel_config, "enable_dbo", False):
            logger.warning(
                "Parameter is currently ignored on Ascend. parameter=enable_dbo, action: resetting to False. "
            )
            vllm_config.parallel_config.enable_dbo = False

        ubatch_size = getattr(vllm_config.parallel_config, "ubatch_size", 0)
        if ubatch_size != 0:
            logger.warning(
                "Parameter is currently ignored on Ascend. parameter=ubatch_size, value=%d, action: resetting to 0. ",
                ubatch_size,
            )
            vllm_config.parallel_config.ubatch_size = 0

    # ==================== 10. Compilation Config ====================
    if vllm_config.compilation_config:
        if getattr(vllm_config.compilation_config, "use_inductor_graph_partition", False):
            logger.warning(
                "Parameter is not supported on Ascend NPU (use_inductor is False). "
                "parameter=use_inductor_graph_partition, action: resetting to False."
            )
            vllm_config.compilation_config.use_inductor_graph_partition = False

    _force_fx_aot_cache()

    # ==================== 11. VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS ====================
    if envs_vllm.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS < 1836:
        envs_vllm.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS = 3000
        logger.info(
            "The timeout interval of the HCCL operator is 1836s. Timeout in "
            "seconds for execute_model RPC calls in multiprocessing must be "
            "greater than 1836s, Set VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000"
        )


def _validate_direct_reload_config(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    if (
        getattr(envs_vllm, "VLLM_RELOAD_MODE", None) == "direct"
        and ascend_config.enable_fused_mc2
        and vllm_config.model_config is not None
        and vllm_config.model_config.is_moe
    ):
        raise ValueError(
            "Direct weight reload does not support fused MC2 or MegaMoE. "
            "Set enable_fused_mc2=0 or use VLLM_RELOAD_MODE=layerwise."
        )


def _validate_kv_load_failure_policy(vllm_config: VllmConfig) -> None:
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return
    if getattr(kv_transfer_config, "kv_load_failure_policy", "fail") == "recompute":
        if getattr(vllm_config.model_config, "is_hybrid", False):
            raise AssertionError("Hybrid models do not support recompute mode kv load failure policy now.")


def _validate_mooncake_connector_v1_role(vllm_config: VllmConfig) -> None:
    """MooncakeConnectorV1 does not support kv_role='kv_both'.

    Its worker branches on exact role strings, so kv_both silently starts only
    the receive thread and prefill-to-decode KV transfer never happens.
    Fail fast instead of degrading silently.
    """
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return

    # MultiConnector children carry their own kv_role; the top-level role is
    # not passed down, so inspect children as well (mirrors
    # AscendKVPPConfig.validate).
    if kv_transfer_config.kv_connector == "MultiConnector":
        extra_config = kv_transfer_config.kv_connector_extra_config or {}
        connectors = extra_config.get("connectors", [])
    else:
        connectors = [{"kv_connector": kv_transfer_config.kv_connector, "kv_role": kv_transfer_config.kv_role}]
    for connector in connectors:
        if connector.get("kv_connector") == "MooncakeConnectorV1" and connector.get("kv_role") == "kv_both":
            raise ValueError(
                "MooncakeConnectorV1 does not support kv_role='kv_both': "
                "only the receive thread would be started and "
                "prefill-to-decode KV transfer would silently never happen. "
                "Use kv_role='kv_producer' on prefill engines and "
                "kv_role='kv_consumer' on decode engines."
            )


def _setup_worker_and_scheduler(
    vllm_config: VllmConfig,
    ascend_config,
) -> None:
    # Select worker class and refresh block size.
    parallel_config = vllm_config.parallel_config
    if parallel_config and parallel_config.worker_cls == "auto":
        hardware_profile = get_current_hardware_profile()
        if ascend_config.xlite_graph_config.enabled and hardware_profile.supports(
            HardwareCapability.STANDARD_WORKER_PATCHES
        ):
            logger.info("openEuler Xlite enabled. See: https://atomgit.com/openeuler/GVirt/tree/master/xlite")
            parallel_config.worker_cls = "vllm_ascend.xlite.xlite_worker.XliteWorker"
        else:
            parallel_config.worker_cls = hardware_profile.default_worker_cls

    refresh_block_size(vllm_config)

    # Select specialized scheduler class
    scheduler_config = ascend_config.scheduler_config
    if scheduler_config.dyntra_lb_config.enabled and not scheduler_config.recompute_scheduler_enable:
        vllm_config.scheduler_config.scheduler_cls = _get_dyntra_lb_scheduler_cls(
            async_scheduling=vllm_config.scheduler_config.async_scheduling
        )
    if scheduler_config.decoder_append_prefill_enable and not scheduler_config.recompute_scheduler_enable:
        vllm_config.scheduler_config.scheduler_cls = _get_decoder_append_prefill_scheduler_cls(
            async_scheduling=vllm_config.scheduler_config.async_scheduling
        )

    # Extend original scheduler_config to use BatchJobAwareScheduler.
    if scheduler_config.batch_job_sched_config.enabled:
        if vllm_config.scheduler_config.async_scheduling:
            vllm_config.scheduler_config.scheduler_cls = (
                "vllm_ascend.core.batch_job_aware_scheduler.BatchJobAwareAsyncScheduler"
            )
        else:
            vllm_config.scheduler_config.scheduler_cls = (
                "vllm_ascend.core.batch_job_aware_scheduler.BatchJobAwareScheduler"
            )

    _downgrade_swa_bounded_replay(vllm_config, ascend_config)


def _validate_sequence_parallelism(vllm_config: VllmConfig) -> None:
    if enable_sp(vllm_config):
        if vllm_config.parallel_config.tensor_parallel_size <= 1:
            raise AssertionError("Sequence parallelism is only supported when tp_size > 1.")

        if is_moe_model(vllm_config) and not vllm_config.parallel_config.enable_expert_parallel:
            raise AssertionError("Sequence parallelism requires enable_expert_parallel=True for MoE models.")


def _validate_full_graph_ep_lora(vllm_config: VllmConfig, ascend_config: AscendConfig) -> None:
    """Check the AllGather layout required by full-graph EP LoRA."""
    parallel = vllm_config.parallel_config
    if (
        vllm_config.lora_config is None
        or not parallel.enable_expert_parallel
        or not vllm_config.model_config.is_moe
        or vllm_config.model_config.enforce_eager
        or not vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs()
    ):
        return

    # The EP group spans TP, DP and PCP and is created later by the worker.
    ep_size = parallel.tensor_parallel_size * parallel.data_parallel_size * parallel.prefill_context_parallel_size
    if ep_size == 1:
        return
    if parallel.use_sequence_parallel_moe:
        raise ValueError(
            "Full-graph LoRA with expert parallelism requires MoE sequence parallelism off. "
            "Unset additional_config.enable_flashcomm1 and VLLM_ASCEND_ENABLE_FLASHCOMM1 to disable FlashComm1."
        )
    if parallel.prefill_context_parallel_size != 1:
        raise ValueError(
            "Full-graph LoRA with expert parallelism requires prefill context parallelism size 1. "
            "Set --prefill-context-parallel-size 1."
        )
    if parallel.expert_placement_strategy != "linear" or ascend_config.mix_placement:
        raise ValueError(
            "Full-graph LoRA with expert parallelism requires linear expert placement. "
            "Set --expert-placement-strategy linear and disable additional_config.mix_placement."
        )


def _set_pytorch_npu_alloc_env(vllm_config: VllmConfig) -> None:
    # Set "PYTORCH_NPU_ALLOC_CONF=expandable_segments:True" by default to optimize NPU memory management.
    # Find more details at https://docs.vllm.ai/projects/ascend/en/latest/faqs.html#how-to-handle-the-out-of-memory-issue
    # NOTE: We should not set this environment variable in RL (sleep mode) scenarios.
    # Find more details about how to configure this environment variable at https://www.hiascend.com/document/detail/zh/Pytorch/720/comref/Envvariables/Envir_012.html
    if vllm_config.model_config and not vllm_config.model_config.enable_sleep_mode:
        npu_alloc_configs = os.getenv("PYTORCH_NPU_ALLOC_CONF", "expandable_segments:True")
        # This environment variable may have more than one key-value pairs.
        # We should append ",expandable_segments:True" to the current configs.
        # For example: "page_size:1g" + ",expandable_segments:True".
        # NOTE: `max_split_size_mb` or `garbage_collection_threshold` cannot
        # be enabled together with `expandable_segments=True`.
        if (
            "expandable_segments" not in npu_alloc_configs
            and "max_split_size_mb" not in npu_alloc_configs
            and "garbage_collection_threshold" not in npu_alloc_configs
        ):
            npu_alloc_configs += ",expandable_segments:True"
        os.environ["PYTORCH_NPU_ALLOC_CONF"] = npu_alloc_configs
        logger.info("Set PYTORCH_NPU_ALLOC_CONF=%s", npu_alloc_configs)


def _disable_expandable_segments() -> None:
    """Remove the allocator option that conflicts with sleep mode."""
    npu_alloc_configs = os.getenv("PYTORCH_NPU_ALLOC_CONF", "")
    if not npu_alloc_configs:
        return

    filtered_configs = [
        config.strip()
        for config in npu_alloc_configs.split(",")
        if config.strip() and not config.strip().startswith("expandable_segments:")
    ]
    updated_configs = ",".join(filtered_configs)
    if updated_configs != npu_alloc_configs:
        os.environ["PYTORCH_NPU_ALLOC_CONF"] = updated_configs
        logger.info("Removed expandable_segments from PYTORCH_NPU_ALLOC_CONF: %s", updated_configs)


def _config_deprecated_logging():
    """Configure deprecated logging format, when used deprecated codes
    in vllm-ascend.
    """
    import logging
    import warnings

    # Customize warning format to be one line
    def one_line_formatwarning(message, category, filename, lineno, line=None):
        return f"{filename}:{lineno}: {category.__name__}: {message}"

    warnings.formatwarning = one_line_formatwarning

    logging.captureWarnings(True)
    warnings.simplefilter("once", DeprecationWarning)

    vllm_logger = logging.getLogger("vllm")
    warnings_logger = logging.getLogger("py.warnings")

    # Propagate vllm logger handlers to warnings logger, to keep the same
    # format with vllm
    if vllm_logger.handlers:
        warnings_logger.handlers = []

        for handler in vllm_logger.handlers:
            warnings_logger.addHandler(handler)

    warnings_logger.propagate = False


def _validate_engram_config(vllm_config: VllmConfig) -> None:
    engram_config = getattr(vllm_config, "engram_config", None)
    model_config = vllm_config.model_config
    spec = vllm_config.speculative_config
    if spec is not None and model_config is spec.draft_model_config:
        model_config = spec.target_model_config
    if model_config is not None and model_config.architecture in (
        "HYV4FlashForCausalLM",
        "HYV4FlashVLForConditionalGeneration",
    ):
        # HY4 validates and allocates its own TP-local Engram tables.
        # Preserve its resolved config; the DeepSeek-only admission below would
        # reject HY4 before its model-side layout and sharing checks can run.
        return
    if model_config is not None and model_config.architecture in (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
        "Qwen4MoeForConditionalGeneration",
    ):
        if engram_config is not None:
            if getattr(engram_config, "disk_offload", False):
                raise ValueError("Qwen PLE disk offload is not supported on Ascend")
            if engram_config.cpu_offload:
                if engram_config.embedding_across_dp or engram_config.use_thp:
                    raise ValueError("Qwen PLE UVA offload requires ETP=TP without THP")
        # Qwen4Exp PLE is managed by its model-specific implementation and the
        # upstream ngram_embedding, which reads engram_config directly. Keep the
        # config flowing to upstream instead of clearing it; model/layer/device
        # validation is already patched in patch_engram_config.py.
        return
    if engram_config is None:
        if (
            model_config is None
            or model_config.architecture != "DeepseekV41ForCausalLM"
            or not getattr(model_config.hf_text_config, "engram_layer_ids", None)
        ):
            return
        # Upstream skips automatic Engram defaults on non-CUDA platforms.
        # Supply its native config here and reuse its resolver and validation.
        from vllm.config import EngramConfig, VllmConfig

        vllm_config.engram_config = engram_config = EngramConfig()
        VllmConfig._resolve_and_verify_engram_config(vllm_config)

    if model_config is None or model_config.architecture != "DeepseekV41ForCausalLM":
        raise ValueError("Ascend Engram requires DeepSeek V4.1.")
    parallel_config = vllm_config.parallel_config
    if engram_config.embedding_across_dp:
        if (
            engram_config.cpu_offload
            or parallel_config.tensor_parallel_size != 1
            or parallel_config.prefill_context_parallel_size != 1
        ):
            raise ValueError("Engram embedding_across_dp requires TP=1, PCP=1 and cpu_offload=False")
        if not get_current_hardware_profile().supports(HardwareCapability.CROSS_DP_HBM_ENGRAM):
            raise ValueError("Engram embedding_across_dp is supported on Ascend 950.")
    if parallel_config.enable_elastic_ep or parallel_config.tensor_parallel_size not in (1, 2, 4, 8):
        raise ValueError("Ascend Engram requires TP=1/2/4/8.")
    if parallel_config.decode_context_parallel_size > 1 and not is_pooled_pcp_producer(vllm_config):
        raise ValueError("Ascend Engram requires DCP=1 outside supported producer configurations.")
    load_format = vllm_config.load_config.load_format
    if load_format not in ("auto", "safetensors", "rfork", "dummy"):
        raise ValueError("Ascend Engram requires indexed safetensors (auto/safetensors/rfork), or dummy weights.")


def _validate_parallel_config(vllm_config: VllmConfig) -> None:
    parallel_config = vllm_config.parallel_config

    kvpp_config = KVPPConfig.from_vllm_config(vllm_config)
    if kvpp_config.size > 1:
        kvpp_config.validate(vllm_config)

    # A separate draft model shares the target model's CacheConfig and must use
    # its resolved cache layout. Model-free proposers may alias the target as
    # draft_model_config, so exclude that case.
    spec_cfg = vllm_config.speculative_config
    if (
        spec_cfg is not None
        and vllm_config.model_config is spec_cfg.draft_model_config
        and vllm_config.model_config is not spec_cfg.target_model_config
    ):
        return

    if enable_sfa_dcp(vllm_config):
        pcp_size = parallel_config.prefill_context_parallel_size
        full_dcp_size = parallel_config.tensor_parallel_size * pcp_size
        supported_dcp_sizes = {pcp_size, full_dcp_size}
        if parallel_config.decode_context_parallel_size not in supported_dcp_sizes:
            raise AssertionError(
                "DCP for SFA is only supported when "
                f"dcp_size({parallel_config.decode_context_parallel_size}) "
                f"is pcp_size({pcp_size}) or tp_size({parallel_config.tensor_parallel_size}) "
                f"* pcp_size({pcp_size}) ({full_dcp_size})."
            )


def _validate_target_dcp_config(vllm_config: VllmConfig) -> ProducerDCPValidator | None:
    """Return the model adapter only for a validated producer DCP deployment."""
    if vllm_config.parallel_config.decode_context_parallel_size <= 1:
        return None

    model_config = vllm_config.model_config
    if (validator := get_producer_dcp_validator(model_config)) is not None:
        validate_producer_dcp_config(vllm_config, validator)
        return validator
    if not model_supports_dcp(model_config):
        raise ValueError(
            "Decode Context Parallelism (DCP) is not supported for GQA/MQA models with this attention backend."
        )
    return None


def _get_deepseek_v4_variant(model_config: ModelConfig) -> str | None:
    hf_config = model_config.hf_config
    hf_text_config = getattr(model_config, "hf_text_config", None)
    model_types = {
        getattr(hf_config, "model_type", None),
        getattr(hf_text_config, "model_type", None),
    }

    if model_types & {
        "deepseek_v4.1",
        "deepseek_v4.1_text",
        "deepseek_v41",
        "deepseek_v41_text",
    }:
        return "V4.1"

    if "deepseek_v4" not in model_types:
        return None

    text_config = hf_text_config if getattr(hf_text_config, "model_type", None) == "deepseek_v4" else hf_config
    num_experts = getattr(text_config, "n_routed_experts", None)
    if num_experts == 256:
        return "V4 Flash"
    if num_experts == 384:
        return "V4 Pro"
    return None


def _validate_speculative_watermarking(vllm_config: VllmConfig) -> None:
    spec = vllm_config.speculative_config
    if spec is None or vllm_config.watermark_config is None or spec.prefill_context_kv_only:
        return
    # Only probabilistic drafts pass watermark tensors to the NPU rejection sampler.
    if spec.draft_sample_method == "probabilistic":
        raise ValueError(
            "Watermarking with probabilistic speculative decoding is not supported on NPU. "
            "Remove --watermark-config or disable speculative decoding."
        )


def _validate_draft_early_exit_config(vllm_config: VllmConfig) -> None:
    spec = vllm_config.speculative_config
    if spec is None or vllm_version_is("0.35.0"):
        return

    if spec.draft_early_exit:
        raise ValueError("draft_early_exit requires CUDA graph WHILE nodes and is not supported on Ascend.")


def _validate_adaptive_verification_config(vllm_config: VllmConfig) -> None:
    spec = vllm_config.speculative_config
    if spec is None or not spec.enable_adaptive_verification:
        return

    parallel = vllm_config.parallel_config
    pcp_size = parallel.prefill_context_parallel_size
    dcp_size = parallel.decode_context_parallel_size
    # Adaptive verification can change query boundaries on device after
    # the host has computed the lengths used for context parallelism.
    if pcp_size > 1 or dcp_size > 1:
        raise ValueError(
            "Adaptive verification on Ascend does not support "
            f"context parallelism (PCP={pcp_size}, DCP={dcp_size}). "
            "Set --prefill-context-parallel-size 1 and --decode-context-parallel-size 1, "
            "or set enable_adaptive_verification=false in --speculative-config."
        )


def _validate_deepseek_v4_tp_config(vllm_config: VllmConfig) -> None:
    variant = _get_deepseek_v4_variant(vllm_config.model_config)
    if variant is None:
        return

    tp_size = vllm_config.parallel_config.tensor_parallel_size
    max_tp_size = 16 if variant == "V4 Pro" else 8
    if tp_size > max_tp_size:
        raise ValueError(f"DeepSeek {variant} supports at most TP{max_tp_size}. Got tp_size={tp_size}.")


def _validate_draft_decode_context_parallel_config(vllm_config: VllmConfig) -> None:
    speculative_config = vllm_config.speculative_config
    if speculative_config is None:
        return

    parallel_config = vllm_config.parallel_config
    decode_context_parallel_size = parallel_config.decode_context_parallel_size
    if decode_context_parallel_size <= 1:
        return

    if speculative_config.num_speculative_tokens_per_batch_size:
        raise ValueError(
            "Dynamic speculative decoding and decode context "
            "parallelism is not supported by vLLM Ascend. Please set "
            "--decode-context-parallel-size to 1 or remove "
            "num_speculative_tokens_per_batch_size from "
            "--speculative-config."
        )
