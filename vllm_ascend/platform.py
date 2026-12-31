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

from vllm_ascend.ascend_config import AscendLogConfig, get_ascend_config, init_ascend_config
from vllm_ascend.attention.backend_selector import _resolve_tree_fa3_backend, _select_attn_backend_cls
from vllm_ascend.attention.context_parallel.generic_dcp import (
    _validate_initial_dcp_kv_interleave,
    prepare_producer_dcp_pool_identity,
)
from vllm_ascend.attention.tree_attention.common_tree import (
    enforce_tree_scheduler,
    get_tree_spec_config,
    max_decode_width,
)
from vllm_ascend.device.device_config import get_ascend_device_type
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.device.hardware_profile import (
    DeviceAdaptorFamily,
    HardwareCapability,
    QuantizationBackendFamily,
    get_current_hardware_profile,
)
from vllm_ascend.feature_validation import (
    _validate_full_graph_ep_lora,
    _validate_hisparse_graph_mode,
    _validate_sequence_parallelism,
    validate_features,
)
from vllm_ascend.models.config import (
    _get_deepseek_v4_variant,
    apply_model_overrides,
    prepare_model_prerequisites,
    register_model_configs,
    validate_model_constraints,
)

# isort: off
from vllm_ascend.model_loader.preload import check_preload_supported
from vllm_ascend.utils import (
    ASCEND_QUANTIZATION_METHOD,
    COMPILATION_PASS_KEY,
    COMPRESSED_TENSORS_METHOD,
    FP8_METHOD,
    bootstrap_custom_op_env,
    bootstrap_flashinfer_op_env,
    is_c8_mxfp_kv_quant,
    is_decoder_append_prefill_scheduler,
    is_deepseek_v41,
    is_moe_model,
    model_uses_kpool_indexer,
    pad_num_tokens,
    refresh_block_size,
    update_cudagraph_capture_sizes,
    vllm_version_is,
)

if TYPE_CHECKING:
    from datetime import timedelta

    import torch.distributed  # noqa: F401
    from torch.distributed import ProcessGroup
    from torch.distributed.distributed_c10d import PrefixStore
    from vllm.config import ModelConfig, ParallelConfig, VllmConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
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


def ensure_hccl_socket_port_range() -> None:
    """Reserve a per-process NPU-adapter port range for HCCL rootInfo detection.

    The NPU-adapter socket used for rootInfo detection defaults to a single
    port (16666) shared by every process on the host. An elastic-EP worker
    hosts several HCCL comms at once (its local ws=1 torch world plus multiple
    stateless groups), and concurrent comm creation across processes then
    fails with Communication_Error_Bind_IP_Port (EI0020, "port already
    bound"). Give each NPU device -- i.e. each worker process on a node -- its
    own port range. The rootInfo exchanged via the store carries the actual
    port, so the ranks of a comm may use different ranges (verified on 910
    with the EEP group-lifecycle test, 4 ranks x distinct ranges). An
    explicitly configured HCCL_NPU_SOCKET_PORT_RANGE (operator override) wins.

    Ray-scheduled workers are fenced to one device via
    ASCEND_RT_VISIBLE_DEVICES, so ``torch.npu.current_device()`` is 0 in all
    of them; the physical device id must come from the env var instead.
    Multi-device processes (harness-spawned test workers sharing one
    ASCEND_RT_VISIBLE_DEVICES list) must instead map their *current logical*
    device to the physical id, otherwise every rank derives the same range
    and concurrent comm creation collides again with EI0020.
    """
    if "HCCL_NPU_SOCKET_PORT_RANGE" in os.environ:
        return
    visible = [t.strip() for t in os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "").split(",") if t.strip()]
    try:
        if len(visible) == 1:
            device = int(visible[0])
        elif len(visible) > 1:
            device = int(visible[torch.npu.current_device()])
        else:
            device = torch.npu.current_device()
    except (ValueError, IndexError):
        device = torch.npu.current_device()
    base = 17000 + device * 20
    os.environ["HCCL_NPU_SOCKET_PORT_RANGE"] = f"{base}-{base + 19}"


class NPUPlatform(Platform):
    _enum = PlatformEnum.OOT
    device_name: str = "npu"
    device_type: str = "npu"
    dist_backend: str = "hccl"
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
        "online",
    ]

    @classmethod
    def supports_non_gated_moe(cls) -> bool:
        # AscendRoutedExperts validates each activation against the selected quantization scheme.
        return True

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

    @classmethod
    def is_current_stream_capturing(cls) -> bool:
        return torch.npu.is_current_stream_capturing()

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
    def stateless_init_device_torch_dist_pg(
        cls,
        backend: str,
        prefix_store: PrefixStore,
        group_rank: int,
        group_size: int,
        timeout: timedelta,
    ) -> ProcessGroup:
        """Create a stateless HCCL process group.

        Used by vLLM elastic EP to create standby groups that live outside
        ``torch.distributed``'s global world state, so that groups can be
        created, switched to, and destroyed during elastic scaling. Mirrors
        the CUDA platform implementation (vllm/platforms/cuda.py) and the
        proven direct-construction pattern from the netloader
        (``vllm_ascend/model_loader/netloader/executor/netloader_pg.py``).
        """
        from datetime import timedelta as _timedelta

        from torch.distributed import PrefixStore, ProcessGroup, is_hccl_available
        from torch.distributed.distributed_c10d import Backend
        from torch_npu._C._distributed_c10d import ProcessGroupHCCL

        if not is_hccl_available():
            raise RuntimeError("HCCL is not available")
        if backend != "hccl":
            raise ValueError(f"Unsupported stateless distributed backend on Ascend NPU: {backend}, expected 'hccl'")

        hccl_backend = Backend("hccl")
        pg: ProcessGroup = ProcessGroup(prefix_store, group_rank, group_size)
        pg._set_default_backend(Backend.backend_type_map[hccl_backend])

        pg_options = ProcessGroupHCCL.Options()
        pg_options.is_high_priority_stream = False
        pg_options._timeout = timeout or _timedelta(minutes=30)
        pg_options.global_ranks_in_group = []
        # Each stateless group rendezvouses on its own TCP port, so the
        # underlying store's host:port is unique per group and identical
        # on every rank. Use it as the HCCL comm identity, like the
        # netloader does (group_id = init_method-based string); an empty
        # group_id lets sequentially created comms collide on HCCL's
        # identity-scoped resources (e.g. the EI0019 port-60000 bind).
        underlying_store = prefix_store
        while isinstance(underlying_store, PrefixStore):
            underlying_store = underlying_store.underlying_store
        pg_options.group_id = f"tcp://{underlying_store.host}:{underlying_store.port}/"
        # Give each stateless group its own HCCL host-socket port window.
        # Listeners used for rootInfo detection are not always released
        # when a group is destroyed, so a later group can hit
        # Communication_Error_Bind_IP_Port (EI0019) on the default 60000
        # range. The rendezvous port is unique per group and identical on
        # every rank, and HCCL comm init is lazy (at the first collective),
        # so the env value seen at init time is this group's. Window:
        # [base, base + 100), 50 windows starting at 60000. An explicitly
        # configured HCCL_IF_BASE_PORT (operator override) wins. We capture
        # the operator override once and always assign a unique port window
        # per stateless group otherwise, because reusing the same environment
        # value across groups causes EI0019 port collisions.
        if not hasattr(cls, "_operator_hccl_if_base_port"):
            cls._operator_hccl_if_base_port = os.environ.get("HCCL_IF_BASE_PORT")
        if cls._operator_hccl_if_base_port is not None:
            os.environ["HCCL_IF_BASE_PORT"] = cls._operator_hccl_if_base_port
        else:
            os.environ["HCCL_IF_BASE_PORT"] = str(60000 + (underlying_store.port % 50) * 100)
        # The NPU-adapter socket used for rootInfo detection defaults to a
        # single port (16666) shared by every process on the host. An
        # elastic-EP worker hosts several HCCL comms at once (its local
        # ws=1 torch world plus multiple stateless groups), and concurrent
        # comm creation across processes then fails with
        # Communication_Error_Bind_IP_Port (EI0020, "port already bound").
        ensure_hccl_socket_port_range()

        backend_class = ProcessGroupHCCL(prefix_store, group_rank, group_size, pg_options)
        backend_class._set_sequence_number_for_group()

        pg._register_backend(torch.device("npu"), ProcessGroup.BackendType.CUSTOM, backend_class)
        return pg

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
        return str(device_props.uuid)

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

    # TODO(vllm-project/vllm#71940): [PATCH] Drop this hook when InputProcessor covers all MegaTree sampling limits.
    @classmethod
    def validate_request(cls, processed_inputs: EngineInput, params: SamplingParams | PoolingParams) -> None:
        super().validate_request(processed_inputs, params)
        tree = get_tree_spec_config()
        if tree is not None:
            # SamplingParams imports vllm.config, which resolves the platform during startup.
            from vllm.sampling_params import SamplingParams

            if isinstance(params, SamplingParams):
                tree.validate_sampling_params(params)

    @classmethod
    def get_attn_backend_cls(cls, selected_backend, attn_selector_config, num_heads: int | None = None):
        backend = _select_attn_backend_cls(attn_selector_config)
        # TODO(vllm-project/vllm#71940): [PATCH] Keep FA3 routing when adopting check_spec_tree_support.
        backend = _resolve_tree_fa3_backend(backend, attn_selector_config)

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
        register_model_configs()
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
                AscendOnlineQuantizationConfig,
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

    @classmethod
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
    def _align_heterogeneous_kv_block_size(cls, vllm_config: VllmConfig, backend_cls) -> None:
        """SFA packed TQ4 does not apply the checkpoint skip-layer list.

        Upstream would bump the primary block_size and set skip_page_size_padded
        for the generic padded page. SFA builds its packed TQ4 and indexer specs
        independently, so that bump changes the worker block size without
        changing those specs and breaks the P/D logical-to-physical mapping.
        """
        if vllm_config.cache_config.cache_dtype == "turboquant_4bit_nc" and backend_cls.get_name() in (
            "ASCEND_SFA",
            "ASCEND_SFA_INDEXER",
        ):
            return
        super()._align_heterogeneous_kv_block_size(vllm_config, backend_cls)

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

        # TODO(vllm-project/vllm): [PATCH] Drop this copy once hybrid block sizing includes the full tree width.
        tree = get_tree_spec_config(vllm_config)
        if tree is not None:
            vllm_config = tree.target_config(vllm_config)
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
            _validate_explicit_mxfp_block_size(vllm_config)

        super().update_block_size_for_backend(vllm_config)

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        # Lazy import vllm/vllm-ascend to avoid circular import
        from vllm_ascend.quantization.utils import maybe_auto_detect_quantization
        from vllm_ascend.logger import configure_ascend_file_logging, configure_ascend_logging

        # 1. Configure logging and early exit
        ascend_log_cfg, old_log_dir = AscendLogConfig.from_config(vllm_config)
        configure_ascend_file_logging(ascend_log_cfg, old_log_dir)
        configure_ascend_logging()

        device_config = getattr(vllm_config, "device_config", None)
        if device_config is not None and getattr(device_config, "device_type", cls.device_type) != cls.device_type:
            logger.debug("Skipping Ascend-specific config updates for device type %s.", device_config.device_type)
            return

        if vllm_config.model_config is None:
            logger.warning("Model config is missing. Skipping Ascend-specific config updates.")
            return

        if not vllm_version_is("0.36.0") and vllm_config.cache_config.kv_cache_host_pinned:
            raise ValueError("kv_cache_host_pinned is not supported on Ascend.")

        # 2. Complete config prerequisites and initialize AscendConfig
        prepare_model_prerequisites(vllm_config)
        maybe_auto_detect_quantization(vllm_config)
        _prepare_fasteep_config(vllm_config)
        _fix_incompatible_config(vllm_config)
        # ascend_config is only used for verification, this object must NOT be modified here
        ascend_config = init_ascend_config(vllm_config)

        # 3. Validate static feature and model constraints
        _validate_int8_swa_bf16(vllm_config)
        _validate_preload_config(vllm_config)
        validate_features(vllm_config, ascend_config)
        validate_model_constraints(vllm_config, ascend_config)

        # 4. Apply platform, model, and component configurations
        _normalize_sleep_backend(vllm_config.model_config)
        apply_model_overrides(vllm_config)
        _fix_upstream_eplb_config(vllm_config, ascend_config)
        _configure_scheduler(vllm_config, ascend_config)
        _update_compilation_modes(vllm_config, ascend_config)
        _setup_compile_backend(
            vllm_config,
            compile_backend=cls.get_compile_backend(),
            enable_shared_expert_dp=ascend_config.enable_shared_expert_dp,
        )
        _setup_worker_and_scheduler(vllm_config, ascend_config)

        # Resolve any model-owned transfer view before scheduler and worker configs diverge.
        if vllm_config.kv_transfer_config is not None:
            # Make engine_id unique so P/D nodes or restarts never collide;
            # _engine_id_patched keeps it idempotent.
            if not getattr(vllm_config.kv_transfer_config, "_engine_id_patched", False):
                vllm_config.kv_transfer_config.engine_id = f"{vllm_config.kv_transfer_config.engine_id}-{uuid4().hex}"
                vllm_config.kv_transfer_config._engine_id_patched = True

            from vllm_ascend.hisparse.config import reconcile_hisparse_auto_host_mem_config
            from vllm_ascend.models import configure_kv_transfer

            reconcile_hisparse_auto_host_mem_config(vllm_config)
            configure_kv_transfer(vllm_config)

        # Capture the pool identity after quantization detection and before worker startup.
        prepare_producer_dcp_pool_identity(vllm_config)

        # 5. Run post-setup validations and set runtime environment
        _validate_initial_dcp_kv_interleave(vllm_config)
        _validate_sequence_parallelism(vllm_config)
        _validate_full_graph_ep_lora(vllm_config, ascend_config)
        _validate_hisparse_graph_mode(vllm_config)
        _set_pytorch_npu_alloc_env(vllm_config)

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
            select_target_moe_comm_routes,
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
        if draft_routing_config is None:
            moe_comm_type, layer_routes = select_target_moe_comm_routes(
                max_tokens_across_dp, vllm_config, cudagraph_runtime_mode=cudagraph_runtime_mode
            )
        else:
            moe_comm_type, layer_routes = select_draft_moe_comm_routes(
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
        if layer_routes:
            extras["draft_moe_comm_types"] = layer_routes
        return extras


def apply_ascend_breakable_cudagraph_allowlist() -> None:
    """Apply Ascend's breakable-graph allowlist in the current process."""
    from vllm.config import vllm as _vllm_config

    _vllm_config.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = _ASCEND_BREAKABLE_CUDAGRAPH_ARCHITECTURES
    _vllm_config.default_breakable_cudagraph_architectures.cache_clear()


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
    executor_backend = getattr(engine_args, "distributed_executor_backend", None)
    if (
        executor_backend == "ray"
        or getattr(executor_backend, "value", None) == "ray"
        or getattr(engine_args, "data_parallel_backend", None) == "ray"
    ):
        return

    # UUIDs need the CANN-side translation, which already resolves them to the
    # physical chip; rewriting the environment would break that mapping.
    if any(not isinstance(device_id, int) for device_id in device_ids):
        return

    current_env = os.environ.get(_DEVICE_VISIBILITY_ENV_VAR, "")
    visible = [item.strip() for item in current_env.split(",") if item.strip()]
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


def _prepare_fasteep_config(vllm_config: VllmConfig) -> None:
    """Move legacy placement options before AscendConfig validates the typed settings."""
    from vllm_ascend.distributed.fasteep.policy import is_fasteep

    additional_config = vllm_config.additional_config or {}
    eplb_config = additional_config.get("eplb_config") or {}
    if is_fasteep(vllm_config):
        if vllm_config.parallel_config.enable_eplb or eplb_config.get("dynamic_eplb", False):
            raise ValueError("Pause continuous EPLB when using FastEEP-controlled expert migration.")
        # Preserve placement files and options used by existing FastEEP launch commands.
        fasteep_config = dict(additional_config.get("fasteep", {}))
        for key in ("expert_map_path", "num_redundant_experts"):
            if key in eplb_config:
                if key in fasteep_config and fasteep_config[key] != eplb_config[key]:
                    raise ValueError(f"Conflicting FastEEP and EPLB {key} settings.")
                fasteep_config[key] = eplb_config[key]
        remaining_eplb = {
            key: value
            for key, value in eplb_config.items()
            if key not in ("dynamic_eplb", "expert_map_path", "num_redundant_experts")
        }
        vllm_config.additional_config = dict(additional_config, fasteep=fasteep_config, eplb_config=remaining_eplb)


def _fix_incompatible_config(vllm_config: VllmConfig) -> None:
    """
    Check and correct parameters in VllmConfig that are incompatible with Ascend NPU.
    If GPU-specific or currently unsupported parameters are set by the user,
    log a warning and reset them to safe values.

    ``additional_config`` is not modified here. It is validated and derived on the
    typed config by ``AscendConfig.derive_and_validate``, which runs after this step.
    """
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
        if not vllm_version_is("0.36.0"):
            from vllm_ascend.patch.platform.patch_parallel_config import resolve_legacy_dcp_q_replicate

            resolve_legacy_dcp_q_replicate(vllm_config)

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


def _validate_int8_swa_bf16(vllm_config: VllmConfig) -> None:
    from vllm_ascend.core.kv_cache_dtype_handlers import INT8_SWA_BF16

    if vllm_config.cache_config.cache_dtype != INT8_SWA_BF16:
        return

    option = f"--kv-cache-dtype {INT8_SWA_BF16}"
    if not is_deepseek_v41(vllm_config.model_config.hf_config):
        raise ValueError(f"{option} requires a DeepSeek V4.1 model.")
    if get_ascend_device_type() not in (AscendDeviceType.A2, AscendDeviceType.A3):
        raise ValueError(f"{option} requires an Ascend A2 or A3 device.")
    parallel = vllm_config.parallel_config
    if (
        parallel.pipeline_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or vllm_config.kv_transfer_config is not None
    ):
        raise ValueError(f"{option} requires worker-local KV without PP, DCP or KV transfer.")


def _setup_worker_and_scheduler(
    vllm_config: VllmConfig,
    ascend_config,
) -> None:
    from vllm_ascend.core.kv_cache_dtype_handlers import INT8_SWA_BF16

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
    cache_config = vllm_config.cache_config
    if cache_config.cache_dtype == INT8_SWA_BF16 and cache_config.block_size not in (32, 64, 96, 128):
        # C2 halves the rows per page. Sparse attention and QLI require 16-row alignment.
        # Above 128 tokens, BF16 SWA pages exceed the 128 KiB C2 ring page.
        raise ValueError(
            f"--kv-cache-dtype {INT8_SWA_BF16} requires --block-size to be 32, 64, 96 or 128, "
            f"got {cache_config.block_size}."
        )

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
    if not upstream_eplb_config.rebalance:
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


def _configure_scheduler(vllm_config: VllmConfig, ascend_config) -> None:
    """Validate Ascend-specific options.

    Covers the scheduler extension policies (enable_balance_scheduling / short_request_first_config /
    dyntra_lb_config / decoder_append_prefill_enable / recompute_scheduler_enable).
    Reads from the AscendConfig singleton
    initialized from vllm_config; env fallbacks are handled inside AscendConfig.
    """
    # Validate scheduler extension policies (read ascend_config.scheduler_config)
    from vllm_ascend.core.recompute_scheduler import RecomputeSchedulerConfig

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

    # short_request_first_config requires FCFS and excludes batch-job and
    # kv-consumer paths.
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
        # It is unavailable on prefill or PD-mixed nodes, across multiple
        # DP nodes, or with balance scheduling.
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

    # These policies replace the scheduler later in _setup_worker_and_scheduler or patch schedule() directly.
    enforce_tree_scheduler(
        vllm_config,
        has_scheduler_override=(
            scheduler_extension_config.enable_balance_scheduling
            or scheduler_extension_config.batch_job_sched_config.enabled
            or dyntra_lb_config.enabled
            or decoder_append
        ),
    )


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
                "vllm::ascend_qsa_shared_dynamic_quant",
                "vllm::minimax_m3_sparse_forward",
                "vllm::minimax_m3_fused_sparse_forward",
                "vllm::qwen_gdn_attention_core_norm_with_output",
                "vllm::qwen_gdn_packed_attention_core_norm_scatter_with_output",
                "vllm::qwen_gdn_packed_attention_core_norm_with_output",
                "vllm::step5_sparse_attention_forward",
            ]
        )
        from vllm_ascend.distributed.fasteep.policy import is_fasteep

        if is_fasteep(vllm_config):
            # Recreated HCCL handles must remain outside retained ACL graphs.
            compilation_config.splitting_ops.extend(
                ["vllm::moe_forward", "vllm::moe_forward_shared", "vllm::ascend_moe_forward_shared_sp"]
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

    Upstream implements the rewind inside ``Scheduler.schedule()``. Some Ascend
    modes replace that method with a verbatim copy of an older upstream body, so
    they neither rewind a prefix hit nor realize that the chunk they scheduled
    is a replay; activating any of them therefore has to turn the switch off.

    Modes that reach upstream's ``schedule()`` inherit the rewind.
    For example, ``batch_job_aware_scheduler`` calls ``super()``, and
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

    decode_query_len = max_decode_width(vllm_config)
    return min(max_num_seqs * decode_query_len, 512)


def _validate_preload_config(vllm_config: VllmConfig) -> None:
    load_config = getattr(vllm_config, "load_config", None)
    if getattr(load_config, "load_format", None) == "ipc_cache":
        check_preload_supported()
