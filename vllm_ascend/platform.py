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
from importlib import import_module, util
from typing import TYPE_CHECKING, Any, get_args
from uuid import uuid4

import torch
import vllm.envs as envs_vllm
from vllm.logger import logger
from vllm.platforms import Platform, PlatformEnum

# todo: please remove it when solve cuda hard code in vllm
os.environ["VLLM_DISABLE_SHARED_EXPERTS_STREAM"] = "1"

from vllm_ascend.ascend_config import (
    KVPPConfig,
    StairConfig,
    get_ascend_config,
    init_ascend_config,
    is_draft_config_context,
)
from vllm_ascend.device.hardware_profile import (
    AttentionBackendFamily,
    HardwareCapability,
    QuantizationBackendFamily,
    get_current_hardware_profile,
)
from vllm_ascend.mrv2_utils import apply_v2_model_runner_config_patch
from vllm_ascend.quantization.quant_type import QuantType

# isort: off
from vllm_ascend.utils import (
    ASCEND_QUANTIZATION_METHOD,
    COMPILATION_PASS_KEY,
    COMPRESSED_TENSORS_METHOD,
    FP8_METHOD,
    dsv4_skips_indexer_topk,
    get_dsv4_compress_ratio,
    bootstrap_custom_op_env,
    check_kv_extra_config,
    enable_sfa_dcp_replicated_indexer,
    is_moe_model,
    model_uses_kpool_indexer,
    model_uses_sfa_sparse,
    refresh_block_size,
    update_cudagraph_capture_sizes,
    enable_sp,
    vllm_version_is,
)

if TYPE_CHECKING:
    from vllm.config import ModelConfig, SpeculativeConfig, VllmConfig
    from vllm.utils import FlexibleArgumentParser
    from vllm_ascend.ascend_config import AscendConfig
else:
    ModelConfig = None
    SpeculativeConfig = None
    VllmConfig = None
    FlexibleArgumentParser = None
    AscendConfig = None

# Keep Breakable CUDAGraph opt-in on Ascend. Upstream may auto-enable it
# for selected architectures when the environment variable is absent.
value = os.environ.setdefault("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
logger.info_once(
    "Breakable CUDAGraph on Ascend is opt-in; using VLLM_USE_BREAKABLE_CUDAGRAPH=%s.",
    value,
    scope="process",
)

_CUSTOM_OP_REGISTERED = False
_MINIMAX_M3_ARCHITECTURES = frozenset(
    {
        "MiniMaxM3SparseForCausalLM",
        "MiniMaxM3SparseForConditionalGeneration",
    }
)
_V2_EPLB_CONFIG_FIELDS = frozenset({"load_collection_phase", "stair_config"})
_V2_STAIR_CONFIG_FIELDS = frozenset(StairConfig.__dataclass_fields__)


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
        "modelopt_mxfp8",
        "mxfp8",
    ]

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
    def get_kv_cache_config_builder_cls(cls, vllm_config: VllmConfig) -> str:
        return "vllm_ascend.core.kv_cache_config_builder.AscendKVCacheConfigBuilder"

    @classmethod
    def visible_device_id_to_physical_device_id(cls, device_id: int) -> int:
        """Resolve a bound runtime device ordinal to its host physical NPU ID.

        Call after torch.npu.set_device. CANN resolves visibility reordering
        and container remapping; device_id is not a vLLM local rank.
        """
        # Keep runtime initialization lazy and independent of compute-op flags.
        bootstrap_custom_op_env()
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
    def register_custom_kv_cache_specs(cls, vllm_config: VllmConfig) -> None:
        from vllm_ascend.core.kv_cache_interface import register_ascend_kv_cache_specs

        register_ascend_kv_cache_specs()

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

        # PCP keeps its distributed backend; eligible local draft layers use CANN FlashAttn.
        if not attn_selector_config.use_pcp and _validate_flash_attn_backend(backend_key, attn_selector_config):
            # vLLM resolves this import path to the backend class.
            return "vllm_ascend.attention.fa_v1.AscendFlashAttentionBackend"

        if _validate_minimax_ecosystem_fa3(backend_key, attn_selector_config):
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

        # B1 paged verify: the head_dim=512 MTP verify step cannot be captured
        # by the default TND/PA paths on Model Runner V2, so give exactly that
        # geometry a dedicated backend that captures it as a FIA-v2 BNSD paged
        # op. Everything else keeps the default backend below.
        if _want_b1_paged_verify(attn_selector_config):
            return "vllm_ascend.attention.attention_v2_b1.AscendB1AttentionBackend"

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
        _CUSTOM_OP_REGISTERED = True

    @classmethod
    def pre_register_and_update(cls, parser: FlexibleArgumentParser | None = None) -> None:
        # Adapt the global patch here.
        from vllm_ascend.utils import adapt_patch

        adapt_patch(is_global_patch=True)

        # For online serving, "ascend" quantization method is not a choice natively,
        # so we need to add "ascend" quantization method to quantization methods list
        # and the user can enable quantization using "vllm serve --quantization ascend".
        if parser is not None:
            quant_action = parser._option_string_actions.get("--quantization")
            if quant_action and hasattr(quant_action, "choices") and quant_action.choices:
                if ASCEND_QUANTIZATION_METHOD not in quant_action.choices:
                    quant_action.choices.append(ASCEND_QUANTIZATION_METHOD)
            # Same pattern for --kv-cache-dtype: the argparse choices were
            # built from the upstream CacheDType Literal before this patch
            # widened it, so append the Ascend-only dtypes here.
            dtype_action = parser._option_string_actions.get("--kv-cache-dtype")
            if dtype_action and hasattr(dtype_action, "choices") and dtype_action.choices:
                from vllm.config.cache import CacheConfig

                for dtype in get_args(CacheConfig.__dataclass_fields__["cache_dtype"].type):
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

        # TODO: Remove this memory-saving capture-size override and its ceiling
        # restoration once MC2 is no longer used.
        reduced_cg_cap = _get_reduced_cg_cap(vllm_config)
        if reduced_cg_cap is not None:
            vllm_config.compilation_config.max_cudagraph_capture_size = reduced_cg_cap
            vllm_config.compilation_config.reduced_cg_cap = reduced_cg_cap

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

    @classmethod
    def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        # DeepSeek V4 keys its page-padding tables on the physical block size, which
        # check_and_update_config has already settled, and nothing this hook would do
        # applies to it. The parent's Phase 1 would replace that size with one derived from
        # get_supported_kernel_block_sizes(), and the compressed cache backends answer that
        # in logical units -- AscendDSAC128Backend reports 4096 for the same physical page.
        # Phase 2 is for hybrid models, Phase 3 for mixed KV dtypes, and the mamba handling
        # below is gated on mamba_cache_mode; none of those is a DeepSeek V4 configuration.
        if model_config is not None and model_config.hf_config.model_type == "deepseek_v4":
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
        if model_config is not None and _get_deepseek_v4_variant(model_config) == "V4.1":
            return

        super().update_block_size_for_backend(vllm_config)

        # TODO: NPU still sets block_size in check_and_update_config.
        # Move that logic here so block_size is chosen by the backend.
        using_kv_transfer_with_hybrid = (
            not vllm_config.scheduler_config.disable_hybrid_kv_cache_manager and vllm_config.kv_transfer_config
        )
        if (
            not cache_config.enable_prefix_caching
            and using_kv_transfer_with_hybrid
            and cache_config.mamba_cache_mode == "align"
        ):
            if cache_config.mamba_block_size is None or cache_config.mamba_block_size == model_config.max_model_len:
                cache_config.mamba_block_size = cache_config.block_size
            else:
                # mamba_block_size must be a multiple of block_size, so that it can hand the block hash
                assert cache_config.mamba_block_size % cache_config.block_size == 0, (
                    f"mamba_block_size must be a multiple of block_size: {cache_config.block_size}"
                )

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
    def _validate_layerwise_host_offload_config(vllm_config: VllmConfig) -> None:
        """Validate the frozen first-release DSA offload shape."""

        kv_transfer_config = getattr(vllm_config, "kv_transfer_config", None)
        extra_config = getattr(kv_transfer_config, "kv_connector_extra_config", None) or {}
        if extra_config.get("layerwise_host_kv_offload") is not True:
            return

        kv_role = getattr(kv_transfer_config, "kv_role", None)
        if kv_role not in {"kv_producer", "kv_consumer"}:
            raise ValueError(
                "layerwise_host_kv_offload requires a PD-disaggregated kv_role ('kv_producer' or 'kv_consumer')"
            )

        # Frozen first-release shape: GLM-5.2 block size 128, MTP disabled or
        # MTP3, and index_topk=2048.
        cache_config = getattr(vllm_config, "cache_config", None)
        if cache_config is not None and getattr(cache_config, "block_size", 128) != 128:
            raise ValueError(
                f"layerwise_host_kv_offload requires block_size=128, got block_size={cache_config.block_size}"
            )
        speculative_config = getattr(vllm_config, "speculative_config", None)
        num_speculative_tokens = (
            getattr(speculative_config, "num_speculative_tokens", None) if speculative_config is not None else None
        )
        if num_speculative_tokens not in (None, 3):
            raise ValueError(
                "layerwise_host_kv_offload supports disabled MTP or MTP3 only, "
                f"got num_speculative_tokens={num_speculative_tokens}"
            )
        hf_text_config = getattr(getattr(vllm_config, "model_config", None), "hf_text_config", None)
        index_topk = getattr(hf_text_config, "index_topk", None) if hf_text_config is not None else None
        if index_topk is not None and int(index_topk) != 2048:
            raise ValueError(f"layerwise_host_kv_offload requires index_topk=2048, got index_topk={index_topk}")

        if kv_role == "kv_producer":
            connector_name = getattr(kv_transfer_config, "kv_connector", None)
            if connector_name != "MultiConnector":
                raise ValueError("layerwise_host_kv_offload Prefill requires kv_connector='MultiConnector'")
            child_configs = extra_config.get("connectors")
            if not isinstance(child_configs, (list, tuple)):
                raise ValueError("layerwise_host_kv_offload Prefill requires a connectors list")
            store_configs = [
                child
                for child in child_configs
                if isinstance(child, dict) and child.get("kv_connector") == "AscendStoreConnector"
            ]
            if len(store_configs) != 1:
                raise ValueError("layerwise_host_kv_offload Prefill requires exactly one AscendStoreConnector child")
            for store_config in store_configs:
                store_extra = store_config.get("kv_connector_extra_config") or {}
                if not (
                    bool(store_extra.get("use_layerwise", False))
                    and bool(store_extra.get("use_layerwise_range", False))
                ):
                    raise ValueError(
                        "layerwise_host_kv_offload Prefill requires every "
                        "AscendStoreConnector child to set use_layerwise=true "
                        "and use_layerwise_range=true"
                    )
            if not any(
                isinstance(child, dict) and child.get("kv_connector") == "MooncakeLayerwiseConnector"
                for child in child_configs
            ):
                raise ValueError("layerwise_host_kv_offload Prefill requires a MooncakeLayerwiseConnector child")

    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        # NOTE: This still monkey-patches VllmConfig by replacing the
        # use_v2_model_runner property (the "patch way"). It is kept here
        # because upstream vLLM does not yet expose a platform hook to
        # make V2 the unconditional platform default.
        # The upstream V2 validation is also neutralized, since Ascend fully
        # owns the V2 enablement decision.
        # TODO(wxsIcey): Remove this once upstream vLLM allows platforms to
        # override the default runner selection.
        apply_v2_model_runner_config_patch()

        # Lazy import vllm/vllm-ascend to avoid circular import
        from vllm_ascend.ascend_forward_context import sync_v2_extra_kwargs
        from vllm_ascend.quantization.utils import maybe_auto_detect_quantization
        from vllm_ascend.logger import configure_ascend_file_logging, configure_ascend_logging

        sync_v2_extra_kwargs(vllm_config)

        # 1.Configure logging
        configure_ascend_file_logging()
        configure_ascend_logging()

        # 2.Early exit checks and validate parallel config
        device_config = getattr(vllm_config, "device_config", None)
        if device_config is not None and getattr(device_config, "device_type", cls.device_type) != cls.device_type:
            logger.debug("Skipping Ascend-specific config updates for device type %s.", device_config.device_type)
            return

        if vllm_config.model_config is None:
            logger.warning("Model config is missing. Skipping Ascend-specific config updates.")
            return

        # vLLM #61392 folds `compress_ratios` into `layer_types`/`compress_rates`.
        # Restore the legacy field before any runner/model/cache component reads
        # it (e.g. NPUModelRunner.__init__ setting `use_compress`).
        if not vllm_version_is("0.32.0"):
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

        _validate_model_runner_config(vllm_config)
        cls._validate_indexer_pp_config(vllm_config)

        _validate_pcp_dcp_config(vllm_config)
        _validate_draft_decode_context_parallel_config(vllm_config)
        _validate_parallel_config(vllm_config)
        _validate_engram_config(vllm_config)
        _validate_aux_output_config(vllm_config)

        # 3.Auto detect quantization method and verify cache dtype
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
        # The attention-backend memo is keyed by geometry alone, so an opted-in
        # engine must not inherit B1 from a sibling engine with a different
        # speculative mode. See _reset_b1_attn_backend_cache.
        _reset_b1_attn_backend_cache(ascend_config)
        _validate_deepseek_v4_tp_config(vllm_config)
        _check_ascend_config(vllm_config, ascend_config)

        # 6.Update compilation / cudagraph modes (ascend_config -> vllm_config).
        _update_compilation_modes(vllm_config, ascend_config)

        # 7.Recompute cudagraph sizes and setup compile backend (vllm_config).
        _setup_compile_backend(
            vllm_config,
            compile_backend=cls.get_compile_backend(),
            enable_shared_expert_dp=ascend_config.enable_shared_expert_dp,
        )

        # 8.Setup worker class, custom ops and scheduler (ascend_config -> vllm_config).
        _setup_worker_and_scheduler(vllm_config, ascend_config)

        # 8.5.Validate the frozen layerwise host offload shape. Runs after
        # _setup_worker_and_scheduler because refresh_block_size() raises the
        # default block size to 128 when chunked prefill or prefix caching is
        # enabled; validating earlier would reject deployments that omit an
        # explicit --block_size.
        cls._validate_layerwise_host_offload_config(vllm_config)
        # 9.Validate SFA / DCP / KV and SP consistency (vllm_config)
        _validate_sfa_dcp_kv_sp(vllm_config)

        # 10.Set pytorch NPU allocator env (vllm_config)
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
            get_mrv2_in_profile_run,
            select_moe_comm_method,
            sync_v2_extra_kwargs,
            use_cann_megamoe,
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
        sync_v2_extra_kwargs(vllm_config)
        # TODO(Ronald1995): model runner v1 still use ascend_forward_context,
        # when v1's forward context is refactored, we can remove this branch.
        # Currently, model runner v2 use the new forward context.
        # compared to v1, v2's forward context lacks some fields, such as:
        # is_first_layer, prefetch_mlp_gate_up_proj, prefetch_mlp_gate_down_proj,
        # prefetch_mlp_enabled, model_instance, is_draft_model.
        dynamic_mx_quant_scale_alg = get_dynamic_mx_quant_scale_alg(vllm_config)
        if not vllm_config.use_v2_model_runner:
            return {"dynamic_mx_quant_scale_alg": dynamic_mx_quant_scale_alg}

        # Export the legacy flag for compatibility. MegaMoE eligibility reads
        # the draft topology recorded on DSpark's private config directly.
        is_draft_model = (
            isinstance(getattr(vllm_config.model_config, "_ascend_draft_moe_topology", None), tuple)
            or getattr(vllm_config.model_config, "runner_type", None) == "draft"
        )
        # v2 has 2 graphs in eager, one for prefill, the other for decodes, this flag is aimed to distinguish them.
        is_draft_model_prefill = False
        sinks = False
        in_profile_run = get_mrv2_in_profile_run()

        try:
            tp_world_size = get_tensor_model_parallel_world_size()
        except AssertionError:
            # Kernel / precision tests call set_forward_context without
            # initializing TP. Keep V1 extras there.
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
        moe_comm_type = select_moe_comm_method(
            max_tokens_across_dp,
            vllm_config,
            is_draft_model=is_draft_model,
            draft_moe_quant_type=(
                getattr(vllm_config.speculative_config.draft_model_config, "draft_moe_quant_type", QuantType.NONE)
                if is_draft_model
                else QuantType.NONE
            ),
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
        return {
            "moe_comm_type": moe_comm_type,
            "moe_comm_method": moe_comm_method,
            "use_mega_moe": use_cann_megamoe(vllm_config),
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
            "sinks": sinks,
            "dynamic_mx_quant_scale_alg": dynamic_mx_quant_scale_alg,
        }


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
    sparse_freq = sparse_config.get("sparse_attention_freq") or []
    sparse_layer_ids = {layer_idx for layer_idx, freq in enumerate(sparse_freq) if freq != 0}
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


def _fix_incompatible_config(vllm_config: VllmConfig) -> None:
    """
    Check and correct parameters in VllmConfig that are incompatible with Ascend NPU.
    If GPU-specific or currently unsupported parameters are set by the user,
    log a warning and reset them to safe values.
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
        if getattr(att_config, "backend", None) is not None:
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

    # ==================== 11. VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS ====================
    if envs_vllm.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS < 1836:
        envs_vllm.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS = 3000
        logger.info(
            "The timeout interval of the HCCL operator is 1836s. Timeout in "
            "seconds for execute_model RPC calls in multiprocessing must be "
            "greater than 1836s, Set VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000"
        )


def _validate_model_runner_config(vllm_config: VllmConfig) -> None:
    if (
        vllm_config.model_config.architecture in ("DeepseekV41ForCausalLM", "DeepseekV41DSparkModel")
        and get_current_hardware_profile().supports(HardwareCapability.DSV41_PACKED_CACHE)
        and not vllm_config.use_v2_model_runner
    ):
        raise ValueError("DeepSeek V4.1 on Ascend A5 requires Model Runner V2 (VLLM_USE_V2_MODEL_RUNNER=1).")


def _validate_eplb_config(vllm_config: VllmConfig) -> None:
    if vllm_config.parallel_config.enable_eplb:
        offload = vllm_config.offload_config
        if offload.uva.cpu_offload_gb > 0 or offload.prefetch.offload_group_size > 0:
            raise ValueError(
                "EPLB is incompatible with weight offload/prefetch on Ascend. "
                "Set cpu_offload_gb=0 and offload_group_size=0, or disable EPLB."
            )
    additional_config = vllm_config.additional_config or {}
    eplb_config = additional_config.get("eplb_config", {})
    if not isinstance(eplb_config, dict):
        raise TypeError("additional_config.eplb_config must be a dictionary.")

    use_v2_model_runner = bool(getattr(vllm_config, "use_v2_model_runner", False))
    if use_v2_model_runner:
        unsupported_eplb_fields = sorted(set(eplb_config) - _V2_EPLB_CONFIG_FIELDS)
        stair_config = eplb_config.get("stair_config")
        unsupported_stair_fields = (
            sorted(set(stair_config) - _V2_STAIR_CONFIG_FIELDS) if isinstance(stair_config, dict) else []
        )
        if unsupported_eplb_fields or unsupported_stair_fields:
            ignored_fields = unsupported_eplb_fields + [f"stair_config.{field}" for field in unsupported_stair_fields]
            logger.warning(
                "Model Runner V2 EPLB currently supports only these parameters: "
                "additional_config.eplb_config fields %s; stair_config fields %s. "
                "The following parameters are unsupported and will be ignored: %s.",
                sorted(_V2_EPLB_CONFIG_FIELDS),
                sorted(_V2_STAIR_CONFIG_FIELDS),
                ignored_fields,
            )
            eplb_config = {key: value for key, value in eplb_config.items() if key in _V2_EPLB_CONFIG_FIELDS}
            if isinstance(stair_config, dict):
                eplb_config["stair_config"] = {
                    key: value for key, value in stair_config.items() if key in _V2_STAIR_CONFIG_FIELDS
                }
            additional_config = dict(additional_config)
            additional_config["eplb_config"] = eplb_config
            vllm_config.additional_config = additional_config
        if os.getenv("DYNAMIC_EPLB", "false").lower() in ("true", "1") or os.getenv(
            "EXPERT_MAP_RECORD", "false"
        ).lower() in ("true", "1"):
            logger.warning(
                "DYNAMIC_EPLB and EXPERT_MAP_RECORD are Model Runner V1 controls and are ignored by "
                "Model Runner V2. Use --enable-eplb and --eplb-config for MRv2; "
                "additional_config.eplb_config supports only %s.",
                sorted(_V2_EPLB_CONFIG_FIELDS),
            )
        load_collection_phase = eplb_config.get("load_collection_phase", "all")
        # Disabled drafts inherit this target-only setting but never collect
        # EPLB load. Keep target validation strict and preserve other checks.
        if (
            load_collection_phase != "all"
            and not vllm_config.parallel_config.enable_eplb
            and not is_draft_config_context()
        ):
            raise ValueError("additional_config.eplb_config.load_collection_phase requires --enable-eplb.")
        if vllm_config.parallel_config.enable_eplb:
            upstream_eplb_config = vllm_config.parallel_config.eplb_config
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
            if vllm_config.parallel_config.enable_elastic_ep:
                raise ValueError("Async EPLB is not supported with elastic EP on Ascend.")
    elif {"load_collection_phase", "stair_config"} & eplb_config.keys():
        raise ValueError(
            "stair_config and load_collection_phase are only supported by Model Runner V2; "
            "use eplb_heat_collection_stage with Model Runner V1."
        )
    elif vllm_config.parallel_config.enable_eplb:
        raise ValueError("Upstream EPLB is only supported by Model Runner V2 on Ascend.")


def _check_ascend_config(vllm_config: VllmConfig, ascend_config) -> None:
    """Validate Ascend-specific options.

    Covers the scheduler extension policies (enable_balance_scheduling / short_request_first_config /
    dyntra_lb_config / recompute_scheduler_enable). Reads from the AscendConfig singleton
    initialized from vllm_config; env fallbacks are handled inside AscendConfig.
    """
    # Validate scheduler extension policies (read ascend_config.scheduler_config)
    from vllm_ascend.core.recompute_scheduler import RecomputeSchedulerConfig

    additional_config = vllm_config.additional_config
    if additional_config is None:
        vllm_config.additional_config = {}
        additional_config = vllm_config.additional_config
    scheduler_extension_config = ascend_config.scheduler_config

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
        if scheduler_extension_config.profiling_chunk_config.enabled:
            raise ValueError("DyntraLB cannot be used with profiling_chunk_config.")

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
            )
            vllm_config.scheduler_config = recompute_scheduler_config

    # Checked here, not in AscendConfig: MultiConnector children re-validate the config
    # with per-child copies that cannot see sibling connectors.
    kv_transfer_config = vllm_config.kv_transfer_config
    offload_missing = kv_transfer_config is None or not kv_transfer_config.has_connector("PreemptOffloadConnector")
    # Only a real split (size > 1) needs the offload guarantee, mirroring the runner gate.
    ftpc = ascend_config.finegrained_tp_config
    if offload_missing and (ftpc.oproj_tensor_parallel_size > 1 or ftpc.mlp_tensor_parallel_size > 1):
        raise AssertionError(
            "oproj_tensor_parallel_size / mlp_tensor_parallel_size require PreemptOffloadConnector "
            "(via MultiConnector): a preempted request must not return to the prefill node, "
            "whose recomputed KV loses precision."
        )


def _validate_kv_load_failure_policy(vllm_config: VllmConfig) -> None:
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return
    if getattr(kv_transfer_config, "kv_load_failure_policy", "fail") == "recompute":
        if getattr(vllm_config.model_config, "is_hybrid", False):
            raise AssertionError("Hybrid models do not support recompute mode kv load failure policy now.")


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
        decode_mode = (
            CUDAGraphMode.NONE
            if spec_config is None or vllm_config.use_v2_model_runner
            else compilation_config.cudagraph_mode.decode_mode()
        )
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
        delattr(compilation_config, "reduced_cg_cap")

    # Recompute cudagraph sizes before extending splitting_ops (honors the
    # current max / size inputs after the mode adjustments above).
    compilation_config.cudagraph_num_of_warmups = 1
    vllm_config._set_cudagraph_sizes()
    additional_config = vllm_config.additional_config or {}
    requires_tp_aligned_capture_sizes = enable_sp(vllm_config) or enable_shared_expert_dp
    if (
        vllm_config.parallel_config.tensor_parallel_size > 1
        and compilation_config.cudagraph_mode != CUDAGraphMode.NONE
        and not vllm_config.model_config.enforce_eager
        and requires_tp_aligned_capture_sizes
    ):
        original_sizes = compilation_config.cudagraph_capture_sizes
        tp_size = vllm_config.parallel_config.tensor_parallel_size
        sp_aclgraph_sizes = [size for size in original_sizes if size % tp_size == 0]
        if not sp_aclgraph_sizes:
            raise AssertionError(
                f"cudagraph_capture_sizes {original_sizes} does not contain"
                f"values that are multiples of tp_size "
                f"{vllm_config.parallel_config.tensor_parallel_size}"
            )

        if len(sp_aclgraph_sizes) != len(original_sizes):
            # Match max_cudagraph_capture_size with the valid max size to avoid
            # initialization error of vllm server.
            compilation_config.max_cudagraph_capture_size = sp_aclgraph_sizes[-1]
            compilation_config.cudagraph_capture_sizes = sp_aclgraph_sizes
            update_cudagraph_capture_sizes(vllm_config, sp_aclgraph_sizes)

    # Get custom compile backend for graph fusion
    compilation_config.oot_compiler = compile_backend
    compilation_config.use_inductor = False
    if compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
        compilation_config.mode = CompilationMode.NONE
        additional_config["ascend_compilation_config"]["enable_npugraph_ex"] = False
        additional_config["ascend_compilation_config"]["enable_static_kernel"] = False
        additional_config["ascend_compilation_config"]["enable_super_kernel"] = False
    elif compilation_config.cudagraph_mode.requires_piecewise_compilation():
        # Our is_cuda_alike is False so we cannot reuse the assertion of upstream
        if compilation_config.mode != CompilationMode.VLLM_COMPILE and not envs_vllm.VLLM_USE_BREAKABLE_CUDAGRAPH:
            raise AssertionError(
                "Compilation mode should be CompilationMode.VLLM_COMPILE "
                "when cudagraph_mode piecewise cudagraphs is used, "
                "cudagraph_mode=%s",
                compilation_config.cudagraph_mode,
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
                "vllm::dsa_forward",
                "vllm::minimax_m3_fused_sparse_forward",
                "vllm::glm5next_kda_forward_with_output",
            ]
        )
        additional_config["ascend_compilation_config"]["enable_npugraph_ex"] = False
        additional_config["ascend_compilation_config"]["enable_static_kernel"] = False
        additional_config["ascend_compilation_config"]["enable_super_kernel"] = False
    elif compilation_config.cudagraph_mode.has_full_cudagraphs():
        # Don't split the FX graph for static kernel; it would compile multiple times.
        compilation_config.splitting_ops = []
    else:
        logger.info("cudagraph_mode %s is unsupported on NPU; falling back to NONE.", compilation_config.cudagraph_mode)
        compilation_config.cudagraph_mode = CUDAGraphMode.NONE
        compilation_config.mode = CompilationMode.NONE
        additional_config["ascend_compilation_config"]["enable_npugraph_ex"] = False
        additional_config["ascend_compilation_config"]["enable_static_kernel"] = False
        additional_config["ascend_compilation_config"]["enable_super_kernel"] = False


def _setup_worker_and_scheduler(
    vllm_config: VllmConfig,
    ascend_config,
) -> None:
    # Select worker class and refresh block size.
    # Decode sharding is derived by is_pcp_decode_sharding_enabled(); do not
    # store it on ParallelConfig. Draft replace() rejects undeclared fields.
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

    # Automatically activate all custom ops on profiles using the standard path.
    if get_current_hardware_profile().supports(HardwareCapability.AUTO_ENABLE_CUSTOM_OPS):
        vllm_config.compilation_config.custom_ops = ["all"]

    # Select specialized scheduler class
    scheduler_config = ascend_config.scheduler_config
    if scheduler_config.dyntra_lb_config.enabled and not scheduler_config.recompute_scheduler_enable:
        vllm_config.scheduler_config.scheduler_cls = _get_dyntra_lb_scheduler_cls(
            async_scheduling=vllm_config.scheduler_config.async_scheduling
        )

    # Use ProfilingChunkScheduler when profiling-based chunk sizing is on.
    if scheduler_config.profiling_chunk_config.enabled:
        vllm_config.scheduler_config.scheduler_cls = (
            "vllm_ascend.core.scheduler_profiling_chunk.ProfilingChunkAsyncScheduler"
            if vllm_config.scheduler_config.async_scheduling
            else "vllm_ascend.core.scheduler_profiling_chunk.ProfilingChunkScheduler"
        )
        # Apply the EngineCore.__init__ patch here for the InprocClient (in-process).
        # And the EngineCore.__init__ patch for EngineCoreProc (the spawned child process)
        # has been moved to patch_engine_core.py.
        import vllm_ascend.patch.platform.patch_profiling_chunk  # noqa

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
    if scheduler_config.profiling_chunk_config.enabled:
        return "profiling_chunk_config"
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
    if cache_config is None or not getattr(cache_config, "swa_bounded_replay", False):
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


def _validate_sfa_dcp_kv_sp(vllm_config: VllmConfig) -> None:
    parallel_config = vllm_config.parallel_config
    cache_config = vllm_config.cache_config
    model_config = vllm_config.model_config

    use_dcp = parallel_config.decode_context_parallel_size > 1
    use_sparse = model_uses_sfa_sparse(model_config)
    if (
        vllm_config.kv_transfer_config is not None
        and cache_config.block_size != parallel_config.cp_kv_cache_interleave_size
        and use_dcp
    ):
        raise AssertionError(
            f"cp_kv_cache_interleave_size({parallel_config.cp_kv_cache_interleave_size}) "
            f"and block_size({cache_config.block_size}) "
            "needs to be equal if DCP is enabled in P/D disaggregate and kv pool scenario."
        )

    if use_sparse and use_dcp and parallel_config.cp_kv_cache_interleave_size != cache_config.block_size:
        logger.warning_once(
            "The current SFA decode-context-parallel implementation requires "
            f"cp_kv_cache_interleave_size({parallel_config.cp_kv_cache_interleave_size})"
            f" == block_size({cache_config.block_size}). "
            f"Override cp_kv_cache_interleave_size to {cache_config.block_size}."
        )
        vllm_config.parallel_config.cp_kv_cache_interleave_size = cache_config.block_size

    if enable_sp(vllm_config):
        if vllm_config.parallel_config.tensor_parallel_size <= 1:
            raise AssertionError("Sequence parallelism is only supported when tp_size > 1.")

        if is_moe_model(vllm_config) and not vllm_config.parallel_config.enable_expert_parallel:
            raise AssertionError("Sequence parallelism requires enable_expert_parallel=True for MoE models.")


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


def _is_supported_flash_attn_draft(spec: SpeculativeConfig, model_tag: str) -> bool:
    """Match supported target/draft pairs against the live loader tag."""
    # V2 keeps the target model_config while loading the draft. Match the live
    # loader tag so the target and other auxiliary models retain their backend.
    target = spec.target_model_config
    if spec.method == "dflash":
        return (
            bool(spec.enforce_eager)
            and model_tag == "dflash_head"
            and target.hf_text_config.model_type == "glm_moe_dsa"
            and "DFlash2DraftModel" in (spec.draft_model_config.architectures or ())
        )
    if spec.method == "dspark":
        return (
            model_tag == "dspark_head"
            and not _MINIMAX_M3_ARCHITECTURES.isdisjoint(target.hf_config.architectures or ())
            and "Qwen3DSparkModel" in (spec.draft_model_config.architectures or ())
        )
    return False


def _validate_flash_attn_backend(backend_key, selector) -> bool:
    """Select CANN FlashAttn for A5 GLM DFlash2 and MiniMax-M3 DSpark drafts."""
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
    if backends.model_tag == "dspark_head" and {"MiniMaxM31FlashA3DSparkModel", "DSparkMiniMaxDraftModel"}.intersection(
        spec.draft_model_config.architectures or ()
    ):
        return _validate_minimax_dspark_flash_attn(config, selector)
    if not _is_supported_flash_attn_draft(spec, backends.model_tag):
        return False

    return (
        # CANN FlashAttn requires FP16/BF16 Q and unquantized KV.
        selector.dtype in (torch.float16, torch.bfloat16)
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
    if spec.method != "dspark" or not spec.enforce_eager:
        return False
    if spec.target_model_config.hf_text_config.model_type != "minimax_m3_text":
        return False
    parallel = config.parallel_config
    return (
        parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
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


def _validate_minimax_ecosystem_fa3(backend_key, selector) -> bool:
    """Select the optional A2/A3 FA3 ABI only for compatible MiniMax attention."""
    if backend_key != (False, False, False) or not get_current_hardware_profile().supports(
        HardwareCapability.MINIMAX_ECOSYSTEM_FA3
    ):
        return False

    # Model configuration imports platforms during initialization.
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.attention.backend import AttentionType

    config = get_current_vllm_config_or_none()
    spec = config.speculative_config if config is not None else None
    if spec is None or spec.draft_model_config is None:
        return False
    if config is None or config.model_config is None or not _uses_minimax_ecosystem_fa3(config):
        return False
    parallel = config.parallel_config
    return (
        selector.attn_type == AttentionType.DECODER
        and selector.dtype in (torch.float16, torch.bfloat16)
        and selector.kv_cache_dtype in (None, "auto", "float16", "bfloat16")
        and not any(
            getattr(selector, flag, False)
            for flag in (
                "has_sink",
                "use_pcp",
                "use_dcp",
                "use_mm_prefix",
                "use_per_head_quant_scales",
                "use_batch_invariant",
                "use_adaptive_verification",
                "use_rswa",
            )
        )
        and parallel.pipeline_parallel_size == 1
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
        and config.cache_config.cache_dtype in ("auto", "float16", "bfloat16")
        and not getattr(config.quant_config, "enable_c8_quant", False)
        and not getattr(spec, "enable_adaptive_verification", False)
        and util.find_spec("flash_attn_npu_3") is not None
    )


def _uses_minimax_ecosystem_fa3(config) -> bool:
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
        getattr(spec, "method", None) in ("dspark",)
        and bool(draft_architectures.intersection(architectures))
        and bool(_MINIMAX_M3_ARCHITECTURES.intersection(getattr(target_hf, "architectures", None) or ()))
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


def _uses_dynamic_speculative_decoding(speculative_config) -> bool:
    """True when the scheduler may pick a verify width narrower than k+1."""
    if speculative_config is None:
        return False
    return bool(getattr(speculative_config, "uses_dynamic_speculative_decoding", lambda: False)())


def _reset_b1_attn_backend_cache(ascend_config) -> None:
    """Drop vLLM's memoized attention-backend selection for an opted-in run.

    ``vllm.v1.attention.selector`` caches the selected backend class by
    attention geometry, and the speculative mode is not part of that key. A
    process that configures a static-MTP engine first and a dynamic-MTP engine
    with the same geometry second would therefore reuse the cached B1 class and
    bypass the dynamic-SD exclusion in ``_want_b1_paged_verify``. The cache only
    memoizes a config-derived decision, so dropping it when an engine is
    configured costs one re-selection and keeps the two modes apart.
    """
    from vllm.v1.attention import selector as attn_selector

    if not ascend_config.b1_paged_verify_config.enabled:
        return
    cache_clear = getattr(getattr(attn_selector, "_cached_get_attn_backend", None), "cache_clear", None)
    if cache_clear is not None:
        cache_clear()


def _want_b1_paged_verify(attn_selector_config) -> bool:
    """Select the B1 paged-verify backend for the exact geometry it serves.

    Model Runner V2 runs every other GQA layer through the shared Ascend
    backend, but the Gemma4-style head_dim=512 MTP verify step cannot be
    captured by its TND/PA paths. Keep this narrowly scoped: static MTP,
    decoder self-attention, head_dim=512, no sliding window, no
    MLA/sparse/compress/PCP/DCP/KV-connector/sinks, and not A5 (where the stock
    PagedAttention capture works). Dynamic speculative decoding is excluded
    because it captures verify widths below k+1. Otherwise keep the default
    backend.
    """
    from vllm.config import get_current_vllm_config_or_none
    from vllm.v1.attention.backend import AttentionType

    from vllm_ascend.ascend_config import get_ascend_config
    from vllm_ascend.device.utils import FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE
    from vllm_ascend.utils import is_950

    try:
        ascend_config = get_ascend_config()
    except RuntimeError:
        # Backend selection can run without Ascend config init; the switch is
        # opt-in, so treat that as disabled.
        return False
    if not ascend_config.b1_paged_verify_config.enabled:
        return False
    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None or not bool(getattr(vllm_config, "use_v2_model_runner", False)):
        return False
    spec_cfg = vllm_config.speculative_config
    if spec_cfg is None:
        return False
    # Dynamic speculative decoding captures uniform verify widths below the
    # configured maximum (including one query when the schedule picks K=0).
    # The B1 capture contract only serves the full k+1 width, so keep dynamic
    # SD on the default backend until those narrower graphs are supported.
    if _uses_dynamic_speculative_decoding(spec_cfg):
        logger.warning_once(
            "b1_paged_verify_config.enabled is ignored with dynamic speculative decoding "
            "(num_speculative_tokens_per_batch_size): B1 capture only supports the uniform "
            "k+1 verify width, so the default attention backend is used."
        )
        return False
    if attn_selector_config.head_size != FIA_TND_LARGE_HEAD_FALLBACK_HEAD_SIZE:
        return False
    if attn_selector_config.has_sliding_window:
        return False
    if attn_selector_config.attn_type != AttentionType.DECODER:
        return False
    # use_mm_prefix is deliberately allowed: Gemma4 sets is_mm_prefix_lm on the
    # whole model, but clears mm_prefix_range for every non-sliding layer each
    # forward (plain causal masking), and the B1 op only ever captures uniform
    # k+1 decode verify steps. Adaptive verification, in contrast, makes the
    # decode graphs varlen, which the uniform k+1 capture contract cannot serve.
    if (
        attn_selector_config.use_mla
        or attn_selector_config.use_sparse
        or getattr(attn_selector_config, "use_compress", False)
        or attn_selector_config.use_pcp
        or attn_selector_config.use_dcp
        or attn_selector_config.use_kv_connector
        or attn_selector_config.has_sink
        or attn_selector_config.use_non_causal
        or attn_selector_config.use_per_head_quant_scales
        or getattr(attn_selector_config, "use_adaptive_verification", False)
        or getattr(attn_selector_config, "use_rswa", False)
        or getattr(attn_selector_config, "use_hisparse", False)
    ):
        return False
    return not is_950()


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

    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    max_num_seqs = getattr(scheduler_config, "max_num_seqs", None)
    if max_num_seqs is None:
        return None

    decode_query_len = 1
    speculative_config = getattr(vllm_config, "speculative_config", None)
    if speculative_config and speculative_config.num_speculative_tokens:
        decode_query_len += speculative_config.num_speculative_tokens

    return min(max_num_seqs * decode_query_len, 512)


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


def _get_recompute_scheduler_cls(
    *,
    async_scheduling: bool,
    dyntra_lb_enabled: bool,
) -> str:
    if dyntra_lb_enabled:
        if async_scheduling:
            return "vllm_ascend.core.recompute_scheduler.AsyncDyntraLBRecomputeScheduler"
        return "vllm_ascend.core.recompute_scheduler.DyntraLBRecomputeScheduler"
    if async_scheduling:
        return "vllm_ascend.core.recompute_scheduler.AsyncRecomputeScheduler"
    return "vllm_ascend.core.recompute_scheduler.RecomputeScheduler"


def _get_dyntra_lb_scheduler_cls(*, async_scheduling: bool) -> str:
    if async_scheduling:
        return "vllm_ascend.core.dyntra_lb_scheduler.AsyncDyntraLBScheduler"
    return "vllm_ascend.core.dyntra_lb_scheduler.DyntraLBScheduler"


def _validate_engram_config(vllm_config: VllmConfig) -> None:
    engram_config = getattr(vllm_config, "engram_config", None)
    model_config = vllm_config.model_config
    spec = vllm_config.speculative_config
    if spec is not None and model_config is spec.draft_model_config:
        model_config = spec.target_model_config
    if model_config is not None and model_config.architecture in (
        "Qwen4ExpForCausalLM",
        "Qwen4ExpForConditionalGeneration",
    ):
        # Qwen4Exp PLE is managed by its model-specific implementation and the
        # upstream ngram_embedding, which reads engram_config directly. Keep the
        # config flowing to upstream instead of clearing it; model/layer/device
        # validation is already patched in patch_engram_config.py.
        if engram_config is not None and engram_config.cpu_offload:
            if engram_config.embedding_across_dp or engram_config.use_thp:
                raise ValueError("Qwen PLE offload requires ETP=TP without THP")
            if not vllm_config.use_v2_model_runner:
                raise ValueError("Qwen PLE offload requires model runner v2")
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
    if engram_config.embedding_across_dp:
        raise ValueError("Ascend Engram does not support embedding_across_dp")
    parallel_config = vllm_config.parallel_config
    if (
        parallel_config.enable_elastic_ep
        or parallel_config.tensor_parallel_size not in (1, 2, 4, 8)
        or parallel_config.pipeline_parallel_size != 1
        or parallel_config.decode_context_parallel_size != 1
    ):
        raise ValueError("Ascend Engram requires TP=1/2/4/8 with PP=DCP=1.")
    load_format = vllm_config.load_config.load_format
    if load_format not in ("auto", "safetensors", "dummy"):
        raise ValueError("Ascend Engram requires indexed safetensors (auto/safetensors), or dummy weights.")


def _validate_parallel_config(vllm_config: VllmConfig) -> None:
    parallel_config = vllm_config.parallel_config
    if not vllm_config.use_v2_model_runner and parallel_config.prefill_context_parallel_size > 1:
        raise ValueError(
            "PCP (Prefill Context Parallelism) is not supported by vLLM Ascend. "
            "Please set --prefill-context-parallel-size to 1. "
            f"Got prefill_context_parallel_size={parallel_config.prefill_context_parallel_size}."
        )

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

    sfa_dcp_replicated_indexer = enable_sfa_dcp_replicated_indexer(vllm_config)
    if sfa_dcp_replicated_indexer:
        pcp_size = parallel_config.prefill_context_parallel_size
        full_dcp_size = parallel_config.tensor_parallel_size * pcp_size
        supported_dcp_sizes = {pcp_size, full_dcp_size}
        if parallel_config.decode_context_parallel_size not in supported_dcp_sizes:
            raise AssertionError(
                "DCP for SFA with replicated indexer is only supported when "
                f"dcp_size({parallel_config.decode_context_parallel_size}) "
                f"is pcp_size({pcp_size}) or tp_size({parallel_config.tensor_parallel_size}) "
                f"* pcp_size({pcp_size}) ({full_dcp_size})."
            )


def _validate_model_pcp_dcp_config(
    model_config: ModelConfig,
    pcp_size: int,
    dcp_size: int,
) -> None:
    """Require equal PCP/DCP sizes for GQA/MQA stacking."""
    if model_config.use_mla or pcp_size <= 1 or dcp_size <= 1:
        return
    if pcp_size != dcp_size:
        raise ValueError(
            "GQA/MQA PCP+DCP requires prefill_context_parallel_size "
            "to equal decode_context_parallel_size; "
            f"got PCP={pcp_size}, DCP={dcp_size}."
        )


def _validate_pcp_dcp_config(vllm_config: VllmConfig) -> None:
    """Validate GQA/MQA PCP+DCP sizes for the target model."""
    parallel_config = vllm_config.parallel_config
    model_config = vllm_config.model_config
    if (
        parallel_config.decode_context_parallel_size > 1
        and not getattr(model_config, "use_mla", False)
        and not model_uses_sfa_sparse(model_config)
    ):
        logger.warning_once(
            "Decode Context Parallelism (DCP) for GQA models is deprecated as of v0.32.0 "
            "and has entered the sunset process. It will be removed in a future release. "
            "GQA draft models can maintain native TP sharding under target DCP. "
            "See RFC #21305 (https://github.com/vllm-project/vllm-ascend/issues/21305) for details."
        )
    _validate_model_pcp_dcp_config(
        vllm_config.model_config,
        parallel_config.prefill_context_parallel_size,
        parallel_config.decode_context_parallel_size,
    )


def _validate_aux_output_config(vllm_config: VllmConfig) -> None:
    """Reject AuxOutput configurations the Ascend runner cannot service.

    vLLM main moved routed-experts output to the AuxOutput connector and
    requires Model Runner V2 for it. Ascend is an out-of-tree platform, so the
    upstream check is skipped and only the V2 NPUModelRunner wires the worker
    connector up. Without this guard a V1 run enables the scheduler-side
    connector and crashes with "auxiliary output worker output is missing".
    """
    if getattr(vllm_config, "aux_output_config", None) is None:
        return
    if vllm_config.aux_output_config.enabled and not vllm_config.use_v2_model_runner:
        raise ValueError(
            "enable_return_routed_experts (AuxOutput Connector) is only "
            "supported by Model Runner V2 on Ascend. Set "
            "VLLM_USE_V2_MODEL_RUNNER=1."
        )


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

    draft_model_config = speculative_config.draft_model_config
    if draft_model_config is None:
        return

    # MLA draft models do not use the GQA/MQA head-sharding rules below.
    if draft_model_config.use_mla:
        return

    pcp_size = parallel_config.prefill_context_parallel_size
    if pcp_size > 1:
        _validate_model_pcp_dcp_config(draft_model_config, pcp_size, decode_context_parallel_size)
        return

    draft_parallel_config = speculative_config.draft_parallel_config
    if draft_parallel_config is not None:
        draft_tensor_parallel_size = draft_parallel_config.tensor_parallel_size
    elif speculative_config.draft_tensor_parallel_size is not None:
        draft_tensor_parallel_size = speculative_config.draft_tensor_parallel_size
    else:
        draft_tensor_parallel_size = parallel_config.tensor_parallel_size

    total_num_attention_heads = draft_model_config.model_arch_config.total_num_attention_heads
    total_num_kv_heads = draft_model_config.get_total_num_kv_heads()

    if draft_tensor_parallel_size <= total_num_kv_heads:
        raise ValueError(
            "Invalid draft model parallel config for speculative decoding: "
            f"tensor parallel size {draft_tensor_parallel_size} must be "
            f"greater than total num kv heads {total_num_kv_heads} when "
            "enable decode context parallel for GQA/MQA draft model"
        )

    max_dcp_size = draft_tensor_parallel_size // total_num_kv_heads
    if decode_context_parallel_size > max_dcp_size:
        raise ValueError(
            "Invalid draft model parallel config for speculative decoding: "
            "decode context parallel size must less than or equal to "
            f"(draft tensor parallel size {draft_tensor_parallel_size} // "
            f"draft total num kv heads {total_num_kv_heads}) = "
            f"{max_dcp_size}, but got {decode_context_parallel_size}"
        )

    num_q_per_kv = total_num_attention_heads // total_num_kv_heads
    if num_q_per_kv % decode_context_parallel_size != 0:
        raise ValueError(
            "Invalid draft model parallel config for speculative decoding: "
            f"total number of q per kv attn heads ({num_q_per_kv}) must "
            "be divisible by dcp world size when enable decode context "
            f"parallel for GQA draft model "
            f"({decode_context_parallel_size})."
        )
