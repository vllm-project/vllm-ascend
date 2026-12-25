# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Adapt vLLM 0.35's CUDA device checks and single-tensor cache binding to Ascend."""

import copy
import sys
from collections.abc import Sequence

import torch
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.kv_transfer import KVCacheAccess
from vllm.logger import logger
from vllm.platforms import current_platform
from vllm.utils import extensible_tensor, vmm_driver
from vllm.v1.worker import extensible_kv_cache as upstream

from vllm_ascend.ascend_config import KVPPConfig, get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile
from vllm_ascend.device_allocator.vmm_driver import get_ascend_vmm_driver

_original_driver = vmm_driver.get_vmm_driver
_original_init = extensible_tensor.ExtensibleTensor.__init__
_original_device = extensible_tensor.ExtensibleTensor.device
_original_limit = upstream.ExtensibleKVCache.set_torch_memory_limit
_original_views = upstream.ExtensibleKVCache.committed_views
_original_extend = upstream.extend_kv_cache
_original_resolve = VllmConfig._resolve_extensible_kv_cache


def _get_vmm_driver():
    return get_ascend_vmm_driver() if current_platform.device_type == "npu" else _original_driver()


def _init_tensor(
    self,
    max_num_bytes: int,
    device: torch.device | str | int | None = None,
    num_segments: int = 1,
    segment_capacities: Sequence[int] | None = None,
    export_handle_types: int = 0,
) -> None:
    if current_platform.device_type == "npu":
        dev = torch.device("npu", device) if device is None or isinstance(device, int) else torch.device(device)
        if dev.type != "npu":
            raise ValueError(f"ExtensibleTensor requires an NPU device, got {dev}.")
        # 0.35 checks the device type and then keeps only the index. This tag
        # never allocates CUDA memory: _VirtualBuffer uses the platform driver.
        device = torch.device("cuda", dev.index)
    _original_init(self, max_num_bytes, device, num_segments, segment_capacities, export_handle_types)


def _device(self) -> torch.device:
    if current_platform.device_type != "npu":
        return _original_device.__get__(self)
    return torch.device(current_platform.device_type, self._device_index)


def _set_torch_memory_limit(self, num_bytes: int | None) -> None:
    device = self.buffer.device
    if device.type != "npu":
        return _original_limit(self, num_bytes)
    total = torch.accelerator.get_memory_info(device)[1]
    fraction = 1.0 if num_bytes is None else min(num_bytes / total, 1.0)
    torch.npu.set_per_process_memory_fraction(fraction, device)
    self.torch_memory_limit = num_bytes


def _committed_views(self, kv_cache_config, layout, kernel_block_sizes=None, *, vllm_config=None):
    if self.buffer.device.type != "npu":
        return _original_views(self, kv_cache_config, layout, kernel_block_sizes)
    # Keep attention backends out of launcher imports.
    from vllm_ascend.worker.v2.attn_utils import build_extensible_committed_views

    if kernel_block_sizes is None:
        kernel_block_sizes = [group.block_size for group in kv_cache_config.kv_cache_groups]
    return build_extensible_committed_views(
        self, kv_cache_config, layout, kernel_block_sizes, vllm_config or get_current_vllm_config()
    )


def _extend_kv_cache(runner, kv_cache_config, num_blocks: int) -> None:
    if runner.device.type != "npu":
        return _original_extend(runner, kv_cache_config, num_blocks)
    from vllm_ascend.worker.v2.attn_utils import device_cache_tensors

    cache = runner.extensible_kv_cache
    layout = runner.cache_config.get_resolved_kv_cache_layout()
    # Use the original groups (before the runner adds sharing aliases), but
    # locate layers in the runner's component-padded reservation.
    final_config = copy.copy(kv_cache_config)
    final_config.num_blocks = num_blocks
    final_config.kv_cache_tensors = runner.kv_cache_config.kv_cache_tensors
    final_config.kv_cache_tensors = cache.committed_kv_cache_tensors(final_config, layout, num_blocks)
    upstream.ensure_kv_transfer_initialized(runner.vllm_config, final_config)
    if upstream.has_kv_transfer_group() and upstream.get_kv_transfer_group().get_mem_pool_context() is not None:
        raise ValueError("Ascend extensible KV cache cannot use a connector's own memory pool.")
    cache.commit(num_blocks, defragment=upstream.registers_kv_cache_memory(runner.vllm_config), shrink=True)
    runner.kv_cache_config.num_blocks = cache.num_committed_blocks
    committed = cache.committed_views(
        runner.kv_cache_config, layout, runner.kernel_block_sizes, vllm_config=runner.vllm_config
    )
    context = runner.compilation_config.static_forward_context
    # Ascend's component views already use kernel blocks, as at initial binding.
    runner.kv_caches_by_layer = upstream.bind_kv_caches(
        runner.kv_caches_by_layer | committed, context, runner.kv_cache_config, runner.vllm_config, attn_groups=()
    )
    runner.kv_caches = device_cache_tensors(runner.kv_caches_by_layer, runner.device)
    if runner.cache_config.use_replayssm:
        from vllm.v1.worker.replayssm_utils import get_replayssm_block_copy_tensors, initialize_replayssm_ring_trackers

        initialize_replayssm_ring_trackers(runner.kv_cache_config, context)
        runner.replayssm_block_copy_tensors = get_replayssm_block_copy_tensors(context)
    runner.kv_connector = upstream.get_kv_connector(runner.vllm_config, runner.kv_caches_by_layer)
    logger.info(
        "Extended KV cache to %d blocks (%.2f GiB).", cache.num_committed_blocks, cache.physical_bytes / (1 << 30)
    )


def _unsupported_feature(config: VllmConfig) -> str | None:
    if config.cache_config.kv_cache_memory_bytes is not None:
        return "kv_cache_memory_bytes"
    if config.cache_config.num_gpu_blocks_override is not None:
        return "num_gpu_blocks_override"
    if config.parallel_config.enable_elastic_ep:
        return "enable_elastic_ep"
    transfer = config.kv_transfer_config
    if transfer is not None:
        if transfer.uses_custom_mem_pool():
            return "custom_mem_pool"
        # Reject other connectors before importing optional dependencies.
        if (
            transfer.kv_connector not in ("MooncakeConnectorV2", "MooncakePullConnector")
            or transfer.kv_connector_module_path
        ):
            return f"kv_transfer_config for {transfer.kv_connector} (only built-in Mooncake V2 pull is supported)"
        access = transfer.kv_cache_access()
        if KVCacheAccess.LEGACY_IPC in access:
            return "legacy IPC"
        if access != KVCacheAccess.REGISTERS:
            return "Mooncake without registration-only KV cache access"
        extra = transfer.kv_connector_extra_config
        if extra.get("use_layerwise") or extra.get("layerwise_num_shared_buffers") is not None:
            return "layerwise Mooncake transfer"
        if extra.get("transfer_backend", "mooncake") != "mooncake":
            return "Mooncake transfer_backend other than mooncake"
    if not get_current_hardware_profile().supports(HardwareCapability.STANDARD_WORKER_PATCHES):
        return "non-standard Ascend workers"
    if KVPPConfig.from_vllm_config(config).size > 1:
        return "KVPP"
    ascend = get_ascend_config()
    if ascend.sparse_kv_offload_config.enabled:
        return "sparse_kv_offload_config"
    if ascend.xlite_graph_config.enabled:
        return "xlite_graph_config"
    if config.attention_config.hisparse_config is not None:
        return "hisparse_config"
    return None


def _resolve_extensible_kv_cache(self: VllmConfig) -> None:
    cache = self.cache_config
    if current_platform.device_type != "npu":
        return _original_resolve(self)
    if cache._extensible_kv_cache_resolved:
        return
    if cache.enable_extensible_kv_cache is None:
        cache.enable_extensible_kv_cache = False
    if not cache.enable_extensible_kv_cache:
        # Preserve upstream validation for connectors requiring FD export.
        return _original_resolve(self)
    if feature := _unsupported_feature(self):
        raise ValueError(f"enable_extensible_kv_cache on Ascend is incompatible with {feature}.")
    cache._extensible_kv_cache_resolved = True


vmm_driver.get_vmm_driver = extensible_tensor.get_vmm_driver = _get_vmm_driver
extensible_tensor.ExtensibleTensor.__init__ = _init_tensor
extensible_tensor.ExtensibleTensor.device = property(_device)
upstream.ExtensibleKVCache.set_torch_memory_limit = _set_torch_memory_limit
upstream.ExtensibleKVCache.committed_views = _committed_views
upstream.extend_kv_cache = _extend_kv_cache
# gpu_worker imports this function by value. A later import will pick up
# the replacement automatically. Avoid loading worker code in the launcher.
if gpu_worker := sys.modules.get("vllm.v1.worker.gpu_worker"):
    gpu_worker.extend_kv_cache = _extend_kv_cache
VllmConfig._resolve_extensible_kv_cache = _resolve_extensible_kv_cache
