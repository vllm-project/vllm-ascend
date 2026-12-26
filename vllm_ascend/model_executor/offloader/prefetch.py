"""Ascend prefetch-based CPU offloading with NZ-format static buffers.

`npu_format_cast` returns an NZ tensor, but `device_loading_context` restores
offloaded parameters through the format-aware D2H copy, which writes an ND
host copy. The prefetch then did `gpu_buffer.copy_(cpu_storage)` into an NZ
static buffer; torch_npu implements that as an ND->NZ TransData (an aclop
Cast), which cannot run inside ACL graph capture.

Instead, each NZ-marked offloaded weight is converted on the NPU once, before
any graph capture, its padded NZ bytes are copied to pinned host memory, and
the prefetch does a pointer-level H2D memcpy of those bytes into the NZ static
buffer. The copy is a plain `aclrtMemcpyAsync` on the copy stream, so ACL graph
capture records it without any aclop Cast, and the FRACTAL_NZ format is
preserved end to end.
"""

from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from typing import Any

import torch
import torch.nn as nn
import torch_npu
from vllm.logger import logger
from vllm.model_executor.offloader.base import should_pin_memory
from vllm.model_executor.offloader.prefetch import (
    ParamInfo as VllmParamInfo,
)
from vllm.model_executor.offloader.prefetch import (
    PrefetchOffloader,
    StaticBufferPool,
)
from vllm.model_executor.offloader.prefetch import (
    _ModuleOffloader as VllmModuleOffloader,
)

from vllm_ascend.utils import ACL_FORMAT_FRACTAL_ND, ACL_FORMAT_FRACTAL_NZ, enable_custom_op

# mark
_ASCEND_PREFETCH_NZ_WEIGHT_ATTR = "_vllm_ascend_prefetch_offload_nz_weight"

# FRACTAL_NZ variants with an explicit C0 size, used by newer SoCs.
ACL_FORMAT_FRACTAL_NZ_C0_16 = 50
ACL_FORMAT_FRACTAL_NZ_C0_32 = 51
ACL_FORMAT_FRACTAL_NZ_C0_2 = 52
ACL_FORMAT_FRACTAL_NZ_C0_4 = 53
ACL_FORMAT_FRACTAL_NZ_C0_8 = 54

_NZ_FORMATS = frozenset(
    {
        ACL_FORMAT_FRACTAL_NZ,  # 29
        ACL_FORMAT_FRACTAL_NZ_C0_16,
        ACL_FORMAT_FRACTAL_NZ_C0_32,
        ACL_FORMAT_FRACTAL_NZ_C0_2,
        ACL_FORMAT_FRACTAL_NZ_C0_4,
        ACL_FORMAT_FRACTAL_NZ_C0_8,
    }
)

def mark_prefetch_offload_nz_weight(param: nn.Parameter) -> None:
    """Mark a parameter whose prefetch static buffer must use NZ format."""
    setattr(param, _ASCEND_PREFETCH_NZ_WEIGHT_ATTR, True)


def _is_using_nz_weight(param: nn.Parameter) -> bool:
    """if its current NPU storage format is FRACTAL_NZ."""
    if param.data.device.type != "npu":
        return False

    try:
        npu_format = int(torch_npu.get_npu_format(param.data))
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False

    return npu_format == ACL_FORMAT_FRACTAL_NZ


def _is_prefetch_offload_nz_weight(param: nn.Parameter) -> bool:
    return bool(getattr(param, _ASCEND_PREFETCH_NZ_WEIGHT_ATTR, False))


def _raw_memcpy_available() -> bool:
    """Whether the pointer-level memcpy custom op can be used."""
    if not enable_custom_op():
        return False
    try:
        return hasattr(torch.ops._C_ascend, "swap_blocks")
    except (AttributeError, RuntimeError):
        return False


def _as_raw_host_bytes(storage: torch.Tensor) -> torch.Tensor:
    """Flattened host bytes as a one-block (1, N) tensor for raw memcpy."""
    raw = storage.reshape(-1).view(torch.uint8)
    return raw.view(1, raw.numel())


def _as_raw_device_bytes(tensor: torch.Tensor) -> torch.Tensor:
    """One-block uint8 ND view over an NPU tensor's padded storage.

    The view shares the static buffer's storage; it only exists so the raw
    memcpy op can address the padded NZ bytes without going through the
    format-aware torch_npu copy path. It owns a reference to the storage.
    """
    storage = tensor.untyped_storage()
    storage_bytes = int(torch_npu.get_storage_size(tensor)) * tensor.element_size()
    try:
        actual_bytes = int(storage.nbytes())
    except AttributeError:  # pragma: no cover - older torch builds
        actual_bytes = storage_bytes
    if actual_bytes < storage_bytes:
        raise RuntimeError(
            f"NPU storage holds {actual_bytes} bytes but the {tensor.dtype} tensor needs {storage_bytes} bytes"
        )
    raw = torch.empty(0, dtype=torch.uint8, device=tensor.device)
    raw.set_(storage, 0, (1, storage_bytes), (storage_bytes, 1))
    return raw


def _raw_memcpy(src: torch.Tensor, dst: torch.Tensor) -> None:
    """Asynchronously copy one raw storage block on the current NPU stream.

    `swap_blocks` performs an `aclrtMemcpyAsync` per mapping entry, unlike
    `swap_blocks_batch` whose `aclrtMemcpyBatchAsync` is not available on
    Atlas A2 (910B). The one-block mapping copies the full padded NZ storage.
    """
    block_mapping = torch.tensor([[0, 0]], dtype=torch.int64, device="cpu")
    torch.ops._C_ascend.swap_blocks(src, dst, block_mapping)


def _is_nd_format(tensor: torch.Tensor) -> bool:
    """Whether an NPU tensor carries the plain ND format (no TransData)."""
    try:
        return int(torch_npu.get_npu_format(tensor)) == ACL_FORMAT_FRACTAL_ND
    except (AttributeError, RuntimeError, TypeError, ValueError):
        return False


def _capture_nz_host_storage(tensor: torch.Tensor) -> torch.Tensor:
    """Copy the padded NZ storage of a device tensor into pinned host memory."""
    storage_numel = int(torch_npu.get_storage_size(tensor))
    host_storage = torch.empty(
        storage_numel,
        dtype=tensor.dtype,
        device="cpu",
        pin_memory=should_pin_memory(),
    )
    src = _as_raw_device_bytes(tensor)
    dst = _as_raw_host_bytes(host_storage)
    _raw_memcpy(src, dst)
    torch.cuda.current_stream().synchronize()
    return host_storage


def _convert_cpu_storage_to_nz_host_storage(
    cpu_storage: torch.Tensor,
    acl_format: int,
    device: torch.device,
    name: str,
    layer_idx: int = -1,
) -> torch.Tensor:
    """Convert an ND host weight to raw FRACTAL_NZ bytes held in host memory.

    Runs before graph capture: the ND->NZ conversion is an ordinary eager NPU
    op here. Only the resulting padded bytes and format are kept, so the
    captured prefetch never needs an aclop Cast.
    """
    nd = torch.empty_strided(
        size=tuple(cpu_storage.shape),
        stride=tuple(cpu_storage.stride()),
        dtype=cpu_storage.dtype,
        device=device,
    )
    nd.copy_(cpu_storage)
    nz = torch_npu.npu_format_cast(nd, acl_format)
    actual_format = int(torch_npu.get_npu_format(nz))
    if actual_format not in _NZ_FORMATS:
        raise RuntimeError(
            f"NZ conversion for {name} produced ACL format {actual_format}, "
            f"expected one of {sorted(_NZ_FORMATS)}"
        )
    host_storage = _capture_nz_host_storage(nz)
    del nd, nz
    return host_storage


@contextmanager
def _patched_vllm_prefetch(**attrs: Any) -> Generator[None, None, None]:
    """Temporarily swap symbols that the vLLM offloader resolves at call time."""
    import vllm.model_executor.offloader.prefetch as vllm_prefetch

    originals = {name: getattr(vllm_prefetch, name) for name in attrs}
    for name, value in attrs.items():
        setattr(vllm_prefetch, name, value)
    try:
        yield
    finally:
        for name, value in originals.items():
            setattr(vllm_prefetch, name, value)


@dataclass
class ParamInfo(VllmParamInfo):
    """Ascend parameter metadata with static-buffer format requirements."""

    nz_format: int | None = None


def _collect_nz_formats(param_infos: list[ParamInfo]) -> dict[tuple, int]:
    """Map each buffer-pool key to the NZ format its parameters require."""
    key_to_format: dict[tuple, int | None] = {}

    for info in param_infos:
        if info.key in key_to_format and key_to_format[info.key] != info.nz_format:
            raise ValueError(
                "Conflicting NZ buffer requirements for prefetch static buffer "
                f"key {info.key}: {key_to_format[info.key]} and {info.nz_format} "
                "are both requested."
            )
        key_to_format[info.key] = info.nz_format

    return {key: acl_format for key, acl_format in key_to_format.items() if acl_format is not None}


class AscendStaticBufferPool(StaticBufferPool):
    """Static buffer pool whose slots use the NZ format of their parameters.

    The cast has to happen while the pool is being built: once
    ``assign_buffer_slot`` has pointed the parameters at their buffers,
    replacing the pooled tensors no longer has any effect.
    """

    def __init__(
        self,
        param_infos: list[ParamInfo],
        slot_capacity: int,
        device: torch.device,
    ):
        super().__init__(param_infos=param_infos, slot_capacity=slot_capacity, device=device)

        nz_formats = _collect_nz_formats(param_infos)
        for key, acl_format in nz_formats.items():
            nd_buffers = self._buffers[key]
            self._buffers[key] = [torch_npu.npu_format_cast(buffer, acl_format) for buffer in nd_buffers]
            for nd_buffer, nz_buffer in zip(nd_buffers, self._buffers[key]):
                padding_numel = int(torch_npu.get_storage_size(nz_buffer)) - nd_buffer.numel()
                self.total_bytes += padding_numel * nd_buffer.element_size()

        if nz_formats:
            logger.info(
                "%d of %d static buffer keys use the NZ format",
                len(nz_formats),
                len(self._buffers),
            )


def _graph_capture_enabled() -> bool:
    """Whether ACL graph capture is configured (i.e. not enforce-eager)."""
    from vllm.config import get_current_vllm_config

    return not bool(get_current_vllm_config().model_config.enforce_eager)


class AscendPrefetchOffloader(PrefetchOffloader):
    """vLLM prefetch offloader with raw FRACTAL_NZ host prefetching."""

    def __init__(
        self,
        group_size: int,
        num_in_group: int,
        prefetch_step: int,
        offload_params: set[str] | None = None,
        mode: str = "cpu",
    ):
        super().__init__(
            group_size=group_size,
            num_in_group=num_in_group,
            prefetch_step=prefetch_step,
            offload_params=offload_params,
            mode=mode,
        )
        self.module_offloaders: list[_ModuleOffloader] = []

    def wrap_modules(
        self,
        modules_generator: Generator[nn.Module, None, None],
    ) -> list[nn.Module]:
        with _patched_vllm_prefetch(_ModuleOffloader=_ModuleOffloader):
            return super().wrap_modules(modules_generator)

    def post_init(self):
        with _patched_vllm_prefetch(StaticBufferPool=AscendStaticBufferPool):
            super().post_init()


class _ModuleOffloader(VllmModuleOffloader):
    """vLLM module offloader that prefetches NZ weights as raw bytes."""

    def __init__(
        self,
        mode: str,
        module: nn.Module,
        copy_stream: torch.cuda.Stream,
        whitelist_param_names: list[str],
        layer_idx: int,
    ):
        super().__init__(
            mode=mode,
            module=module,
            copy_stream=copy_stream,
            whitelist_param_names=whitelist_param_names,
            layer_idx=layer_idx,
        )
        # Padded NZ storage per parameter name, mirrored in pinned host memory.
        self._nz_host_storages: dict[str, torch.Tensor] = {}
        # Raw views of host/device NZ storages, paired in prefetch order.
        self._nz_src_views: list[torch.Tensor] = []
        self._nz_dst_views: list[torch.Tensor] = []
        # Raw views whose NPU side is ND: plain copy_ is the safer H2D path.
        self._nz_copy_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        self._nz_memcpy_src_views: list[torch.Tensor] = []
        self._nz_memcpy_dst_views: list[torch.Tensor] = []
        # Non-NZ (or legacy NZ without raw memcpy) parameters copied by copy_.
        self._nd_copies: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        self._wrap_process_weights_for_format_detection()

    def _capture_static_buffer_formats_from_npu_params(self) -> None:
        """
        This function should be invoked during the `process_weights_after_loading`.
        And during `process_weights_after_loading`, the weights would be loaded to NPU
        for quantization and transformation of NPU formats.
        So the format of weights could be figured out during the `process_weights_after_loading`.
        This function is for checking the format of the weights,
        and set a mark to param if its weights is in NZ format.
        """
        for name, param_offloader in self._param_offloaders.items():
            param = param_offloader._param
            if _is_using_nz_weight(param):
                mark_prefetch_offload_nz_weight(param)

    def _wrap_process_weights_for_format_detection(self) -> None:
        """maybe_trans_nz was called only in quantization scenario"""
        wrapped_quant_methods: set[int] = set()
        for submodule in self.module.modules():
            quant_method = getattr(submodule, "quant_method", None)
            if quant_method is not None and id(quant_method) not in wrapped_quant_methods:
                process_weights = getattr(quant_method, "process_weights_after_loading", None)
                if callable(process_weights):
                    quant_method.process_weights_after_loading = self._wrap_process_weights(process_weights)
                    wrapped_quant_methods.add(id(quant_method))

    def _wrap_process_weights(self, process_weights: Callable) -> Callable:
        @wraps(process_weights)
        def wrapped_process_weights(*args: Any, **kwargs: Any) -> Any:
            result = process_weights(*args, **kwargs)
            self._capture_static_buffer_formats_from_npu_params()
            return result

        return wrapped_process_weights

    def get_param_infos(self) -> list[ParamInfo]:
        infos = []
        for name, offloader in self._param_offloaders.items():
            cpu_storage = offloader._cpu_storage
            assert cpu_storage is not None, "CPU storage not initialized"
            infos.append(
                ParamInfo(
                    name=name,
                    shape=tuple(cpu_storage.shape),
                    stride=tuple(cpu_storage.stride()),
                    dtype=cpu_storage.dtype,
                    # NOTE(wangjin) different from base
                    nz_format=(
                        ACL_FORMAT_FRACTAL_NZ if _is_prefetch_offload_nz_weight(offloader._param) else None
                    ),
                )
            )
        return infos

    def post_init(self):
        """Build the prefetch plan once the static buffers are assigned.

        NZ weights are converted and captured as raw padded bytes here, before
        any ACL graph capture; the periodic prefetch is then a pure H2D memcpy.
        """
        super().post_init()

        raw_available = _raw_memcpy_available()
        src_views: list[torch.Tensor] = []
        dst_views: list[torch.Tensor] = []
        copy_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        nd_copies: list[tuple[str, torch.Tensor, torch.Tensor]] = []
        missing_raw: list[str] = []
        unpinned_raw: list[str] = []
        raw_bytes = 0

        for name, offloader in self._param_offloaders.items():
            gpu_buffer = offloader._gpu_buffer
            assert gpu_buffer is not None, f"GPU buffer for {name} not assigned"
            param = offloader._param
            cpu_storage = offloader._cpu_storage
            is_nz = _is_prefetch_offload_nz_weight(param)

            if is_nz and raw_available:
                assert cpu_storage is not None, f"CPU storage for {name} not initialized"
                host_storage = _convert_cpu_storage_to_nz_host_storage(
                    cpu_storage,
                    ACL_FORMAT_FRACTAL_NZ,
                    gpu_buffer.device,
                    name,
                    layer_idx=self.layer_idx,
                )
                buffer_bytes = int(torch_npu.get_storage_size(gpu_buffer)) * gpu_buffer.element_size()
                host_bytes = host_storage.numel() * host_storage.element_size()
                if host_bytes != buffer_bytes:
                    raise RuntimeError(
                        f"NZ storage size mismatch for {name}: static buffer holds "
                        f"{buffer_bytes} bytes but the captured weight holds {host_bytes}. "
                        "The static buffer layout does not match the weight produced by "
                        "process_weights_after_loading."
                    )

                src_view = _as_raw_host_bytes(host_storage)
                dst_view = _as_raw_device_bytes(gpu_buffer)
                if _is_nd_format(dst_view):
                    copy_pairs.append((src_view, dst_view))
                else:
                    src_views.append(src_view)
                    dst_views.append(dst_view)
                self._nz_host_storages[name] = host_storage
                raw_bytes += buffer_bytes
                if not host_storage.is_pinned():
                    unpinned_raw.append(name)
                # The ND host copy is superseded by the raw NZ bytes.
                offloader._cpu_storage = None
            else:
                assert cpu_storage is not None, f"CPU storage for {name} not initialized"
                nd_copies.append((name, cpu_storage, gpu_buffer))
                if is_nz:
                    missing_raw.append(name)

        self._nz_src_views = src_views
        self._nz_dst_views = dst_views
        self._nz_copy_pairs = copy_pairs
        self._nz_memcpy_src_views = src_views
        self._nz_memcpy_dst_views = dst_views
        self._nd_copies = nd_copies

        if missing_raw and _graph_capture_enabled():
            raise RuntimeError(
                f"CPU weight offload is incompatible with ACL graph capture for "
                f"{len(missing_raw)} parameter(s) stored in FRACTAL_NZ: the raw "
                f"pointer-level H2D memcpy via _C_ascend.swap_blocks is unavailable "
                f"(enable_custom_op()={enable_custom_op()}), so the prefetch would fall "
                f"back to an ND->NZ aclop Cast that cannot run during NPU graph capture. "
                f"Use enforce_eager=True, or disable NZ weights "
                f"(additional_config={{'weight_nz_mode': 0}})."
            )

        if unpinned_raw and _graph_capture_enabled():
            raise RuntimeError(
                f"CPU weight offload is incompatible with ACL graph capture for "
                f"{len(unpinned_raw)} parameter(s) stored in FRACTAL_NZ: the pinned "
                f"host storage is required because aclrtMemcpyAsync on pageable "
                f"memory is not allowed during ACL graph capture "
                f"(should_pin_memory()={should_pin_memory()}). Unset "
                f"VLLM_WEIGHT_OFFLOADING_DISABLE_PIN_MEMORY, or use "
                f"enforce_eager=True, or disable NZ weights "
                f"(additional_config={{'weight_nz_mode': 0}})."
            )


    def start_onload_to_static(self):
        """Start async copy from host storage to the static NPU buffers.

        Follows the same fork/record protocol as the base implementation; only
        the NZ copies differ: they are pointer-level memcpys of the padded NZ
        storage, which avoid the ND -> NZ TransData that torch_npu inserts for
        every H2D copy_ into a non-base-format tensor.
        """
        assert self._buffer_pool is not None, "Buffer pool not assigned"

        self._prefetch_in_capture = torch.cuda.is_current_stream_capturing()

        fork_event = torch.cuda.Event()
        torch.cuda.current_stream().record_event(fork_event)
        self.copy_stream.wait_event(fork_event)

        with torch.cuda.stream(self.copy_stream):
            for src_view, dst_view in self._nz_copy_pairs:
                assert not should_pin_memory() or src_view.is_pinned(), (
                    "host NZ storage is not pinned! non_blocking=True H2D copy "
                    "from non-pinned memory breaks event-based fork synchronization."
                )
                dst_view.copy_(src_view, non_blocking=True)
            for src_view, dst_view in zip(self._nz_memcpy_src_views, self._nz_memcpy_dst_views):
                assert not should_pin_memory() or src_view.is_pinned(), (
                    "host NZ storage is not pinned! raw H2D memcpy from non-pinned "
                    "memory is unsafe during ACL graph capture."
                )
                _raw_memcpy(src_view, dst_view)
            for name, cpu_storage, gpu_buffer in self._nd_copies:
                assert not should_pin_memory() or cpu_storage.is_pinned(), (
                    f"CPU storage for {name} is not pinned! "
                    "non_blocking=True H2D copy from non-pinned memory "
                    "causes stream synchronization that breaks "
                    "event-based fork synchronization."
                )
                gpu_buffer.copy_(cpu_storage, non_blocking=True)

        self._copy_done_event.record(self.copy_stream)
        self._event_valid_for_eager = not torch.cuda.is_current_stream_capturing()
