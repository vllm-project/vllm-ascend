import json
import os
from collections import OrderedDict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm.v1.request import Request


MAX_HCCL_REGISTER_REGIONS = 256
REGISTER_MERGE_GAP_BYTES = 4096

QOS_KEY = "comm_resource_config.qos"
QOS_MAX = 7
QOS_WARNING_THRESHOLD = 4


def truncate_block_hashes_fallback(request: "Request", hash_block_size: int, num_hash_lookahead_tokens: int) -> None:
    """Discard hashes invalidated by P-side truncation on vLLM versions earlier than 0.34."""
    num_valid_hashes = max(0, request.num_tokens - num_hash_lookahead_tokens) // hash_block_size
    del request.block_hashes[num_valid_hashes:]
    request._prompt_embeds_per_block_hashes.clear()


def inject_qos(extra_config: dict[str, Any]) -> None:
    """Merge P/D QoS before engine initialization, preserving all other fields."""
    if "qos_priority" not in extra_config:
        return
    qos = extra_config["qos_priority"]
    if type(qos) is not int or not 0 <= qos <= QOS_MAX:
        raise ValueError(f"kv_connector_extra_config.qos_priority must be an integer in [0, {QOS_MAX}]")
    raw = os.getenv("ASCEND_GLOBAL_RESOURCE_CONFIG", "")
    try:
        config = json.loads(raw) if raw else {}
    except (ValueError, TypeError) as exc:
        raise ValueError("ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object") from exc
    if not isinstance(config, dict):
        raise ValueError("ASCEND_GLOBAL_RESOURCE_CONFIG must be a JSON object")
    if QOS_KEY in config:
        logger.warning(
            "Overriding comm_resource_config.qos=%s from ASCEND_GLOBAL_RESOURCE_CONFIG "
            "with qos=%s from kv_connector_extra_config.",
            config[QOS_KEY],
            qos,
        )
    if qos > QOS_WARNING_THRESHOLD:
        logger.warning(
            "QoS %d in kv_connector_extra_config.qos_priority exceeds %d. "
            "Verify that the transfer backend and switch are configured for this priority.",
            qos,
            QOS_WARNING_THRESHOLD,
        )
    config[QOS_KEY] = qos
    os.environ["ASCEND_GLOBAL_RESOURCE_CONFIG"] = json.dumps(config)
    logger.info(
        "Injected comm_resource_config.qos=%d from kv_connector_extra_config into ASCEND_GLOBAL_RESOURCE_CONFIG.",
        qos,
    )


def align_memory(tensor: torch.Tensor, alignment: int) -> torch.Tensor:
    data_ptr = tensor.data_ptr()
    aligned_addr = (data_ptr + alignment - 1) // alignment * alignment
    offset = (aligned_addr - data_ptr) // tensor.element_size()
    return tensor[int(offset) :]


def get_transfer_timeout_value():
    ascend_transfer_timeout = os.getenv("ASCEND_TRANSFER_TIMEOUT", "")
    if len(ascend_transfer_timeout) > 0:
        return int(ascend_transfer_timeout)
    hccl_rdma_timeout = int(os.getenv("HCCL_RDMA_TIMEOUT", "20"))  # type: ignore
    hccl_rdma_retry_cnt = int(os.getenv("HCCL_RDMA_RETRY_CNT", "7"))  # type: ignore
    return int((4.096 * (2**hccl_rdma_timeout)) * hccl_rdma_retry_cnt // 1000 + 3000)


@dataclass
class RegisterRange:
    start: int
    end: int


@dataclass
class RegisterRegions:
    ptrs: list[int]
    lengths: list[int]
    logical_tensor_count: int | None = None
    logical_total_bytes: int | None = None

    @property
    def registered_bytes(self) -> int:
        return sum(self.lengths)


def iter_kv_cache_tensors(obj: Any) -> Iterator[torch.Tensor]:
    """Flatten kv_caches into tensors without materializing new tensors."""
    if obj is None:
        return

    if isinstance(obj, torch.Tensor):
        yield obj
        return

    if isinstance(obj, (tuple, list)):
        for item in obj:
            yield from iter_kv_cache_tensors(item)
        return

    if isinstance(obj, dict):
        for item in obj.values():
            yield from iter_kv_cache_tensors(item)
        return


def tensor_storage_key(tensor: torch.Tensor) -> int:
    """Return a stable grouping key for tensors sharing the same storage.

    Do NOT use this key as the register address directly. For aligned KV cache
    views, tensor.untyped_storage().data_ptr() may point to the original raw
    allocation, whose address can be unaligned. We only use it to group views.
    """
    try:
        return tensor.untyped_storage().data_ptr()
    except Exception:
        try:
            return tensor.storage().data_ptr()
        except Exception:
            return tensor.data_ptr()


def collect_storage_merged_register_regions(
    kv_caches: dict[str, Any],
) -> RegisterRegions:
    """Collect HCCL/Mooncake register regions with storage-aware merging.

    Metadata should still use each logical tensor's own data_ptr().
    register_buffer should use the merged memory ranges returned here.
    """
    ranges_by_storage: OrderedDict[int, list[RegisterRange]] = OrderedDict()
    logical_tensor_count = 0
    logical_total_bytes = 0

    for tensor in iter_kv_cache_tensors(kv_caches):
        if tensor is None or tensor.numel() == 0:
            continue

        nbytes = tensor.nbytes
        start = tensor.data_ptr()
        # Strided K/V views can touch bytes beyond their logical payload.
        # Start at the view pointer so storage offsets remain accounted for.
        span_bytes = tensor.element_size() + sum(
            (size - 1) * stride * tensor.element_size() for size, stride in zip(tensor.shape, tensor.stride())
        )
        end = start + span_bytes
        storage_key = tensor_storage_key(tensor)

        logical_tensor_count += 1
        logical_total_bytes += nbytes

        ranges_by_storage.setdefault(storage_key, []).append(RegisterRange(start, end))

    register_ptrs: list[int] = []
    register_lengths: list[int] = []

    for ranges in ranges_by_storage.values():
        ranges.sort(key=lambda r: r.start)

        merged_start = ranges[0].start
        merged_end = ranges[0].end

        for region in ranges[1:]:
            if region.start <= merged_end + REGISTER_MERGE_GAP_BYTES:
                merged_end = max(merged_end, region.end)
            else:
                register_ptrs.append(merged_start)
                register_lengths.append(merged_end - merged_start)
                merged_start = region.start
                merged_end = region.end

        register_ptrs.append(merged_start)
        register_lengths.append(merged_end - merged_start)

    return RegisterRegions(
        ptrs=register_ptrs,
        lengths=register_lengths,
        logical_tensor_count=logical_tensor_count,
        logical_total_bytes=logical_total_bytes,
    )


def validate_register_region_count(regions: RegisterRegions) -> None:
    region_count = len(regions.ptrs)
    if region_count <= MAX_HCCL_REGISTER_REGIONS:
        return

    detail = f"registered_bytes={regions.registered_bytes}"
    if regions.logical_tensor_count is not None:
        detail += f", logical_tensors={regions.logical_tensor_count}, logical_bytes={regions.logical_total_bytes}"

    raise RuntimeError(
        "Mooncake register_buffer region count "
        f"{region_count} exceeds HCCL per-process limit "
        f"{MAX_HCCL_REGISTER_REGIONS}. "
        "KV cache registration would fail. "
        f"{detail}. "
        "Please reduce KV cache allocation fragmentation or merge "
        "k/v/dsa/scale allocations further."
    )


def as_uint64_transfer_array(values: Any) -> npt.NDArray[np.uint64]:
    """Coerce an integer sequence or 1D array into contiguous native uint64."""
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError("Transfer column must be 1D.")
        if values.dtype == np.dtype(np.uint64) and values.flags.c_contiguous:
            return values
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError("Transfer column must contain integer values.")
        if np.issubdtype(values.dtype, np.signedinteger) and values.size and int(values.min()) < 0:
            raise ValueError("Transfer column must not contain negative values.")
        return np.ascontiguousarray(values, dtype=np.uint64)

    if isinstance(values, (str, bytes, bytearray)) or not isinstance(values, Iterable):
        raise ValueError("Transfer column must contain integer values.")
    items = list(values)
    for v in items:
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or int(v) < 0 or int(v) >= (1 << 64):
            raise ValueError("Transfer column values must be integers in [0, 2**64).")
    return np.array(items, dtype=np.uint64)


def concat_uint64_chunks(chunks: Sequence[Any]) -> npt.NDArray[np.uint64]:
    """Concatenate 1D uint64 descriptor chunks while avoiding extra copies when possible."""
    if not chunks:
        return np.empty(0, dtype=np.uint64)
    if len(chunks) == 1:
        return as_uint64_transfer_array(chunks[0])
    normalized = [as_uint64_transfer_array(chunk) for chunk in chunks]
    return np.ascontiguousarray(np.concatenate(normalized), dtype=np.uint64)


def validate_uint64_transfer_columns(
    src_addrs: npt.NDArray[np.uint64],
    dst_addrs: npt.NDArray[np.uint64],
    lengths: npt.NDArray[np.uint64],
) -> int:
    """Verify transfer columns are contiguous 1D native uint64 arrays of equal length."""
    for col in (src_addrs, dst_addrs, lengths):
        if (
            not isinstance(col, np.ndarray)
            or col.ndim != 1
            or col.dtype != np.dtype(np.uint64)
            or not col.flags.c_contiguous
        ):
            raise ValueError("Transfer columns must be contiguous 1D native uint64.")
    num_ranges = len(src_addrs)
    if len(dst_addrs) != num_ranges or len(lengths) != num_ranges:
        raise ValueError("Transfer columns must have equal lengths.")
    return num_ranges
