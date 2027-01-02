# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend head-sharded Engram tables with BF16, INT8 or native MXFP8 storage.

Subclasses upstream ``ParallelEngramEmbedding`` and preserves its parameter
and loader interface. Ascend supplies initialization, uniform head layout,
storage and lookup; upstream rank selection and hash gathering are reused:

* BF16 and A5 MXFP8 checkpoints retain their original rows and scales;
  INT8 checkpoints use group-32 FP32 scales;
* the table is either NPU memory or CANN-registered host memory read through a
  chunked device pointer table.
"""

import contextlib
import ctypes
import errno
import json
import math
import os
import stat
import struct
import sys
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, cast

import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
)
from vllm.distributed.parallel_state import get_tp_group, in_the_same_node_as
from vllm.logger import logger
from vllm.model_executor.model_loader.reload import weight_update_active
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs

# Upstream #56741 normalized the V4.1 model package name.
from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding

from .local_shared_vmm import (
    EngramSharedInitError,
    LocalSharedVmmBuffer,
    LocalSharedVmmScaleView,
    local_vmm_available,
)
from .npu import (
    HostUvaBuffer,
    HostUvaBufferCleanupError,
    SharedUvaBuffer,
    gather_dequantize_engram_int8,
    gather_dequantize_host_uva,
    quantize_engram_rows,
)
from .parallel import (
    engram_head_shard_rank,
    exchange_engram_rows,
    gather_engram_hashes,
    get_engram_dp_group,
    get_engram_dp_size,
)
from .shared_pool import rollback_shared_engram

if TYPE_CHECKING:
    from .shared_host import HostTableSlice
    from .shared_pool import ShardedPoolClient, SharedPoolClient

HOST_OFFLOAD_STORAGE_ATTR = "_host_offload_storage"
SKIP_DUMMY_INIT_ATTR = "_ascend_skip_dummy_init"

_HOST_OFFLOAD_PARAMS = (
    ("weight", "_codes_uva"),
    ("weight_scale_inv", "_scales_uva"),
)

_MAX_SAFETENSORS_HEADER_BYTES = 100 * (1 << 20)
_PREAD_STRIPE_BYTES = 32 * (1 << 20)
_PREAD_MAX_WORKERS = 32
_MXFP8_SOURCE_DTYPES = ("F8_E4M3", "F8_E4M3FN")
_MXFP8_SCALE_DTYPES = ("F8_E8M0",)


@cache
def _libc_pread() -> ctypes.CDLL | None:
    """Load libc ``pread`` for zero-copy parallel reads directly into host memory."""
    if sys.maxsize <= (1 << 32):
        return None
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
        libc.pread.restype = ctypes.c_ssize_t
        return libc
    except (OSError, AttributeError):
        return None


def _pread_bytes(fd: int, size: int, offset: int) -> bytes | None:
    """Read exactly ``size`` bytes from ``fd`` at ``offset``, or return ``None`` on short read."""
    chunks: list[bytes] = []
    remaining = size
    cursor = offset
    while remaining > 0:
        try:
            chunk = os.pread(fd, remaining, cursor)
        except OSError as exc:
            if exc.errno == errno.EINTR:
                continue
            return None
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
        cursor += len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _parse_safetensors_header(fd: int, file_size: int) -> tuple[int, dict[str, object]] | None:
    """Parse and bounds-check the JSON header of an open safetensors shard."""
    if file_size < 8:
        return None
    raw_len = _pread_bytes(fd, 8, 0)
    if raw_len is None:
        return None
    header_len = struct.unpack("<Q", raw_len)[0]
    if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + header_len > file_size:
        return None
    raw_header = _pread_bytes(fd, header_len, 8)
    if raw_header is None:
        return None
    try:
        header = json.loads(raw_header)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(header, dict):
        return None
    return 8 + header_len, header


def _validated_tensor_meta(
    header: dict[str, object],
    key: str,
    expected_dtypes: tuple[str, ...],
    file_size: int,
    data_start: int,
) -> tuple[list[int], int, int] | None:
    """Extract and validate 2D tensor metadata from a safetensors header."""
    meta = header.get(key)
    if not isinstance(meta, dict):
        return None
    if meta.get("dtype") not in expected_dtypes:
        return None
    shape = meta.get("shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or not all(isinstance(dim, int) and not isinstance(dim, bool) and dim >= 0 for dim in shape)
    ):
        return None
    offsets = meta.get("data_offsets")
    if (
        not isinstance(offsets, list)
        or len(offsets) != 2
        or not all(isinstance(off, int) and not isinstance(off, bool) for off in offsets)
    ):
        return None
    off0, off1 = int(offsets[0]), int(offsets[1])
    if off0 < 0 or off1 < off0 or data_start + off1 > file_size:
        return None
    return [int(shape[0]), int(shape[1])], off0, off1


def _pread_exact_span(
    libc: ctypes.CDLL,
    fd: int,
    dst_ptr: int,
    total_bytes: int,
    file_off: int,
    *,
    fadvise_dontneed: bool,
) -> None:
    """Read one contiguous byte span directly into ``dst_ptr`` with ``EINTR`` handling."""
    ptr = dst_ptr
    rem = total_bytes
    cur_off = file_off
    while rem > 0:
        got = int(libc.pread(fd, ctypes.c_void_p(ptr), rem, cur_off))
        if got < 0:
            err = ctypes.get_errno()
            if err == errno.EINTR:
                continue
            raise OSError(err, f"libc.pread failed off={cur_off} rem={rem}: {os.strerror(err)}")
        if got == 0:
            raise EOFError(f"Unexpected EOF in libc.pread off={cur_off} rem={rem}")
        ptr += got
        cur_off += got
        rem -= got
    if fadvise_dontneed and total_bytes > 0:
        with contextlib.suppress(OSError):
            os.posix_fadvise(fd, file_off, total_bytes, os.POSIX_FADV_DONTNEED)


def _pread_parallel(
    libc: ctypes.CDLL,
    fd: int,
    dst_ptr: int,
    total_bytes: int,
    file_off: int,
    *,
    max_workers: int,
    fadvise_dontneed: bool,
) -> None:
    """Stripe a contiguous read directly into host memory across bounded worker threads."""
    if total_bytes <= 0:
        return
    spans: list[tuple[int, int, int]] = []
    offset = 0
    while offset < total_bytes:
        length = min(_PREAD_STRIPE_BYTES, total_bytes - offset)
        spans.append((dst_ptr + offset, length, file_off + offset))
        offset += length
    if len(spans) == 1 or max_workers <= 1:
        for span_dst, span_len, span_off in spans:
            _pread_exact_span(libc, fd, span_dst, span_len, span_off, fadvise_dontneed=fadvise_dontneed)
        return
    with ThreadPoolExecutor(max_workers=min(max_workers, len(spans))) as executor:
        list(
            executor.map(
                lambda span: _pread_exact_span(libc, fd, span[0], span[1], span[2], fadvise_dontneed=fadvise_dontneed),
                spans,
            )
        )


def register_host_offload_storage(module: nn.Module) -> None:
    """Expose a host-offloaded table's storage to reload and weight updates.

    ``cpu_offload`` aliases ``weight``/``weight_scale_inv`` onto registered host
    memory.  A layerwise reload moves the parameters to the meta device and would
    materialize them again on the device - a full per-rank allocation for a table
    this large (see ``worker/patch_offload_reload.py`` in
    ``vllm_ascend/patch/__init__.py``).  Attaching the host range here gives the
    reload the tensor to rebuild the parameter on, so an update lands in the
    storage the lookup kernel already reads.
    """
    for param_name, holder_attr in _HOST_OFFLOAD_PARAMS:
        param = getattr(module, param_name, None)
        holder = getattr(module, holder_attr, None)
        if holder is None:
            continue
        if not isinstance(param, nn.Parameter):
            raise TypeError(f"{type(module).__name__}.{param_name} must be a Parameter to carry {holder_attr}")
        # Registered storage, not a registered buffer: a non-persistent buffer
        # that aliases a parameter's storage is deliberately not captured for
        # reloading (`_is_non_persistent_parameter_alias_buffer`), and the
        # quantized scale parameter is a second alias of the codes range.
        try:
            param.__dict__[HOST_OFFLOAD_STORAGE_ATTR] = holder.tensor
        except AttributeError as exc:
            raise RuntimeError(
                f"{type(module).__name__}.{param_name} cannot carry its host storage; a layerwise reload would "
                f"rebuild the offloaded table on the device and run out of memory"
            ) from exc


class EngramSharedLoadError(RuntimeError):
    """A checkpoint error has been propagated to the entire sharing group."""


if TYPE_CHECKING:
    from .offload import EngramOffloadPool


class AscendParallelEngramEmbedding(ParallelEngramEmbedding):
    """TP(+EDP) head shard with BF16, INT8/FP32 or native MXFP8/E8M0."""

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        head_sizes: tuple[int, ...],
        layer_hash_index: int,
        block_size: int = 32,
        cpu_offload: bool = False,
        dp_shared_memory: bool = False,
        storage_dtype: torch.dtype = torch.int8,
        local_vmm: bool = False,
        remote_reader=None,
        shared_pool_endpoint: list[str] | None = None,
        shared_pool_identity: str | None = None,
        shared_pool_key: str | None = None,
        checkpoint_layer_id: int | None = None,
        dummy: bool = False,
        offload_pool: "EngramOffloadPool | None" = None,
        shared_pool_timeout: int | None = None,
        deep_ep_offload: bool = False,
    ) -> None:
        if deep_ep_offload and (
            offload_pool is not None or local_vmm or remote_reader is not None or shared_pool_endpoint
        ):
            raise ValueError("DeepEP Engram offload cannot be combined with another host storage backend")
        if offload_pool is not None and (local_vmm or remote_reader is not None or shared_pool_endpoint):
            raise ValueError("MemFabric Engram cannot be combined with another host storage backend")
        if local_vmm and (remote_reader is not None or shared_pool_endpoint):
            raise ValueError("Local Engram VMM cannot be combined with an external shared table")
        self._remote_reader = remote_reader
        if remote_reader is not None and shared_pool_endpoint:
            raise ValueError("Remote reader and shared pool are mutually exclusive")
        if remote_reader is not None and (
            not cpu_offload or not dp_shared_memory or storage_dtype not in (torch.int8, torch.float8_e4m3fn)
        ):
            raise ValueError("Remote Engram requires INT8 or FP8 cpu_offload with dp_shared_memory")
        self._shared_pool_spec = (shared_pool_endpoint, shared_pool_identity, shared_pool_key)
        self._shared_pool_timeout = shared_pool_timeout
        self._shared_pool_client: SharedPoolClient | ShardedPoolClient | None = None
        if shared_pool_endpoint and (
            not cpu_offload or storage_dtype != torch.int8 or not shared_pool_identity or not shared_pool_key
        ):
            raise ValueError("Shared Engram requires INT8 host storage and an explicit pool identity/key")
        self.storage_dtype = storage_dtype
        if storage_dtype not in (torch.bfloat16, torch.int8, torch.float8_e4m3fn):
            raise ValueError(f"Unsupported Engram storage dtype: {storage_dtype}")
        self.scale_dtype = torch.uint8 if storage_dtype == torch.float8_e4m3fn else torch.float32
        self._dummy = dummy
        self.cpu_offload = cpu_offload
        self.local_vmm = local_vmm
        # A CPU-offloaded table lives in its host range; parking the parameter on
        # the meta device and materializing it again would rebuild the whole
        # per-rank table (upstream #68048). The base class derives this from
        # ``cpu_offload and peer_rows == 0``; Ascend has no peer rows.
        self._skip_layerwise_reload = bool(cpu_offload)
        if local_vmm and (not cpu_offload or not dp_shared_memory or storage_dtype != torch.int8):
            raise ValueError("Local Engram VMM requires shared CPU offload with INT8/FP32 storage")
        self.layer_hash_index = layer_hash_index
        self.checkpoint_layer_id = checkpoint_layer_id
        self._shared_group = None
        self._offload_pool = offload_pool
        if not all(in_the_same_node_as(get_tp_group().cpu_group)):
            raise ValueError("Ascend Engram requires the TP ranks of one replica to stay on a single node")
        group = get_engram_dp_group()
        remote_row_fetch = (
            offload_pool is None
            and group is not None
            and not cpu_offload
            and not dp_shared_memory
            and len(head_sizes) % (get_tensor_model_parallel_world_size() * group.world_size) != 0
        )
        if (
            offload_pool is None
            and group is not None
            and not remote_row_fetch
            and not all(in_the_same_node_as(group.cpu_group))
        ):
            raise ValueError(
                "Ascend Engram requires all DP replicas to share the same node and shared-memory namespace"
            )
        if deep_ep_offload:
            if not (cpu_offload and dp_shared_memory and group is not None and group.world_size > 1):
                raise ValueError("DeepEP Engram offload needs a node-local CPU sharing group")
            if storage_dtype != torch.float8_e4m3fn or block_size != 32:
                raise ValueError("DeepEP Engram offload requires native MXFP8 with group-32 scales")
            # Each rank loads its own checkpoint rows. DeepEP, not rank zero,
            # publishes the shared host table after all shards have loaded.
            self.dp_size = group.world_size
        elif offload_pool is not None:
            self.dp_size = 1
        elif dp_shared_memory:
            if group is None or group.world_size <= 1:
                raise ValueError("dp_shared_memory needs a node-local sharing group with more than one rank")
            self._shared_group = group
            if self.local_vmm:
                self.local_vmm = local_vmm_available(group)
            # DP x PCP peers map the same TP shard and look up their own
            # tokens without per-step DP lookup collectives.
            self.dp_size = 1
        else:
            self.dp_size = max(get_engram_dp_size(), 1)
        self._engram_dp_group = group
        self._codes_uva: HostUvaBuffer | SharedUvaBuffer | HostTableSlice | LocalSharedVmmBuffer | None = None
        self._scales_uva: HostUvaBuffer | SharedUvaBuffer | HostTableSlice | LocalSharedVmmScaleView | None = None
        # Tensors the online weight update installed; the layerwise replay hands the
        # same objects back, which identifies it for device-resident tables too.
        self._update_payloads: weakref.WeakValueDictionary[int, torch.Tensor] = weakref.WeakValueDictionary()
        # The upstream constructor queries CUDA properties; keep its parameter
        # contract with Ascend storage and device allocation.
        nn.Module.__init__(self)
        assert head_sizes and all(size > 0 for size in head_sizes)
        assert sum(head_sizes) <= num_embeddings
        self.num_embeddings = num_embeddings
        self.dim = dim
        self.block_size = block_size
        self.n_hash_cols = len(head_sizes)
        self.tp_size = get_tensor_model_parallel_world_size()
        self._edp_group = group
        # A large EP group can outnumber the hash heads.  In that topology
        # head sharding would leave ranks idle, so the full flattened table is
        # split by rows and DeepEP supplies remote rows at lookup time.
        self.edp_row_sharded = deep_ep_offload or (
            self.dp_size > 1
            and self._edp_group is not None
            and not cpu_offload
            and not dp_shared_memory
            and self.n_hash_cols % (self.tp_size * self.dp_size) != 0
        )
        if self.edp_row_sharded and self._edp_group.world_size != self.dp_size:
            raise ValueError("EDP row sharding requires the Engram DP group size to match its configured size")
        num_shards, head_rank = self._get_shard_info()
        if self.edp_row_sharded:
            alignment = math.lcm(256, self.dp_size)
            padded_rows = math.ceil(sum(head_sizes) / alignment) * alignment
            self.part_n_hash_cols = self.n_hash_cols
            self.head_start = 0
            self.vocab_start_idx = self._edp_group.rank_in_group * (padded_rows // self.dp_size)
            self.vocab_end_idx = self.vocab_start_idx + padded_rows // self.dp_size
            self.part_num_embeddings = padded_rows // self.dp_size
        elif self.n_hash_cols % num_shards:
            raise ValueError(
                f"Engram requires uniform head shards: {self.n_hash_cols} heads "
                f"cannot be divided over {num_shards} TP x EDP shards. "
                "Use a divisible topology or enable dp_shared_memory."
            )
        else:
            self.part_n_hash_cols = self.n_hash_cols // num_shards
            self.head_start = head_rank * self.part_n_hash_cols
            self.vocab_start_idx = sum(head_sizes[: self.head_start])
            self.vocab_end_idx = sum(head_sizes[: self.head_start + self.part_n_hash_cols])
            self.part_num_embeddings = self.vocab_end_idx - self.vocab_start_idx
        self.storage_start_idx, self.storage_end_idx = (
            offload_pool.owner_range(layer_hash_index)
            if offload_pool is not None
            else (self.vocab_start_idx, self.vocab_end_idx)
        )
        weight, scales = self._allocate_weights()
        try:
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.weight_scale_inv = nn.Parameter(scales, requires_grad=False) if scales is not None else None
            for param in (self.weight, self.weight_scale_inv):
                if param is None:
                    continue
                set_weight_attrs(
                    param, {"weight_loader": self._weight_loader, "engram_vocab_start": self.vocab_start_idx}
                )
            if remote_reader is None:
                scale_one = 127 if self.scale_dtype == torch.uint8 else 1.0
                is_shared_follower = self._shared_group is not None and self._shared_group.rank_in_group != 0
                skip_dummy_init = self._dummy or is_shared_follower
                for param, value in ((self.weight, 0), (self.weight_scale_inv, scale_one)):
                    if param is not None:
                        set_weight_attrs(param, {"dummy_weight_value": value, SKIP_DUMMY_INIT_ATTR: skip_dummy_init})
            if cpu_offload and remote_reader is None:
                logger.info(
                    "Engram table offloaded to %s host memory: %d rows x %d, %.2f GiB per rank",
                    "DeepEP staging" if deep_ep_offload else ("VMM-mapped" if self.local_vmm else "registered"),
                    self.part_num_embeddings,
                    self.dim,
                    (
                        weight.numel() * weight.element_size()
                        + (scales.numel() * scales.element_size() if scales is not None else 0)
                    )
                    / 1024**3,
                )

        except BaseException:
            if self._shared_pool_client is not None:
                if rollback_shared_engram(self._shared_pool_client.close):
                    self._shared_pool_client = None
            raise

        register_host_offload_storage(self)

    def process_weights_after_loading(self) -> None:
        """Ascend storage setup is complete at load time and has no GPU peer table to finalize."""

    def _release_edp_source_storage(self) -> None:
        """Drop the checkpoint staging tensor after DeepEP owns the data."""
        if not self.edp_row_sharded:
            raise RuntimeError("only row-sharded Engram tables can release source storage")
        close = getattr(self, "close_host_offload", None)
        if close is not None and (self._codes_uva is not None or self._scales_uva is not None):
            close()
            return
        self.weight = nn.Parameter(torch.empty(0, dtype=self.storage_dtype, device="meta"), requires_grad=False)
        if self.weight_scale_inv is not None:
            self.weight_scale_inv = nn.Parameter(
                torch.empty(0, dtype=self.scale_dtype, device="meta"), requires_grad=False
            )

    def _get_shard_info(self) -> tuple[int, int]:
        if self.dp_size == 1:
            return self.tp_size, get_tensor_model_parallel_rank()
        return self.tp_size * self.dp_size, engram_head_shard_rank()

    def _allocate_weights(self) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self._offload_pool is not None:
            return self._offload_pool.weights(self.layer_hash_index)
        codes_shape = (self.part_num_embeddings, self.dim)
        scales_shape = (self.part_num_embeddings, self.dim // self.block_size)
        device = torch.device("npu", torch.npu.current_device())
        quantized = self.storage_dtype != torch.bfloat16
        if getattr(self, "_remote_reader", None) is not None:
            return (
                torch.empty(codes_shape, dtype=self.storage_dtype, device="meta"),
                torch.empty(scales_shape, dtype=self.scale_dtype, device="meta"),
            )
        pool_endpoint, identity, key = self._shared_pool_spec
        if pool_endpoint:
            from .common import warmup_shared_engram_aicpu
            from .shared_pool import ShardedPoolClient, SharedPoolClient

            assert identity is not None and key is not None
            warmup_shared_engram_aicpu()
            client: SharedPoolClient | ShardedPoolClient
            if len(pool_endpoint) > 1:
                client = ShardedPoolClient(
                    pool_endpoint, identity, device=device, timeout_seconds=self._shared_pool_timeout
                )
            else:
                client = SharedPoolClient(
                    pool_endpoint[0], identity, device=device, timeout_seconds=self._shared_pool_timeout
                )
                if client.manifest.get("shard", {"index": 0, "count": 1}) != {"index": 0, "count": 1}:
                    client.close()
                    raise ValueError("single-owner Engram endpoint points to a sharded owner")
            self._shared_pool_client = client
            try:
                self._codes_uva = codes = client.view(
                    key + ".weight",
                    self.vocab_start_idx,
                    self.vocab_end_idx,
                    rows=self.num_embeddings,
                    width=self.dim,
                    dtype=torch.int8,
                )
                self._scales_uva = scales = client.view(
                    key + ".scale",
                    self.vocab_start_idx,
                    self.vocab_end_idx,
                    rows=self.num_embeddings,
                    width=self.dim // self.block_size,
                    dtype=torch.float32,
                )
                return codes.tensor, scales.tensor
            except BaseException:
                rollback_shared_engram(client.close)
                raise
        dummy = getattr(self, "_dummy", False)
        scale_one = 127 if self.scale_dtype == torch.uint8 else 1.0
        host_shard = self.cpu_offload and getattr(self, "edp_row_sharded", False)
        if host_shard:
            # Keep checkpoint shards pageable until EngramBuffer.write owns
            # their contents. Never materialize a full code shard on the NPU.
            device = torch.device("cpu")
        if not self.cpu_offload or host_shard:
            # Use a byte view because NPU zero_ does not support FP8.
            codes_dtype = torch.uint8 if self.storage_dtype == torch.float8_e4m3fn else self.storage_dtype
            codes = torch.zeros(codes_shape, dtype=codes_dtype, device=device).view(self.storage_dtype)
            scales = (
                torch.full(scales_shape, scale_one if dummy else 0, dtype=self.scale_dtype, device=device)
                if quantized
                else None
            )
            return codes, scales
        if self.local_vmm:
            assert self._shared_group is not None
            try:
                codes = LocalSharedVmmBuffer(
                    codes_shape,
                    self.storage_dtype,
                    device,
                    self._shared_group,
                    scales_shape=scales_shape,
                    scale_dtype=self.scale_dtype,
                    dummy=dummy,
                )
            except EngramSharedInitError as exc:
                logger.warning("Engram Host VMM allocation failed; using HostRegister: %s", exc)
                self.local_vmm = False
                self._shared_group._engram_local_vmm_available = False
            else:
                self._codes_uva = codes
                assert codes.scales is not None
                self._scales_uva = codes.scales
                return codes.tensor, codes.scales.tensor
        self._codes_uva = self._allocate_host_table(codes_shape, self.storage_dtype, device, "_codes_uva")
        if quantized:
            try:
                self._scales_uva = self._allocate_host_table(scales_shape, self.scale_dtype, device, "_scales_uva")
            except BaseException as initialization_error:
                try:
                    self._codes_uva.close()
                except Exception as cleanup_error:
                    # The scales error can itself carry a buffer that needs a cleanup retry.
                    raise HostUvaBufferCleanupError(
                        self._codes_uva, initialization_error, cleanup_error
                    ) from initialization_error
                self._codes_uva = None
                self._buffers.pop("_codes_uva_ptrs", None)
                raise
        if dummy and self._scales_uva is not None:
            if self._shared_group is None or self._shared_group.rank_in_group == 0:
                assert self._scales_uva.tensor is not None
                self._scales_uva.tensor.fill_(scale_one)
            if self._shared_group is not None:
                dist.barrier(group=self._shared_group.cpu_group)
        if self._shared_group is None:
            # aclrtMallocHost may return dirty pages that the profiling forward
            # reads before the checkpoint load fills them.
            if not dummy and self._scales_uva is not None:
                assert self._scales_uva.tensor is not None
                self._scales_uva.tensor.zero_()
            assert self._codes_uva.tensor is not None
            self._codes_uva.tensor.zero_()
        return self._codes_uva.tensor, self._scales_uva.tensor if self._scales_uva is not None else None

    def _allocate_host_table(
        self, shape: tuple[int, int], dtype: torch.dtype, device: torch.device, name: str
    ) -> HostUvaBuffer | SharedUvaBuffer:
        if self._shared_group is None:
            return HostUvaBuffer(shape, dtype, device, name, self)
        return SharedUvaBuffer(
            shape, dtype, device, self._shared_group, name, self, checkpoint_layer_id=self.checkpoint_layer_id
        )

    def close_host_offload(self) -> None:
        """Release the registered host ranges (shutdown / reload path).

        The parameters alias the host range, so a released buffer has to take
        its alias with it: otherwise a later reader follows a live tensor into
        unmapped memory.  Each buffer and its own alias are dropped together,
        and only after that buffer's close succeeded, so a failed unregister
        stays retryable and a half-finished release never leaves a live
        parameter pointing at memory the other buffer has already freed.
        """
        reader = getattr(self, "_remote_reader", None)
        if reader is not None:
            reader.close()
            return
        client = getattr(self, "_shared_pool_client", None)
        if client is not None:
            client.close()
            self._shared_pool_client = None
            self._codes_uva = self._scales_uva = None
            self.weight = nn.Parameter(torch.empty(0, dtype=self.storage_dtype, device="meta"), requires_grad=False)
            self.weight_scale_inv = nn.Parameter(
                torch.empty(0, dtype=self.scale_dtype, device="meta"), requires_grad=False
            )
            return
        if isinstance(self._codes_uva, LocalSharedVmmBuffer):
            self._codes_uva.close_collective()
            self._codes_uva = self._scales_uva = None
            self.weight = nn.Parameter(torch.empty(0, dtype=self.storage_dtype, device="meta"), requires_grad=False)
            self.weight_scale_inv = nn.Parameter(
                torch.empty(0, dtype=self.scale_dtype, device="meta"), requires_grad=False
            )
            return
        aliases = {
            "_codes_uva": "weight",
            "_scales_uva": "weight_scale_inv",
        }
        for name, alias in aliases.items():
            buffer = getattr(self, name)
            if buffer is None:
                continue
            buffer.close()
            setattr(self, name, None)
            param = getattr(self, alias)
            # The released range is gone; drop the host storage the alias was
            # rebuilt on so a later reload cannot materialize a parameter into
            # unmapped host memory.
            if isinstance(param, nn.Parameter):
                param.__dict__.pop(HOST_OFFLOAD_STORAGE_ATTR, None)
            setattr(
                self,
                alias,
                nn.Parameter(
                    torch.empty(0, dtype=param.dtype, device=param.device),
                    requires_grad=False,
                ),
            )

    def bind_checkpoint(self, model_path, key: str) -> None:
        """Use parameter callbacks while retaining the indexed shard reader.

        Codes and scales are read together from the selected index when the
        weight arrives. The scale callback is deliberately a no-op: iterator
        order and a separate unquantized index must not overwrite that pair.
        """
        self._checkpoint_path = model_path
        self._checkpoint_key = key

    def _validate_weight_update_storage(self) -> None:
        """Reject Engram storage backends a weight update cannot write into."""
        if getattr(self, "local_vmm", False):
            raise NotImplementedError("Engram weight updates are not supported with local VMM storage")
        if getattr(self, "edp_row_sharded", False):
            raise NotImplementedError("Engram weight updates are not supported with EDP row-sharded storage")
        if getattr(self, "_offload_pool", None) is not None:
            raise NotImplementedError("Engram weight updates are not supported with MemFabric offload-pool storage")
        if getattr(self, "_remote_reader", None) is not None or getattr(self, "_shared_pool_client", None) is not None:
            raise NotImplementedError(
                "Engram weight updates are not supported with remote or shared-pool storage; "
                "the update would leave the model with dense weights from the trainer and Engram "
                "rows from the external store"
            )

    def _weight_loader(self, param, loaded_weight) -> None:
        """Install the tensor a load hands us, or stream the bound shard.

        A weight update (``start_weight_update`` .. ``finish_weight_update``) owns
        the model: the payload is in ``loaded_weight`` and the checkpoint on disk
        is stale, so the rows have to be installed from it. Startup keeps
        streaming from the bound shard, because the loader there either receives a
        profiling dummy or would have to materialize a multi-GiB table first.

        The reload that finishes the update replays the buffered loads *after*
        ``finish_reload`` has already cleared the lifecycle flag, and the replay
        hands back the same tensor object. Remembering the payloads the update
        installed identifies that replay for every storage type, including a
        device-resident table and a parameter the reload rebuilt.
        """
        update_payload = weight_update_active() or self._is_update_payload(loaded_weight)
        if update_payload:
            self._validate_weight_update_storage()
            if self._shared_group is None:
                self._copy_loaded_rows(param, loaded_weight)
            else:
                # Shared host tables skip layerwise replay. Only the owner writes
                # the mapped TP shard, and peers wait for the copy result.
                self._load_shared(lambda: self._copy_loaded_rows(param, loaded_weight))
            self._remember_update_payload(loaded_weight)
            return
        if getattr(self, "_remote_reader", None) is not None:
            return
        if param is self.weight:
            # The shared pool goes through load_checkpoint, which validates the key and
            # leaves the rows to the external owner.
            self.load_checkpoint(self._checkpoint_path, self._checkpoint_key)

    def _remember_update_payload(self, loaded_weight) -> None:
        """Remember a tensor an update installed; the replay hands the same object back.

        Keyed by ``id`` because a tensor's ``__eq__`` is elementwise, and held as a
        weak value so the entry dies with the payload and its ``id`` can be reused.
        """
        self._update_payloads[id(loaded_weight)] = loaded_weight

    def _is_update_payload(self, loaded_weight) -> bool:
        payload = self._update_payloads.get(id(loaded_weight))
        return payload is not None and payload is loaded_weight

    def _copy_loaded_rows(self, param, loaded_weight) -> None:
        """Install this rank's head bucket from a weight update's tensor."""
        # A torch build without the ue8m0 dtype (or a payload that never uses it)
        # must not turn this into an AttributeError.
        e8m0 = getattr(torch, "float8_e8m0fnu", None)
        if e8m0 is not None and loaded_weight.dtype == e8m0:
            # ue8m0 scales arrive in that dtype while the parameter stores bytes.
            loaded_weight = loaded_weight.view(torch.uint8)
        if loaded_weight.dtype != param.dtype:
            raise ValueError(
                f"Engram update payload is {loaded_weight.dtype} but the table stores {param.dtype}; "
                "a checkpoint whose Engram rows are FP8/E8M0 needs the payload quantized to the "
                "table's INT8/FP32 storage first (the startup path decodes and requantizes it), "
                "or native MXFP8 storage so the bits can be copied."
            )
        part_rows = param.shape[0]
        # The loader is bound with the attribute, but a parameter rebuilt outside
        # `_bind_parameters` (a reload in a future engine) may not carry it.
        vocab_start = getattr(param, "engram_vocab_start", None)
        if vocab_start is None:
            vocab_start = self.vocab_start_idx
        if vocab_start + part_rows > loaded_weight.shape[0]:
            raise ValueError(
                f"Engram update payload has {loaded_weight.shape[0]} rows, but this rank loads rows "
                f"[{vocab_start}, {vocab_start + part_rows}); the payload must be the full table, "
                "not a per-rank shard"
            )
        shard = loaded_weight.narrow(0, vocab_start, part_rows)
        assert shard.shape == param.shape, f"engram shard {tuple(shard.shape)} does not fit param {tuple(param.shape)}"
        if param.dtype == torch.float8_e4m3fn:
            # Match checkpoint loading and preserve native MXFP8 code bits.
            param.data.view(torch.uint8).copy_(shard.view(torch.uint8))
            return
        default_weight_loader(param, shard)

    def load_checkpoint(self, model_path, key, chunk_rows=65536):
        """Stream assigned rows, preserving BF16 in non-quantized models.

        Shared head slices have one writer per DP x PCP group. The final CPU
        collective synchronizes writes and propagates loading failures.
        """
        if getattr(self, "_remote_reader", None) is not None:
            return
        if getattr(self, "_shared_pool_client", None) is not None:
            pool_key = self._shared_pool_spec[2]
            assert pool_key is not None
            expected = pool_key + ".weight"
            if key != expected:
                raise ValueError("Shared Engram checkpoint key mismatch")
            return  # The external owner has already loaded and published these rows.
        if self._offload_pool is not None:
            error = None
            try:
                self._load_into_storage(model_path, key, chunk_rows)
            except Exception as exc:  # noqa: BLE001 - report owner load failures to P and D readers
                error = f"{type(exc).__name__}: {exc}"
            self._offload_pool.finish_load(self.layer_hash_index, error)
            return
        if self._shared_group is None:
            self._load_into_storage(model_path, key, chunk_rows)
            return
        self._load_shared(lambda: self._load_into_storage(model_path, key, chunk_rows))

    def _load_shared(self, write: Callable[[], None]) -> None:
        """Publish an owner write or its failure to all DP x PCP peers."""
        assert self._shared_group is not None
        error = None
        if self._shared_group.rank_in_group == 0:
            try:
                write()
            except Exception as exc:  # noqa: BLE001 - propagated to every rank
                error = f"{type(exc).__name__}: {exc}"
        errors: list[str | None] = [None] * self._shared_group.world_size
        dist.all_gather_object(errors, error, group=self._shared_group.cpu_group)
        failures = "; ".join(f"rank {rank}: {failure}" for rank, failure in enumerate(errors) if failure is not None)
        if failures:
            if getattr(self, "local_vmm", False):
                raise EngramSharedLoadError(f"Engram shared load failed: {failures}")
            raise RuntimeError(f"Engram shared load failed: {failures}")

    # The Ascend table is streamed out of these indexed safetensors shards.
    _INDEX_FILES = (
        "quant_model_weights.safetensors.index.json",
        "model.safetensors.index.json",
    )

    @classmethod
    def _checkpoint_index(cls, root: Path, key: str) -> dict[str, str]:
        """Weight map of the shard that holds ``key``.

        A checkpoint without an index, or a single-file/``pt`` one, cannot be
        served by this loader.  Inside the loader this is the last line of
        defence, after the tables are already allocated; the construction path
        runs `preflight_engram_checkpoint()` first so an unreadable checkpoint
        fails before any backing exists.
        """
        named = []
        for name in cls._INDEX_FILES:
            candidate = root / name
            if not candidate.is_file():
                continue
            named.append(name)
            weight_map = json.loads(candidate.read_text())["weight_map"]
            if key in weight_map:
                return weight_map
        raise ValueError(
            f"Engram table {key!r} is not in an indexed safetensors checkpoint "
            f"under {root} (found: {', '.join(named) or 'no index'})."
        )

    def _store_rows(self, parameter, buffer, offset, source):
        if isinstance(buffer, (LocalSharedVmmBuffer, LocalSharedVmmScaleView)):
            buffer.publish(offset, source.to(dtype=parameter.dtype))
        else:
            parameter.data[offset : offset + len(source)].copy_(source)

    def _load_mxfp8_parallel_pread(
        self,
        root: Path,
        index: dict[str, str],
        key: str,
        scale_key: str,
        start: int,
        end: int,
    ) -> bool:
        """Load contiguous host-resident MXFP8 codes and E8M0 scales via parallel ``libc.pread``.

        Returns ``True`` when the range was loaded directly into host memory, or
        ``False`` to fall back to the ``safe_open`` chunked copy path.
        """
        scales = self.weight_scale_inv
        if (
            self.weight.dtype != torch.float8_e4m3fn
            or not self.weight.is_cpu
            or not self.weight.is_contiguous()
            or self.weight.ndim != 2
            or scales is None
            or scales.dtype != torch.uint8
            or not scales.is_cpu
            or not scales.is_contiguous()
            or scales.ndim != 2
            or key not in index
            or scale_key not in index
        ):
            return False
        libc = _libc_pread()
        if libc is None:
            return False

        w_path = root / index[key]
        s_path = root / index[scale_key]
        same_shard = w_path == s_path
        try:
            w_fd = os.open(os.fspath(w_path), os.O_RDONLY)
        except OSError:
            return False
        s_fd = w_fd
        did_pread = False
        fadvise_dontneed = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
        try:
            if not same_shard:
                try:
                    s_fd = os.open(os.fspath(s_path), os.O_RDONLY)
                except OSError:
                    return False

            w_stat = os.fstat(w_fd)
            s_stat = w_stat if s_fd == w_fd else os.fstat(s_fd)
            if not (stat.S_ISREG(w_stat.st_mode) and stat.S_ISREG(s_stat.st_mode)):
                return False

            w_parsed = _parse_safetensors_header(w_fd, w_stat.st_size)
            if w_parsed is None:
                return False
            w_data_start, w_header = w_parsed
            if s_fd == w_fd:
                s_data_start, s_header = w_data_start, w_header
            else:
                s_parsed = _parse_safetensors_header(s_fd, s_stat.st_size)
                if s_parsed is None:
                    return False
                s_data_start, s_header = s_parsed

            w_meta = _validated_tensor_meta(w_header, key, _MXFP8_SOURCE_DTYPES, w_stat.st_size, w_data_start)
            s_meta = _validated_tensor_meta(s_header, scale_key, _MXFP8_SCALE_DTYPES, s_stat.st_size, s_data_start)
            if w_meta is None or s_meta is None:
                return False

            w_shape, w_off0, w_off1 = w_meta
            s_shape, s_off0, s_off1 = s_meta
            if w_shape[0] != s_shape[0] or w_shape[1] != self.weight.shape[1] or s_shape[1] != scales.shape[1]:
                return False

            w_row_bytes = w_shape[1] * self.weight.element_size()
            s_row_bytes = s_shape[1] * scales.element_size()
            if w_off1 - w_off0 != w_shape[0] * w_row_bytes or s_off1 - s_off0 != s_shape[0] * s_row_bytes:
                return False

            source_start = max(start, 0)
            source_end = min(end, w_shape[0])
            if source_end <= source_start:
                logger.info("Engram rows [%d, %d) loaded from %s", start, end, index[key])
                return True

            live_rows = source_end - source_start
            dst_row_offset = source_start - start
            if dst_row_offset + live_rows > self.weight.shape[0] or dst_row_offset + live_rows > scales.shape[0]:
                return False

            w_bytes = live_rows * w_row_bytes
            s_bytes = live_rows * s_row_bytes
            w_file_off = w_data_start + w_off0 + source_start * w_row_bytes
            s_file_off = s_data_start + s_off0 + source_start * s_row_bytes
            if w_file_off + w_bytes > w_data_start + w_off1 or s_file_off + s_bytes > s_data_start + s_off1:
                return False

            w_dst_ptr = self.weight.data_ptr() + dst_row_offset * w_row_bytes
            s_dst_ptr = scales.data_ptr() + dst_row_offset * s_row_bytes
            threads = min(_PREAD_MAX_WORKERS, max(1, os.cpu_count() or 8))
            started = perf_counter()
            try:
                did_pread = True
                _pread_parallel(
                    libc,
                    w_fd,
                    w_dst_ptr,
                    w_bytes,
                    w_file_off,
                    max_workers=threads,
                    fadvise_dontneed=fadvise_dontneed,
                )
                _pread_parallel(
                    libc,
                    s_fd,
                    s_dst_ptr,
                    s_bytes,
                    s_file_off,
                    max_workers=min(threads, 16),
                    fadvise_dontneed=fadvise_dontneed,
                )
            except (OSError, EOFError) as exc:
                logger.warning("Engram parallel pread failed for %s (%s); falling back to safe_open", index[key], exc)
                return False

            elapsed = perf_counter() - started
            total_gib = (w_bytes + s_bytes) / (1 << 30)
            logger.info(
                "Engram rows [%d, %d) loaded via parallel pread from %s (%.2f GiB in %.2fs, %.2f GiB/s, threads=%d)",
                start,
                end,
                index[key],
                total_gib,
                elapsed,
                total_gib / max(elapsed, 1e-6),
                threads,
            )
            return True
        finally:
            if did_pread and fadvise_dontneed:
                for fd in {w_fd, s_fd}:
                    with contextlib.suppress(OSError):
                        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            if s_fd != w_fd:
                os.close(s_fd)
            os.close(w_fd)

    def _load_into_storage(self, model_path, key, chunk_rows) -> None:
        start, end = self.storage_start_idx, self.storage_end_idx
        if start == end:
            return
        root = Path(model_path)
        scale_key = key.removesuffix(".weight") + ".scale"
        index = self._checkpoint_index(root, key)
        if (
            self.weight.dtype == torch.float8_e4m3fn
            and self.weight.is_cpu
            and self.weight_scale_inv is not None
            and self.weight_scale_inv.is_cpu
            and self._load_mxfp8_parallel_pread(root, index, key, scale_key, start, end)
        ):
            return
        with torch.device("cpu"), safe_open(root / index[key], framework="pt", device="cpu") as file:
            tensor = file.get_slice(key)
            source_start = max(start, 0)
            source_end = min(end, tensor.get_shape()[0])
            source_dtype = tensor.get_dtype()
            if self.weight.dtype == torch.bfloat16:
                if tensor.get_dtype() != "BF16":
                    raise ValueError(f"{key}: expected BF16 source for BF16 storage")
                for chunk_start in range(source_start, source_end, chunk_rows):
                    stop = min(chunk_start + chunk_rows, source_end)
                    offset = chunk_start - start
                    self.weight.data[offset : offset + stop - chunk_start].copy_(tensor[chunk_start:stop])
            elif self.weight.dtype == torch.float8_e4m3fn:
                if source_dtype not in ("F8_E4M3", "F8_E4M3FN"):
                    raise ValueError(f"{key}: expected MXFP8 source for MXFP8 storage")
                with safe_open(root / index[scale_key], framework="pt", device="cpu") as sf:
                    scale = sf.get_slice(scale_key)
                    if scale.get_dtype() != "F8_E8M0":
                        raise ValueError(f"{scale_key}: MXFP8 requires E8M0 scales")
                    for chunk_start in range(source_start, source_end, chunk_rows):
                        stop = min(chunk_start + chunk_rows, source_end)
                        offset = chunk_start - start
                        target_end = offset + stop - chunk_start
                        # Preserve the checkpoint bits; uint8 scales hold the
                        # E8M0 exponent, not a numerically cast integer value.
                        self.weight.data[offset:target_end].view(torch.uint8).copy_(
                            tensor[chunk_start:stop].view(torch.uint8)
                        )
                        self.weight_scale_inv.data[offset:target_end].copy_(scale[chunk_start:stop].view(torch.uint8))
            elif source_dtype in ("I8", "INT8"):
                with safe_open(root / index[scale_key], framework="pt", device="cpu") as sf:
                    scale = sf.get_slice(scale_key)
                    for chunk_start in range(source_start, source_end, chunk_rows):
                        stop = min(chunk_start + chunk_rows, source_end)
                        offset = chunk_start - start
                        self._store_rows(
                            self.weight, getattr(self, "_codes_uva", None), offset, tensor[chunk_start:stop]
                        )
                        self._store_rows(
                            self.weight_scale_inv, getattr(self, "_scales_uva", None), offset, scale[chunk_start:stop]
                        )
            elif source_dtype in ("F8_E4M3", "F8_E4M3FN"):
                # Older devices use INT8/FP32 storage. Decode the checkpoint's
                # E8M0 group-32 scales before requantizing; A5 takes the native
                # bit-preserving load path above.
                with safe_open(root / index[scale_key], framework="pt", device="cpu") as sf:
                    scale = sf.get_slice(scale_key)
                    for chunk_start in range(source_start, source_end, chunk_rows):
                        stop = min(chunk_start + chunk_rows, source_end)
                        offset = chunk_start - start
                        values = tensor[chunk_start:stop].float()
                        group_scales = scale[chunk_start:stop].float()
                        values = (values.unflatten(-1, (-1, self.block_size)) * group_scales.unsqueeze(-1)).flatten(-2)
                        codes, scales = quantize_engram_rows(values)
                        self._store_rows(self.weight, getattr(self, "_codes_uva", None), offset, codes)
                        self._store_rows(self.weight_scale_inv, getattr(self, "_scales_uva", None), offset, scales)
            else:
                for chunk_start in range(source_start, source_end, chunk_rows):
                    stop = min(chunk_start + chunk_rows, source_end)
                    offset = chunk_start - start
                    codes, scales = quantize_engram_rows(tensor[chunk_start:stop].to(torch.float32))
                    self._store_rows(self.weight, getattr(self, "_codes_uva", None), offset, codes)
                    self._store_rows(self.weight_scale_inv, getattr(self, "_scales_uva", None), offset, scales)
        logger.info("Engram rows [%d, %d) loaded from %s", start, end, index[key])

    def embed_gathered(
        self, gathered: torch.Tensor, num_tokens: int, *, cpu_ids=None, local_values=None
    ) -> torch.Tensor:
        """Embed ids already gathered across the EDP group.

        ``gathered`` is ``[slot * EDP, n_hash_cols]`` rank-major; each replica
        keeps its own ``num_tokens`` window. Returns ``[num_tokens, n_hash_cols,
        dim]`` bf16 with the heads back in checkpoint order.
        """
        # The kernel supports the per-layer slice without a contiguous copy.
        if local_values is not None:
            out = local_values
        else:
            out = torch.empty(
                (gathered.shape[0], self.part_n_hash_cols, self.dim),
                dtype=torch.bfloat16,
                device=gathered.device,
            )
            if cpu_ids is None:
                self.lookup(gathered, out)
            else:
                self.lookup(gathered, out, cpu_ids=cpu_ids)
        if self.dp_size > 1:
            out = exchange_engram_rows(out, num_tokens)
        else:
            out = out[:num_tokens]
        if self.tp_size > 1:
            out = tensor_model_parallel_all_gather(out, dim=1)
        return out[:, : self.n_hash_cols]

    @staticmethod
    @eager_break_during_capture
    def wait_lookup(done: torch.npu.Event, external: bool = False) -> None:
        """Make the current stream wait for an asynchronous table lookup."""
        stream = torch.npu.current_stream()
        if external:
            done.wait(stream)
            done.reset(stream)
        else:
            stream.wait_event(done)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """indices: [num_tokens, n_hash_cols] -> [num_tokens, n_hash_cols, dim].

        The shared mode has to be passed through: the replicas of one TP slot
        map the same table, so a gathered batch would make each of them embed
        EDP0's ids instead of its own window.
        """
        num_tokens = indices.shape[0]
        gathered = gather_engram_hashes(
            indices, dp_shared_memory=self._shared_group is not None or self._offload_pool is not None
        )
        return self.embed_gathered(gathered, num_tokens)

    def lookup(self, indices: torch.Tensor, out: torch.Tensor, background: bool = False, *, cpu_ids=None) -> None:
        """Look up this shard's heads into ``[tokens, padded_heads, dim]`` bf16.

        All local head columns are written, including zeroes for invalid IDs.
        """
        tokens = indices.shape[0]
        if tokens == 0 or self.part_n_hash_cols == 0:
            return
        if self._offload_pool is not None:
            self._offload_pool.lookup(
                self.layer_hash_index,
                indices,
                out,
                self.head_start,
                self.part_n_hash_cols,
                self.vocab_start_idx,
                self.vocab_end_idx,
            )
            return
        reader = getattr(self, "_remote_reader", None)
        if reader is not None:
            reader.lookup(self, indices, out, cpu_ids=cpu_ids)
            return
        launch = dict(
            head_start=self.head_start,
            local_heads=self.part_n_hash_cols,
            pad_heads=self.part_n_hash_cols,
            vocab_start=self.vocab_start_idx,
            vocab_end=self.vocab_end_idx,
            output=out.view(-1, self.dim),
        )
        if self._codes_uva is not None:
            codes_uva = cast(HostUvaBuffer, self._codes_uva)
            scales_uva = cast(HostUvaBuffer, self._scales_uva) if self._scales_uva is not None else None
            gather_dequantize_host_uva(codes_uva, scales_uva, indices, **launch)
        elif self.weight.device.type != "cpu":
            gather_dequantize_engram_int8(self.weight, self.weight_scale_inv, indices, self.dim, **launch)
        else:
            _torch_lookup(self, indices, out)


def _torch_lookup(embed: AscendParallelEngramEmbedding, indices, out) -> None:
    """CPU reference used by tests and bring-up without a device table."""
    heads = embed.part_n_hash_cols
    columns = indices[:, embed.head_start : embed.head_start + heads].long()
    owned = (columns >= embed.vocab_start_idx) & (columns < embed.vocab_end_idx)
    local = torch.where(owned, columns - embed.vocab_start_idx, 0).reshape(-1)
    # CPU index_select does not implement all float8 dtypes.
    if embed.weight.dtype == torch.float8_e4m3fn:
        codes = torch.index_select(embed.weight.data.view(torch.uint8), 0, local).view(embed.weight.dtype)
    else:
        codes = torch.index_select(embed.weight.data, 0, local)
    if embed.weight_scale_inv is None:
        decoded = codes
    else:
        scales = torch.index_select(embed.weight_scale_inv.data, 0, local)
        if scales.dtype == torch.uint8:
            scales = torch.where(
                scales == 255,
                float("nan"),
                torch.ldexp(torch.ones_like(scales, dtype=torch.float32), scales.int() - 127),
            )
        decoded = (codes.float().unflatten(-1, (-1, embed.block_size)) * scales.unsqueeze(-1)).flatten(-2).bfloat16()
    decoded = decoded.view(indices.shape[0], heads, embed.dim)
    out[:, :heads].copy_(torch.where(owned.unsqueeze(-1), decoded, 0.0))


def engram_storage_dtype(root, layer_id: int) -> torch.dtype:
    """Choose storage from the table header, independently of dense-layer quantization."""
    root = Path(root)
    key = f"layers.{layer_id}.engram.embed.weight"
    index = AscendParallelEngramEmbedding._checkpoint_index(root, key)
    with safe_open(root / index[key], framework="pt", device="cpu") as file:
        dtype = file.get_slice(key).get_dtype()
    if dtype == "BF16":
        return torch.bfloat16
    if dtype in ("I8", "INT8"):
        return torch.int8
    if dtype in ("F8_E4M3", "F8_E4M3FN"):
        return torch.float8_e4m3fn
    raise ValueError(f"{key}: unsupported Engram checkpoint dtype {dtype}")


def preflight_engram_checkpoint(root, layer_ids, embed_cls=AscendParallelEngramEmbedding) -> None:
    """Check that this checkpoint can be served *before* any table is allocated.

    The shard loader streams indexed safetensors, so a checkpoint without an
    index (or with a missing Engram key, or an INT8 weight without its scale)
    cannot be loaded here.  Finding that out during weight iteration would be
    after every rank has already allocated and registered its table,
    potentially the complete node table in row shared mode. Resolve the index
    entries and read the safetensors headers first.  The loader
    keeps its own check as the last line of defence.
    """
    root = Path(root)
    for layer_id in layer_ids:
        key = f"layers.{layer_id}.engram.embed.weight"
        index = embed_cls._checkpoint_index(root, key)
        shard = root / index[key]
        if not shard.is_file():
            raise ValueError(f"Engram layer {layer_id}: the checkpoint index points at {shard}, which does not exist.")
        with safe_open(shard, framework="pt", device="cpu") as file:
            source_dtype = file.get_slice(key).get_dtype()
        if source_dtype not in ("I8", "INT8", "F8_E4M3", "F8_E4M3FN"):
            continue
        scale_key = key.removesuffix(".weight") + ".scale"
        # The loader resolves scales from the weight's selected index too.
        if scale_key not in index:
            raise ValueError(
                f"Engram layer {layer_id}: {scale_key!r} is missing from the checkpoint index selected for {key!r}."
            )
        scale_shard = root / index[scale_key]
        if not scale_shard.is_file():
            raise ValueError(
                f"Engram layer {layer_id}: the checkpoint index points at "
                f"{scale_shard} for {scale_key!r}, which does not exist."
            )
        with safe_open(scale_shard, framework="pt", device="cpu") as file:
            if scale_key not in file.keys():  # noqa: SIM118 - safe_open is not a mapping
                raise ValueError(
                    f"Engram layer {layer_id}: {scale_shard} does not contain the scale tensor {scale_key!r}."
                )
            scale_dtype = file.get_slice(scale_key).get_dtype()
            if source_dtype in ("F8_E4M3", "F8_E4M3FN") and scale_dtype != "F8_E8M0":
                raise ValueError(f"Engram layer {layer_id}: MXFP8 table requires E8M0 scales, got {scale_dtype}.")
