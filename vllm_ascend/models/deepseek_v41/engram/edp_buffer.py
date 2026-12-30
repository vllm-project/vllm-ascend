# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EDP-row-sharded Engram storage and lookup."""

import ctypes
import inspect
import json
from collections.abc import Sequence

import torch
import torch.distributed as dist
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.distributed.parallel_state import get_engram_dp_group, in_the_same_node_as
from vllm.logger import logger

from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile


def _read_engram_topology() -> tuple[int, dict]:
    """Read the same physical device and topology JSON as DeepEP, before entering its native probe."""
    from vllm_ascend.platform import NPUPlatform

    physical = NPUPlatform.visible_device_id_to_physical_device_id(torch.npu.current_device())
    topo = ctypes.CDLL("libtopoaddrinfo.so")
    size = ctypes.c_size_t()
    topo.TopoAddrInfoGetSize.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_size_t)]
    topo.TopoAddrInfoGet.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char), ctypes.POINTER(ctypes.c_size_t)]
    rc = topo.TopoAddrInfoGetSize(physical, ctypes.byref(size))
    if rc != 0 or not size.value:
        raise RuntimeError(f"TopoAddrInfoGetSize failed for device {physical} (rc={rc}, size={size.value})")
    data = ctypes.create_string_buffer(size.value)
    rc = topo.TopoAddrInfoGet(physical, data, ctypes.byref(size))
    if rc != 0:
        raise RuntimeError(f"TopoAddrInfoGet failed for device {physical} (rc={rc})")
    return physical, json.loads(data.value)


def _local_engram_has_clos() -> bool:
    physical, topology = _read_engram_topology()
    ranks = topology["rank_list"]
    if len(ranks) == 1:
        local = ranks[0]
    else:
        local = next((rank for rank in ranks if int(rank["device_id"]) == physical), None)
        if local is None:
            raise RuntimeError(f"Cannot identify physical device {physical}")
    for level in local["level_list"]:
        if int(level["net_layer"]) == 1:
            return level["net_type"] == "CLOS"
    return False


def _engram_group_has_clos(group) -> bool:
    # Some wheels abort inside get_physical_domain_size when layer 1 is absent.
    # Agree on the CPU group first so no rank enters a native collective alone.
    # TODO: Remove this pre-check once all supported DeepEP wheels expose
    # EngramBuffer.SUPPORTS_L0_MESH and can probe mesh safely without aborting.
    try:
        status = "clos" if _local_engram_has_clos() else "missing"
    except (OSError, ImportError, AttributeError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        status = f"probe failed: {exc}"
    reports = [""] * group.world_size
    dist.all_gather_object(reports, status, group=group.cpu_group)
    for rank, report in enumerate(reports):
        if report not in ("clos", "missing"):
            raise RuntimeError(f"Engram topology on rank {rank} {report}")
    if len(set(reports)) != 1:
        raise RuntimeError("Engram ranks disagree on layer 1 CLOS availability")
    return reports[0] == "clos"


def deep_ep_l0_mesh_supported() -> bool:
    """Return whether the installed deep_ep wheel supports L0 full-mesh Engram UBMEM."""
    try:
        from deep_ep import EngramBuffer  # type: ignore[import-not-found]
    except ImportError:
        return False
    return bool(getattr(EngramBuffer, "SUPPORTS_L0_MESH", False))


def deep_ep_host_storage_supported() -> bool:
    """Return whether the installed deep_ep wheel supports host Engram storage."""
    try:
        from deep_ep import EngramBuffer, get_physical_domain_size  # type: ignore[import-not-found]
    except ImportError:
        return False
    if get_physical_domain_size is None:
        return False
    explicit = getattr(EngramBuffer, "SUPPORTS_CPU_RDMA_STORAGE", None)
    if isinstance(explicit, bool):
        return explicit
    try:
        sig = inspect.signature(EngramBuffer.__init__)
    except (TypeError, ValueError):
        return False
    if "use_cpu_rdma_storage" not in sig.parameters:
        return False
    # Upstream DeepEP-Ascend v1.1 accepts use_cpu_rdma_storage but rejects True
    # at the top of __init__. Probe with zero sizes so a compatible build fails
    # argument validation without touching NPU or distributed state.
    try:
        EngramBuffer(
            group=None,
            num_gpu_bytes=0,
            num_rdma_storage_bytes=0,
            use_cpu_rdma_storage=True,
            num_allocated_qps=0,
            qp_depth=0,
        )
    except (NotImplementedError, TypeError):
        return False
    except Exception:
        return True
    return False


def should_use_deep_ep_host_offload(
    vllm_config,
    *,
    cpu_offload: bool,
    dp_shared_memory: bool,
    storage_dtypes: Sequence[torch.dtype],
    has_shared_pool: bool,
) -> bool:
    """Select DeepEP shared host storage by default on eligible A5 MXFP8 setups."""
    if not (cpu_offload and dp_shared_memory) or has_shared_pool or not storage_dtypes:
        return False
    if not all(dtype == torch.float8_e4m3fn for dtype in storage_dtypes):
        return False
    profile = get_current_hardware_profile()
    if not (
        profile.supports(HardwareCapability.ENGRAM_MXFP8) and profile.supports(HardwareCapability.CROSS_DP_HBM_ENGRAM)
    ):
        return False
    if getattr(vllm_config.model_config, "enable_sleep_mode", False):
        return False
    pc = vllm_config.parallel_config
    if pc.tensor_parallel_size != 1 or pc.prefill_context_parallel_size != 1 or pc.data_parallel_size <= 1:
        return False
    group = get_engram_dp_group()
    if (
        group is None
        or group.world_size <= 1
        or getattr(group, "device_group", None) is None
        or getattr(group, "cpu_group", None) is None
        or not all(in_the_same_node_as(group.cpu_group))
    ):
        return False
    if not deep_ep_host_storage_supported():
        logger.info(
            "DeepEP Engram host storage is unavailable in the installed deep_ep wheel; "
            "using native HostRegister UVA offload."
        )
        return False
    if not deep_ep_l0_mesh_supported() and not _engram_group_has_clos(group):
        logger.warning_once("No layer 1 CLOS on the Engram group. Using native HostRegister UVA offload.")
        return False
    from deep_ep import get_physical_domain_size

    scaleout, scaleup = get_physical_domain_size(group.device_group)
    if scaleout != 1 or scaleup != group.world_size:
        logger.warning_once(
            "DeepEP host storage needs a single Engram scale-up domain. Using HostRegister UVA offload."
        )
        return False
    return True


def allocate_mxfp8_lookup(tokens, heads, width, device):
    k = heads * width
    return (
        torch.zeros((tokens, k), dtype=torch.float8_e4m3fn, device=device),
        torch.full((tokens, k // 64, 2), 127, dtype=torch.uint8, device=device),
    )


def stage_mxfp8_lookup(values, scales, hashes, out, output_tokens):
    """Publish both fetch outputs to graph-stable WKV inputs, zeroing invalid heads and padded tokens."""
    from vllm.triton_utils import triton

    from vllm_ascend.ops.triton.engram_lookup import _stage_engram_mxfp8_kernel
    from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton

    if output_tokens:
        init_device_properties_triton()
        heads = hashes.shape[1]
        width = values.shape[1] // heads
        _stage_engram_mxfp8_kernel[(output_tokens, triton.cdiv(heads * width, 1024))](
            values.view(torch.uint8),
            scales,
            hashes,
            out[0].view(torch.uint8),
            out[1].view(torch.int16),
            hashes.shape[0],
            HEADS=heads,
            WIDTH=width,
            BLOCK=1024,
        )


class EngramEpdBuffer:
    """Fetch local token rows from DeepEP-managed HBM or shared host storage."""

    def __init__(self, tables: Sequence, max_tokens: int) -> None:
        if not tables or max_tokens <= 0:
            raise ValueError("EDP Engram storage needs tables and a positive token capacity")
        self.tables = tuple(tables)
        self.group = tables[0]._engram_dp_group
        if self.group is None or self.group.world_size <= 1:
            raise ValueError("EDP-row-sharded Engram requires a multi-rank Engram DP group")
        if any(table._engram_dp_group is not self.group for table in tables):
            raise ValueError("all EDP-sharded Engram tables must use the same EDP group")
        host_storage = getattr(tables[0], "cpu_offload", False)
        if any(getattr(table, "cpu_offload", False) != host_storage for table in tables):
            raise ValueError("EDP Engram tables must use the same storage backend")
        self.max_tokens = max_tokens
        self.num_heads = tables[0].n_hash_cols
        self.hidden = tables[0].dim
        self.dtype = tables[0].storage_dtype
        if self.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError("EDP Engram fetch supports BF16 or native MXFP8 tables")
        if any(
            table.n_hash_cols != self.num_heads or table.dim != self.hidden or table.storage_dtype != self.dtype
            for table in tables
        ):
            raise ValueError("EDP Engram tables must have a uniform head and row layout")

        try:
            from deep_ep import EngramBuffer, get_physical_domain_size  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Cross-DP Engram requires an external DeepEP-Ascend wheel "
                "with EngramBuffer support for this image's Torch and CANN."
            ) from exc

        # All group ranks participate in DeepEP's first topology discovery.
        scaleout, scaleup = get_physical_domain_size(self.group.device_group)
        if scaleout != 1 or scaleup != self.group.world_size:
            raise ValueError(
                "Cross-DP Engram requires one DeepEP scale-up domain "
                f"for the whole group ({self.group.world_size} ranks, {scaleout} x {scaleup} topology)"
            )

        self.runtime = None
        self._closed = False
        device = torch.device("npu", torch.npu.current_device())
        entries_per_layer = [table.part_num_embeddings for table in tables]
        num_sf_packs = self._num_sf_packs()
        num_gpu_bytes, num_storage_bytes = EngramBuffer.get_storage_size_hint(
            self.group.device_group,
            entries_per_layer,
            self.hidden,
            max_tokens,
            self.num_heads,
            self.dtype,
            num_sf_packs,
        )
        num_qps, qp_depth, restrict_rd_atomic = EngramBuffer.get_theoretical_config(
            self.group.device_group,
            len(tables),
            max_tokens,
            self.num_heads,
        )
        try:
            runtime = EngramBuffer(
                group=self.group.device_group,
                num_gpu_bytes=num_gpu_bytes,
                num_rdma_storage_bytes=num_storage_bytes,
                use_cpu_rdma_storage=host_storage,
                num_allocated_qps=num_qps,
                qp_depth=qp_depth,
                restrict_rd_atomic=restrict_rd_atomic,
                explicitly_destroy=True,
            )
        except TypeError as exc:
            if "use_cpu_rdma_storage" not in str(exc):
                raise
            if host_storage:
                raise RuntimeError(
                    "DeepEP Engram host storage requires an Ascend EngramBuffer with use_cpu_rdma_storage=True."
                ) from exc
            runtime = EngramBuffer(
                group=self.group.device_group,
                num_gpu_bytes=num_gpu_bytes,
                num_rdma_storage_bytes=num_storage_bytes,
                num_allocated_qps=num_qps,
                qp_depth=qp_depth,
                restrict_rd_atomic=restrict_rd_atomic,
                explicitly_destroy=True,
            )
        except NotImplementedError as exc:
            if not host_storage:
                raise
            raise RuntimeError(
                "DeepEP Engram host storage requires an Ascend EngramBuffer with use_cpu_rdma_storage=True."
            ) from exc
        self.runtime = runtime
        try:
            runtime.set_config(entries_per_layer, self.hidden, max_tokens, self.num_heads, self.dtype, num_sf_packs)
            storage_device = torch.device("cpu") if host_storage else device
            weights = [
                table.weight.detach().to(device=storage_device, non_blocking=True).contiguous() for table in tables
            ]
            scales = self._gather_scales(device) if num_sf_packs else None
            runtime.write(weights, sfs=scales)
            # Fence the device copy before dropping staging tensors so the
            # DeepEP buffer owns the only live storage after model loading.
            torch.npu.synchronize()
            del weights, scales
            for table in tables:
                table._release_edp_source_storage()
        except BaseException:
            self.close()
            raise
        logger.info(
            "Initialized EDP-row-sharded Engram %s storage: %d layers, EDP=%d, rows/layer/rank=%d",
            "host" if host_storage else "HBM",
            len(tables),
            self.group.world_size,
            entries_per_layer[0],
        )

    def _num_sf_packs(self) -> int:
        if self.dtype == torch.bfloat16:
            return 0
        groups = self.hidden // 32
        if self.hidden % 32 or groups % 2:
            raise ValueError("MXFP8 Engram rows need an even number of group-32 scales")
        return groups // 2

    def _gather_scales(self, device: torch.device) -> list[torch.Tensor]:
        packed_scales = []
        scale_groups = self.hidden // 32
        for table in self.tables:
            local = table.weight_scale_inv.detach().to(device=device, non_blocking=True).contiguous()
            if local.dtype != torch.uint8 or local.shape != (table.part_num_embeddings, scale_groups):
                raise ValueError("MXFP8 Engram scale shards must be uint8 with one E8M0 per 32 values")
            all_scales = torch.empty(
                (self.group.world_size * table.part_num_embeddings, scale_groups), dtype=torch.uint8, device=device
            )
            dist.all_gather_into_tensor(all_scales, local, group=self.group.device_group)
            packed_scales.append(all_scales.view(torch.int16).contiguous())
        return packed_scales

    def init_staging(self, device, *, packed: bool, overlap: bool) -> None:
        self.packed = packed
        self.slots = {table.layer_hash_index: i for i, table in enumerate(self.tables)}
        self.stream = torch.npu.Stream(device=device) if overlap else None
        if overlap:
            self.done = torch.npu.Event()
            self.rows = [
                allocate_mxfp8_lookup(self.max_tokens, self.num_heads, self.hidden, device)
                if packed
                else torch.empty(self.max_tokens, self.num_heads, self.hidden, dtype=torch.bfloat16, device=device)
                for _ in self.tables
            ]

    def prepare_embeddings(self, indices: torch.Tensor) -> None:
        if self.stream is None:
            # The consumer reads the DeepEP receive views on the same stream.
            self.rows = self.fetch(indices, direct_packed=self.packed)
        else:
            self._start_prefetch(indices)

    @eager_break_during_capture
    def _start_prefetch(self, indices: torch.Tensor) -> None:
        self.stream.wait_stream(torch.npu.current_stream())
        indices.record_stream(self.stream)
        with torch.npu.stream(self.stream):
            n = indices.shape[1]
            if self.packed:
                self.fetch(indices, packed_outputs=self.rows, output_tokens=n)
            else:
                for dest, src in zip(self.rows, self.fetch(indices), strict=True):
                    dest[:n].copy_(src)
            self.done.record(self.stream)

    @eager_break_during_capture
    def _finish_prefetch(self) -> None:
        torch.npu.current_stream().wait_event(self.done)

    def embed(self, layer_hash_index: int, num_tokens: int):
        if self.stream is not None:
            self._finish_prefetch()
        rows = self.rows[self.slots[layer_hash_index]]
        if self.packed:
            return rows[0][:num_tokens], rows[1][:num_tokens]
        return rows[:num_tokens].flatten(1)

    def fetch(self, indices: torch.Tensor, *, packed_outputs=None, output_tokens=None, direct_packed: bool = False):
        """Fetch both tables, publishing native FP8 rows when their WKV accepts this format."""
        if self._closed or self.runtime is None:
            raise RuntimeError("EDP Engram buffer is closed")
        if indices.ndim != 3 or indices.shape[0] != len(self.tables) or indices.shape[2] != self.num_heads:
            raise ValueError("EDP Engram hashes must have shape [layers, local_tokens, heads]")
        if indices.shape[1] > self.max_tokens:
            raise ValueError("Engram token count exceeds the EDP receive-buffer capacity")
        if indices.dtype != torch.int32 or indices.device.type != "npu":
            raise ValueError("EDP Engram hashes must be int32 NPU tensors")

        if direct_packed:
            num_tokens = indices.shape[1]
            if num_tokens == 0:
                return [allocate_mxfp8_lookup(0, self.num_heads, self.hidden, indices.device) for _ in self.tables]
            # Caller guarantees every index is a valid non-negative row (e.g.
            # pad_id hash for dead/padded tokens, masked later by engram_gate)
            # and consumes the DeepEP receive/SF views directly without copying.
            safe_indices = indices if indices.is_contiguous() else indices.contiguous()
            hooks = self.runtime.fetch(safe_indices, use_tma_aligned_col_major_sf=False)
            scale_cols = (self.num_heads * self.hidden) // 64
            outputs = []
            for hook in hooks:
                values, scales = hook()
                outputs.append((values, scales.view(torch.uint8).view(num_tokens, scale_cols, 2)))
            return outputs

        # The packed writer masks skipped negative rows while publishing graph inputs.
        # The BF16 reader uses a valid source row and masks the decoded result.
        safe_indices = indices.contiguous() if packed_outputs is not None else indices.clamp_min(0).contiguous()
        hooks = self.runtime.fetch(safe_indices, use_tma_aligned_col_major_sf=False)
        outputs = []
        for slot, (table, hook, layer_indices) in enumerate(zip(self.tables, hooks, indices.unbind(0), strict=True)):
            fetched = hook()
            if packed_outputs is not None:
                output = packed_outputs[slot]
                values, scales = fetched
                stage_mxfp8_lookup(values, scales, layer_indices, output, output_tokens)
            elif isinstance(fetched, tuple):
                values, scales = fetched
                from .npu import dequantize_fetched_engram_mxfp8

                output = dequantize_fetched_engram_mxfp8(values, scales, layer_indices, self.hidden)
            else:
                output = fetched.view(-1, self.num_heads, self.hidden)
                output.masked_fill_((layer_indices < 0).unsqueeze(-1), 0)
            outputs.append(output)
        return outputs

    def close(self) -> None:
        if self._closed:
            return
        runtime = self.runtime
        if runtime is not None:
            runtime.destroy()
        self.runtime = None
        self._closed = True
