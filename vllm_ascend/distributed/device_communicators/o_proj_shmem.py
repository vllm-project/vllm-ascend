#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
#
"""ACLSHMEM workspace for the fused static-W8A8 o_proj GEMM + AllReduce.

A worker owns one context: every bound ``o_proj`` layer shares the symmetric
workspace, which is safe because a worker runs one layer at a time. Per-bucket
workspaces pad each decode call to its own bucket (16 or 32 tokens) instead of
always paying the maximum capacity. Calls above the largest bucket (prefill and
long decode batches) fall back to the native quantized GEMM + TP AllReduce.
"""

import os
import socket
import sys

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401 - registers the ``torch.npu`` namespace
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.logger import logger

from vllm_ascend.ops.linear import AscendRowParallelLinear
from vllm_ascend.ops.linear_op import W8A8OProjAllReduceOp
from vllm_ascend.ops.tilelang.w8a8_plan import (
    BLOCK_N,
    FLAG_WORDS,
    layer_unsupported_reason,
    plan_w8a8,
    select_buckets,
)
from vllm_ascend.utils import oproj_tp_enable

# Symmetric allocations must be 64 B aligned (one cache line).
_ALIGN = 64
# The symmetric heap is backed by HBM huge pages, so its size must be a
# multiple of the huge-page granularity (2 MiB) or the physical allocation fails.
_HEAP_ALIGN = 2 << 20
# Extra heap so the inbox/flags allocations are never the last byte.
_HEAP_SLACK = 1 << 20
# Base TCP port for the config-store bootstrap, one port per TP group.
_STORE_PORT_BASE = 18666


def _numel(shape) -> int:
    count = 1
    for dim in shape:
        count *= dim
    return count


def _align_heap(size: int) -> int:
    return -(-size // _HEAP_ALIGN) * _HEAP_ALIGN


def _tp_eligible(tp_group: GroupCoordinator) -> bool:
    world = tp_group.world_size
    return world >= 2 and not world & (world - 1)


def _planned_heap_bytes(tp_group: GroupCoordinator, buckets: tuple[int, ...], aic: int) -> int:
    """Reserve the worst-case inbox/flags workspace of the fused decode buckets.

    The model's ``N`` is unknown before it loads, and a plan uses at most one
    256-column tile per AI core, so reserve ``aic`` groups. ``K`` does not
    enter the symmetric workspace shapes.
    """
    world = tp_group.world_size
    steps = world.bit_length() - 1
    needed = 0
    for tokens in buckets:
        needed += world * aic * tokens * BLOCK_N * 2  # inbox, BF16
        needed += aic * steps * world * FLAG_WORDS * 4  # flags, int32
    return _align_heap(needed + _HEAP_SLACK)


def _init_shmem_uid(tp_group: GroupCoordinator, heap_bytes: int) -> int:
    import shmem
    from shmem.core.init_final import init as shmem_init

    unique_id = [shmem.aclshmem_get_unique_id() if tp_group.rank_in_group == 0 else None]
    # The CPU group keeps this off the NPU stream; the id is not device data.
    # ``src`` is a global rank, so map the group's first member explicitly.
    dist.broadcast_object_list(unique_id, src=tp_group.ranks[0], group=tp_group.cpu_group)
    try:
        shmem_init(
            uid=unique_id[0],
            rank=tp_group.rank_in_group,
            nranks=tp_group.world_size,
            initializer_method="uid",
            mem_size=heap_bytes,
        )
    except Exception as exc:  # noqa: BLE001 - the caller retries with the store
        logger.debug("ACLSHMEM: uid init raised: %s", exc)
        return -1
    return 0


def _init_shmem_store(tp_group: GroupCoordinator, heap_bytes: int) -> int:
    """Config-store bootstrap: the group's first member hosts the TCP store."""
    import shmem

    address = [socket.gethostbyname(socket.gethostname()) if tp_group.rank_in_group == 0 else None]
    dist.broadcast_object_list(address, src=tp_group.ranks[0], group=tp_group.cpu_group)
    # A distinct port per group keeps PP/DP groups from colliding.
    attrs = shmem.InitAttr()
    attrs.my_rank = tp_group.rank_in_group
    attrs.n_ranks = tp_group.world_size
    attrs.local_mem_size = heap_bytes
    attrs.ip_port = f"tcp://{address[0]}:{_STORE_PORT_BASE + tp_group.ranks[0]}"
    attrs.option_attr.data_op_engine_type = shmem.OpEngineType.MTE
    return shmem.aclshmem_init(attrs)


def _init_shmem(tp_group: GroupCoordinator, heap_bytes: int) -> None:
    """Bootstrap ACLSHMEM over the TP group, unique id first, TCP store second."""
    import shmem

    if shmem.set_conf_store_tls(False, "") != 0:
        raise RuntimeError("ACLSHMEM: set_conf_store_tls failed")
    heap_bytes = _align_heap(heap_bytes)
    ret = _init_shmem_uid(tp_group, heap_bytes)
    ret_tensor = torch.tensor([ret], dtype=torch.int32, device="cpu")
    dist.all_reduce(ret_tensor, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
    ret = ret_tensor.item()
    if ret != 0:
        logger.warning("ACLSHMEM: unique-id bootstrap failed (%d); falling back to the TCP store.", ret)
        ret = _init_shmem_store(tp_group, heap_bytes)
    if ret != 0:
        raise RuntimeError(f"ACLSHMEM: init failed ({ret})")


def init_o_proj_shmem_runtime(device: torch.device, tp_group: GroupCoordinator, max_tokens: int) -> int:
    """Start ACLSHMEM before the model is loaded; returns the reserved heap size.

    ACLSHMEM resolves its device from the process state while initialising, so it
    has to run as early as possible: initialising it after the weights are
    resident makes the hybm import step fail on this stack. The symmetric heap
    is sized from the decode buckets here, before the model's ``N`` is known.
    """
    if not _tp_eligible(tp_group):
        logger.warning(
            "o_proj W8A8 SHMEM fusion needs a power-of-two TP >= 2 (got %d); staying on the native path.",
            tp_group.world_size,
        )
        return 0
    torch.npu.set_device(device)
    cube_cores = int(torch.npu.get_device_properties(device).cube_core_num)
    buckets = select_buckets(max_tokens)
    heap_bytes = _planned_heap_bytes(tp_group, buckets, cube_cores)
    _init_shmem(tp_group, heap_bytes)
    logger.info(
        "o_proj W8A8 SHMEM runtime ready: device=%s world=%d buckets=%s heap=%d MiB",
        device,
        tp_group.world_size,
        list(buckets),
        heap_bytes >> 20,
    )
    return heap_bytes


def _alloc_symmetric(shape, dtype: torch.dtype, itemsize: int, device: torch.device, ptrs: list) -> torch.Tensor:
    import shmem

    ptr = shmem.aclshmem_align(_ALIGN, _numel(shape) * itemsize)
    if not ptr:
        raise RuntimeError(f"ACLSHMEM: aclshmem_align failed for {shape}")
    ptrs.append(ptr)
    return shmem.construct_tensor_from_ptr(ptr, shape, dtype, device)


def _release_shmem(ptrs: list) -> None:
    import shmem

    torch.npu.synchronize()
    while ptrs:
        shmem.aclshmem_free(ptrs.pop())
    if shmem.aclshmem_finialize() != 0:
        logger.warning("ACLSHMEM: aclshmem_finialize failed")


def _refill(existing: torch.Tensor | None, new: torch.Tensor) -> torch.Tensor:
    """Copy ``new`` into ``existing`` when compatible, else return ``new``.

    Decode graphs capture the packed weight and scale tensors by address;
    refilling in place keeps those graphs valid across weight updates.
    """
    if existing is new or (isinstance(existing, torch.Tensor) and existing.data_ptr() == new.data_ptr()):
        return existing
    if (
        isinstance(existing, torch.Tensor)
        and existing.shape == new.shape
        and existing.dtype == new.dtype
        and existing.device == new.device
    ):
        existing.copy_(new)
        return existing
    return new


class _Bucket:
    """Compiled kernel plus its private symmetric and device workspaces."""

    __slots__ = ("plan", "kernel", "inbox", "flags", "partials", "out", "aq")

    def __init__(self, plan, kernel, inbox, flags, partials, out, aq):
        self.plan = plan
        self.kernel = kernel
        self.inbox = inbox
        self.flags = flags
        self.partials = partials
        self.out = out
        self.aq = aq


class W8A8OProjShmemContext:
    """Per-bucket compiled kernels and symmetric workspace shared by o_proj layers."""

    def __init__(self, buckets, rank: int, ptrs: list):
        self._buckets = buckets  # sorted by plan.m
        self._rank = rank
        self._ptrs = ptrs
        # (layer, op) pairs bound by ``attach_o_proj_allreduce``; the kernel
        # reads a prepacked copy of each layer weight, so a weight update has
        # to repack them through ``refresh_weights``.
        self._bound: list[tuple[torch.nn.Module, W8A8OProjAllReduceOp]] = []
        self.max_tokens = buckets[-1].plan.m
        self.input_size = buckets[-1].plan.k

    def supports(self, activation: torch.Tensor) -> bool:
        return (
            activation.dim() == 2
            and activation.dtype == torch.bfloat16
            and activation.shape[1] == self.input_size
            and 0 < activation.shape[0] <= self.max_tokens
        )

    def _bucket(self, num_tokens: int) -> _Bucket:
        for bucket in self._buckets:
            if num_tokens <= bucket.plan.m:
                return bucket
        raise ValueError(f"num_tokens={num_tokens} exceeds the fused capacity {self.max_tokens}")

    def bind(self, layer: torch.nn.Module, op: W8A8OProjAllReduceOp) -> None:
        """Track a bound o_proj layer so weight updates can repack its weight."""
        self._bound.append((layer, op))

    def refresh_weights(self) -> None:
        """Re-derive every packed weight and scale tensor from its layer.

        ``finish_weight_update`` and ``reload_weights`` rerun
        ``process_weights_after_loading``, which rewrites ``layer.weight`` in
        place, but the fused kernel reads the zN copy packed at attach time.
        Repack after the update so the fused path serves the new weights; the
        derived dequant/bias tensors and the quantisation references are
        re-read for the same reason.

        The refresh copies into the existing tensors whenever they match, so
        the data pointers captured by the decode graphs stay valid.
        """
        bias_owner = self._rank == 0
        for layer, op in self._bound:
            op.weight = _refill(op.weight, _pack_weight(layer))
            op.deq_scale = _refill(op.deq_scale, _deq_scale_fp32(layer))
            if bias_owner:
                op.quant_bias = _refill(op.quant_bias, layer.quant_bias.data.contiguous())
            op.input_scale = _refill(op.input_scale, layer.aclnn_input_scale)
            op.input_scale_reciprocal = _refill(op.input_scale_reciprocal, layer.aclnn_input_scale_reciprocal)
            op.input_offset = _refill(op.input_offset, layer.aclnn_input_offset)

    def run(
        self,
        activation: torch.Tensor,
        weight: torch.Tensor,
        deq_scale: torch.Tensor,
        quant_bias: torch.Tensor,
        input_scale: torch.Tensor,
        input_scale_reciprocal: torch.Tensor,
        input_offset: torch.Tensor,
    ) -> torch.Tensor:
        """Quantise the activation natively, then run the fused GEMM+AllReduce."""
        num_tokens = activation.shape[0]
        bucket = self._bucket(num_tokens)
        quantized = torch.ops.vllm.quantize(
            activation, input_scale, input_scale_reciprocal, input_offset
        )
        # Padding rows keep their previous contents; every output row only
        # depends on its own GEMM row and its own AllReduce row.
        bucket.aq[:num_tokens].copy_(quantized)
        bucket.kernel(
            bucket.aq,
            weight,
            deq_scale,
            quant_bias,
            bucket.out,
            bucket.partials,
            bucket.inbox,
            bucket.flags,
            self._rank,
        )
        # A view of the shared output: callers must consume it before the next
        # bound layer runs (the decode paths copy it immediately).
        return bucket.out[:num_tokens]

    def release(self) -> None:
        _release_shmem(self._ptrs)


def _deq_scale_fp32(layer) -> torch.Tensor:
    deq = layer.deq_scale.data
    if deq.dtype == torch.int64:
        # FP16 quant_matmul scales encode FP32 bits in the low 32 bits.
        deq = deq.to(torch.int32).view(torch.float32)
    return deq.float().contiguous()


def _pack_weight(layer) -> torch.Tensor:
    """Pack one layer weight into the L1 zN byte order [K/32][N][32].

    The work stays on the host: casting an internal-format tensor on the NPU
    initialises the CCE compiler, whose TVM clashes with tilelang's. A
    device->host copy already returns the logical [K, N] ND layout.
    """
    host = layer.weight.data.cpu()  # [K, N]
    weight_nk = host.t().contiguous()  # [N, K]
    n, k = weight_nk.shape
    n_tiles = n // BLOCK_N
    weight_nk = (
        weight_nk.view(n_tiles, BLOCK_N, k // 32, 32)
        .permute(0, 2, 1, 3)
        .contiguous()
        .view(-1)
    )
    return weight_nk.to(layer.weight.device)


def _prepare_weights(layers) -> list[torch.Tensor]:
    """Pack every layer weight for the fused kernel."""
    return [_pack_weight(layer) for layer in layers]


def attach_o_proj_allreduce(
    model,
    device: torch.device,
    tp_group: GroupCoordinator,
    max_tokens: int,
    heap_bytes: int,
) -> W8A8OProjShmemContext | None:
    """Fuse every eligible ``*.o_proj`` of ``model`` onto the SHMEM workspace."""
    if not _tp_eligible(tp_group):
        logger.warning("o_proj SHMEM fusion needs TP > 1; staying on the quantized path.")
        return None
    if oproj_tp_enable():
        logger.warning("o_proj SHMEM fusion does not support fine-grained o_proj TP; staying on the quantized path.")
        return None

    layers = []
    for name, module in model.named_modules():
        if not name.endswith(".o_proj") or not isinstance(module, AscendRowParallelLinear):
            continue
        reason = layer_unsupported_reason(module)
        if reason is not None:
            logger.info_once("o_proj SHMEM fusion skips %s: %s", name, reason)
            continue
        layers.append(module)
    if not layers:
        logger.warning("o_proj SHMEM fusion enabled but no layer is eligible; staying on the quantized path.")
        return None

    shapes = {(layer.output_size, layer.input_size_per_partition) for layer in layers}
    if len(shapes) != 1:
        raise ValueError(f"o_proj SHMEM fusion needs one (N, K) across layers, got {sorted(shapes)}")
    output_size, input_size = shapes.pop()

    cube_cores = int(torch.npu.get_device_properties(device).cube_core_num)
    buckets = select_buckets(max_tokens)
    try:
        plans = [plan_w8a8(tokens, output_size, input_size, tp_group.world_size, cube_cores) for tokens in buckets]
    except ValueError as exc:
        logger.warning("o_proj SHMEM fusion skipped: %s; staying on the quantized path.", exc)
        return None

    # Dequantising/repacking must finish before tilelang replaces tvm.
    weights = _prepare_weights(layers)
    for name in [n for n in sys.modules if n == "tvm" or n.startswith("tvm.")]:
        del sys.modules[name]

    success = False
    ptrs: list[int] = []
    built = []
    try:
        from vllm_ascend.ops.tilelang.matmul_allreduce_w8a8 import build_fusion

        compiled = [build_fusion(plan.m, output_size, input_size, tp_group.world_size, cube_cores) for plan in plans]
        if any(plan.weight_numel != output_size * input_size for plan, _ in compiled):
            raise ValueError("prepacked weight size disagrees with the fused plans")

        needed = sum(_numel(plan.inbox_shape) * 2 + _numel(plan.flags_shape) * 4 for plan, _ in compiled)
        needed = _align_heap(needed + _HEAP_SLACK)
        if needed > heap_bytes:
            raise ValueError(
                f"o_proj W8A8 SHMEM fusion needs {needed >> 20} MiB of symmetric heap "
                f"for buckets {[p.m for p, _ in compiled]}, but the runtime reserved "
                f"{heap_bytes >> 20} MiB; the automatic heap sizing is inconsistent with the plans."
            )

        for plan, kernel in compiled:
            inbox = _alloc_symmetric(plan.inbox_shape, torch.bfloat16, 2, device, ptrs)
            flags = _alloc_symmetric(plan.flags_shape, torch.int32, 4, device, ptrs)
            flags.zero_()
            built.append((plan, kernel, inbox, flags))
        torch.npu.synchronize()
        success = True
    except Exception as exc:
        logger.warning("o_proj SHMEM fusion setup failed on rank %d: %s", tp_group.rank_in_group, exc)

    success_tensor = torch.tensor([1 if success else 0], dtype=torch.int32, device="cpu")
    dist.all_reduce(success_tensor, op=dist.ReduceOp.MIN, group=tp_group.cpu_group)
    if success_tensor.item() == 0:
        _release_shmem(ptrs)
        return None

    tp_group.barrier()

    bucket_objs = []
    for plan, kernel, inbox, flags in built:
        bucket_objs.append(
            _Bucket(
                plan=plan,
                kernel=kernel,
                inbox=inbox,
                flags=flags,
                partials=torch.empty(plan.partials_shape, dtype=torch.int32, device=device),
                out=torch.empty(plan.out_shape, dtype=torch.bfloat16, device=device),
                aq=torch.zeros((plan.block_m, input_size), dtype=torch.int8, device=device),
            )
        )

    context = W8A8OProjShmemContext(bucket_objs, tp_group.rank_in_group, ptrs)
    # The native op includes the full quant_bias once, on the TP rank that owns
    # it; other ranks contribute a zero bias so the fused epilogue matches.
    zero_bias = torch.zeros_like(layers[0].quant_bias.data).contiguous()
    bias_owner = tp_group.rank_in_group == 0
    for layer, weight in zip(layers, weights):
        op = W8A8OProjAllReduceOp(
            layer=layer,
            context=context,
            weight=weight,
            deq_scale=_deq_scale_fp32(layer),
            quant_bias=layer.quant_bias.data.contiguous() if bias_owner else zero_bias,
            input_scale=layer.aclnn_input_scale,
            input_scale_reciprocal=layer.aclnn_input_scale_reciprocal,
            input_offset=layer.aclnn_input_offset,
        )
        layer.custom_op = op
        context.bind(layer, op)

    logger.info(
        "o_proj W8A8 SHMEM fusion bound %d layers: N=%d K=%d world=%d buckets=%s heap=%.1f MiB",
        len(layers),
        output_size,
        input_size,
        tp_group.world_size,
        [p.m for p, _ in compiled],
        heap_bytes / (1 << 20),
    )
    return context