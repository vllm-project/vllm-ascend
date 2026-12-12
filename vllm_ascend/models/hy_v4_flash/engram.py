# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HYV4 Flash Engram with request-local n-grams and TP-sharded row storage."""

import math
import os
from multiprocessing import shared_memory
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist
import torch_npu
from torch import nn
from vllm.config import CUDAGraphMode
from vllm.distributed import (
    get_dp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_reduce,
)
from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.models.hy_v4_flash.common.engram import FlashNgramHashState as UpstreamFlashNgramHashState
from vllm.models.hy_v4_flash.common.engram import head_range
from vllm.triton_utils import HAS_TRITON, triton
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, ModelCudaGraphManager

from vllm_ascend.compilation.updatable_graph import UpdatableGraph
from vllm_ascend.device.device_config import is_950
from vllm_ascend.models.deepseek_v41.engram.npu import CHUNK_ROWS, HostUvaBuffer, SharedUvaBuffer
from vllm_ascend.ops.triton.engram_lookback import _gather_lookback_kernel
from vllm_ascend.ops.triton.hy_v4_flash import engram_kernels
from vllm_ascend.ops.triton.hy_v4_flash.prepare import _fused_engram_hash_kernel
from vllm_ascend.worker.v2.aclgraph_utils import ModelAclGraphManager
from vllm_ascend.worker.v2.model_states.default import AscendModelState

from .attention_backend import flash_metadata_batch

if TYPE_CHECKING:
    from vllm_ascend.worker.v2.input_batch import AscendInputBatch


def get_flash_attention_metadata(layer_name=None):
    """Read the public metadata without introducing a private attention backend."""
    if not is_forward_context_available():
        return None
    metadata = get_forward_context().attn_metadata
    if not isinstance(metadata, dict):
        return None
    batch = metadata.get(layer_name) if layer_name is not None else next(iter(metadata.values()), None)
    if batch is None or hasattr(batch, "query_start_loc_device"):
        return batch
    flags = getattr(batch, "is_prefilling", None)
    return SimpleNamespace(
        query_start_loc=tuple(batch.query_start_loc_cpu[: batch.num_reqs + 1].tolist()),
        query_start_loc_device=batch.query_start_loc,
        prefill_reqs=tuple(flags[: batch.num_reqs].tolist()) if flags is not None else (),
    )


def is_prefill_batch(batch):
    return batch is not None and bool(batch.prefill_reqs) and all(batch.prefill_reqs)


def is_decode_batch(batch):
    return batch is not None and bool(batch.prefill_reqs) and not any(batch.prefill_reqs)


def uses_prefill_ops(config):
    transfer = config.kv_transfer_config
    return transfer is None or transfer.kv_role == "kv_producer"


def is_decode_consumer(config):
    transfer = config.kv_transfer_config
    return transfer is not None and transfer.kv_role == "kv_consumer"


def uses_decode_fusions(config):
    transfer = config.kv_transfer_config
    return (transfer is None or transfer.kv_role == "kv_consumer") and is_950()


_CANN_ENGRAM_MAX_TOKENS = 512
_CANN_RMS_ALIGNMENT = 32
_ACL_HOST_REG_READONLY = 0x8


class _ReadOnlyHostLibrary:
    """Add the read-only bit to this HY4 instance's host registration only."""

    def __init__(self, library):
        self._library = library

    def aclrtHostRegisterV2(self, pointer, size, flags):
        return self._library.aclrtHostRegisterV2(pointer, size, flags | _ACL_HOST_REG_READONLY)

    def __getattr__(self, name):
        return getattr(self._library, name)


class _ReadOnlyRegistration:
    @property
    def lib(self):
        return self._registration_library

    @lib.setter
    def lib(self, library):
        # Base constructors bind their runtime here. Wrap it per instance;
        # never replace a function on the shared CDLL or DeviceOperator.
        self._registration_library = _ReadOnlyHostLibrary(library)


class ReadOnlyHostUvaBuffer(_ReadOnlyRegistration, HostUvaBuffer):
    """HY4 read-only registration with the inherited private-buffer lifetime."""

    lib: Any


class ReadOnlySharedUvaBuffer(_ReadOnlyRegistration, SharedUvaBuffer):
    """HY4 read-only registration with the inherited shared-buffer lifetime."""

    lib: Any


def decode_e4m3fn(bits: torch.Tensor) -> torch.Tensor:
    """Decode FP8 bytes without requiring float8 tensor support on device."""
    bits = bits.int()
    exp = (bits >> 3) & 15
    fraction = (bits & 7).float() / 8
    magnitude = torch.exp2(exp.float().clamp_min(1) - 7)
    magnitude = magnitude * (fraction + (exp != 0))
    value = torch.where(bits >= 128, -magnitude, magnitude)
    return value.masked_fill((bits & 127) == 127, torch.nan)


def hash_ngrams(
    input_ids,
    lookback,
    token_map,
    multipliers,
    primes,
    offsets,
    pad_id,
    pad_token_id,
    visual_ids,
):
    """lookback[0] is the token immediately before this chunk."""
    depth = multipliers.shape[1] - 1
    tokens = torch.cat((lookback[:depth].flip(0), input_ids)).long()
    dead = tokens >= token_map.numel()
    source = token_map[tokens.clamp(0, token_map.numel() - 1)].long()
    count = input_ids.numel()
    rolling = torch.zeros((multipliers.shape[0], count), dtype=torch.int64, device=input_ids.device)
    blocked = torch.zeros(count, dtype=torch.bool, device=input_ids.device)
    hashes = []
    for shift in range(depth + 1):
        start = depth - shift
        span = slice(start, start + count)
        blocked = blocked | dead[span] | (tokens[span] < 0)
        mapped = torch.where(blocked, pad_id, source[span])
        rolling = torch.bitwise_xor(rolling, mapped * multipliers[:, shift, None])
        if shift:
            hashes.append(
                (rolling.unsqueeze(-1) % primes[:, None, shift - 1]) + offsets.reshape_as(primes)[:, None, shift - 1]
            )
    invalid = (input_ids < 0) | (input_ids >= token_map.numel()) | (input_ids == pad_token_id)
    for token_id in visual_ids:
        invalid = invalid | (input_ids == token_id)
    return torch.cat(hashes, dim=-1).masked_fill(invalid[None, :, None], -1).int()


def _engram_inverse_rms(value, weight, epsilon, use_cann, *, layer_name=None):
    if is_decode_batch(get_flash_attention_metadata(layer_name)):
        return torch_npu.npu_rms_norm(value, weight, epsilon)[1]
    if (
        use_cann
        and value.device.type == "npu"
        and value.dtype == weight.dtype == torch.float32
        and value.ndim in (2, 3)
        and 0 < value.shape[0] <= _CANN_ENGRAM_MAX_TOKENS
        and value.shape[-1] % _CANN_RMS_ALIGNMENT == 0
        and value.is_contiguous()
        and weight.shape == (value.shape[-1],)
        and weight.device == value.device
        and weight.is_contiguous()
        and not torch.is_autocast_enabled("npu")
    ):
        # gamma does not affect rstd. Keep the original multiply order below.
        return torch_npu.npu_rms_norm(value, weight, epsilon)[1]
    return (value.square().mean(-1, keepdim=True) + epsilon).rsqrt()


def _write_ngram_hashes(
    current,
    lookback,
    request,
    local,
    position,
    token_map,
    multipliers,
    primes,
    offsets,
    pad_id,
    pad_token_id,
    visual_ids,
    output,
    *,
    live=None,
):
    """Write the same request-local n-grams during eager execution and graph capture."""
    rolling = torch.zeros((multipliers.shape[0], position.numel()), dtype=torch.int64, device=current.device)
    blocked = torch.zeros_like(current, dtype=torch.bool)
    hashes = []
    for shift in range(multipliers.shape[1]):
        preceding = local - shift
        history_index = (-preceding - 1).clamp(0, lookback.shape[1] - 1)
        tokens = torch.where(
            preceding >= 0, current[(position - shift).clamp_min(0)], lookback[request, history_index]
        ).long()
        blocked = blocked | (tokens < 0) | (tokens >= token_map.numel())
        mapped = token_map[tokens.clamp(0, token_map.numel() - 1)].long()
        mapped = torch.where(blocked, pad_id, mapped)
        rolling = torch.bitwise_xor(rolling, mapped * multipliers[:, shift, None])
        if shift:
            hashes.append(
                rolling.unsqueeze(-1) % primes[:, None, shift - 1] + offsets.reshape_as(primes)[:, None, shift - 1]
            )
    invalid = (current < 0) | (current >= token_map.numel()) | (current == pad_token_id)
    for token in visual_ids:
        invalid = invalid | (current == token)
    if live is not None:
        invalid = invalid | ~live
    output.copy_(torch.cat(hashes, dim=-1).masked_fill(invalid[None, :, None], -1).int())


def batched_hashes(
    input_ids, lookback, starts, token_map, multipliers, primes, offsets, pad_id, pad_token_id, visual_ids, output
):
    # Host request boundaries are already available at this caller.
    lengths = [int(b) - int(a) for a, b in zip(starts, starts[1:])]
    count = sum(lengths)
    output[:, count:].fill_(-1)
    if count == 0:
        return output
    device = input_ids.device
    request = torch.tensor([r for r, n in enumerate(lengths) for _ in range(n)], device=device, dtype=torch.long)
    local = torch.tensor([i for n in lengths for i in range(n)], device=device, dtype=torch.long)
    position = torch.arange(count, device=device)
    current = input_ids[:count]
    _write_ngram_hashes(
        current,
        lookback,
        request,
        local,
        position,
        token_map,
        multipliers,
        primes,
        offsets,
        pad_id,
        pad_token_id,
        visual_ids,
        output[:, :count],
    )
    return output


class DecodeHashGraph:
    """Capture hash arithmetic; keep request boundaries as explicit inputs.

    The graph writes the existing padded output view. Request layout changes
    update only fixed input buffers, including the validity mask for padding.
    CPU-offloaded embedding lookup still consumes the completed hash tensor.
    """

    def __init__(
        self, input_ids, lookback, token_map, multipliers, primes, offsets, pad_id, pad_token_id, visual_ids, output
    ):
        self.capacity = output.shape[1]
        self.ids = torch.zeros(self.capacity, dtype=input_ids.dtype, device=input_ids.device)
        self.history = torch.zeros((self.capacity, lookback.shape[1]), dtype=lookback.dtype, device=lookback.device)
        self.request = torch.zeros(self.capacity, dtype=torch.long, device=input_ids.device)
        self.local = torch.zeros_like(self.request)
        self.live = torch.zeros(self.capacity, dtype=torch.bool, device=input_ids.device)
        self.position = torch.arange(self.capacity, device=input_ids.device)
        self.output = output

        def forward():
            _write_ngram_hashes(
                self.ids,
                self.history,
                self.request,
                self.local,
                self.position,
                token_map,
                multipliers,
                primes,
                offsets,
                pad_id,
                pad_token_id,
                visual_ids,
                output,
                live=self.live,
            )

        # Capture only on a cache miss, outside measured steady-state windows.
        for _ in range(2):
            forward()
        self.graph = torch.npu.NPUGraph()
        with torch.npu.graph(self.graph):
            forward()

    def run(self, input_ids, lookback, starts):
        lengths = [int(b) - int(a) for a, b in zip(starts, starts[1:])]
        count = sum(lengths)
        if (
            int(starts[0]) != 0
            or min(lengths, default=0) < 0
            or count > self.capacity
            or len(lengths) > self.capacity
            or lookback.shape[0] != len(lengths)
        ):
            raise ValueError("Invalid request layout for captured Engram hashes")
        request = [r for r, n in enumerate(lengths) for _ in range(n)]
        local = [i for n in lengths for i in range(n)]
        request.extend([0] * (self.capacity - count))
        local.extend([0] * (self.capacity - count))
        self.request.copy_(torch.tensor(request, dtype=torch.long))
        self.local.copy_(torch.tensor(local, dtype=torch.long))
        self.live.copy_(torch.arange(self.capacity) < count)
        self.ids[:count].copy_(input_ids[:count])
        self.history[: len(lengths)].copy_(lookback)
        self.graph.replay()
        return self.output


class FlashNgramHashState(UpstreamFlashNgramHashState):
    primes: torch.Tensor
    use_fused_prefill = False

    def __init__(self, config, *, dummy=False):
        super().__init__(config, dummy=dummy)
        # Ascend hashes index bucket primes by n-gram order and head.
        self.primes = self.primes.unflatten(1, (self.lookback_depth, self.layout.n_heads))

    def prepare_hashes_with_output(self, input_ids, lookback, layer_name, output):
        batch = get_flash_attention_metadata(layer_name)
        if batch is None:
            output.fill_(-1)
            return
        starts = batch.query_start_loc
        starts_device = batch.query_start_loc_device
        if (
            self.use_fused_prefill
            and HAS_TRITON
            and input_ids.device.type == "npu"
            and starts_device is not None
            and starts_device.device == input_ids.device
            and self.layout.lookup_table is not None
            and lookback is not None
            and is_prefill_batch(batch)
            and 128 <= starts[-1] <= input_ids.numel()
            and lookback.shape == (len(starts) - 1, self.lookback_depth)
            and self.lookback_depth == 2
            and self.primes.shape[-1] == 8
            and all(t.is_contiguous() for t in (input_ids, lookback, output))
        ):
            from vllm_ascend.ops.triton.hy_v4_flash.engram_kernels import flash_prefill_hash

            flash_prefill_hash(
                input_ids,
                lookback,
                starts_device,
                starts[-1],
                self.token_map,
                self.multipliers,
                self.primes,
                self.offsets,
                output,
                self.pad_id,
                self.layout.pad_token_id,
                self.visual_token_ids,
                query_starts=starts,
            )
            logger.info_once("HYV4 Prefill uses the fused Engram hash")
            return
        self.prepare_batch_hashes(input_ids, lookback, starts, output)

    def prepare_batch_hashes(self, input_ids, lookback, query_start_loc, output, *, use_graph=False):
        """Only opt into graph caching for executor-owned, address-stable output views.

        Dynamic outputs must stay eager: each cached graph retains its output,
        preventing allocator reuse and growing the address-keyed cache per call.
        """
        if self.layout.lookup_table is None:
            raise ValueError("Missing checkpoint Engram token map")
        if lookback is None or lookback.shape[1] != self.lookback_depth:
            raise ValueError("Flash Engram requires per-request lookback_token_ids")
        # Decode graph inputs carry host boundaries. Batch all requests so
        # launch count does not grow with the number of active requests.
        if (
            not isinstance(query_start_loc, torch.Tensor)
            and self.lookback_depth > 0
            and len(query_start_loc) > 1
            and max(np.diff(query_start_loc), default=0) <= 6
        ):
            if use_graph and input_ids.device.type == "npu" and output.device.type == "npu":
                graphs = getattr(self, "_decode_hash_graphs", None)
                if graphs is None:
                    self._decode_hash_graphs = graphs = {}
                key = (
                    output.data_ptr(),
                    tuple(output.shape),
                    tuple(output.stride()),
                    input_ids.dtype,
                    lookback.dtype,
                    lookback.shape[1],
                )
                if key not in graphs:
                    graphs[key] = DecodeHashGraph(
                        input_ids,
                        lookback,
                        self.token_map,
                        self.multipliers,
                        self.primes,
                        self.offsets,
                        self.pad_id,
                        self.layout.pad_token_id,
                        self.visual_token_ids,
                        output,
                    )
                    logger.info("HYV4 ENGRAM_HASH_GRAPH_CAPTURE capacity=%d pid=%d", output.shape[1], os.getpid())
                return graphs[key].run(input_ids, lookback, query_start_loc)

            return batched_hashes(
                input_ids,
                lookback,
                query_start_loc,
                self.token_map,
                self.multipliers,
                self.primes,
                self.offsets,
                self.pad_id,
                self.layout.pad_token_id,
                self.visual_token_ids,
                output,
            )
        output.fill_(-1)
        for request, (start, stop) in enumerate(zip(query_start_loc, query_start_loc[1:])):
            if start == stop:
                continue
            output[:, start:stop].copy_(
                hash_ngrams(
                    input_ids[start:stop],
                    lookback[request],
                    self.token_map,
                    self.multipliers,
                    self.primes,
                    self.offsets,
                    self.pad_id,
                    self.layout.pad_token_id,
                    self.visual_token_ids,
                )
            )


class PageableEngramBuffer:
    def __init__(self, shape, dtype, group):
        self.shm = None
        self.tensor = None
        self.group = group
        count = math.prod(shape)
        size = count * torch.empty((), dtype=dtype).element_size()
        leader = dist.get_global_rank(group.cpu_group, 0)
        payload: list[str | None] = [None]
        if group.rank_in_group == 0:
            try:
                self.shm = shared_memory.SharedMemory(create=True, size=size)
                payload[0] = self.shm.name
            except Exception as exc:
                payload[0] = "ERROR: " + repr(exc)
        dist.broadcast_object_list(payload, src=leader, group=group.cpu_group)
        if payload[0] is None or payload[0].startswith("ERROR:"):
            raise RuntimeError(f"CPU shared Engram creation failed: {payload[0]}")
        error = None
        try:
            if self.shm is None:
                with patch("multiprocessing.resource_tracker.register", lambda *a, **k: None):
                    self.shm = shared_memory.SharedMemory(name=payload[0])
            self.tensor = torch.frombuffer(self.shm.buf, dtype=dtype, count=count).reshape(shape)
        except Exception as exc:
            error = repr(exc)
        errors = [None] * group.world_size
        dist.all_gather_object(errors, error, group=group.cpu_group)
        dist.barrier(group=group.cpu_group)
        if group.rank_in_group == 0:
            cast(shared_memory.SharedMemory, self.shm).unlink()
        if any(errors):
            raise RuntimeError(f"CPU shared Engram mapping failed: {errors}")

    def close(self):
        self.tensor = None
        if self.shm is not None:
            try:
                self.shm.close()
            except BufferError:
                return
            self.shm = None


class FlashEmbedding(nn.Module):
    def __init__(
        self, sizes, dim, dtype, cpu_offload, dp_shared_memory=False, *, map_host_weight=False, map_decode_bf16=False
    ):
        super().__init__()
        self.tp_size = get_tensor_model_parallel_world_size()
        self.head_start, self.head_end = head_range(sizes, self.tp_size, get_tensor_model_parallel_rank())
        self.vocab_start = sum(sizes[: self.head_start])
        self.vocab_end = sum(sizes[: self.head_end])
        self.num_embeddings = sum(sizes)
        self.n_hash_cols = len(sizes)
        self.dim = dim
        self.cpu_offload = cpu_offload
        self._shared_group = None
        self._host_buffers = {}
        self.map_host_weight = map_host_weight
        self.map_decode_bf16 = map_decode_bf16
        if dp_shared_memory:
            if not cpu_offload:
                raise ValueError("Flash Engram dp_shared_memory requires CPU offload")
            group = get_dp_group()
            if group.world_size <= 1:
                raise ValueError("Flash Engram dp_shared_memory requires DP > 1")
            if not all(in_the_same_node_as(group.cpu_group)):
                raise ValueError("Flash Engram shared DP peers must be on the same node")
            self._shared_group = group
        rows = self.vocab_end - self.vocab_start
        self.embedding = nn.Module()
        self.embedding.weight = nn.Parameter(
            self._allocate_storage(
                (0,) if dtype is None else (rows, dim),
                torch.uint8 if dtype == torch.float8_e4m3fn else (dtype or torch.bfloat16),
                "weight",
            ),
            requires_grad=False,
        )
        self.fp8 = dtype == torch.float8_e4m3fn
        # INT8 tables store one FP32 scale per GROUP channels instead of a
        # single BF16 row scale, so the scale tensor cannot be sized until the
        # checkpoint's scale shard reveals the group count.
        self.int8 = dtype == torch.int8
        self.scale_group = None
        self.embedding.register_parameter("weight_scale_inv", None)
        self.embedding.register_parameter("scale", None)
        if self.fp8:
            self.embedding.weight_scale_inv = nn.Parameter(
                self._allocate_storage((rows,), torch.bfloat16, "weight_scale_inv"),
                requires_grad=False,
            )
        for parameter in self.embedding.parameters():
            if parameter is not None:
                set_weight_attrs(parameter, {"weight_loader": self._load_shard})

    def _allocate_storage(self, shape, dtype, leaf):
        buffer: Any
        map_int8 = (self.map_host_weight or self.map_decode_bf16) and (
            (leaf == "weight" and dtype == torch.int8) or leaf == "scale"
        )
        read_only = map_int8 or (self.map_decode_bf16 and leaf == "weight" and dtype == torch.bfloat16)
        map_prefill_weight = self.map_host_weight and dtype != torch.int8 and leaf != "scale"
        map_weight = map_prefill_weight or read_only
        if self._shared_group is not None and shape[0]:
            if not map_weight:
                buffer = PageableEngramBuffer(shape, dtype, self._shared_group)
            else:
                shared_buffer_cls = ReadOnlySharedUvaBuffer if read_only else SharedUvaBuffer
                buffer = shared_buffer_cls(
                    shape,
                    dtype,
                    torch.device("npu", torch.npu.current_device()),
                    self._shared_group,
                    f"_host_{leaf}",
                    self,
                )
            self._host_buffers[leaf] = buffer
            logger.info(
                "HYV4 Flash Engram DP shared table: dp_rank=%d tp_rank=%d field=%s rows=%d bytes=%d backing=%s",
                self._shared_group.rank_in_group,
                get_tensor_model_parallel_rank(),
                leaf,
                shape[0],
                buffer.tensor.numel() * buffer.tensor.element_size(),
                buffer.shm.name,
            )
            return buffer.tensor
        if map_weight and shape[0]:
            private_buffer_cls = ReadOnlyHostUvaBuffer if read_only else HostUvaBuffer
            try:
                buffer = private_buffer_cls(
                    shape,
                    dtype,
                    torch.device("npu", torch.npu.current_device()),
                    f"_host_{leaf}",
                    self,
                )
            except RuntimeError as exc:
                # HostUvaBuffer cleans up before re-raising registration errors.
                # Never hide its cleanup-error subclass or unrelated failures.
                if type(exc) is not RuntimeError or not str(exc).startswith("aclrtHostRegisterV2 failed: rc=507899 "):
                    raise
                self.map_host_weight = False
                logger.warning("HYV4 Engram host registration unsupported; retaining CPU gather: %s", exc)
            else:
                self._host_buffers[leaf] = buffer
                return buffer.tensor
        parameter = getattr(self.embedding, leaf, None)
        storage = {"device": parameter.device} if parameter is not None else {}
        if self.cpu_offload:
            storage = {
                "device": "cpu",
                "pin_memory": map_prefill_weight and self.map_host_weight,
            }
        return torch.empty(shape, dtype=dtype, **storage)

    def _copy_shared_weight(self, parameter, shard):
        group = self._shared_group
        if group is None:
            default_weight_loader(parameter, shard)
            return
        error = None
        if group.rank_in_group == 0:
            try:
                default_weight_loader(parameter, shard)
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        errors = [None] * group.world_size
        # Publish the one writer's completed copy (or error) before either DP
        # replica can look up its own tokens from the shared CPU table.
        dist.all_gather_object(errors, error, group=group.cpu_group)
        if any(errors):
            raise RuntimeError(f"Flash Engram shared table loading failed: {errors}")

    def close_host_offload(self):
        for leaf, buffer in tuple(self._host_buffers.items()):
            buffer.close()
            parameter = getattr(self.embedding, leaf)
            parameter.data = torch.empty(0, dtype=parameter.dtype, device="cpu")
            name = f"_host_{leaf}_ptrs"
            if name in self._buffers:
                delattr(self, name)
            del self._host_buffers[leaf]

    def load_weight(self, leaf, value):
        if leaf == "weight_scale_inv" and self.embedding.weight_scale_inv is None:
            self.embedding.weight_scale_inv = nn.Parameter(
                self.embedding.weight.new_empty(0, dtype=torch.bfloat16),
                requires_grad=False,
            )
            set_weight_attrs(self.embedding.weight_scale_inv, {"weight_loader": self._load_shard})
        if leaf == "scale" and self.embedding.scale is None:
            # INT8-group tables name their FP32 group scales ``scale`` in the
            # checkpoint. Size follows the shard's group count once it arrives.
            self.embedding.scale = nn.Parameter(
                self.embedding.weight.new_empty(0, dtype=torch.float32),
                requires_grad=False,
            )
            set_weight_attrs(self.embedding.scale, {"weight_loader": self._load_shard})
        self._load_shard(getattr(self.embedding, leaf), value)

    def _load_shard(self, parameter, value):
        is_weight = parameter is self.embedding.weight
        is_scale = parameter is getattr(self.embedding, "scale", None)
        expected: tuple[int, ...]
        dtypes: tuple[torch.dtype, ...]
        if is_scale:
            expected = (self.num_embeddings, value.shape[1])
            dtypes = (torch.float32,)
            storage_dtype = torch.float32
            leaf = "scale"
        else:
            expected = (self.num_embeddings, self.dim) if is_weight else (self.num_embeddings,)
            dtypes = (torch.bfloat16, torch.float8_e4m3fn, torch.int8) if is_weight else (torch.bfloat16,)
            storage_dtype = torch.uint8 if value.dtype == torch.float8_e4m3fn else value.dtype
            leaf = "weight" if is_weight else "weight_scale_inv"
        if tuple(value.shape) != expected or value.dtype not in dtypes:
            raise ValueError(f"Invalid Engram table: {tuple(value.shape)}/{value.dtype}")
        if parameter.numel() and parameter.dtype != storage_dtype:
            raise ValueError("Engram table dtype changed during weight reload")
        if is_weight:
            if value.dtype != torch.float8_e4m3fn and self.embedding.weight_scale_inv is not None:
                raise ValueError("BF16 Engram table must not have FP8 row scales")
            if value.dtype == torch.int8 and self.scale_group is not None:
                if self.dim % self.scale_group:
                    raise ValueError("INT8 Engram group scale does not divide the row width")
        elif not is_scale and self.embedding.weight.numel() and not (self.fp8 or self.int8):
            raise ValueError("BF16 Engram table must not have FP8 row scales")
        if parameter.numel() == 0:
            parameter.data = self._allocate_storage(
                (self.vocab_end - self.vocab_start, *expected[1:]),
                storage_dtype,
                leaf,
            )
        shard = value[self.vocab_start : self.vocab_end]
        if storage_dtype == torch.uint8:
            shard = shard.view(torch.uint8)
        self._copy_shared_weight(parameter, shard)
        if is_weight:
            self.fp8 = value.dtype == torch.float8_e4m3fn
            self.int8 = value.dtype == torch.int8
        elif is_scale:
            self.scale_group = self.dim // int(value.shape[1])
        if is_weight and self.fp8 and self.embedding.weight_scale_inv is None:
            self.embedding.weight_scale_inv = nn.Parameter(
                parameter.new_empty(0, dtype=torch.bfloat16), requires_grad=False
            )
            set_weight_attrs(self.embedding.weight_scale_inv, {"weight_loader": self._load_shard})

    def _dequant_int8(self, rows, flat_local):
        scale = self.embedding.scale
        group = self.scale_group
        width = rows.shape[-1]
        if group is None or width % group:
            raise ValueError("INT8 Engram table has no valid group scale")
        scales = scale.index_select(0, flat_local).float()
        codes = rows.float().unflatten(-1, (width // group, group))
        scales = scales.view(*codes.shape[:-2], width // group, 1)
        return (codes * scales).flatten(-2)

    def _prefetch_int8(self, hashes, *, out=None):
        weight: Any = self._host_buffers.get("weight")
        scale: Any = self._host_buffers.get("scale")
        if (
            hashes.device.type == "npu"
            and getattr(weight, "ptrs", None) is not None
            and getattr(scale, "ptrs", None) is not None
        ):
            from vllm_ascend.ops.triton.hy_v4_flash.engram_kernels import gather_flash_engram_rows

            logger.info_once(
                "HYV4 Flash INT8 Engram UVA: read-only weight/scale, group=%d local_heads=%d",
                self.scale_group,
                self.head_end - self.head_start,
            )
            return gather_flash_engram_rows(
                hashes,
                weight.ptrs,
                scale.ptrs,
                self.head_start,
                self.head_end,
                self.vocab_start,
                self.vocab_end,
                width=self.dim,
                chunk_rows=CHUNK_ROWS,
                contiguous_bf16=False,
                int8_group=self.scale_group,
                out=out,
            )
        local_hashes = hashes[:, self.head_start : self.head_end]
        rows, flat_local = self.gather_rows(hashes)
        rows = self._dequant_int8(rows, flat_local)
        owned = (local_hashes >= self.vocab_start) & (local_hashes < self.vocab_end)
        rows = rows.masked_fill(~owned.unsqueeze(-1).to(rows.device), 0)
        rows = rows.to(hashes.device)
        if out is not None:
            if (
                out.shape != rows.shape
                or out.dtype != rows.dtype
                or out.device != rows.device
                or not out.is_contiguous()
            ):
                raise ValueError("HY4 mapped Engram output must be a contiguous FP32 tensor on the hash device")
            return out.copy_(rows)
        return rows

    @property
    def has_decode_bf16_mapping(self):
        weight = self._host_buffers.get("weight")
        return (
            self.map_decode_bf16
            and self.embedding.weight.dtype == torch.bfloat16
            and weight is not None
            and getattr(weight, "ptrs", None) is not None
        )

    def prefetch_rows(self, hashes, *, out=None):
        if self.int8:
            return self._prefetch_int8(hashes, out=out)

        from vllm_ascend.ops.triton.hy_v4_flash.engram_kernels import gather_flash_engram_rows

        weight = self._host_buffers["weight"]
        scale = self._host_buffers.get("weight_scale_inv") if self.fp8 else None
        return gather_flash_engram_rows(
            hashes,
            weight.ptrs,
            scale.ptrs if scale is not None else None,
            self.head_start,
            self.head_end,
            self.vocab_start,
            self.vocab_end,
            width=weight.tensor.size(1),
            chunk_rows=CHUNK_ROWS,
            contiguous_bf16=isinstance(weight, (HostUvaBuffer, SharedUvaBuffer))
            and cast(torch.Tensor, weight.tensor).dtype == torch.bfloat16,
            out=out,
        )

    def gather_rows(self, hashes):
        indices = hashes[:, self.head_start : self.head_end].long() - self.vocab_start
        local = indices.clamp(0, self.vocab_end - self.vocab_start - 1)
        weight = self.embedding.weight
        flat_local = local.flatten().to(weight.device)
        return weight.index_select(0, flat_local).view(*indices.shape, self.dim), flat_local

    def forward(self, hashes):
        # Eager serving also has stable table mappings; it does not need graph
        # capture to consume the same mapped BF16/FP8 row-gather wrapper.
        if hashes.device.type == "npu" and getattr(self._host_buffers.get("weight"), "ptrs", None) is not None:
            return self.prefetch_rows(hashes)
        rows, flat_local = self.gather_rows(hashes)
        if self.int8:
            return self._dequant_int8(rows, flat_local).to(hashes.device)
        rows = rows.to(hashes.device)
        if self.fp8:
            scale = self.embedding.weight_scale_inv
            scales = scale.index_select(0, flat_local).view(rows.shape[:-1]).to(hashes.device)
            rows = decode_e4m3fn(rows) * scales.float().unsqueeze(-1)
        return rows.float()


class FlashEngram(nn.Module):
    metadata_layer_name: str | None = None

    def __init__(self, vllm_config, layout, layer_id, prefix):
        super().__init__()
        config = vllm_config.model_config.hf_text_config
        self.use_cann_inverse_rms = is_950() and hasattr(torch_npu, "npu_rms_norm") and is_decode_consumer(vllm_config)
        index = layout.layer_ids.index(layer_id)
        sizes = [p for order in layout.primes[index] for p in order]
        storage = vllm_config.engram_config
        if storage.disk_offload or storage.embedding_across_dp:
            raise ValueError("Flash Engram does not support DP head sharding or disk offload")
        dtype = None
        if vllm_config.load_config.load_format == "dummy":
            if storage.dp_shared_memory:
                raise ValueError("Flash Engram DP shared memory requires checkpoint loading")
            dtype = torch.float8_e4m3fn if config.engram_fp8_embedding else torch.bfloat16
        map_decode_bf16 = (
            storage.cpu_offload
            and HAS_TRITON
            and is_950()
            and (vllm_config.kv_transfer_config is None or is_decode_consumer(vllm_config))
        )
        self.multi_head_embedding = FlashEmbedding(
            sizes,
            layout.head_dim,
            dtype,
            storage.cpu_offload,
            storage.dp_shared_memory,
            map_host_weight=storage.cpu_offload and HAS_TRITON and is_950() and uses_prefill_ops(vllm_config),
            map_decode_bf16=map_decode_bf16,
        )
        self.hidden_size, self.hc_mult = config.hidden_size, config.hc_mult
        self._use_small_aiv = HAS_TRITON and is_950() and uses_prefill_ops(vllm_config)
        self.use_packed_decode_projection = (
            HAS_TRITON and uses_decode_fusions(vllm_config) and self.multi_head_embedding.tp_size == 1
        )
        self.register_buffer("_decode_kv_weight", None, persistent=False)
        self.register_buffer("_decode_kv_bias", None, persistent=False)
        self.use_fused_decode_gate = self.use_packed_decode_projection
        self.register_buffer("_decode_gate_key_gamma", None, persistent=False)
        self.register_buffer("_decode_gate_query_gamma", None, persistent=False)
        self._decode_gate_eps = None
        self.register_buffer("_lookup_gamma", None, persistent=False)
        self.register_buffer("_key_gamma", None, persistent=False)
        self.register_buffer("_query_gamma", None, persistent=False)
        self.register_buffer("_packed_kv_weight", None, persistent=False)
        self.register_buffer("_packed_kv_bias", None, persistent=False)
        self.register_buffer("_pre_gamma", None, persistent=False)
        self.register_buffer("_residual_scales", None, persistent=False)
        local = self.multi_head_embedding.head_end - self.multi_head_embedding.head_start
        self.lookup_per_head_norms = nn.ModuleList([nn.RMSNorm(layout.head_dim) for _ in range(local)])
        self.value_proj = nn.Linear(local * layout.head_dim, self.hidden_size)
        self.key_projs = nn.ModuleList(
            [nn.Linear(local * layout.head_dim, self.hidden_size) for _ in range(self.hc_mult)]
        )

        self._decode_pack_constants = None
        self.norm_key = nn.ModuleList([nn.RMSNorm(self.hidden_size) for _ in range(self.hc_mult)])
        self.norm_query = nn.ModuleList([nn.RMSNorm(self.hidden_size) for _ in range(self.hc_mult)])
        self.unified_pre_gamma = nn.Parameter(torch.empty(self.hidden_size))
        self.unified_per_hc_scales = nn.ParameterList(
            [nn.Parameter(torch.empty(self.hidden_size)) for _ in range(self.hc_mult)]
        )
        self.total_width = len(sizes) * layout.head_dim
        self.start = self.multi_head_embedding.head_start * layout.head_dim
        self.stop = self.multi_head_embedding.head_end * layout.head_dim
        self.rank = get_tensor_model_parallel_rank()
        for projection in [self.value_proj, *self.key_projs]:
            set_weight_attrs(projection.weight, {"weight_loader": self._load_projection})
            set_weight_attrs(projection.bias, {"weight_loader": self._load_bias})

    def load_weight(self, leaf, value):
        embedding = self.multi_head_embedding
        if leaf in {
            "multi_head_embedding.embedding.weight",
            "multi_head_embedding.embedding.weight_scale_inv",
            "multi_head_embedding.embedding.scale",
        }:
            embedding.load_weight(leaf.rsplit(".", 1)[1], value)
        else:
            if leaf.startswith("lookup_per_head_norms."):
                _, head, suffix = leaf.split(".", 2)
                head = int(head)
                if not embedding.head_start <= head < embedding.head_end:
                    return None
                leaf = f"lookup_per_head_norms.{head - embedding.head_start}.{suffix}"
            parameter = self.get_parameter(leaf)
            getattr(parameter, "weight_loader", default_weight_loader)(parameter, value)
        return leaf, None

    def _load_projection(self, parameter, value):
        self._invalidate_decode_weights()
        if value.shape != (self.hidden_size, self.total_width):
            raise ValueError("Flash Engram projection weight shape mismatch")
        default_weight_loader(parameter, value[:, self.start : self.stop])

    def _load_bias(self, parameter, value):
        self._invalidate_decode_weights()
        default_weight_loader(parameter, value if self.rank == 0 else torch.zeros_like(value))

    @torch.no_grad()
    def pack_prefill_weights(self):
        if self._use_small_aiv:
            self._lookup_gamma = torch.stack([norm.weight for norm in self.lookup_per_head_norms]).float()
            self._pre_gamma = self.unified_pre_gamma.float()
            self._residual_scales = torch.stack(list(self.unified_per_hc_scales)).float()

            if all(
                norm.eps is None and norm.weight.dtype == torch.bfloat16 for norm in (*self.norm_key, *self.norm_query)
            ):
                self._key_gamma = torch.stack([norm.weight for norm in self.norm_key])
                self._query_gamma = torch.stack([norm.weight for norm in self.norm_query])

            if self.multi_head_embedding.tp_size == 4 and self.hc_mult == 4 and self.hidden_size == 3072:
                projections = (*self.key_projs, self.value_proj)
                if all(p.weight.shape[1] == 384 and p.weight.dtype == torch.bfloat16 for p in projections):
                    self._packed_kv_weight = torch.cat([p.weight for p in projections])
                    self._packed_kv_bias = torch.cat([p.bias for p in projections])

    def _invalidate_decode_weights(self):
        self._decode_kv_weight = None
        self._decode_kv_bias = None
        self._decode_gate_key_gamma = None
        self._decode_gate_query_gamma = None
        self._decode_gate_eps = None
        self._decode_pack_constants = None

    @torch.no_grad()
    def pack_decode_weights(self):
        """Pack TP1 BF16 projections after loading, before graph capture."""
        self._invalidate_decode_weights()
        if not self.use_packed_decode_projection or self.multi_head_embedding.tp_size != 1:
            return
        projections = (*self.key_projs, self.value_proj)
        weight = self.value_proj.weight
        if not all(
            type(projection) is nn.Linear
            and projection.weight.shape == (self.hidden_size, self.total_width)
            and projection.weight.device == weight.device
            and projection.weight.dtype == torch.bfloat16
            and projection.weight.is_contiguous()
            and projection.bias is not None
            and projection.bias.shape == (self.hidden_size,)
            and projection.bias.device == weight.device
            and projection.bias.dtype == torch.bfloat16
            and projection.bias.is_contiguous()
            for projection in projections
        ):
            return
        # Keep the original parameters and loaders for fallback and reload.
        self._decode_kv_weight = torch.cat([projection.weight for projection in projections])
        self._decode_kv_bias = torch.cat([projection.bias for projection in projections])
        self._pack_decode_gate_weights()

    def _pack_decode_gate_weights(self):
        if not getattr(self, "use_fused_decode_gate", False):
            return
        norms = (*self.norm_key, *self.norm_query)
        if not all(
            type(norm) is nn.RMSNorm
            and norm.weight.shape == (self.hidden_size,)
            and norm.weight.dtype == torch.bfloat16
            and norm.weight.device == cast(torch.Tensor, self._decode_kv_weight).device
            and norm.weight.is_contiguous()
            for norm in norms
        ):
            return
        key_eps = [norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps for norm in self.norm_key]
        query_eps = [norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps for norm in self.norm_query]
        if len(set(key_eps)) != 1 or len(set(query_eps)) != 1:
            return
        self._decode_gate_key_gamma = torch.stack([norm.weight for norm in self.norm_key])
        self._decode_gate_query_gamma = torch.stack([norm.weight for norm in self.norm_query])
        self._decode_gate_eps = (key_eps[0], query_eps[0])

    def _project_decode_gates(self, projections, hidden):
        if (
            not getattr(self, "use_fused_decode_gate", False)
            or projections is None
            or self._decode_gate_eps is None
            or self._decode_gate_key_gamma is None
            or self._decode_gate_query_gamma is None
            or hidden.device.type != "npu"
            or self._decode_gate_key_gamma.device != hidden.device
            or self._decode_gate_query_gamma.device != hidden.device
            or hidden.ndim != 3
            or hidden.shape[1:] != (self.hc_mult, self.hidden_size)
            or hidden.dtype != torch.bfloat16
            or not hidden.is_contiguous()
            or len(projections) != self.hc_mult + 1
            or projections[0].dtype != hidden.dtype
            or projections[0].device != hidden.device
            or projections[0].shape != (hidden.shape[0], self.hidden_size)
            or projections[0].stride() != ((self.hc_mult + 1) * self.hidden_size, 1)
        ):
            return None
        from vllm_ascend.ops.triton.hy_v4_flash.engram_kernels import fused_norm_dot_gates

        return fused_norm_dot_gates(
            projections[0], hidden, self._decode_gate_key_gamma, self._decode_gate_query_gamma, *self._decode_gate_eps
        )

    def _project_decode_kv(self, x):
        weight, bias = self._decode_kv_weight, self._decode_kv_bias
        if (
            not self.use_packed_decode_projection
            or self.multi_head_embedding.tp_size != 1
            or weight is None
            or bias is None
            or x.ndim != 2
            or not x.shape[0]
            or x.shape[1] != self.total_width
            or x.dtype != weight.dtype
            or x.device != weight.device
            or not x.is_contiguous()
        ):
            return None
        projected = nn.functional.linear(x, weight, bias)
        # Key norm kernels consume row strides, so these views need no copies.
        # The final value retains its BF16 boundary before the existing FP32 cast.
        return projected.split(self.hidden_size, dim=-1)

    def _project(self, projection, x):
        result = projection(x)
        if self.multi_head_embedding.tp_size > 1:
            result = tensor_model_parallel_all_reduce(result)
        return result

    def forward(self, hidden, hashes, embedding_rows=None):
        if (
            is_decode_batch(get_flash_attention_metadata(self.metadata_layer_name))
            and hidden.device.type == "npu"
            and is_950()
            and HAS_TRITON
        ):
            return self._forward_decode(hidden, hashes, embedding_rows)
        return self._forward_prefill(hidden, hashes, embedding_rows)

    def _forward_prefill(self, hidden, hashes, embedding_rows=None):
        rows = self.multi_head_embedding(hashes) if embedding_rows is None else embedding_rows
        eps = torch.finfo(torch.float32).eps
        use_fused = (
            self._use_small_aiv
            and hidden.device.type == "npu"
            and hidden.dtype == torch.bfloat16
            and hidden.is_contiguous()
            and hidden.shape[0] > 0
            and self.hc_mult == 4
            and self.hidden_size == 3072
            and self._lookup_gamma is not None
            and self._lookup_gamma.device == hidden.device
        )
        if use_fused:
            from vllm_ascend.ops.triton.hy_v4_flash import engram_kernels

        gamma = (
            self._lookup_gamma
            if use_fused
            else torch.stack([norm.weight for norm in self.lookup_per_head_norms]).float()
        )
        local = self.multi_head_embedding
        local_hashes = hashes[:, local.head_start : local.head_end]
        # Mapped prefetch writes zeros for negative hashes while it gathers.
        x = rows if embedding_rows is not None else rows.masked_fill(local_hashes.unsqueeze(-1) < 0, 0)
        use_lookup_kernel = (
            use_fused
            and x.shape[0] >= 512
            and x.dtype == gamma.dtype == torch.float32
            and x.is_contiguous()
            and gamma.is_contiguous()
        )
        fuse_inverse = (
            use_lookup_kernel
            and x.shape[1] > 0
            and x.shape[2] == 96
            and gamma.shape == x.shape[1:]
            and not self.use_cann_inverse_rms
        )
        inverse = (
            None
            if fuse_inverse
            else _engram_inverse_rms(x, gamma[0], eps, self.use_cann_inverse_rms, layer_name=self.metadata_layer_name)
        )
        if use_lookup_kernel and (inverse is None or (inverse.dtype == torch.float32 and inverse.is_contiguous())):
            from vllm_ascend.ops.triton.hy_v4_flash.engram_kernels import apply_lookup_norm

            x = apply_lookup_norm(x, gamma, hidden.dtype, eps, inverse=inverse)
        else:
            x = (x * inverse * gamma).to(hidden.dtype)
        x = x.flatten(1)
        # Cap the batched workspace based on the current token count.
        use_batched_norm = (
            use_fused and 512 <= hidden.shape[0] <= 2048 and self._key_gamma is not None and x.dtype is torch.bfloat16
        )
        gate_scale = self.hidden_size**-0.5
        # This TP4 message range keeps the BF16 collective's tested reduction order.
        packed_projection = (
            use_fused
            and self._packed_kv_weight is not None
            and x.dtype is torch.bfloat16
            and x.is_contiguous()
            and 64 <= x.shape[0] <= 1024
        )
        if packed_projection:
            projected = nn.functional.linear(x, self._packed_kv_weight, self._packed_kv_bias)
            projected = tensor_model_parallel_all_reduce(projected)
            packed = projected.unflatten(-1, (self.hc_mult + 1, self.hidden_size))
            *packed_keys, value = packed.transpose(0, 1).contiguous().unbind(0)

        dots: tuple[Any, ...] | list[torch.Tensor]
        # Match CANN reductions for the two full Prefill scheduling buckets.
        if use_fused and x.shape[0] in (2048, 4096) and self._key_gamma is not None:
            dots = tuple(
                engram_kernels.gate_dot(
                    self._project(projection, x),
                    hidden,
                    self._key_gamma[channel],
                    self._query_gamma[channel],
                    channel,
                    eps,
                )
                for channel, projection in enumerate(self.key_projs)
            )
            value = self._project(self.value_proj, x)
            inverse = engram_kernels.gate_value_inverse(value, eps)
            return engram_kernels.engram_gate_residual(
                hidden,
                hashes,
                dots,
                self._residual_scales,
                value,
                self._pre_gamma,
                inverse,
                gate_scale,
            )

        if use_batched_norm:
            keys = (
                tuple(packed_keys)
                if packed_projection
                else tuple(self._project(projection, x) for projection in self.key_projs)
            )
            dots = engram_kernels.engram_batched_dots(keys, hidden, self._key_gamma, self._query_gamma)
        else:
            dots = []
            for channel, projection in enumerate(self.key_projs):
                key = packed_keys[channel] if packed_projection else self._project(projection, x)
                query = hidden[:, channel]
                key_norm = self.norm_key[channel]
                query_norm = self.norm_query[channel]
                if (
                    use_fused
                    and hidden.shape[0] >= 512
                    and key.dtype is torch.bfloat16
                    and key.is_contiguous()
                    and key_norm.eps is None
                    and query_norm.eps is None
                    and key_norm.weight.dtype == query_norm.weight.dtype == torch.bfloat16
                    and key_norm.weight.is_contiguous()
                    and query_norm.weight.is_contiguous()
                ):
                    dot = engram_kernels.engram_normalized_dot(key, query, key_norm.weight, query_norm.weight)
                else:
                    dot = (key_norm(key) * query_norm(query)).sum(-1)
                dots.append(dot)

        if not packed_projection:
            value = self._project(self.value_proj, x)
        simple_dots = use_fused and all(dot.dtype is torch.bfloat16 and dot.is_contiguous() for dot in dots)
        contiguous_value_norm = (
            use_fused and value.dtype == torch.bfloat16 and value.is_contiguous() and 512 <= value.shape[0] <= 4096
        )
        if contiguous_value_norm and simple_dots:
            inverse = engram_kernels.engram_value_inverse(value, eps)
            return engram_kernels.engram_gate_residual(
                hidden,
                hashes,
                dots,
                self._residual_scales,
                value,
                self._pre_gamma,
                inverse,
                gate_scale,
            )

        if use_fused:
            if simple_dots:
                gate = engram_kernels.engram_gates(dots, gate_scale)
            else:
                gate = hidden.new_empty((hidden.shape[0], self.hc_mult))
                for channel, dot in enumerate(dots):
                    engram_kernels.engram_gate_epilogue(dot, gate, channel, gate_scale)
        else:
            scaled = [dot * gate_scale for dot in dots]
            gate = torch.stack([(g.abs().clamp_min(1e-6).sqrt() * g.sign()).sigmoid() for g in scaled], dim=1)
        if contiguous_value_norm:
            inverse = engram_kernels.engram_value_inverse(value, eps)
            return engram_kernels.engram_residual(
                hidden,
                hashes,
                gate,
                self._residual_scales,
                value,
                gamma=self._pre_gamma,
                inverse=inverse,
            )
        value = value.float()
        if use_fused:
            signal = self._pre_gamma * value * (value.square().mean(-1, keepdim=True) + eps).rsqrt()
            return engram_kernels.engram_residual(hidden, hashes, gate, self._residual_scales, signal)
        gamma = self.unified_pre_gamma.float()
        inverse = _engram_inverse_rms(value, gamma, eps, self.use_cann_inverse_rms, layer_name=self.metadata_layer_name)
        signal = gamma * value * inverse
        scales = torch.stack(list(self.unified_per_hc_scales)).float()
        result = ((gate.float().unsqueeze(-1) + scales) * signal.unsqueeze(1)).to(hidden.dtype)
        return hidden + result.masked_fill((hashes < 0).all(-1)[:, None, None], 0)

    def _forward_decode(self, hidden, hashes, embedding_rows=None):
        from vllm_ascend.ops.triton.hy_v4_flash.engram_kernels import (
            fused_lookup_norm,
            fused_norm_dot_gate,
            fused_residual,
        )

        rows = self.multi_head_embedding(hashes) if embedding_rows is None else embedding_rows
        eps = torch.finfo(torch.float32).eps
        if self._decode_pack_constants is None:
            # Graph replays consume the same checkpoint-derived tensors.
            self._decode_pack_constants = (
                torch.stack([norm.weight for norm in self.lookup_per_head_norms]).float(),
                torch.stack(list(self.unified_per_hc_scales)).float(),
                self.unified_pre_gamma.detach().float(),
            )
        gamma, scales, unified_gamma = self._decode_pack_constants
        local = self.multi_head_embedding
        local_hashes = hashes[:, local.head_start : local.head_end]
        x = fused_lookup_norm(rows, local_hashes, gamma, eps, hidden.dtype).flatten(1)
        packed_projections = self._project_decode_kv(x)
        gate = self._project_decode_gates(packed_projections, hidden)
        if gate is None:
            gates = []
            for channel, projection in enumerate(self.key_projs):
                key = packed_projections[channel] if packed_projections is not None else self._project(projection, x)
                gates.append(
                    fused_norm_dot_gate(key, hidden[:, channel], self.norm_key[channel], self.norm_query[channel])
                )
            gate = torch.stack(gates, dim=1)
        value = packed_projections[-1] if packed_projections is not None else self._project(self.value_proj, x)
        value = value.float()
        inverse = _engram_inverse_rms(
            value, unified_gamma, eps, self.use_cann_inverse_rms, layer_name=self.metadata_layer_name
        )
        return fused_residual(hidden, value, unified_gamma, inverse, gate, scales, hashes)


MAX_FUSED_QUERY_LEN = 6
NUM_LAYERS = 4
pack_engram_row_hashes = engram_kernels.pack_engram_row_hashes
scatter_engram_rows = engram_kernels.scatter_engram_rows
try_gather_decode_engram_rows = engram_kernels.try_gather_decode_engram_rows
graph_logger = logger


def fused_engram_hashes(
    input_ids,
    query_start_loc,
    idx_mapping,
    num_computed_tokens,
    all_token_ids,
    token_map,
    multipliers,
    primes,
    offsets,
    pad_id,
    pad_token_id,
    visual_ids,
    output,
    *,
    num_reqs=None,
    max_query_len=MAX_FUSED_QUERY_LEN,
    rope_state=None,
    prefill_lens=None,
    packed_output=None,
):
    """Write integer-exact hashes including -1 padding in one kernel launch.

    All tensor inputs are NPU tensors. max_query_len is a host-side upper bound,
    not a device reduction; caller must ensure it covers the batch's query size.
    Output may be a noncontiguous slice of a larger capacity allocation.
    """
    nreq = idx_mapping.numel() if num_reqs is None else num_reqs
    layers, ntok, total_heads = output.shape
    depth = multipliers.shape[1] - 1
    if depth < 1 or primes.shape != (layers, depth, total_heads // depth):
        raise ValueError("Invalid Engram prime/head shape")
    if total_heads % depth or output.dtype != torch.int32:
        raise ValueError("Expected flattened int32 Engram heads")
    if query_start_loc.numel() < nreq + 1 or idx_mapping.numel() < nreq:
        raise ValueError("Insufficient request metadata")
    if max_query_len < 1 or token_map.numel() < 1:
        raise ValueError("Empty token map or invalid query bound")
    if not all(
        t.is_contiguous()
        for t in (input_ids, query_start_loc, idx_mapping, num_computed_tokens, token_map, multipliers, primes, offsets)
    ):
        raise ValueError("Engram metadata must be contiguous")
    if all_token_ids.stride(1) != 1:
        raise ValueError("Token histories need contiguous rows")
    if packed_output is not None and (
        packed_output.shape != output.shape
        or packed_output.dtype != output.dtype
        or packed_output.device != output.device
        or not packed_output.is_contiguous()
    ):
        raise ValueError("Packed hash destination must match shape/dtype/device and be contiguous")
    if layers == 0 or ntok == 0:
        return output
    linear = None
    if rope_state is not None:
        if prefill_lens is None or not prefill_lens.is_contiguous():
            raise ValueError("RoPE fusion needs contiguous device prefill lengths")
        positions = rope_state.positions
        prefill = rope_state.prefill_positions.gpu
        delta = rope_state.prefill_delta.gpu
        linear = getattr(rope_state, "prefill_linear", None)
        if positions.stride(1) != 1 or not prefill.is_contiguous() or not delta.is_contiguous():
            raise ValueError("Unsupported RoPE buffer strides")
        dims, pos_stride, prefill_stride = rope_state.num_dims, positions.stride(0), rope_state.max_model_len
    else:
        positions = prefill = delta = prefill_lens = input_ids
        dims, pos_stride, prefill_stride = 0, 0, 0
    _fused_engram_hash_kernel[(layers, nreq + 1)](
        input_ids,
        query_start_loc,
        idx_mapping,
        num_computed_tokens,
        all_token_ids,
        token_map,
        multipliers,
        primes,
        offsets,
        output,
        positions,
        prefill,
        delta,
        linear.gpu if linear is not None else None,
        prefill_lens,
        output if packed_output is None else packed_output,
        all_token_ids.stride(0),
        *output.stride(),
        nreq,
        ntok,
        token_map.numel(),
        depth,
        total_heads // depth,
        total_heads,
        max_query_len,
        pad_id,
        pad_token_id,
        tuple(visual_ids),
        triton.next_power_of_2(max_query_len * total_heads),
        triton.next_power_of_2(ntok * total_heads),
        rope_state is not None,
        triton.next_power_of_2(max_query_len),
        dims,
        pos_stride,
        prefill_stride,
        packed_output is not None,
    )
    return output


def _supports_fused_query_lengths(input_batch):
    starts = input_batch.query_start_loc_np[: input_batch.num_reqs + 1]
    return all(0 <= int(end) - int(start) <= MAX_FUSED_QUERY_LEN for start, end in zip(starts, starts[1:]))


class FlashAclGraphManager(ModelAclGraphManager):
    graphs: dict[Any, Any]

    def capture(self, model, model_state, *args, **kwargs):
        super().capture(model, model_state, *args, **kwargs)
        self._short_graphs = {}
        if not uses_decode_fusions(self.vllm_config):
            return
        layers = [
            module
            for module in model.modules()
            if getattr(module, "indexer", None) is not None and hasattr(module, "_short_indexpool_capture")
        ]
        if not layers:
            return
        self._short_limits = {layer.layer_name: (layer.indexer.budget + 1) * layer.indexer.ratio for layer in layers}
        long_graphs = self.graphs
        self.graphs = {}
        try:
            for layer in layers:
                layer._short_indexpool_capture = True
            super().capture(model, model_state, *args, **kwargs)
            self._short_graphs = self.graphs
        finally:
            self.graphs = long_graphs
            for layer in layers:
                layer._short_indexpool_capture = False

    def _init_candidates(self):
        super()._init_candidates()
        decode_graphs = [
            desc for desc in self._capture_descs.get(CUDAGraphMode.FULL, ()) if desc.uniform_token_count is not None
        ]
        self._capture_descs.clear()
        self._candidates.clear()
        if decode_graphs:
            self._capture_descs[CUDAGraphMode.FULL] = decode_graphs

    def dispatch(self, num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len=None, num_ubatches=1):
        if uniform_token_count is not None:
            desc = super().dispatch(
                num_reqs, num_tokens, uniform_token_count, num_active_loras, max_query_len, num_ubatches
            )
            if desc in self.graphs:
                return desc
        return BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
            num_ubatches=num_ubatches,
        )

    def run_fullgraph(self, desc):
        short_graph = getattr(self, "_short_graphs", {}).get(desc)
        state = self.model_runner.model_state
        if short_graph is not None and self._can_replay_short_graph(state.attn_metadata):
            original = self.graphs[desc]
            self.graphs[desc] = short_graph
            try:
                output = super().run_fullgraph(desc)
            finally:
                self.graphs[desc] = original
        else:
            output = super().run_fullgraph(desc)
        graph_logger.info_once(
            "FULL ACLGraph replay is active for HYV4 Flash target (%d requests, %d query tokens).",
            desc.num_reqs,
            desc.num_tokens,
        )
        return output

    def _updatable_graph_replay(self, desc, attn_metadata):
        graph = self.graphs[desc]
        if isinstance(graph, UpdatableGraph) and not graph.tasks and not graph.provider_sizes:
            return ModelCudaGraphManager.run_fullgraph(self, desc)
        return super()._updatable_graph_replay(desc, attn_metadata)

    def _can_replay_short_graph(self, metadata):
        if not isinstance(metadata, dict):
            return False
        # KV groups can supply different sequence lengths. Check every captured
        # sparse layer and reuse the maximum across layers sharing a group.
        maxima = {}
        for name, limit in self._short_limits.items():
            batch = metadata.get(name)
            if batch is None or not batch.seq_lens:
                return False
            key = id(batch)
            if key not in maxima:
                maxima[key] = max(batch.seq_lens)
            if maxima[key] > limit:
                return False
        return True


def has_decode_engram_mapping(embedding):
    """Retain BF16 routing and accept the target adapter's mapped INT8 tables."""
    if embedding.has_decode_bf16_mapping:
        return True
    if not getattr(embedding, "int8", False) or not getattr(embedding, "map_decode_bf16", False):
        return False
    buffers = embedding._host_buffers
    return all(getattr(buffers.get(leaf), "ptrs", None) is not None for leaf in ("weight", "scale"))


class FlashModelState(AscendModelState):
    """Own fixed graph inputs through the public ModelState preparation hooks."""

    _graph_hashes: Any
    aclgraph_manager_cls = FlashAclGraphManager

    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        self._flash_model = getattr(model, "language_model", model).model
        self._decode_optimizations = uses_decode_fusions(vllm_config) and device.type == "npu"
        self._graph_decode = False
        self._graph_hashes = None
        if model.token_lookback_depth and vllm_config.compilation_config.cudagraph_mode.has_full_cudagraphs():
            state = self._flash_model.engram_hash
            capacity = min(
                vllm_config.scheduler_config.max_num_batched_tokens,
                vllm_config.scheduler_config.max_num_seqs * vllm_config.uniform_decode_query_len,
            )
            self._graph_hashes = torch.full(
                (len(state.layout.layer_ids), capacity, state.offsets.shape[1]),
                -1,
                dtype=torch.int32,
                device=device,
            )
            self._engram_embeddings = tuple(
                self._flash_model.layers[layer - 1].engram_layer.multi_head_embedding
                for layer in state.layout.layer_ids
            )
            self._graph_rows = tuple(
                torch.zeros(
                    (capacity, embedding.head_end - embedding.head_start, embedding.dim),
                    dtype=torch.float32,
                    device=device,
                )
                for embedding in self._engram_embeddings
            )

    def can_skip_spec_cpu_length_sync(self) -> bool:
        """Use the common runner's global device-length policy for DFly."""
        return self._decode_optimizations and self._flash_model.uses_dfly

    def prepare_attn(self, input_batch, cudagraph_mode, *args, **kwargs):
        self._graph_decode = cudagraph_mode == CUDAGraphMode.FULL
        if (
            self._decode_optimizations
            and self._graph_decode
            and not getattr(input_batch, "has_prefill", True)
            and not kwargs.get("for_capture", False)
        ):
            with flash_metadata_batch():
                return super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)
        return super().prepare_attn(input_batch, cudagraph_mode, *args, **kwargs)

    def prepare_engram_dummy_inputs(self, num_reqs, num_tokens):
        if self._graph_hashes is None:
            return {}
        return {
            "prepared_engram": (
                self._graph_hashes[:, :num_tokens],
                tuple(rows[:num_tokens] for rows in self._graph_rows),
            )
        }

    def _can_fuse_rope_hash(self, input_batch):
        return (
            self._decode_optimizations
            and self._graph_decode
            and not input_batch.is_dummy
            and self._graph_hashes is not None
            and self.model.token_lookback_depth > 0
            and input_batch.num_tokens_after_padding > 0
            and self.rope_state is not None
            # Original RopeState launches once for every mapping entry, while
            # hash uses num_reqs. Fall back if those scopes differ (padding).
            and input_batch.idx_mapping.ndim == 1
            and input_batch.idx_mapping.shape[0] == input_batch.num_reqs
            and _supports_fused_query_lengths(input_batch)
        )

    def prepare_inputs(self, input_batch, req_states):
        if not self._can_fuse_rope_hash(input_batch):
            return super().prepare_inputs(input_batch, req_states)
        # Parent prepare_inputs performs only RoPE preparation followed by the
        # Engram hook. Compute both here before either result is consumed.
        model_inputs = self.prepare_engram_inputs(input_batch, req_states, rope_state=self.rope_state)
        model_inputs["positions"] = self.rope_state.get_positions(input_batch.num_tokens_after_padding)
        return model_inputs

    def prepare_engram_inputs(self, input_batch: "AscendInputBatch", req_states, *, rope_state=None):
        depth = self.model.token_lookback_depth
        if depth == 0:
            return {}
        # Decide once for the whole batch. Only the CPU path needs a compact
        # second copy of the hashes for its device-to-host transfer.
        use_uva = (
            self._graph_decode
            and not input_batch.is_dummy
            and self._decode_optimizations
            and all(has_decode_engram_mapping(embedding) for embedding in self._engram_embeddings)
        )
        if (
            self._graph_decode
            and not input_batch.is_dummy
            and self._decode_optimizations
            and (rope_state is not None or _supports_fused_query_lengths(input_batch))
        ):
            inputs = self.prepare_engram_dummy_inputs(
                input_batch.num_reqs_after_padding, input_batch.num_tokens_after_padding
            )
            hashes, rows = inputs["prepared_engram"]
            packed_hashes = None
            if (
                not use_uva
                and rows
                and all(
                    output.shape == rows[0].shape
                    and embedding.embedding.weight.device.type == "cpu"
                    and embedding.embedding.weight.dtype == torch.bfloat16
                    and not embedding.fp8
                    for embedding, output in zip(self._engram_embeddings, rows, strict=True)
                )
            ):
                # Keep graph-visible hash addresses/strides unchanged. The flat
                # staging allocation is reused, but its compact layer stride
                # follows this batch's NTOK, so .cpu() needs no Slice packing.
                storage = getattr(self, "_engram_packed_hash_storage", None)
                if storage is None:
                    storage = self._engram_packed_hash_storage = torch.empty(
                        self._graph_hashes.numel(), dtype=hashes.dtype, device=hashes.device
                    )
                packed_hashes = storage[: hashes.numel()].view(hashes.shape)
            state = self._flash_model.engram_hash
            if state.layout.lookup_table is None:
                raise ValueError("Missing checkpoint Engram token map")
            fused_engram_hashes(
                input_batch.input_ids,
                input_batch.query_start_loc,
                input_batch.idx_mapping,
                req_states.num_computed_tokens.gpu,
                req_states.all_token_ids.gpu,
                state.token_map,
                state.multipliers,
                state.primes,
                state.offsets,
                state.pad_id,
                state.layout.pad_token_id,
                state.visual_token_ids,
                hashes,
                num_reqs=input_batch.num_reqs,
                rope_state=rope_state,
                prefill_lens=req_states.prefill_len.gpu,
                packed_output=packed_hashes,
            )
            self._prepare_engram_rows(hashes, rows, use_uva=use_uva, packed_hashes=packed_hashes)
            return inputs
        history = torch.empty((input_batch.num_reqs, depth), dtype=torch.int32, device=self.device)
        if input_batch.is_dummy:
            history.fill_(-1)
        elif input_batch.num_reqs:
            all_token_ids = req_states.all_token_ids.gpu
            _gather_lookback_kernel[(input_batch.num_reqs,)](
                history,
                input_batch.idx_mapping,
                req_states.num_computed_tokens.gpu,
                all_token_ids,
                all_token_ids.stride(0),
                input_batch.num_reqs,
                DEPTH=depth,
                BLOCK_DEPTH=triton.next_power_of_2(depth),
            )
        if self._graph_decode:
            num_tokens = input_batch.num_tokens_after_padding
            inputs = self.prepare_engram_dummy_inputs(input_batch.num_reqs_after_padding, num_tokens)
            hashes, rows = inputs["prepared_engram"]
            if input_batch.is_dummy:
                hashes.fill_(-1)
                for output in rows:
                    output.zero_()
            else:
                self._flash_model.engram_hash.prepare_batch_hashes(
                    input_batch.input_ids,
                    history,
                    input_batch.query_start_loc_np[: input_batch.num_reqs + 1],
                    hashes,
                    # Views of the executor's fixed _graph_hashes allocation;
                    # dynamic model-forward outputs must not enter this cache.
                    use_graph=True,
                )
                self._prepare_engram_rows(hashes, rows, use_uva=use_uva)
            return inputs
        return {"lookback_token_ids": history}

    def _prepare_engram_rows(self, hashes, rows, *, use_uva, packed_hashes=None):
        embeddings = self._engram_embeddings
        if use_uva and rows:
            if (
                len(embeddings) == NUM_LAYERS
                and all(
                    not getattr(e, "int8", False)
                    and e.tp_size == 1
                    and e.head_start == e.vocab_start == 0
                    and e.head_end == hashes.shape[2]
                    for e in embeddings
                )
                and try_gather_decode_engram_rows(
                    hashes,
                    tuple(e._host_weight_ptrs for e in embeddings),
                    tuple(e.vocab_end for e in embeddings),
                    rows,
                )
            ):
                logger.info_once("HYV4 Decode uses fused four-layer read-only BF16 Engram UVA lookup")
                return
            for embedding, layer_hashes, output in zip(embeddings, hashes, rows, strict=True):
                embedding.prefetch_rows(layer_hashes, out=output)
            logger.info_once("HYV4 Decode uses mapped NPU Engram lookup")
            return
        if rows and all(
            output.shape == rows[0].shape
            and embedding.embedding.weight.device.type == "cpu"
            and embedding.embedding.weight.dtype == torch.bfloat16
            and not embedding.fp8
            for embedding, output in zip(embeddings, rows, strict=True)
        ):
            # Each layer keeps its existing shard and clamp rules. Transfer the
            # hashes and native BF16 rows together to avoid per-layer barriers.
            if packed_hashes is not None:
                if (
                    packed_hashes.shape != hashes.shape
                    or packed_hashes.dtype != hashes.dtype
                    or packed_hashes.device != hashes.device
                    or not packed_hashes.is_contiguous()
                ):
                    raise ValueError("Invalid packed Engram hash staging view")
                host_hashes = packed_hashes.cpu()
            else:
                host_hashes = hashes.cpu()
            host_rows = [
                embedding.gather_rows(layer_hashes)[0]
                for embedding, layer_hashes in zip(embeddings, host_hashes, strict=True)
            ]
            device_rows = torch.stack(host_rows).to(hashes.device)
            fused_rows = False
            if self._decode_optimizations:
                fused_rows = scatter_engram_rows(device_rows, rows)
            if not fused_rows:
                for output, layer_rows in zip(rows, device_rows, strict=True):
                    output.copy_(layer_rows)
            logger.info_once("HYV4 Decode batches CPU-offloaded BF16 Engram lookups")
            return

        for embedding, layer_hashes, output in zip(embeddings, hashes, rows, strict=True):
            output.copy_(embedding(layer_hashes))
