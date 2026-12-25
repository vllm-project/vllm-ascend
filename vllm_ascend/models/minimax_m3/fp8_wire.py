# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Compact FP4 transfer buffers for MiniMax M3 layers with native FP8 prefill."""

import torch
from vllm.logger import logger

from vllm_ascend.ops.triton.msa.minimax_fp8_wire import pack_wire
from vllm_ascend.ops.triton.msa.msa_m3_compact_a8c4_cache import (
    A8C4_HEAD_DIM,
    A8C4_PACKED_BYTES_PER_HEAD,
    A8C4_TOKENS_PER_PAGE,
    COMPACT_A8C4_PHYSICAL_HEAD_SIZE,
    compact_a8c4_cache_views,
)

from .fp8_wire_cache import fp8_bnbd_views

WIRE_PAGE_BYTES = A8C4_TOKENS_PER_PAGE * COMPACT_A8C4_PHYSICAL_HEAD_SIZE
WIRE_DATA_BYTES = A8C4_TOKENS_PER_PAGE * A8C4_PACKED_BYTES_PER_HEAD


def wire_shape(capacity: int) -> tuple[int, ...]:
    # Match the decode page order so V2 can read adjacent K/V components in one range.
    return (capacity, 2, A8C4_TOKENS_PER_PAGE, 1, COMPACT_A8C4_PHYSICAL_HEAD_SIZE)


def head_transfer_views(worker, kv_caches):
    """Expose head-contiguous slices while preserving physical page strides and cache owners."""
    context = worker.vllm_config.compilation_config.static_forward_context
    view = kv_caches.copy()
    for name, planes in kv_caches.items():
        layer = context.get(name)
        fmt = getattr(layer, "main_kv_cache_format", None)
        if getattr(layer, "c4_wire", None) is not None or fmt == "a8c4":
            # D stores all heads' codes before all heads' scales in each K/V page.
            if len(planes) != 2 or any(t.dtype not in (torch.uint8, torch.float8_e4m3fn) for t in planes):
                raise ValueError(f"MiniMax incompatible compact layout for {name}")
            k, v = compact_a8c4_cache_views(tuple(t.view(torch.float8_e4m3fn) for t in planes))
            view[name] = [*k, *v]
        elif fmt in ("fp8_fallback", "fp8_bnbd"):
            if fmt == "fp8_fallback" and planes[0].shape[2] != 1:
                raise ValueError("MiniMax FP8 prefill requires one KV head per rank")
            view[name] = list(fp8_bnbd_views(planes))
    return view


class WireWriter:
    """Pack selected layers on one stream per worker and join it before publishing the step."""

    def __init__(self, layers):
        self.layers = layers
        self.stream = torch.npu.Stream()
        self.metadata = None
        self.plan = None
        self.written_layers = set()
        self.steps = 0

    @classmethod
    def prepare(cls, worker, capacity, kv_caches):
        """Build a shallow registration view, keeping compute and store bindings intact."""
        config = worker.kv_cache_config
        if len(config.kv_cache_groups) != 1 or worker.block_size != A8C4_TOKENS_PER_PAGE:
            raise ValueError("MiniMax wire mode expects a single 128-token group")
        context = worker.vllm_config.compilation_config.static_forward_context
        layers = {}
        view = kv_caches.copy()
        for name, native in kv_caches.items():
            buffer = getattr(context.get(name), "c4_wire", None)
            if buffer is None:
                continue
            if (
                buffer.device.type != "npu"
                or buffer.dtype != torch.uint8
                or buffer.shape != wire_shape(capacity)
                or not buffer.is_contiguous()
                or not isinstance(native, (list, tuple))
                or len(native) != 2
                or any(
                    plane.shape != (config.num_blocks, A8C4_TOKENS_PER_PAGE, 1, A8C4_HEAD_DIM)
                    or plane.dtype != torch.float8_e4m3fn
                    or plane.device != buffer.device
                    for plane in native
                )
            ):
                raise ValueError(f"MiniMax incompatible P layout for {name}")
            layers[name] = buffer
            view[name] = [buffer[:, 0], buffer[:, 1]]
        if not layers:
            raise ValueError("No MiniMax wire layers registered")
        logger.info("FP8_WIRE_READY layers=%s slots=%d", list(layers), capacity)
        return cls(layers), view

    def finalize_layout(self, metadata, *, split_heads=False):
        """Normalize page-table semantics before vLLM fetches the producer handshake."""
        if metadata is None or not self.layers.keys() <= set(metadata.layer_names):
            raise ValueError("Missing MiniMax wire layers in the transfer handshake")
        lengths = [WIRE_DATA_BYTES, WIRE_PAGE_BYTES - WIRE_DATA_BYTES] * 2 if split_heads else [WIRE_PAGE_BYTES] * 2
        # All views advance by one interleaved K/V slot, even when codes and scales are split.
        strides = [2 * WIRE_PAGE_BYTES] * len(lengths)
        for index, name in enumerate(metadata.layer_names):
            if name not in self.layers:
                continue
            if metadata.block_lens[index] != lengths or metadata.block_strides[index] != strides:
                raise ValueError(f"MiniMax incompatible transfer page for {name}")
            # The slot count differs from num_blocks, but both tables use
            # exactly 128 tokens per page. Group 1 indexes the compact slots.
            metadata.block_size_scales[index] = [1] * len(lengths)
            metadata.group_indices[index] = 1

    def save(self, metadata, layer_name, cache):
        rows = getattr(metadata, "transfer_plan", None)
        if layer_name not in self.layers or not rows:
            return
        current = torch.npu.current_stream()
        if self.metadata is not metadata:
            if self.plan is not None:
                raise RuntimeError("Unfinished MiniMax C4 send batch")
            self.metadata = metadata
            self.written_layers.clear()
            host_plan = torch.tensor(rows, device="cpu", dtype=torch.int32, pin_memory=True)
            self.plan = host_plan.to(cache[0].device, non_blocking=True)
            self.plan.record_stream(self.stream)
        if layer_name in self.written_layers:
            raise RuntimeError("Repeated MiniMax C4 write in one step")
        self.written_layers.add(layer_name)
        self.stream.wait_stream(current)
        with torch.npu.stream(self.stream):
            pack_wire(cache[0], cache[1], self.layers[layer_name], self.plan)
        if len(self.written_layers) == len(self.layers):
            current.wait_stream(self.stream)
            self.plan = None
            self.steps += 1
            if self.steps <= 2 or self.steps % 100 == 0:
                logger.info("FP8_WIRE_PACK steps=%s layers=%s pages=%s", self.steps, len(self.layers), len(rows))

    def finish(self, metadata):
        if self.plan is not None or (getattr(metadata, "transfer_plan", None) and self.metadata is not metadata):
            raise RuntimeError("MiniMax P did not fill every advertised C4 layer")
