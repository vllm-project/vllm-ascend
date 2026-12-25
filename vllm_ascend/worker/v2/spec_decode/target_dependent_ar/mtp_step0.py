# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in GLM MTP Step 0 diagnostics for full ACL graph replay."""

import logging
from collections import deque
from collections.abc import Callable
from statistics import median
from typing import Any

import torch
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from vllm_ascend.logger import init_logger_ascend

logger = init_logger_ascend(__name__)

_WARMUP_REPLAYS = 16
_WINDOW = 64
_MAX_PENDING = 8


class MTPStep0Diagnostics:
    """Keep observations on the graph manager that owns the captured descriptors."""

    @classmethod
    def for_prefill(cls, speculator):
        if speculator is None or not logger.isEnabledFor(logging.DEBUG):
            return None
        if not torch.distributed.is_initialized() or torch.distributed.get_rank() != 0:
            return None
        predictor = getattr(speculator.model, "model", None)
        layers = getattr(predictor, "_mtp_layers", None)
        if not layers or not hasattr(layers[0], "mtp_block"):
            logger.info("MTP Step 0 diagnostics skipped: no supported MTP block found.")
            return None
        logger.info("MTP Step 0 diagnostics enabled on rank 0 for FULL graph replay.")
        return cls(predictor)

    def __init__(self, predictor):
        self.predictor = predictor
        self.shapes: dict[BatchExecutionDescriptor, tuple[int, int, bool]] = {}
        self.counts: dict[tuple, int] = {}
        self.samples: dict[tuple, list[float]] = {}
        self.pending: deque[tuple[tuple, Any, Any]] = deque()
        self.free: list[tuple[Any, Any]] = []

    def capture(self, desc: BatchExecutionDescriptor, forward: Callable[[], Any]) -> Any:
        # Hooks exist only while recording this descriptor. No device tensor is retained.
        block = self.predictor._mtp_layers[0].mtp_block
        rows = {}

        def before_block(module, args, kwargs):
            rows["selected"] = kwargs.get("mtp_rows") is not None

        def after_attention(module, args, output):
            rows["attention"] = output.shape[0]

        def before_moe(module, args):
            rows["moe"] = args[0].shape[0]

        selection = block.register_forward_pre_hook(before_block, with_kwargs=True)
        attention = block.self_attn.register_forward_hook(after_attention)
        moe = block.mlp.register_forward_pre_hook(before_moe)
        try:
            result = forward()
        finally:
            selection.remove()
            moe.remove()
            attention.remove()
        if "attention" not in rows or "moe" not in rows:
            logger.warning("MTP Step 0 capture: unavailable row counts for %s.", desc)
            return result
        pruned = rows.get("selected", False) and rows["moe"] < rows["attention"]
        self.shapes[desc] = (rows["attention"], rows["moe"], pruned)
        logger.info(
            "MTP Step 0 capture: graph_tokens=%d graph_requests=%s attention_rows=%d moe_rows=%d pruning=%s",
            desc.num_tokens,
            desc.num_reqs,
            rows["attention"],
            rows["moe"],
            "active" if pruned else "inactive",
        )
        return result

    def _collect(self) -> None:
        # Never block the worker waiting for an in-flight event.
        while self.pending and self.pending[0][2].query():
            key, start, end = self.pending.popleft()
            elapsed_us = start.elapsed_time(end) * 1000
            self.free.append((start, end))
            samples = self.samples.setdefault(key, [])
            samples.append(elapsed_us)
            if len(samples) == _WINDOW:
                desc, requests, tokens = key
                attention, moe, pruned = self.shapes[desc]
                logger.info(
                    "MTP Step 0 replay: mode=FULL requests=%d tokens=%d graph_tokens=%d "
                    "attention_rows=%d moe_rows=%d pruning=%s replays=%d samples=%d "
                    "median_us=%.3f mean_us=%.3f",
                    requests,
                    tokens,
                    desc.num_tokens,
                    attention,
                    moe,
                    "active" if pruned else "inactive",
                    self.counts[key],
                    len(samples),
                    median(samples),
                    sum(samples) / len(samples),
                )
                samples.clear()

    def replay(self, desc, batch, run: Callable) -> Any:
        self._collect()
        if desc not in self.shapes:
            return run(desc)
        key = (desc, batch.num_reqs, batch.num_tokens)
        count = self.counts.get(key, 0) + 1
        self.counts[key] = count
        if count == 1:
            attention, moe, pruned = self.shapes[desc]
            logger.info(
                "MTP Step 0 first replay: mode=FULL requests=%d tokens=%d graph_tokens=%d "
                "attention_rows=%d moe_rows=%d pruning=%s warmup_replays=%d",
                batch.num_reqs,
                batch.num_tokens,
                desc.num_tokens,
                attention,
                moe,
                "active" if pruned else "inactive",
                _WARMUP_REPLAYS,
            )
        if count <= _WARMUP_REPLAYS or len(self.pending) >= _MAX_PENDING:
            return run(desc)
        if self.free:
            start, end = self.free.pop()
        else:
            start = torch.npu.Event(enable_timing=True)
            end = torch.npu.Event(enable_timing=True)
        start.record()
        result = run(desc)
        end.record()
        self.pending.append((key, start, end))
        return result
