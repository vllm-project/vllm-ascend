# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Local experiment for rebinding the original FIA graph kernel's KV lengths."""

from contextvars import ContextVar
from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING

import torch
import torch_npu
from vllm.logger import logger

if TYPE_CHECKING:
    from vllm_ascend.compilation.updatable_graph import GraphUpdateTask

_native: ModuleType | None
try:
    _native = import_module("vllm_ascend._experimental_fia_replay")
except ImportError:
    _native = None

CAPTURE_FIA_REPLAY: ContextVar[bool] = ContextVar("capture_fia_replay", default=False)


def available() -> bool:
    return _native is not None


def captured_model(stream: torch.npu.Stream) -> int:
    if _native is None or not CAPTURE_FIA_REPLAY.get():
        return 0
    return _native.capture_model(stream.npu_stream)


@dataclass(slots=True)
class FIAReplay:
    layer_name: str
    block_table: torch.Tensor
    lengths: torch.Tensor
    launch_args: torch.Tensor

    @classmethod
    def bind(cls, model: int, tasks: list["GraphUpdateTask"]) -> "FIAReplay | None":
        if _native is None or not tasks:
            return None
        fia_operation = torch_npu.npu_fused_infer_attention_score.out
        first_task = tasks[0]
        layer_name = getattr(first_task.provider, "layer_name", None)
        if first_task.operation != fia_operation or not isinstance(layer_name, str):
            return None
        first = first_task.kwargs
        table = first.get("block_table")
        lengths = first.get("actual_seq_lengths_kv")
        if table is None or not lengths or table.shape[0] != len(lengths):
            return None

        query_outputs = []
        for task in tasks:
            kwargs = task.kwargs
            if (
                task.operation != fia_operation
                or kwargs["input_layout"] != "TND"
                or kwargs["sparse_mode"] != 0
                or kwargs["query"].dtype != torch.bfloat16
                or kwargs["query"].shape[0] != len(lengths)
                or kwargs["actual_seq_lengths_kv"] != lengths
                or kwargs["block_table"] is None
                or kwargs["block_table"].data_ptr() != table.data_ptr()
            ):
                return None
            query_outputs.append((kwargs["query"].data_ptr(), kwargs["out"][0].data_ptr()))

        shared_lengths = torch.empty(len(lengths), dtype=torch.int64, device=table.device)
        # The launch payload packs both query and KV length arrays, one entry per
        # request. Scale the per-task storage with the captured batch.
        lengths_bytes = 2 * len(lengths) * shared_lengths.element_size()
        args_stride = _native.ARGS_CAPACITY + ((lengths_bytes + 31) // 32) * 32
        launch_args = torch.empty((len(tasks), args_stride), dtype=torch.uint8, device=table.device)
        if not _native.bind_lengths(
            model,
            query_outputs,
            table.data_ptr(),
            lengths,
            shared_lengths.data_ptr(),
            launch_args.data_ptr(),
            args_stride,
        ):
            logger.debug("FIA capture did not match the experimental ACL Graph ABI.")
            return None
        logger.info("Bound %d captured FIA kernels to one device KV length buffer.", len(tasks))
        return cls(layer_name, table, shared_lengths, launch_args)

    def prepare(self, attn_metadata) -> None:
        metadata = attn_metadata.get(self.layer_name) if attn_metadata is not None else None
        if metadata is None:
            raise RuntimeError(f"Missing FIA replay metadata for layer {self.layer_name}.")
        block_table = metadata.block_tables
        seq_lens = metadata.seq_lens_gpu
        if (
            metadata.max_query_len != 1
            or block_table is None
            or seq_lens is None
            or block_table.data_ptr() != self.block_table.data_ptr()
            or seq_lens.shape != self.lengths.shape
        ):
            raise RuntimeError("Shared FIA graph replay requires the captured single-token batch shape.")
        # The runner provides int32 lengths, and the captured FIA kernel reads int64.
        # copy_ converts directly into the fixed-address buffer on the replay stream.
        self.lengths.copy_(seq_lens, non_blocking=True)
