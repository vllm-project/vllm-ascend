# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CreateForwardFn, CudaGraphManager

from vllm_ascend.worker.v2.aclgraph_utils import model_capture_wrapper
from vllm_ascend.worker.v2.utils import communicator_switch

if TYPE_CHECKING:
    from .speculator import AscendFlashDFlySpeculator


class DFlyAclGraphManager(CudaGraphManager):
    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        cudagraph_mode: CUDAGraphMode,
        decode_query_lens: Mapping[int, int],
        speculator: "AscendFlashDFlySpeculator",
        *,
        decode_request_sizes: Sequence[int],
    ):
        super().__init__(
            vllm_config,
            device,
            cudagraph_mode,
            decode_query_lens,
            decode_request_sizes=decode_request_sizes,
        )
        self.speculator = speculator
        # Keep target-derived hidden and top-k storage independent of draft outputs.
        self.pool = torch.npu.graph_pool_handle()

    def capture(
        self,
        create_forward_fn: CreateForwardFn,
        progress_bar_desc: str = "Capturing HYV4 DFly ACLGraphs",
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        with communicator_switch(), model_capture_wrapper(self.speculator, False):
            if stream is None and self.speculator._requires_dp_vocab_sync():
                stream = torch.npu.Stream(device=self.device)
            super().capture(create_forward_fn, progress_bar_desc=progress_bar_desc, stream=stream)

    def _capture_stream(self, desc: BatchExecutionDescriptor) -> torch.cuda.Stream:
        # Vocab collectives must capture on the graph manager's explicit stream.
        if desc.num_ubatches == 1 and self.capture_stream is not None:
            return self.capture_stream
        return super()._capture_stream(desc)
