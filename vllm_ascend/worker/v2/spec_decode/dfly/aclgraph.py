# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor, CreateForwardFn, CudaGraphManager

from vllm_ascend.ops.vocab_parallel_embedding import supports_draft_vocab_dp_graph
from vllm_ascend.worker.v2.aclgraph_utils import AscendGraphManagerMixin
from vllm_ascend.worker.v2.spec_decode.lmhead_tp_utils import draft_vocab_graph_context
from vllm_ascend.worker.v2.utils import communicator_switch

if TYPE_CHECKING:
    from .speculator import AscendFlashDFlySpeculator


class DFlyAclGraphManager(AscendGraphManagerMixin, CudaGraphManager):
    @staticmethod
    def supports_dp_graph(speculator: "AscendFlashDFlySpeculator") -> bool:
        # HY4 validates PP/PCP/DCP and matching draft/target TP at model setup.
        # Only the shared vocabulary may communicate across DP during replay.
        return speculator.speculative_config.draft_parallel_config.tensor_parallel_size == 1 and (
            supports_draft_vocab_dp_graph(speculator.target.model.embed_tokens, speculator.target.lm_head)
        )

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

    def capture(
        self,
        create_forward_fn: CreateForwardFn,
        progress_bar_desc: str = "Capturing HYV4 DFly ACLGraphs",
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        with communicator_switch(), draft_vocab_graph_context():
            if stream is None and self.speculator.requires_dp_vocab_sync():
                stream = torch.npu.Stream(device=self.device)
            super().capture(create_forward_fn, progress_bar_desc=progress_bar_desc, stream=stream)

    def _capture_stream(self, desc: BatchExecutionDescriptor) -> torch.cuda.Stream:
        # Vocab collectives must capture on the graph manager's explicit stream.
        if desc.num_ubatches == 1 and self.capture_stream is not None:
            return self.capture_stream
        return super()._capture_stream(desc)
