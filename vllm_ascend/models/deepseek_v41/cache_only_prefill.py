# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.v1.outputs import AsyncModelRunnerOutput, ModelRunnerOutput

from vllm_ascend.models.deepseek_v41.engram.model_state import EngramModelState

if TYPE_CHECKING:
    from vllm.compilation.cuda_graph import CUDAGraphStat
    from vllm.distributed.kv_transfer.kv_connector.base import KVConnectorBaseType
    from vllm.v1.outputs import ECConnectorOutput, KVConnectorOutput


class _CacheOnlyPrefillOutput(AsyncModelRunnerOutput):
    """Delay the host result until the P rank's KV writes are visible."""

    def __init__(self, output: ModelRunnerOutput, device: torch.device):
        self._output = output
        self._kv_ready = torch.npu.Event(blocking=True)
        self._kv_ready.record(torch.npu.current_stream(device))

    def get_output(self) -> ModelRunnerOutput:
        self._kv_ready.synchronize()
        return self._output

    def get_kv_connector_output(self) -> KVConnectorOutput | None:
        return self._output.kv_connector_output


class DeepseekV41CacheOnlyModelState(EngramModelState):
    """Build the zero-token result for a dedicated DeepSeek V4.1 producer."""

    returns_prefill_output = True

    def dummy_sampler_run(self, sampler, hidden_states: torch.Tensor) -> bool:
        # Cache-only producers do not use the LM head or sampler.
        return True

    def validate_prefill_output_connector(self, connector: KVConnectorBaseType | None) -> None:
        if not getattr(connector, "supports_dsv41_encoder_only_prefill", False):
            raise ValueError("Encoder-only prefill requires a KV connector with zero-output completion support.")

    def make_prefill_output(
        self,
        req_ids: list[str],
        *,
        kv_connector_output: KVConnectorOutput | None,
        ec_connector_output: ECConnectorOutput | None,
        cudagraph_stats: CUDAGraphStat | None,
    ) -> AsyncModelRunnerOutput:
        output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=[[] for _ in req_ids],
            kv_connector_output=kv_connector_output,
            ec_connector_output=ec_connector_output,
            cudagraph_stats=cudagraph_stats,
        )
        return _CacheOnlyPrefillOutput(output, self.device)
