# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

import torch
from vllm.distributed import get_pcp_group
from vllm.distributed.kv_transfer.kv_connector.v1.example_hidden_states_connector import ExampleHiddenStatesConnector


class AscendExampleHiddenStatesConnector(ExampleHiddenStatesConnector):
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        super().register_kv_caches(kv_caches)
        if self._vllm_config.parallel_config.prefill_context_parallel_size > 1:
            # The scheduler expects one finished-sending notification. Each
            # PCP group has its own TP rank zero.
            self._is_tp_rank_zero = self._is_tp_rank_zero and get_pcp_group().rank_in_group == 0
