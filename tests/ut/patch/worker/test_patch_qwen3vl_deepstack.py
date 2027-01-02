# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch
from vllm.config import set_current_vllm_config
from vllm.distributed import parallel_state
from vllm.model_executor.models import qwen3_moe
from vllm.model_executor.models.qwen3_vl_moe import Qwen3MoeLLMModel, Qwen3VLMoeForConditionalGeneration
from vllm.model_executor.models.utils import sequence_parallel_chunk_impl


class TestQwen3VLDeepStack(TestCase):
    def test_moe_sequence_parallel_preserves_deepstack_token_order(self):
        config = SimpleNamespace(parallel_config=SimpleNamespace(use_sequence_parallel_moe=True))
        pp = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        # Both ranks have identical text inputs. Only the visual rows distinguish tokens.
        tp = SimpleNamespace(
            world_size=2,
            rank_in_group=1,
            all_gather=lambda input_, dim=-1: torch.cat((input_, input_), dim=dim),
        )
        visual = torch.arange(8, dtype=torch.float32).view(4, 2)
        model = SimpleNamespace(deepstack_num_level=1, deepstack_input_embeds=[visual])
        moe = SimpleNamespace(is_sequence_parallel=True, experts=lambda hidden_states, router_logits: hidden_states)
        llm = SimpleNamespace(
            start_layer=0,
            end_layer=1,
            layers=[lambda _, x, residual: (qwen3_moe.Qwen3MoeSparseMoeBlock.forward(moe, x), residual)],
            _maybe_add_hidden_state=lambda states, *_: states,
            norm=lambda x, residual: (x, residual),
        )
        with (
            set_current_vllm_config(config),
            patch.object(parallel_state, "_TP", tp),
            patch.object(parallel_state, "_PP", pp),
            patch.object(qwen3_moe, "sequence_parallel_chunk", sequence_parallel_chunk_impl),
        ):
            for n in (4, 2):
                with self.subTest(num_tokens=n):
                    deepstack = Qwen3VLMoeForConditionalGeneration._get_deepstack_input_embeds(model, n)
                    hidden = torch.ones_like(visual[:n])
                    result = Qwen3MoeLLMModel.forward(
                        llm, None, torch.arange(n), inputs_embeds=hidden, deepstack_input_embeds=deepstack
                    )
                    torch.testing.assert_close(result, hidden + visual[:n])
