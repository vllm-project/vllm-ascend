# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from functools import partial
from unittest.mock import MagicMock, patch

import torch
from vllm.model_executor.models.qwen3_vl import Qwen3VLForConditionalGeneration

from vllm_ascend.utils import vllm_version_is


class TestXliteWrapper(unittest.TestCase):
    def test_deepstack_cleanup_after_forward(self):
        with patch.dict(sys.modules, {"xlite._C": MagicMock(Model=object, ModelConfig=object)}):
            import vllm_ascend.xlite.xlite as xlite

        wrapper = MagicMock(max_tokens=4, _is_dummy_batch=False, aux_hidden_state_layers=[])
        wrapper._common_attn_metadata.return_value.num_actual_tokens = 2
        model = wrapper.npu_runnable
        scratch = torch.ones(2, 4)
        model.deepstack_input_embeds = [scratch]
        model.deepstack_num_level = 1
        model.deepstack_input_embeds_num_tokens = 2
        model._clear_deepstack_input_embeds = partial(
            Qwen3VLForConditionalGeneration._clear_deepstack_input_embeds, model
        )
        with (
            patch.object(xlite, "get_forward_context"),
            patch.object(xlite, "_EXTRA_CTX", max_tokens_across_dp=2),
            patch.object(torch, "npu", create=True),
        ):
            xlite.XliteWrapper.__call__(wrapper, None, torch.arange(2), inputs_embeds=torch.ones(2, 4))

        forwarded = wrapper.xlite_model.forward_with_inputs_embeds_v2.call_args.kwargs["deepstack_input"]
        self.assertEqual(forwarded[0].data_ptr(), scratch.data_ptr())
        expected = torch.zeros_like(scratch) if vllm_version_is("0.35.0") else torch.ones_like(scratch)
        torch.testing.assert_close(scratch, expected)
