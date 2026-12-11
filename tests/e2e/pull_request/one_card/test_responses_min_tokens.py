# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project

import openai
import pytest
from vllm.utils.network_utils import get_open_port

from tests.e2e.conftest import RemoteOpenAIServer, wait_until_npu_memory_free


@pytest.mark.e2e_model("Qwen/Qwen3-0.6B")
@wait_until_npu_memory_free()
def test_responses_min_tokens():
    model = "Qwen/Qwen3-0.6B"
    port = get_open_port()
    args = ["--enforce-eager", "--max-model-len", "512", "--port", str(port)]
    with (
        RemoteOpenAIServer(model, args, server_host="127.0.0.1", server_port=port, auto_port=False) as server,
        server.get_client() as client,
    ):
        request = dict(model=model, input="Hello", max_output_tokens=1, store=False)
        response = client.responses.create(**request, extra_body={"min_tokens": 1})
        assert response.usage.output_tokens == 1

        with pytest.raises(openai.BadRequestError, match="min_tokens must be less than or equal to max_tokens=1"):
            client.responses.create(**request, extra_body={"min_tokens": 2})
