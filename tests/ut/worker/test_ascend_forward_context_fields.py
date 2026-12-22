# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm_ascend.ascend_forward_context import _FORWARD_CONTEXT_FIELDS


def test_input_ids_propagated():
    assert "input_ids" in _FORWARD_CONTEXT_FIELDS
