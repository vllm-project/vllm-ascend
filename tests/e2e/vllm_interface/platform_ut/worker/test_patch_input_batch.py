# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Symbol-existence sentinel for ``vllm_ascend/patch/worker/patch_input_batch.py``.

That patch replaces ``InputBatch`` in two upstream namespaces::

    cudagraph_utils.InputBatch = AscendInputBatch
    model_runner.InputBatch = AscendInputBatch

Dead-patch failure mode: if upstream renames or moves ``InputBatch`` out of
either namespace, the assignment silently creates a dead attribute instead of
raising, and the Ascend input batch is never used. These tests pin that
upstream still exposes ``InputBatch`` in both namespaces, plus the definition
module ``vllm.v1.worker.gpu.input_batch`` (which the patch does not modify).

Only upstream modules are imported here -- never the patch itself -- because
importing the patch would perform the assignment and mask an upstream removal.
"""

import pytest
from vllm.v1.worker.gpu import cudagraph_utils, model_runner
from vllm.v1.worker.gpu import input_batch as _upstream_input_batch

pytestmark = pytest.mark.cpu_test


def test_upstream_defines_input_batch_class():
    assert hasattr(_upstream_input_batch, "InputBatch"), (
        "upstream vllm.v1.worker.gpu.input_batch no longer defines InputBatch; "
        "patch_input_batch imports would break"
    )


def test_cudagraph_utils_exposes_input_batch():
    assert hasattr(cudagraph_utils, "InputBatch"), (
        "upstream cudagraph_utils no longer exposes InputBatch; patch_input_batch replacement would be dead"
    )


def test_model_runner_exposes_input_batch():
    assert hasattr(model_runner, "InputBatch"), (
        "upstream model_runner no longer exposes InputBatch; patch_input_batch replacement would be dead"
    )