# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check example launch and checkpoint hashing without starting a server."""

import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

EXAMPLES = Path(__file__).resolve().parents[4] / "examples" / "rl"


@pytest.mark.parametrize("existing", [None, "", "/existing"])
def test_worker_search_path(monkeypatch, existing):
    serve = runpy.run_path(str(EXAMPLES / "rdt_hixl_vllm_serve.py"))
    monkeypatch.setenv("RDT_CHECKPOINT_VERIFY_DIR", "/verify")
    monkeypatch.delenv("PYTHONPATH", raising=False)
    if existing is not None:
        monkeypatch.setenv("PYTHONPATH", existing)
    monkeypatch.setattr(serve["ray"], "is_initialized", lambda: False)
    popen = MagicMock()
    monkeypatch.setattr(serve["subprocess"], "Popen", popen)
    serve["launch_vllm_serve"]("model")
    args = popen.call_args.args[0]
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert json.loads(args[args.index("--weight-transfer-config") + 1])["backend"] == "sharded_rdt_hixl"
    paths = popen.call_args.kwargs["env"]["PYTHONPATH"].split(os.pathsep)
    assert paths == [str(EXAMPLES)] + ([existing] if existing else [])


def test_digest_noncontiguous_bfloat16(monkeypatch):
    monkeypatch.setitem(sys.modules, "vllm_ascend.worker.worker", SimpleNamespace(NPUWorker=object))
    worker = runpy.run_path(str(EXAMPLES / "rdt_hixl_checkpoint_worker.py"))
    param = torch.arange(6, dtype=torch.bfloat16).reshape(2, 3).T
    expected = torch.tensor([0, 3, 1, 4, 2, 5], dtype=torch.bfloat16).view(torch.uint8)
    assert worker["_digest"](param) == hashlib.sha256(bytes(expected.tolist())).hexdigest()
