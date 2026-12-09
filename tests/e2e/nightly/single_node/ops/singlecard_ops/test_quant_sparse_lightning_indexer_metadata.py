# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check real C++ dispatcher registration without allocating NPU tensors.

Run against a rebuilt plugin. A subprocess turns a native registration abort
into a pytest failure instead of terminating the entire test worker.
"""

import importlib.util
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest


def _check_native_dispatch(fake):
    import torch
    import torch_npu  # noqa: F401
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    # Load the actual library's static registrations without importing the
    # plugin's unrelated Python platform initialization path.
    package = importlib.util.find_spec("vllm_ascend")
    assert package is not None and package.submodule_search_locations
    libraries = [
        library
        for directory in package.submodule_search_locations
        for library in Path(directory).glob("vllm_ascend_C*.so")
    ]
    assert len(libraries) == 1, libraries
    torch.ops.load_library(str(libraries[0]))

    op = torch.ops._C_ascend.npu_quant_sparse_lightning_indexer_metadata
    assert len(op.default._schema.arguments) == 18

    device = "cpu" if fake else "meta"
    with FakeTensorMode() if fake else nullcontext():
        starts = torch.empty(2, device=device, dtype=torch.int32)
        lengths = torch.empty(1, device=device, dtype=torch.int32)
        candidate_lengths = torch.empty(3, 1, device=device, dtype=torch.int32)
        sparse_metadata = op(
            32,
            1,
            128,
            512,
            2,
            candidate_block_length=candidate_lengths,
            cu_seqlens_q=starts,
            seqused_k=lengths,
            batch_size=1,
        )
        assert sparse_metadata.shape == (1024,) and sparse_metadata.dtype == torch.int32
        assert sparse_metadata.device.type == device
        if fake:
            assert isinstance(sparse_metadata, FakeTensor)
        for invalid, message in (
            (candidate_lengths.to(torch.int64), "int32"),
            (candidate_lengths.squeeze(1), "shape"),
            (torch.empty(3, 2, device=device, dtype=torch.int32)[:, :1], "contiguous"),
        ):
            with pytest.raises(RuntimeError, match=message):
                op(32, 1, 128, 512, 2, candidate_block_length=invalid)


@pytest.mark.parametrize("mode", ["meta", "fake"])
def test_quant_sparse_lightning_indexer_metadata(mode):
    pytest.importorskip("torch_npu")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            # Do not prepend this test's directory: its triton/ fixtures would
            # shadow the installed Triton package used by FakeTensor.
            "import runpy,sys; sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')",
            str(Path(__file__).resolve()),
            mode,
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr


if __name__ == "__main__":
    _check_native_dispatch(fake=sys.argv[1] == "fake")
