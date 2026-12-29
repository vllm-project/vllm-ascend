# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch
import torch_npu  # noqa: F401
from vllm.v1.worker.gpu import buffer_utils

from vllm_ascend.patch.worker import patch_uva


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.uint64])
@pytest.mark.parametrize("source", ["numpy", "tensor", "list"])
def test_uva_prefix_pool_reuse(monkeypatch, dtype, source):
    monkeypatch.setattr(buffer_utils, "is_uva_available", lambda: False)
    pool = buffer_utils.UvaBufferPool(4, dtype, max_concurrency=2)
    for n in [16, 3, 8, 2, 393216, 7]:
        values: np.ndarray = np.arange(n, dtype=np.int64)
        if dtype == torch.uint64:
            values = values.astype(np.uint64) + np.uint64(2**63)
        cpu = torch.from_numpy(values).to(dtype)
        data = cpu if source == "tensor" else cpu.numpy()
        if source == "list":
            data = data.tolist()
        output = pool.copy_to_uva(data)
        # Queue a reader before the next slot use, preserving pool ordering.
        saved = output.clone()
        torch.npu.synchronize()
        assert saved.cpu().tolist() == cpu.tolist()
        buf = pool._uva_bufs[pool._curr]
        assert isinstance(buf, patch_uva.AscendNonUvaBuffer)
        assert buf.cpu.is_pinned()


def test_ascend_non_uva_buffer_copies_prefix():
    buf = patch_uva.AscendNonUvaBuffer((4, 2), torch.int32)
    buf.np[:2] = np.array([[1, 2], [3, 4]], dtype=np.int32)

    output = buf.uva(2).clone()
    torch.npu.synchronize()
    torch.testing.assert_close(output.cpu(), torch.tensor([[1, 2], [3, 4]], dtype=torch.int32))
