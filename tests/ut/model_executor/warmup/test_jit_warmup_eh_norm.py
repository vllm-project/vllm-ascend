# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from unittest.mock import MagicMock

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_registry
from vllm_ascend.device.hardware import AscendDeviceType
from vllm_ascend.models.glm5next.mtp import GLM_MTP_EH_NORM
from vllm_ascend.ops.triton.linearnorm import fused_eh_norm as eh


def test_dense_mtp_warmup(monkeypatch):
    monkeypatch.setattr(eh, "get_ascend_device_type", lambda: AscendDeviceType.A2)
    owner = GLM_MTP_EH_NORM
    config = (4096, torch.bfloat16, 4096)
    registry = make_registry()
    owner.register_warmup(*config)
    assert len(registry) == 0
    with registry.activate():
        owner.register_warmup(*config)
    assert len(registry) == 1
    assert owner.get_warmup_keys(*config) == [torch.int64]
    assert not owner.get_warmup_keys(4096, torch.bfloat16, 4095)
    assert not owner.get_warmup_keys(2048, torch.bfloat16, 8192)
    assert not owner.get_warmup_keys(4096, torch.float16, 8192)
    monkeypatch.setattr(eh, "get_ascend_device_type", lambda: AscendDeviceType.A3)
    assert not owner.get_warmup_keys(*config)


@pytest.mark.parametrize("width,cutoff", [(0, 1), (3072, 1), (4096, 0)])
def test_persistent_kernel_requires_full_rows_and_positive_cutoff(width, cutoff):
    with pytest.raises(ValueError):
        eh.PersistentEhNormKernel(hidden_size=width, min_tokens=cutoff)


@pytest.mark.parametrize(
    "n,case",
    [(4095, "glm"), (4096, "glm"), (4096, "default"), (4096, "strided"), (4096, "fp16"), (4096, "a3")],
)
def test_mtp_layout_and_launch(monkeypatch, n, case):
    device = AscendDeviceType.A3 if case == "a3" else AscendDeviceType.A2
    monkeypatch.setattr(eh, "get_ascend_device_type", lambda: device)
    monkeypatch.setattr(eh, "init_device_properties_triton", lambda: None)
    monkeypatch.setattr(eh, "get_vectorcore_num", lambda: 40)
    general = MagicMock()
    monkeypatch.setattr(eh, "_fused_eh_norm_kernel", general)
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    stride = 2 if case == "strided" else 1
    x = torch.empty((n, 4096 * stride), dtype=dtype, device="meta")[:, ::stride]
    pos = torch.arange(2 * n)[::2]
    ew = torch.randn(8192, dtype=dtype)[::2]
    hw = torch.randn(8192, dtype=dtype)[1::2]
    if n < 4096 or case != "glm":
        kwargs = {} if case == "default" else {"persistent_kernel": GLM_MTP_EH_NORM}
        eh.fused_eh_norm(pos, x, x, ew, hw, 1e-5, **kwargs)
        general.__getitem__.assert_called_once_with((n,))
        args = general.__getitem__.return_value.call_args.args
        vectors = args[0], args[5], args[6]
    else:
        dense = MagicMock()
        dense.arg_names = (
            "pos_ptr",
            "embeds_ptr",
            "prev_ptr",
            "enorm_w_ptr",
            "hnorm_w_ptr",
            "eps",
            "out_ptr",
            "num_tokens",
            "H",
        )
        # The launcher caches argument names. Keep the mock off the model's
        # shared wrapper so later tests still inspect the real kernel.
        owner = eh.PersistentEhNormKernel(
            hidden_size=GLM_MTP_EH_NORM.hidden_size, min_tokens=GLM_MTP_EH_NORM.min_tokens
        )
        monkeypatch.setattr(owner, "kernel", dense)
        owner.compile(torch.int64)
        dense.__getitem__.assert_not_called()
        out = eh.fused_eh_norm(pos, x, x, ew, hw, 1e-5, persistent_kernel=owner)
        general.__getitem__.assert_not_called()
        dense.__getitem__.assert_called_once_with((80,))
        launch = dense.__getitem__.return_value.call_args.kwargs
        warmup = dense.warmup.call_args.kwargs
        assert set(launch) == set(dense.arg_names) == set(warmup) - {"grid"}
        assert launch["out_ptr"] is out
        assert launch["H"] == warmup["H"] == 4096
        assert launch["num_tokens"] == n
        for name in launch:
            if name.endswith("_ptr"):
                assert launch[name].dtype == warmup[name].dtype
        vectors = launch["pos_ptr"], launch["enorm_w_ptr"], launch["hnorm_w_ptr"]
    for vector, expected in zip(vectors, (pos, ew, hw)):
        assert vector.is_contiguous()
        torch.testing.assert_close(vector, expected)
