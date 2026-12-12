# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

import sys
import types

import pytest

from vllm_ascend.patch.platform import patch_acl_dvpp_shim


def test_acl_dvpp_shim_handles_dunders_and_preserves_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _DvppNotAvailable(types.ModuleType):
        def __getattr__(self, attr: str):
            raise RuntimeError("DVPP feature is not supported on this platform.")

    fake_acl = types.ModuleType("acl")
    fake_media = _DvppNotAvailable("acl.media")
    fake_himpi = _DvppNotAvailable("acl.himpi")

    monkeypatch.setitem(sys.modules, "acl", fake_acl)
    monkeypatch.setitem(sys.modules, "acl.media", fake_media)
    monkeypatch.setitem(sys.modules, "acl.himpi", fake_himpi)

    patch_acl_dvpp_shim.apply()
    # Calling apply() a second time must be idempotent.
    patch_acl_dvpp_shim.apply()

    assert hasattr(fake_media, "__file__")
    assert fake_media.__file__ is None
    assert not hasattr(fake_media, "__nonexistent_dunder__")
    assert not hasattr(fake_himpi, "__nonexistent_dunder__")

    with pytest.raises(RuntimeError, match="DVPP feature is not supported"):
        _ = fake_media.hi_mpi_vpc_create_chn
