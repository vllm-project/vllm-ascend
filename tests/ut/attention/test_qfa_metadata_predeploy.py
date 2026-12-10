# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Pre-deploy guard for the QFA INT8 metadata AICPU package."""

import sys
from types import SimpleNamespace
from typing import Any

import torch

from vllm_ascend.attention import attention_int8_gqa as attn


def _config(num_heads: int = 2, num_kv_heads: int = 1, head_size: int = 4, max_model_len: int = 4096):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            get_num_attention_heads=lambda parallel_config: num_heads,
            get_num_kv_heads=lambda parallel_config: num_kv_heads,
            get_head_size=lambda: head_size,
            max_model_len=max_model_len,
        ),
        parallel_config=SimpleNamespace(),
    )


def test_predeploy_skips_when_flashinfer_is_missing(monkeypatch):
    # The guard must never make an installation without flashinfer worse: it
    # reports "not applicable" and callers keep their normal path.
    monkeypatch.setitem(sys.modules, "flashinfer", None)
    assert attn.deploy_qfa_int8_metadata_package(_config(), device=torch.device("cpu")) is None


def test_predeploy_skips_an_unresolved_max_model_len(monkeypatch):
    # max_model_len is -1 until the engine resolves the served length; a plan
    # deployed with that invariant would be reused by every captured graph.
    calls = []
    monkeypatch.setitem(
        sys.modules,
        "flashinfer",
        SimpleNamespace(quant_flash_attn_metadata=lambda *a, **k: calls.append((a, k))),
    )

    assert attn.deploy_qfa_int8_metadata_package(_config(max_model_len=-1), device=torch.device("cpu")) is None
    assert calls == []


def test_predeploy_builds_single_token_geometry(monkeypatch):
    recorded: dict[str, Any] = {}

    def _record(*args, **kwargs):
        recorded["args"] = args
        recorded["kwargs"] = kwargs

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(quant_flash_attn_metadata=_record))
    assert attn.deploy_qfa_int8_metadata_package(_config(max_model_len=32768), device=torch.device("cpu")) is True

    # A single-token geometry is legal for the operator and the deployment is
    # per operator, not per shape: the served geometry still reuses it.
    assert recorded["args"] == (2, 1, 4)
    kwargs = recorded["kwargs"]
    assert kwargs["layout_q"] == "TND"
    assert kwargs["layout_q_descale"] == "NT"
    assert kwargs["layout_kv"] == "PA_NZ"
    assert kwargs["layout_out"] == "TND"
    assert kwargs["mask_mode"] == attn.QFA_MASK_CAUSAL
    assert kwargs["max_seqlen_q"] == 1
    assert kwargs["max_seqlen_kv"] == 32768
    assert kwargs["cu_seqlens_q"].tolist() == [0, 1]
    assert kwargs["seqused_kv"].tolist() == [1]


def test_predeploy_failure_does_not_raise(monkeypatch):
    def _boom(*args, **kwargs):
        raise RuntimeError("kernel missing")

    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(quant_flash_attn_metadata=_boom))
    assert attn.deploy_qfa_int8_metadata_package(_config(), device=torch.device("cpu")) is False


def test_predeploy_and_step_options_share_the_geometry():
    # Both producers must emit the same keyword set; a drift here plans a
    # different kernel for the deployed package than for the served step.
    cache: dict[str, Any] = {}
    impl = object.__new__(attn.AscendQFA3Int8Impl)
    impl.vllm_config = SimpleNamespace(model_config=SimpleNamespace(max_model_len=4096))
    impl._step_cache = lambda meta: cache
    cu_seqlens_q = torch.zeros(2, dtype=torch.int32)
    seqused_kv = torch.ones(1, dtype=torch.int32)

    step = impl._step_qfa_options(None, cu_seqlens_q, seqused_kv, 1, attn.QFA_MASK_NO_MASK)
    deployed = attn._qfa_metadata_kwargs(
        cu_seqlens_q=cu_seqlens_q,
        seqused_kv=seqused_kv,
        max_seqlen_q=1,
        max_seqlen_kv=4096,
        mask_mode=attn.QFA_MASK_CAUSAL,
    )

    assert set(step) == set(deployed)
    assert step["max_seqlen_kv"] == deployed["max_seqlen_kv"] == 4096
