# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cover the native SFA KV/q multistream split.

Inside the native SFA preprocessing the KV chain and the q chain only share the
fused ``qkv_lora`` projection, so an enabled switch may issue the KV chain --
rmsnorm, block quant, KV pack and cache scatter -- on an auxiliary stream while
the q projection occupies the Cube engine on the main stream. These cases pin
the stream the KV operators are issued on, the event the main stream has to
wait for, and the fallback to the single-stream order.
"""

import contextlib

import pytest
import torch

import vllm_ascend.attention.sfa_v1 as sfa_module
from vllm_ascend.attention.sfa_v1 import AscendSFAImpl


class _FakeStream:
    """Record event traffic so the test can assert the cross-stream ordering."""

    def __init__(self, name: str, log: list) -> None:
        self.name = name
        self._log = log

    def record_event(self):
        self._log.append(("record", self.name))
        return ("event", self.name)

    def wait_event(self, event) -> None:
        self._log.append(("wait", self.name, event))


def _install_streams(monkeypatch, log: list) -> tuple[_FakeStream, _FakeStream]:
    main = _FakeStream("main", log)
    aux = _FakeStream("aux", log)
    current = {"stream": main}

    monkeypatch.setattr(torch.npu, "current_stream", lambda: current["stream"])
    monkeypatch.setattr(sfa_module, "_sfa_kv_overlap_stream", lambda: aux)

    @contextlib.contextmanager
    def switch(target, *, enabled=True):
        assert enabled and target is aux
        previous = current["stream"]
        current["stream"] = target
        log.append(("enter", target.name))
        try:
            yield
        finally:
            log.append(("exit", current["stream"].name))
            current["stream"] = previous

    monkeypatch.setattr(sfa_module, "npu_stream_switch", switch)
    return main, aux


def _impl(uses_packed: bool, calls: list) -> AscendSFAImpl:
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    # uses_packed_sfa_main_cache is derived from the sparse KV layout switches.
    impl.enable_sparse_sfa_c8 = uses_packed
    impl.enable_sparse_sfa_turboquant = False

    def fake_exec_kv(*args, **kwargs):
        calls.append("exec_kv")
        return (1, 2, 3)

    def fake_store(*args, **kwargs):
        calls.append("store")

    impl.exec_kv = fake_exec_kv
    impl._store_packed_kv_cache = fake_store
    return impl


@pytest.mark.parametrize("uses_packed", [True, False], ids=["packed-cache", "direct-cache-write"])
def test_kv_chain_is_issued_on_aux_stream(monkeypatch, uses_packed):
    log: list = []
    main, aux = _install_streams(monkeypatch, log)
    calls: list = []
    impl = _impl(uses_packed, calls)
    cache, slots = (torch.zeros(4, 3),), torch.arange(4)
    metadata = object()
    kv_args = (None, None, None, cache, slots, metadata)

    event = impl._launch_kv_chain_on_aux_stream(kv_args, cache, slots, metadata)

    # The main stream hands the aux stream its state, then waits for the KV
    # completion event; only the aux stream records that event.
    assert event == ("event", "aux")
    assert log == [
        ("record", "main"),
        ("enter", "aux"),
        ("wait", "aux", ("event", "main")),
        ("record", "aux"),
        ("exit", "aux"),
    ]
    # Direct cache writes happen inside exec_kv, so only the packed layout
    # needs the separate pack + scatter step.
    assert calls == (["exec_kv", "store"] if uses_packed else ["exec_kv"])


@pytest.mark.parametrize(
    "enabled,pcp_enabled,expected",
    [
        (False, False, False),
        (True, False, True),
        (True, True, False),
        (False, True, False),
    ],
    ids=["default", "enabled", "pcp-keeps-single-stream", "disabled-on-pcp"],
)
def test_kv_q_multistream_active_requires_non_pcp(enabled, pcp_enabled, expected):
    impl = AscendSFAImpl.__new__(AscendSFAImpl)
    impl.sfa_kv_q_multistream = enabled
    impl.pcp_enabled = pcp_enabled

    assert impl.kv_q_multistream_active is expected
