# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Unit tests for skipping empty FULL static ACLGraph replay synchronization."""

from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.forward_context import BatchDescriptor

from vllm_ascend.attention.attention_v1 import AscendAttentionBackend
from vllm_ascend.attention.dsa_v1 import AscendDSABackend
from vllm_ascend.compilation import acl_graph, breakable_aclgraph
from vllm_ascend.compilation.breakable_aclgraph import BreakableACLGraphWrapper


def _make_graph_params(
    num_tokens: int = 8,
    *,
    events: list[object] | None = None,
    handles: list[object] | None = None,
    attn_params: list[object] | None = None,
):
    return SimpleNamespace(
        events={num_tokens: [] if events is None else events},
        handles={num_tokens: [] if handles is None else handles},
        attn_params={num_tokens: [] if attn_params is None else attn_params},
    )


def _make_acl_wrapper(*, skip_enabled: bool, attn_backend: object) -> tuple[acl_graph.ACLGraphWrapper, MagicMock]:
    desc = BatchDescriptor(num_tokens=8, num_reqs=1)
    vllm_config = SimpleNamespace(compilation_config=SimpleNamespace())
    ascend_cfg = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False))
    with patch.dict(os.environ, {"VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC": "1" if skip_enabled else "0"}), patch.object(
        acl_graph, "get_ascend_config", return_value=ascend_cfg
    ), patch.object(acl_graph.current_platform, "get_global_graph_pool", return_value=None):
        wrapper = acl_graph.ACLGraphWrapper(
            runnable=lambda *a, **kw: None,
            vllm_config=vllm_config,
            runtime_mode=CUDAGraphMode.FULL,
            use_eagle=False,
            enable_enpu=False,
        )
    wrapper.set_attn_backend(attn_backend)
    wrapper._updatable_graph_replay = MagicMock()
    replay_mock = MagicMock()
    wrapper.concrete_aclgraph_entries = {
        desc: acl_graph.ACLGraphEntry(batch_descriptor=desc, aclgraph=SimpleNamespace(replay=replay_mock), output="aok")
    }
    return wrapper, replay_mock


def _make_breakable_wrapper(*, skip_enabled: bool, attn_backend: object) -> BreakableACLGraphWrapper:
    vllm_config = SimpleNamespace(compilation_config=SimpleNamespace())
    with patch.dict(os.environ, {"VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC": "1" if skip_enabled else "0"}), patch(
        "vllm_ascend.compilation.breakable_aclgraph.BreakableCUDAGraphWrapper.__init__",
        return_value=None,
    ):
        wrapper = BreakableACLGraphWrapper(
            runnable=lambda *a, **kw: None,
            vllm_config=vllm_config,
            use_eagle=False,
            enable_enpu=False,
        )
    if skip_enabled:
        wrapper.set_attn_backend(attn_backend)
    return wrapper


class _CountingExtraCtx:
    def __init__(self, is_draft_model: bool) -> None:
        self._is_draft_model = is_draft_model
        self.reads = 0

    @property
    def is_draft_model(self) -> bool:
        self.reads += 1
        return self._is_draft_model


@pytest.mark.parametrize("env_val,expected", [("0", False), ("1", True)])
def test_wrapper_constructors_cache_flag_and_gate_breakable_setter(env_val: str, expected: bool):
    vllm_config = SimpleNamespace(compilation_config=SimpleNamespace())
    ascend_cfg = SimpleNamespace(ascend_compilation_config=SimpleNamespace(enable_super_kernel=False))
    with patch.dict(os.environ, {"VLLM_ASCEND_SKIP_SFA_REPLAY_SYNC": env_val}), patch.object(
        acl_graph, "get_ascend_config", return_value=ascend_cfg
    ), patch.object(acl_graph.current_platform, "get_global_graph_pool", return_value=None), patch(
        "vllm_ascend.compilation.breakable_aclgraph.BreakableCUDAGraphWrapper.__init__",
        return_value=None,
    ):
        acl_w = acl_graph.ACLGraphWrapper(
            runnable=lambda *a, **kw: None,
            vllm_config=vllm_config,
            runtime_mode=CUDAGraphMode.FULL,
        )
        brk_w = BreakableACLGraphWrapper(
            runnable=lambda *a, **kw: None,
            vllm_config=vllm_config,
        )
    assert acl_w._skip_empty_replay_sync is expected
    assert brk_w._skip_empty_replay_sync is expected
    assert hasattr(brk_w, "set_attn_backend") is expected
    if expected:
        brk_w.set_attn_backend(AscendDSABackend)
        assert brk_w.attn_backend is AscendDSABackend


@pytest.mark.parametrize(
    ("is_draft_model", "is_updatable_graph", "graph_params", "expected"),
    [
        # Eligible static FULL non-SFA backend (e.g. Ascend DSA) with empty legacy bucket -> skip.
        (False, False, _make_graph_params(), True),
        # Updatable graph with empty legacy bucket -> must NOT skip.
        (False, True, _make_graph_params(), False),
        # Non-EAGLE draft model -> must NOT skip (uses separate draft registries).
        (True, False, _make_graph_params(), False),
        # Uninitialized graph params -> must NOT skip.
        (False, False, None, False),
        # Each legacy param bucket populated independently -> must NOT skip.
        (False, False, _make_graph_params(events=[object()]), False),
        (False, False, _make_graph_params(handles=[object()]), False),
        (False, False, _make_graph_params(attn_params=[object()]), False),
    ],
)
def test_should_skip_empty_full_graph_replay_sync_cases(
    is_draft_model: bool,
    is_updatable_graph: bool,
    graph_params: SimpleNamespace | None,
    expected: bool,
):
    with patch.object(acl_graph, "_graph_params", graph_params):
        assert (
            acl_graph.should_skip_empty_full_graph_replay_sync(
                num_tokens=8,
                is_draft_model=is_draft_model,
                is_updatable_graph=is_updatable_graph,
            )
            is expected
        )


@pytest.mark.parametrize(
    ("case_name", "is_draft_model", "attn_backend", "is_updatable", "params_kwargs", "expected_sync_calls"),
    [
        ("eligible_static_full_dsa_empty_bucket", False, AscendDSABackend, False, {}, 0),
        ("updatable_graph_with_empty_bucket", False, AscendAttentionBackend, True, {}, 1),
        ("non_eagle_draft_model", True, AscendDSABackend, False, {}, 1),
        ("populated_events", False, AscendDSABackend, False, {"events": [object()]}, 1),
        ("populated_handles", False, AscendDSABackend, False, {"handles": [object()]}, 1),
        ("populated_attn_params", False, AscendDSABackend, False, {"attn_params": [object()]}, 1),
    ],
)
@pytest.mark.parametrize("wrapper_kind", ["acl", "breakable"])
def test_wrappers_replay_sync_barrier_matrix(
    wrapper_kind: str,
    case_name: str,
    is_draft_model: bool,
    attn_backend: object,
    is_updatable: bool,
    params_kwargs: dict[str, list[object]],
    expected_sync_calls: int,
):
    del case_name
    desc = BatchDescriptor(num_tokens=8, num_reqs=1)
    fc = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL, batch_descriptor=desc)
    params = _make_graph_params(**params_kwargs)
    extra_ctx = _CountingExtraCtx(is_draft_model)
    sync_mock = MagicMock()
    fake_npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=sync_mock))

    if wrapper_kind == "acl":
        wrapper, replay_mock = _make_acl_wrapper(skip_enabled=True, attn_backend=attn_backend)
        with patch.object(acl_graph, "_graph_params", params), patch.object(
            acl_graph, "get_forward_context", return_value=fc
        ), patch.object(acl_graph, "_EXTRA_CTX", extra_ctx), patch.object(torch, "npu", fake_npu, create=True):
            assert wrapper() == "aok"
            assert sync_mock.call_count == expected_sync_calls
            assert extra_ctx.reads == 1
            if is_updatable:
                wrapper._updatable_graph_replay.assert_called_once()
            else:
                replay_mock.assert_called_once()
    else:
        wrapper = _make_breakable_wrapper(skip_enabled=True, attn_backend=attn_backend)
        entry = SimpleNamespace(batch_descriptor=desc, output="ok")
        with patch.object(acl_graph, "_graph_params", params), patch.object(
            breakable_aclgraph, "get_forward_context", return_value=fc
        ), patch.object(breakable_aclgraph, "_EXTRA_CTX", extra_ctx), patch.object(
            torch, "npu", fake_npu, create=True
        ), patch(
            "vllm_ascend.compilation.breakable_aclgraph.BreakableCUDAGraphWrapper._replay",
            return_value=entry.output,
        ):
            assert wrapper._replay(entry, (), {}) == "ok"
            assert sync_mock.call_count == expected_sync_calls
            assert extra_ctx.reads == 1


@pytest.mark.parametrize("wrapper_kind", ["acl", "breakable"])
def test_disabled_replay_never_calls_skip_helper_or_getenv(wrapper_kind: str):
    desc = BatchDescriptor(num_tokens=8, num_reqs=1)
    fc = SimpleNamespace(cudagraph_runtime_mode=CUDAGraphMode.FULL, batch_descriptor=desc)
    sync_mock = MagicMock()
    fake_npu = SimpleNamespace(current_stream=lambda: SimpleNamespace(synchronize=sync_mock))
    helper_mock = MagicMock(side_effect=AssertionError("skip helper must not be called when disabled"))
    getenv_mock = MagicMock(side_effect=AssertionError("os.getenv must not be called on replay when disabled"))

    if wrapper_kind == "acl":
        wrapper, replay_mock = _make_acl_wrapper(skip_enabled=False, attn_backend=AscendDSABackend)
        with patch.object(acl_graph, "should_skip_empty_full_graph_replay_sync", helper_mock), patch.object(
            os, "getenv", getenv_mock
        ), patch.object(acl_graph, "get_forward_context", return_value=fc), patch.object(
            acl_graph, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False)
        ), patch.object(torch, "npu", fake_npu, create=True):
            assert wrapper() == "aok"
            assert sync_mock.call_count == 1
            replay_mock.assert_called_once()
    else:
        wrapper = _make_breakable_wrapper(skip_enabled=False, attn_backend=AscendDSABackend)
        assert not hasattr(wrapper, "set_attn_backend")
        entry = SimpleNamespace(batch_descriptor=desc, output="ok")
        with patch.object(
            breakable_aclgraph, "should_skip_empty_full_graph_replay_sync", helper_mock
        ), patch.object(os, "getenv", getenv_mock), patch.object(
            breakable_aclgraph,
            "use_updatable_graph",
            side_effect=AssertionError("use_updatable_graph must not be called when disabled"),
        ), patch.object(breakable_aclgraph, "get_forward_context", return_value=fc), patch.object(
            breakable_aclgraph, "_EXTRA_CTX", SimpleNamespace(is_draft_model=False)
        ), patch.object(torch, "npu", fake_npu, create=True), patch(
            "vllm_ascend.compilation.breakable_aclgraph.BreakableCUDAGraphWrapper._replay",
            return_value=entry.output,
        ):
            assert wrapper._replay(entry, (), {}) == "ok"
            assert sync_mock.call_count == 1

    helper_mock.assert_not_called()
    getenv_mock.assert_not_called()


def test_sleep_reset_all_graph_params_clears_breakable_graphs():
    from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper

    from vllm_ascend.device_allocator.sleep_mem_optimized import AclGraphSleepWakeupManager

    with patch.object(BreakableCUDAGraphWrapper, "clear_all_graphs") as clear_mock:
        AclGraphSleepWakeupManager.reset_all_graph_params()
        clear_mock.assert_called_once_with()
