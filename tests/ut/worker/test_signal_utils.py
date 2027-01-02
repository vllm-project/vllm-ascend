# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Compiler imports must not consume the engine's termination request."""

import signal
from contextlib import nullcontext
from unittest.mock import patch

import pytest

from vllm_ascend.worker.signal_utils import preserve_termination_handlers


@pytest.mark.parametrize("raises", [False, True])
def test_restores_engine_handlers_after_backend_import(raises):
    original = {signal.SIGTERM: object(), signal.SIGINT: object()}
    handlers = original.copy()
    with (
        patch("signal.getsignal", side_effect=handlers.__getitem__),
        patch("signal.signal", side_effect=handlers.__setitem__) as install,
    ):
        error_context = pytest.raises(RuntimeError) if raises else nullcontext()
        with error_context, preserve_termination_handlers():
            handlers.update({signal.SIGTERM: object(), signal.SIGINT: object()})
            if raises:
                raise RuntimeError("backend import failed")
        assert handlers == original
        assert install.call_count == 2


@pytest.mark.parametrize("body_fails", [False, True])
def test_restore_failure_preserves_primary_error_and_restores_other_handler(body_fails):
    original = {signal.SIGTERM: object(), signal.SIGINT: object()}
    body_error = RuntimeError("backend import failed")
    restore_error = OSError("signal restoration failed")

    def restore(signum, handler):
        if signum == signal.SIGTERM:
            raise restore_error

    expected = body_error if body_fails else restore_error
    with (
        patch("signal.getsignal", side_effect=original.__getitem__),
        patch("signal.signal", side_effect=restore) as install,
        pytest.raises(type(expected)) as call,
        preserve_termination_handlers(),
    ):
        if body_fails:
            raise body_error

    assert call.value is expected
    install.assert_any_call(signal.SIGTERM, original[signal.SIGTERM])
    install.assert_any_call(signal.SIGINT, original[signal.SIGINT])


def test_preserves_default_and_ignored_handlers():
    handlers: dict[signal.Signals, object] = {signal.SIGTERM: signal.SIG_DFL, signal.SIGINT: signal.SIG_IGN}
    with (
        patch("signal.getsignal", side_effect=handlers.__getitem__),
        patch("signal.signal", side_effect=handlers.__setitem__),
        preserve_termination_handlers(),
    ):
        handlers[signal.SIGTERM] = object()
        handlers[signal.SIGINT] = object()
    assert handlers == {signal.SIGTERM: signal.SIG_DFL, signal.SIGINT: signal.SIG_IGN}


def test_leaves_unknown_native_handlers_alone():
    handlers: dict[signal.Signals, object] = {signal.SIGTERM: signal.SIG_DFL, signal.SIGINT: None}
    with patch("signal.getsignal", side_effect=handlers.__getitem__), patch("signal.signal") as install:
        with preserve_termination_handlers():
            handlers[signal.SIGINT] = object()
        install.assert_called_once_with(signal.SIGTERM, signal.SIG_DFL)


@pytest.mark.parametrize("os_disposition", [signal.SIG_DFL, signal.SIG_IGN])
def test_reinstalls_handlers_even_when_registry_is_unchanged(os_disposition):
    def handle_term(signum, frame):
        pass

    handlers = {signal.SIGTERM: handle_term, signal.SIGINT: os_disposition}
    with patch("signal.getsignal", side_effect=handlers.__getitem__), patch("signal.signal") as install:
        with preserve_termination_handlers():
            pass
        assert install.call_count == 2
        install.assert_any_call(signal.SIGTERM, handle_term)
        install.assert_any_call(signal.SIGINT, os_disposition)


def test_non_main_thread_does_not_touch_process_handlers():
    with (
        patch("threading.current_thread", return_value=object()),
        patch("signal.getsignal") as get,
        patch("signal.signal") as install,
    ):
        with preserve_termination_handlers():
            pass
        get.assert_not_called()
        install.assert_not_called()
