# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
"""Keep engine-owned termination handlers across lazy backend initialization."""

import logging
import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager

logger = logging.getLogger(__name__)


@contextmanager
def preserve_termination_handlers() -> Iterator[None]:
    # Some compiler backend imports install process-wide handlers. The engine
    # must retain its shutdown protocol; backend atexit cleanup is unaffected.
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    handlers = {signum: signal.getsignal(signum) for signum in (signal.SIGTERM, signal.SIGINT)}
    body_failed = False
    try:
        yield
    except BaseException:
        body_failed = True
        raise
    finally:
        restore_error: Exception | None = None
        for signum, handler in handlers.items():
            # Native sigaction can change the OS disposition without changing
            # Python's getsignal() result.
            if handler is None:
                continue
            try:
                signal.signal(signum, handler)
            except Exception as error:
                if body_failed or restore_error is not None:
                    logger.warning("Failed to restore the %s handler", signum.name, exc_info=True)
                else:
                    restore_error = error
        if restore_error is not None:
            raise restore_error
