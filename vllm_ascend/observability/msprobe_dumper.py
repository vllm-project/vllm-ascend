# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""msprobe precision-data dump lifecycle.

``additional_config.dump_config`` / ``dump_config_path`` asks msprobe to record
every forward. Which msprobe dumper does that follows the cudagraph mode, not
the configuration, and the two manage their dump window differently:
``PrecisionDebugger`` brackets every step with ``start()`` / ``stop()``, while
``AclGraphDumper`` instruments capture/replay instead — it has no ``stop()``
and is started once before graph capture.

:meth:`MsProbeDumper.bind` owns that choice and :class:`MsProbeDumper` owns the
window state, so the model runner only decides *when* a step begins and ends.
msprobe stays an optional dependency: it is imported lazily, and only when
dumping is configured.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from vllm.config.compilation import CUDAGraphMode

if TYPE_CHECKING:
    from vllm_ascend.ascend_config import AscendConfig


class MsProbeDumper:
    """One msprobe dumper plus the state of its dump window."""

    def __init__(self, debugger: Any) -> None:
        self._debugger = debugger
        self._started = False

    @classmethod
    def bind(cls, ascend_config: AscendConfig, *, cudagraph_mode: CUDAGraphMode) -> MsProbeDumper | None:
        """Build the dumper ``ascend_config`` asks for, or ``None`` if dumping is off.

        A ``None`` result is the "disabled" state: the runner then skips
        :meth:`start` / :meth:`finalize` and no msprobe code runs.
        """
        dump_config = ascend_config.dump_config_path
        if dump_config is None:
            return None
        if cudagraph_mode == CUDAGraphMode.NONE:
            from msprobe.pytorch import PrecisionDebugger

            return cls(PrecisionDebugger(dump_config))
        try:
            from msprobe.pytorch import AclGraphDumper
        except ImportError as exc:
            raise RuntimeError(_aclgraph_import_hint(exc)) from exc
        return cls(AclGraphDumper(dump_config))

    @property
    def started(self) -> bool:
        """Whether a dump window is currently open."""
        return self._started

    def start(self, model: Any, **kwargs: Any) -> None:
        """Open a dump window around ``model``, unless one is already open."""
        if self._started:
            return
        self._debugger.start(model, **kwargs)
        self._started = True

    def finalize(self, **kwargs: Any) -> None:
        """Close the current step and hand it to msprobe.

        No-op while no window is open, so paths that never started one (dummy
        runs on a cudagraph-less runner, non-last PP ranks on the pooling path)
        can call this unconditionally. ``AclGraphDumper`` keeps the window open
        across steps, so for it only ``step()`` runs here.
        """
        if not self._started:
            return
        if hasattr(self._debugger, "stop"):
            self._debugger.stop()
            self._started = False
        self._debugger.step(**kwargs)


def _aclgraph_import_hint(exc: ImportError) -> str:
    """Tell "msprobe is not installed" from "installed without the aclgraph dump extension".

    ``ImportError.name`` alone cannot tell them apart (a missing package surfaces
    as ``msprobe.pytorch``, the name in the ``from`` clause), so the parent
    package is checked as well. Anything else is left to the exception chain.
    """
    missing = exc.name
    if sys.modules.get("msprobe") is None and missing in (None, "msprobe", "msprobe.pytorch"):
        return "msprobe is not installed. Install msprobe to use dump_config in a cudagraph mode."
    if missing in ("msprobe.pytorch", "AclGraphDumper"):
        return "Failed to import AclGraphDumper from msprobe. Please rebuild msprobe with aclgraph_dump enabled."
    return "Failed to import AclGraphDumper from msprobe (see the chained exception for the cause)."
